// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
// If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Sound banks.
//! A sound bank holds, in one file, everything that the sound of a game is made of: the recordings, and what is done with the recordings.
//!
//! A [`Bank`] holds sounds (WAV or Ogg Vorbis files, unchanged), buses with their effects, events, parameters, and what the parameters drive.
//! Each of these things has a *name*.
//! A game loads a bank, and after that the game uses only names: the game posts "footstep" and sets "depth".
//! The sound of a footstep is in the file, so the sound can be changed without a change to the game.
//!
//! # The file
//!
//! The file uses a format that belongs to this crate, and this module writes and reads the file byte by byte:
//!
//! ```text
//! "ARIOBANK"          8 bytes
//! version             u16
//! then sections, each:
//!   tag               4 bytes   "SNDS" "BUSS" "PARM" "EVNT" "FADE" "ATTN" "SIZE" "SEND" "LOOP" "BIND"
//!   length            u64       of what follows, in bytes
//!   count             u32       of entries, then the entries
//! ```
//!
//! Numbers are little-endian.
//! A string is a `u16` length, followed by that number of bytes of UTF-8.
//! The reader skips a section whose tag is not known.
//! The reader also skips everything that follows the entries of a section whose tag is known.
//! So this version can still read a file written by a later version of this format, for the parts that this version understands.
//!
//! Like any file that this crate reads, a bank can be damaged, or can be made to cause harm.
//! So reading a bank gives an error or a bank, and never a panic.
//! Reading a bank also never takes more memory than the length of the file.

use std::collections::HashMap;
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, MutexGuard, PoisonError};

use crate::AudioEngine;
use crate::bus::{BusError, BusId};
use crate::cue::LoopRegion;
use crate::effect::{
    Compressor, Delay, Effect, EffectError, EffectId, Filter, FilterKind, Limiter, Reverb,
};
use crate::error::AudioError;
use crate::event::{Event, EventId, EventSound, StreamSound};
use crate::mixer::VoiceSend;
use crate::parameter::{BindingId, Curve, ParameterError, ParameterId, Setting, Target};
use crate::profile::Profile;
use crate::spatial::{Attenuation, ROLLOFFS};
use crate::voices::Priority;
use crate::vorbis::Decoder as VorbisDecoder;

const MAGIC: &[u8; 8] = b"ARIOBANK";
const VERSION: u16 = 1;

/// Everything that the sound of a game is made of, by name.
/// This is what a bank file holds (see [`Bank::from_bytes`]).
/// This is also what a program builds to make a bank file (see [`Bank::to_bytes`]).
///
/// ```
/// use arioso::{Bank, BankEvent, BankSound};
///
/// # let recording = vec![0u8; 4];
/// let mut bank = Bank::default();
/// bank.sounds.push(BankSound::new("step_1", recording));
/// bank.events.push(BankEvent::new("footstep", ["step_1"]));
/// let file: Vec<u8> = bank.to_bytes();
/// assert_eq!(Bank::from_bytes(&file), Ok(bank));
/// ```
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Bank {
    pub sounds: Vec<BankSound>,
    pub buses: Vec<BankBus>,
    pub parameters: Vec<BankParameter>,
    pub events: Vec<BankEvent>,
    pub bindings: Vec<BankBinding>,
}

/// A recording in a bank.
/// The recording is a complete WAV file or a complete Ogg Vorbis file.
#[derive(Debug, Clone, PartialEq)]
pub struct BankSound {
    pub name: String,
    /// The bytes of the file.
    pub data: Vec<u8>,
    /// Whether the sound is decoded while it plays, and not decoded one time when the bank is loaded.
    /// This is for music, and for any other sound that is too long to keep decoded in memory.
    /// A streamed sound is Ogg Vorbis.
    /// An event plays a streamed sound as it plays any sound.
    /// Without an event, the program opens a streamed sound with [`AudioEngine::open_stream`](crate::AudioEngine::open_stream).
    pub streamed: bool,
}

impl BankSound {
    /// A sound that is decoded when the bank is loaded.
    pub fn new(name: impl Into<String>, data: Vec<u8>) -> Self {
        Self {
            name: name.into(),
            data,
            streamed: false,
        }
    }

    /// A sound that is decoded while it plays.
    pub fn streamed(name: impl Into<String>, data: Vec<u8>) -> Self {
        Self {
            streamed: true,
            ..Self::new(name, data)
        }
    }
}

/// A bus in a bank, with everything that is on the bus.
#[derive(Debug, Clone, PartialEq)]
pub struct BankBus {
    pub name: String,
    /// The name of the bus that this bus plays into.
    /// That bus is in this bank, or in a bank that was loaded before this bank.
    /// The name is empty for the master.
    pub output: String,
    pub gain: f32,
    /// The number of voices of this bus that are heard at the same time.
    /// `None` means no limit.
    pub voice_limit: Option<u32>,
    /// The effects of this bus, in the order in which they run.
    pub effects: Vec<Effect>,
    /// The buses that this bus sends to, by name, each with the gain of the send.
    pub sends: Vec<(String, f32)>,
}

impl BankBus {
    /// A bus with a gain of 1 that plays into the master, with no limit, no effects and no sends.
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            output: String::new(),
            gain: 1.0,
            voice_limit: None,
            effects: Vec::new(),
            sends: Vec::new(),
        }
    }
}

/// A game parameter in a bank, and the value that the parameter starts at.
#[derive(Debug, Clone, PartialEq)]
pub struct BankParameter {
    pub name: String,
    pub value: f32,
}

impl BankParameter {
    pub fn new(name: impl Into<String>, value: f32) -> Self {
        Self {
            name: name.into(),
            value,
        }
    }
}

/// An event in a bank.
/// This is an [`Event`] that has names in the places where an event has sounds and a bus.
#[derive(Debug, Clone, PartialEq)]
pub struct BankEvent {
    pub name: String,
    /// The names of the sounds that the event can play.
    /// These sounds are sounds of this bank.
    /// Most of them are decoded sounds, and streamed sounds are for music and similar sounds.
    pub sounds: Vec<String>,
    /// The name of the bus that the event plays into.
    /// That bus is in this bank, or in a bank that was loaded before this bank.
    /// The name is empty for the master.
    pub bus: String,
    pub gain: f32,
    pub gain_variation: f32,
    pub pitch: f32,
    pub pitch_variation: f32,
    pub looping: bool,
    /// The same as [`Event::loop_region`].
    pub loop_region: Option<LoopRegion>,
    pub priority: Priority,
    pub limit: Option<u32>,
    /// In seconds, the same as [`Event::fade_in`] and [`Event::fade_out`].
    pub fade_in: f32,
    pub fade_out: f32,
    /// The same as [`Event::attenuation`].
    pub attenuation: Option<Attenuation>,
    /// The same as [`Event::send`].
    /// This is the name of the bus that the instances of the event send to, in addition to the bus that they play into, and how much they send.
    /// That bus is in this bank, or in a bank that was loaded before this bank.
    pub send: Option<(String, f32)>,
}

impl BankEvent {
    /// An event that plays one of `sounds`, with the default values of [`Event::new`].
    pub fn new<S: Into<String>>(
        name: impl Into<String>,
        sounds: impl IntoIterator<Item = S>,
    ) -> Self {
        Self {
            name: name.into(),
            sounds: sounds.into_iter().map(Into::into).collect(),
            bus: String::new(),
            gain: 1.0,
            gain_variation: 0.0,
            pitch: 1.0,
            pitch_variation: 0.0,
            looping: false,
            loop_region: None,
            priority: Priority::NORMAL,
            limit: None,
            fade_in: 0.0,
            fade_out: 0.0,
            attenuation: None,
            send: None,
        }
    }
}

/// What a parameter drives, in a bank.
/// This is a [`Target`] that uses names.
#[derive(Debug, Clone, PartialEq)]
pub enum BankTarget {
    /// The gain of the bus that has this name.
    BusGain(String),
    /// The gain of the instances of the event that has this name.
    EventGain(String),
    /// The pitch of the instances of the event that has this name.
    EventPitch(String),
    /// A setting of an effect.
    /// The effect is on the bus that has this name, at place `index` in the order in which the effects run, counted from 0.
    Effect {
        bus: String,
        index: u8,
        setting: Setting,
    },
}

/// A binding in a bank.
/// The parameter that has this name drives `target` through `curve`.
#[derive(Debug, Clone, PartialEq)]
pub struct BankBinding {
    pub parameter: String,
    pub target: BankTarget,
    pub curve: Curve,
}

/// The reason why a bank could not be read or loaded.
#[derive(Debug, Clone, PartialEq)]
pub enum BankError {
    /// The file does not start as a bank file starts.
    NotABank,
    /// The file is a bank of a version that this crate does not read.
    UnsupportedVersion(u16),
    /// The file ends too early: the file announces more data than it holds.
    Truncated,
    /// Something in the file is not what is expected at that place.
    Malformed(&'static str),
    /// A sound, a bus, an event or a parameter has no name.
    EmptyName,
    /// Two things of the same kind have this name, in the bank or among the things that are already loaded.
    DuplicateName(String),
    /// Nothing of the wanted kind has this name.
    UnknownName(String),
    /// The sound that has this name could not be decoded.
    Sound { name: String, error: AudioError },
    /// The sound that has this name is not a WAV file and is not an Ogg Vorbis file.
    UnknownSoundFormat(String),
    /// A bus could not be created or connected.
    Bus(BusError),
    /// An effect could not be added.
    Effect(EffectError),
    /// A parameter could not be bound.
    Parameter(ParameterError),
}

impl fmt::Display for BankError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BankError::NotABank => write!(f, "not a sound bank"),
            BankError::UnsupportedVersion(version) => {
                write!(f, "a sound bank of version {version}, which is not read")
            }
            BankError::Truncated => write!(f, "the sound bank ends before it should"),
            BankError::Malformed(what) => write!(f, "malformed sound bank: {what}"),
            BankError::EmptyName => write!(f, "something in the sound bank has no name"),
            BankError::DuplicateName(name) => write!(f, "\"{name}\" is there twice"),
            BankError::UnknownName(name) => write!(f, "there is no \"{name}\""),
            BankError::Sound { name, error } => write!(f, "sound \"{name}\": {error:?}"),
            BankError::UnknownSoundFormat(name) => {
                write!(f, "sound \"{name}\" is neither WAV nor Ogg Vorbis")
            }
            BankError::Bus(error) => write!(f, "{error}"),
            BankError::Effect(error) => write!(f, "{error}"),
            BankError::Parameter(error) => write!(f, "{error}"),
        }
    }
}

impl std::error::Error for BankError {}

impl From<BusError> for BankError {
    fn from(error: BusError) -> Self {
        BankError::Bus(error)
    }
}

impl From<EffectError> for BankError {
    fn from(error: EffectError) -> Self {
        BankError::Effect(error)
    }
}

impl From<ParameterError> for BankError {
    fn from(error: ParameterError) -> Self {
        BankError::Parameter(error)
    }
}

/// The settings that a parameter can drive.
/// Each setting is at the place that is the number of the setting in a file.
/// New settings go at the end, because a number that was given to a setting belongs to that setting for ever.
pub(crate) const SETTINGS: [Setting; 19] = [
    Setting::FilterFrequency,
    Setting::FilterQ,
    Setting::FilterGainDb,
    Setting::DelayTime,
    Setting::DelayFeedback,
    Setting::DelayDry,
    Setting::DelayWet,
    Setting::ReverbDecay,
    Setting::ReverbDamping,
    Setting::ReverbDry,
    Setting::ReverbWet,
    Setting::CompressorThresholdDb,
    Setting::CompressorRatio,
    Setting::CompressorKneeDb,
    Setting::CompressorAttack,
    Setting::CompressorRelease,
    Setting::CompressorMakeupDb,
    Setting::LimiterCeilingDb,
    Setting::LimiterRelease,
];

/// The same for the kinds of filter.
pub(crate) const FILTER_KINDS: [FilterKind; 7] = [
    FilterKind::LowPass,
    FilterKind::HighPass,
    FilterKind::BandPass,
    FilterKind::Notch,
    FilterKind::Peak,
    FilterKind::LowShelf,
    FilterKind::HighShelf,
];

/// The number that `item` has in a file.
/// This number is the place of `item` in `table`.
fn code<T: PartialEq>(table: &[T], item: &T) -> u8 {
    table.iter().position(|entry| entry == item).unwrap_or(0) as u8
}

/// The value that means "none" in the places where a file has a limit.
const NO_LIMIT: u32 = u32::MAX;

/// A file that is being written.
struct Writer(Vec<u8>);

impl Writer {
    fn u8(&mut self, value: u8) {
        self.0.push(value);
    }

    fn u16(&mut self, value: u16) {
        self.0.extend_from_slice(&value.to_le_bytes());
    }

    fn u32(&mut self, value: u32) {
        self.0.extend_from_slice(&value.to_le_bytes());
    }

    fn u64(&mut self, value: u64) {
        self.0.extend_from_slice(&value.to_le_bytes());
    }

    fn f32(&mut self, value: f32) {
        self.0.extend_from_slice(&value.to_le_bytes());
    }

    fn f64(&mut self, value: f64) {
        self.0.extend_from_slice(&value.to_le_bytes());
    }

    /// Writes a string.
    /// If needed, the writer cuts the string at the last complete character that fits in the length that a file can give.
    fn string(&mut self, value: &str) {
        let mut end = value.len().min(u16::MAX as usize);
        while !value.is_char_boundary(end) {
            end -= 1;
        }
        self.u16(end as u16);
        self.0.extend_from_slice(&value.as_bytes()[..end]);
    }

    fn limit(&mut self, limit: Option<u32>) {
        self.u32(limit.map_or(NO_LIMIT, |limit| limit.min(NO_LIMIT - 1)));
    }

    /// Writes a section of `count` entries.
    /// `entries` writes the entries.
    /// The writer writes the tag of the section, and writes the length of the section when the length is known.
    fn section(&mut self, tag: &[u8; 4], count: usize, entries: impl FnOnce(&mut Writer)) {
        self.0.extend_from_slice(tag);
        let length_at = self.0.len();
        self.u64(0);
        self.u32(count as u32);
        entries(self);
        let length = (self.0.len() - length_at - 8) as u64;
        self.0[length_at..length_at + 8].copy_from_slice(&length.to_le_bytes());
    }

    fn effect(&mut self, effect: &Effect) {
        match effect {
            Effect::Filter(filter) => {
                self.u8(0);
                self.u8(code(&FILTER_KINDS, &filter.kind));
                for value in [filter.frequency, filter.q, filter.gain_db] {
                    self.f32(value);
                }
            }
            Effect::Delay(delay) => {
                self.u8(1);
                for value in [delay.time, delay.feedback, delay.dry, delay.wet] {
                    self.f32(value);
                }
            }
            Effect::Reverb(reverb) => {
                self.u8(2);
                for value in [reverb.decay, reverb.damping, reverb.dry, reverb.wet] {
                    self.f32(value);
                }
            }
            Effect::Compressor(c) => {
                self.u8(3);
                let values = [
                    c.threshold_db,
                    c.ratio,
                    c.knee_db,
                    c.attack,
                    c.release,
                    c.makeup_db,
                ];
                for value in values {
                    self.f32(value);
                }
            }
            Effect::Limiter(limiter) => {
                self.u8(4);
                self.f32(limiter.ceiling_db);
                self.f32(limiter.release);
            }
        }
    }
}

/// A file that is being read.
/// Every read is checked against what is left of the file.
struct Reader<'a> {
    data: &'a [u8],
}

impl<'a> Reader<'a> {
    fn bytes(&mut self, count: usize) -> Result<&'a [u8], BankError> {
        if count > self.data.len() {
            return Err(BankError::Truncated);
        }
        let (taken, rest) = self.data.split_at(count);
        self.data = rest;
        Ok(taken)
    }

    fn array<const N: usize>(&mut self) -> Result<[u8; N], BankError> {
        let mut array = [0; N];
        array.copy_from_slice(self.bytes(N)?);
        Ok(array)
    }

    fn u8(&mut self) -> Result<u8, BankError> {
        Ok(self.array::<1>()?[0])
    }

    fn u16(&mut self) -> Result<u16, BankError> {
        Ok(u16::from_le_bytes(self.array()?))
    }

    fn u32(&mut self) -> Result<u32, BankError> {
        Ok(u32::from_le_bytes(self.array()?))
    }

    fn u64(&mut self) -> Result<u64, BankError> {
        Ok(u64::from_le_bytes(self.array()?))
    }

    fn f32(&mut self) -> Result<f32, BankError> {
        Ok(f32::from_le_bytes(self.array()?))
    }

    fn f64(&mut self) -> Result<f64, BankError> {
        Ok(f64::from_le_bytes(self.array()?))
    }

    fn string(&mut self) -> Result<String, BankError> {
        let length = self.u16()? as usize;
        let bytes = self.bytes(length)?;
        match std::str::from_utf8(bytes) {
            Ok(string) => Ok(string.to_owned()),
            Err(_) => Err(BankError::Malformed("a name that is not text")),
        }
    }

    fn limit(&mut self) -> Result<Option<u32>, BankError> {
        let limit = self.u32()?;
        Ok((limit != NO_LIMIT).then_some(limit))
    }

    /// Reads `count` entries with `entry`.
    /// The reader does not reserve memory for the entries before it reads them.
    /// The reason is that a count is only a number in a file, and a file can claim four thousand million entries in twelve bytes.
    fn entries<T>(
        &mut self,
        count: usize,
        mut entry: impl FnMut(&mut Self) -> Result<T, BankError>,
    ) -> Result<Vec<T>, BankError> {
        let mut entries = Vec::new();
        for _ in 0..count {
            entries.push(entry(self)?);
        }
        Ok(entries)
    }

    fn effect(&mut self) -> Result<Effect, BankError> {
        Ok(match self.u8()? {
            0 => {
                let kind = FILTER_KINDS
                    .get(self.u8()? as usize)
                    .ok_or(BankError::Malformed("a kind of filter there isn't"))?;
                Effect::Filter(Filter {
                    kind: *kind,
                    frequency: self.f32()?,
                    q: self.f32()?,
                    gain_db: self.f32()?,
                })
            }
            1 => Effect::Delay(Delay {
                time: self.f32()?,
                feedback: self.f32()?,
                dry: self.f32()?,
                wet: self.f32()?,
            }),
            2 => Effect::Reverb(Reverb {
                decay: self.f32()?,
                damping: self.f32()?,
                dry: self.f32()?,
                wet: self.f32()?,
            }),
            3 => Effect::Compressor(Compressor {
                threshold_db: self.f32()?,
                ratio: self.f32()?,
                knee_db: self.f32()?,
                attack: self.f32()?,
                release: self.f32()?,
                makeup_db: self.f32()?,
            }),
            4 => Effect::Limiter(Limiter {
                ceiling_db: self.f32()?,
                release: self.f32()?,
            }),
            _ => return Err(BankError::Malformed("a kind of effect there isn't")),
        })
    }

    fn sound(&mut self) -> Result<BankSound, BankError> {
        let name = self.string()?;
        let streamed = self.u8()? != 0;
        let length = self.u64()?;
        // If the length is larger than any file on this machine can be, then the length is past the end of this file.
        let length = usize::try_from(length).map_err(|_| BankError::Truncated)?;
        let data = self.bytes(length)?.to_vec();
        Ok(BankSound {
            name,
            data,
            streamed,
        })
    }

    fn bus(&mut self) -> Result<BankBus, BankError> {
        let name = self.string()?;
        let output = self.string()?;
        let gain = self.f32()?;
        let voice_limit = self.limit()?;
        let effects = self.u8()? as usize;
        let effects = self.entries(effects, Self::effect)?;
        let sends = self.u8()? as usize;
        let sends = self.entries(sends, |reader| Ok((reader.string()?, reader.f32()?)))?;
        Ok(BankBus {
            name,
            output,
            gain,
            voice_limit,
            effects,
            sends,
        })
    }

    fn event(&mut self) -> Result<BankEvent, BankError> {
        let name = self.string()?;
        let bus = self.string()?;
        let gain = self.f32()?;
        let gain_variation = self.f32()?;
        let pitch = self.f32()?;
        let pitch_variation = self.f32()?;
        let looping = self.u8()? != 0;
        let priority = Priority(self.u8()?);
        let limit = self.limit()?;
        let sounds = self.u16()? as usize;
        let sounds = self.entries(sounds, Self::string)?;
        Ok(BankEvent {
            name,
            sounds,
            bus,
            gain,
            gain_variation,
            pitch,
            pitch_variation,
            looping,
            loop_region: None,
            priority,
            limit,
            fade_in: 0.0,
            fade_out: 0.0,
            attenuation: None,
            send: None,
        })
    }

    /// Reads the send of one event.
    /// First comes the event, given by its place among the events of the file, then the name of the bus, then the gain.
    fn send(&mut self) -> Result<(u32, String, f32), BankError> {
        Ok((self.u32()?, self.string()?, self.f32()?))
    }

    /// Reads the attenuation of one event.
    /// First comes the event, given by its place among the events of the file, then the two distances, the rolloff and the far cutoff.
    fn attenuation(&mut self) -> Result<(u32, Attenuation), BankError> {
        let event = self.u32()?;
        let min_distance = self.f32()?;
        let max_distance = self.f32()?;
        let rolloff = ROLLOFFS
            .get(self.u8()? as usize)
            .ok_or(BankError::Malformed("a rolloff there isn't"))?;
        let attenuation = Attenuation {
            min_distance,
            max_distance,
            rolloff: *rolloff,
            far_cutoff: self.f32()?,
            size: None,
        };
        Ok((event, attenuation))
    }

    /// Reads the size of the thing that the attenuation of one event applies to.
    /// First comes the event, given by its place among the events of the file, then the size.
    fn size(&mut self) -> Result<(u32, f32), BankError> {
        Ok((self.u32()?, self.f32()?))
    }

    /// Reads the fades of one event.
    /// First comes the event, given by its place among the events of the file, then the fade in, then the fade out.
    fn fade(&mut self) -> Result<(u32, f32, f32), BankError> {
        Ok((self.u32()?, self.f32()?, self.f32()?))
    }

    /// The index of an event, and the part of its sounds that repeats.
    fn loop_region(&mut self) -> Result<(u32, LoopRegion), BankError> {
        let (event, start) = (self.u32()?, self.f64()?);
        let (has_end, end) = (self.u8()? != 0, self.f64()?);
        let end = has_end.then_some(end);
        Ok((event, LoopRegion { start, end }))
    }

    fn binding(&mut self) -> Result<BankBinding, BankError> {
        let parameter = self.string()?;
        let target = match self.u8()? {
            0 => BankTarget::BusGain(self.string()?),
            1 => BankTarget::EventGain(self.string()?),
            2 => BankTarget::EventPitch(self.string()?),
            3 => {
                let bus = self.string()?;
                let index = self.u8()?;
                let setting = SETTINGS
                    .get(self.u8()? as usize)
                    .ok_or(BankError::Malformed("a setting there isn't"))?;
                BankTarget::Effect {
                    bus,
                    index,
                    setting: *setting,
                }
            }
            _ => return Err(BankError::Malformed("a kind of target there isn't")),
        };
        let points = self.u16()? as usize;
        let points = self.entries(points, |reader| Ok((reader.f32()?, reader.f32()?)))?;
        Ok(BankBinding {
            parameter,
            target,
            curve: Curve::new(points),
        })
    }
}

impl Bank {
    /// Returns the bank as the bytes of a file (see the documentation of the module for the format).
    ///
    /// The function leaves out what the format has no room for.
    /// For a name, the function leaves out what is after 65 535 bytes.
    /// For the effects or the sends of a bus, the function leaves out those after the 255th.
    /// For the sounds of an event or the points of a curve, the function leaves out those after the 65 535th.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut file = Writer(Vec::new());
        file.0.extend_from_slice(MAGIC);
        file.u16(VERSION);

        file.section(b"SNDS", self.sounds.len(), |file| {
            for sound in &self.sounds {
                file.string(&sound.name);
                file.u8(sound.streamed as u8);
                file.u64(sound.data.len() as u64);
                file.0.extend_from_slice(&sound.data);
            }
        });
        file.section(b"BUSS", self.buses.len(), |file| {
            for bus in &self.buses {
                file.string(&bus.name);
                file.string(&bus.output);
                file.f32(bus.gain);
                file.limit(bus.voice_limit);
                let effects = &bus.effects[..bus.effects.len().min(u8::MAX as usize)];
                file.u8(effects.len() as u8);
                effects.iter().for_each(|effect| file.effect(effect));
                let sends = &bus.sends[..bus.sends.len().min(u8::MAX as usize)];
                file.u8(sends.len() as u8);
                for (to, gain) in sends {
                    file.string(to);
                    file.f32(*gain);
                }
            }
        });
        file.section(b"PARM", self.parameters.len(), |file| {
            for parameter in &self.parameters {
                file.string(&parameter.name);
                file.f32(parameter.value);
            }
        });
        file.section(b"EVNT", self.events.len(), |file| {
            for event in &self.events {
                file.string(&event.name);
                file.string(&event.bus);
                let numbers = [
                    event.gain,
                    event.gain_variation,
                    event.pitch,
                    event.pitch_variation,
                ];
                numbers.into_iter().for_each(|number| file.f32(number));
                file.u8(event.looping as u8);
                file.u8(event.priority.0);
                file.limit(event.limit);
                let sounds = &event.sounds[..event.sounds.len().min(u16::MAX as usize)];
                file.u16(sounds.len() as u16);
                sounds.iter().for_each(|sound| file.string(sound));
            }
        });
        // The fades are written only for the events that fade.
        // The section is written only if at least one event fades.
        // So a bank with no fades gives the same file as before fades existed.
        let fading = |event: &&BankEvent| event.fade_in != 0.0 || event.fade_out != 0.0;
        let fades = self.events.iter().filter(fading).count();
        if fades > 0 {
            file.section(b"FADE", fades, |file| {
                for (index, event) in self.events.iter().enumerate() {
                    if fading(&event) {
                        file.u32(index as u32);
                        file.f32(event.fade_in);
                        file.f32(event.fade_out);
                    }
                }
            });
        }
        // The same is done for the events that have their own attenuation.
        let own = self
            .events
            .iter()
            .filter(|event| event.attenuation.is_some());
        if own.clone().count() > 0 {
            file.section(b"ATTN", own.count(), |file| {
                for (index, event) in self.events.iter().enumerate() {
                    if let Some(attenuation) = &event.attenuation {
                        file.u32(index as u32);
                        file.f32(attenuation.min_distance);
                        file.f32(attenuation.max_distance);
                        file.u8(code(&ROLLOFFS, &attenuation.rolloff));
                        file.f32(attenuation.far_cutoff);
                    }
                }
            });
        }
        // The same is done for the events whose attenuation applies to a thing that has its own size.
        // The sizes go in a separate section.
        // So the section before it stays the same as it was before sizes existed.
        let size = |event: &BankEvent| event.attenuation.and_then(|attenuation| attenuation.size);
        let sized = self.events.iter().filter_map(size).count();
        if sized > 0 {
            file.section(b"SIZE", sized, |file| {
                for (index, event) in self.events.iter().enumerate() {
                    if let Some(size) = size(event) {
                        file.u32(index as u32);
                        file.f32(size);
                    }
                }
            });
        }
        // The same is done for the events that send to a bus in addition to their own bus.
        let sending = self.events.iter().filter(|event| event.send.is_some());
        if sending.clone().count() > 0 {
            file.section(b"SEND", sending.count(), |file| {
                for (index, event) in self.events.iter().enumerate() {
                    if let Some((bus, gain)) = &event.send {
                        file.u32(index as u32);
                        file.string(bus);
                        file.f32(*gain);
                    }
                }
            });
        }
        // The same is done for the events that repeat only a part of their sounds.
        let regions = self.events.iter().filter_map(|event| event.loop_region);
        if regions.clone().count() > 0 {
            file.section(b"LOOP", regions.count(), |file| {
                for (index, event) in self.events.iter().enumerate() {
                    if let Some(region) = &event.loop_region {
                        file.u32(index as u32);
                        file.f64(region.start);
                        file.u8(region.end.is_some() as u8);
                        file.f64(region.end.unwrap_or(0.0));
                    }
                }
            });
        }
        file.section(b"BIND", self.bindings.len(), |file| {
            for binding in &self.bindings {
                file.string(&binding.parameter);
                match &binding.target {
                    BankTarget::BusGain(bus) => {
                        file.u8(0);
                        file.string(bus);
                    }
                    BankTarget::EventGain(event) => {
                        file.u8(1);
                        file.string(event);
                    }
                    BankTarget::EventPitch(event) => {
                        file.u8(2);
                        file.string(event);
                    }
                    BankTarget::Effect {
                        bus,
                        index,
                        setting,
                    } => {
                        file.u8(3);
                        file.string(bus);
                        file.u8(*index);
                        file.u8(code(&SETTINGS, setting));
                    }
                }
                let points = binding.curve.points();
                let points = &points[..points.len().min(u16::MAX as usize)];
                file.u16(points.len() as u16);
                for (x, y) in points {
                    file.f32(*x);
                    file.f32(*y);
                }
            }
        });
        file.0
    }

    /// Reads a bank from the bytes of a file.
    /// This function checks only that the file is a bank.
    /// Loading the bank finds out whether the sounds can be decoded and whether the names lead to something (see [`AudioEngine::load_bank`](crate::AudioEngine::load_bank)).
    pub fn from_bytes(data: &[u8]) -> Result<Bank, BankError> {
        let mut file = Reader { data };
        if file.bytes(MAGIC.len()).ok() != Some(&MAGIC[..]) {
            return Err(BankError::NotABank);
        }
        let version = file.u16()?;
        if version != VERSION {
            return Err(BankError::UnsupportedVersion(version));
        }

        let mut bank = Bank::default();
        let mut fades = Vec::new();
        let mut attenuations = Vec::new();
        let mut sizes = Vec::new();
        let mut sends = Vec::new();
        let mut regions = Vec::new();
        while !file.data.is_empty() {
            let tag: [u8; 4] = file.array()?;
            let length = usize::try_from(file.u64()?).map_err(|_| BankError::Truncated)?;
            let mut section = Reader {
                data: file.bytes(length)?,
            };
            // A section of a kind that this version does not know says nothing about how many entries it has.
            // So the reader does not ask such a section for its count.
            match &tag {
                b"SNDS" => {
                    let count = section.u32()? as usize;
                    bank.sounds.extend(section.entries(count, Reader::sound)?);
                }
                b"BUSS" => {
                    let count = section.u32()? as usize;
                    bank.buses.extend(section.entries(count, Reader::bus)?);
                }
                b"PARM" => {
                    let count = section.u32()? as usize;
                    let parameters = section.entries(count, |reader| {
                        Ok(BankParameter {
                            name: reader.string()?,
                            value: reader.f32()?,
                        })
                    })?;
                    bank.parameters.extend(parameters);
                }
                b"EVNT" => {
                    let count = section.u32()? as usize;
                    bank.events.extend(section.entries(count, Reader::event)?);
                }
                b"BIND" => {
                    let count = section.u32()? as usize;
                    bank.bindings
                        .extend(section.entries(count, Reader::binding)?);
                }
                b"FADE" => {
                    let count = section.u32()? as usize;
                    fades.extend(section.entries(count, Reader::fade)?);
                }
                b"ATTN" => {
                    let count = section.u32()? as usize;
                    attenuations.extend(section.entries(count, Reader::attenuation)?);
                }
                b"SIZE" => {
                    let count = section.u32()? as usize;
                    sizes.extend(section.entries(count, Reader::size)?);
                }
                b"SEND" => {
                    let count = section.u32()? as usize;
                    sends.extend(section.entries(count, Reader::send)?);
                }
                b"LOOP" => {
                    let count = section.u32()? as usize;
                    regions.extend(section.entries(count, Reader::loop_region)?);
                }
                _ => {}
            }
        }
        // The place of the section in the file does not matter, because all the events of the file are read at this point.
        for (event, fade_in, fade_out) in fades {
            let Some(event) = bank.events.get_mut(event as usize) else {
                return Err(BankError::Malformed(
                    "a fade for an event that is not there",
                ));
            };
            event.fade_in = fade_in;
            event.fade_out = fade_out;
        }
        for (event, attenuation) in attenuations {
            let Some(event) = bank.events.get_mut(event as usize) else {
                return Err(BankError::Malformed(
                    "an attenuation for an event that is not there",
                ));
            };
            event.attenuation = Some(attenuation);
        }
        // (The sizes come after the attenuations, because the sizes are a part of the attenuations.)
        for (event, size) in sizes {
            let attenuation = bank
                .events
                .get_mut(event as usize)
                .and_then(|event| event.attenuation.as_mut());
            let Some(attenuation) = attenuation else {
                return Err(BankError::Malformed(
                    "a size for an event that has no attenuation",
                ));
            };
            attenuation.size = Some(size);
        }
        for (event, bus, gain) in sends {
            let Some(event) = bank.events.get_mut(event as usize) else {
                return Err(BankError::Malformed(
                    "a send for an event that is not there",
                ));
            };
            event.send = Some((bus, gain));
        }
        for (event, region) in regions {
            let Some(event) = bank.events.get_mut(event as usize) else {
                return Err(BankError::Malformed(
                    "a loop region for an event that is not there",
                ));
            };
            event.loop_region = Some(region);
        }
        Ok(bank)
    }
}

static NEXT_BANK_ID: AtomicU64 = AtomicU64::new(1);

/// Identifies a bank that is loaded.
/// The id is valid from [`AudioEngine::load_bank`](crate::AudioEngine::load_bank) to [`AudioEngine::unload_bank`](crate::AudioEngine::unload_bank).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BankId(u64);

/// What the loading of one bank added to the engine, in the order in which it was added.
/// This is what the unloading of the bank removes.
#[derive(Default)]
struct Loaded {
    streams: Vec<String>,
    parameters: Vec<(String, ParameterId)>,
    buses: Vec<(String, BusId)>,
    events: Vec<(String, EventId)>,
    bindings: Vec<BindingId>,
}

/// The names that things have, and which bank gave which name.
/// The names are those that the loaded banks gave, and those that the program itself gave to buses.
#[derive(Default)]
pub(crate) struct Registry {
    buses: HashMap<String, BusId>,
    /// For each bus name, the effects that a bank put on that bus, in order.
    effects: HashMap<String, Vec<EffectId>>,
    events: HashMap<String, EventId>,
    parameters: HashMap<String, ParameterId>,
    /// The sounds that are decoded while they play, each one opened.
    /// What is played is another decoder of the same stream (see [`VorbisDecoder::from_start`]).
    streams: HashMap<String, VorbisDecoder>,
    loaded: HashMap<BankId, Loaded>,
}

/// The reason why a thing could not be given a name (see [`AudioEngine::name_bus`](crate::AudioEngine::name_bus), [`AudioEngine::name_event`](crate::AudioEngine::name_event) and [`AudioEngine::name_parameter`](crate::AudioEngine::name_parameter)).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NameError {
    /// The thing to name does not exist: it was removed, or its id belongs to another engine.
    Unknown,
    /// The name is empty, and an empty name is not a name.
    Empty,
    /// Another thing of the same kind has this name.
    Taken,
    /// The thing already has a name.
    /// The thing keeps the name that a sound bank or the program gave to it.
    AlreadyNamed,
}

impl fmt::Display for NameError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            NameError::Unknown => write!(f, "there is no such thing to name"),
            NameError::Empty => write!(f, "nothing is not a name"),
            NameError::Taken => write!(f, "that name is taken"),
            NameError::AlreadyNamed => write!(f, "it has a name already"),
        }
    }
}

impl std::error::Error for NameError {}

/// Gives `id` the name `name` among `names`, if this is possible.
fn give<T: Copy + PartialEq>(
    names: &mut HashMap<String, T>,
    id: T,
    name: String,
) -> Result<(), NameError> {
    if name.is_empty() {
        return Err(NameError::Empty);
    }
    if names.values().any(|named| *named == id) {
        return Err(NameError::AlreadyNamed);
    }
    if names.contains_key(&name) {
        return Err(NameError::Taken);
    }
    names.insert(name, id);
    Ok(())
}

/// The name that `id` has among `names`, if `id` has a name.
fn name_of<T: PartialEq>(names: &HashMap<String, T>, id: T) -> Option<String> {
    let mut named = names.iter().filter(|(_, named)| **named == id);
    named.next().map(|(name, _)| name.clone())
}

impl Registry {
    /// `event` is gone.
    /// After this call, no name refers to `event`.
    pub(crate) fn forget_event(&mut self, event: EventId) {
        self.events.retain(|_, named| *named != event);
    }

    /// `parameter` is gone.
    /// After this call, no name refers to `parameter`.
    pub(crate) fn forget_parameter(&mut self, parameter: ParameterId) {
        self.parameters.retain(|_, named| *named != parameter);
    }

    /// `bus` is gone.
    /// After this call, no name refers to `bus`, and that name no longer refers to the effects that were on `bus`.
    pub(crate) fn forget_bus(&mut self, bus: BusId) {
        let effects = &mut self.effects;
        self.buses.retain(|name, named| {
            let kept = *named != bus;
            if !kept {
                effects.remove(name);
            }
            kept
        });
    }

    /// Gives the buses, the events and the parameters of `profile` the names that they have.
    pub(crate) fn name(&self, profile: &mut Profile) {
        for bus in &mut profile.buses {
            bus.name = name_of(&self.buses, bus.id);
        }
        for event in &mut profile.events {
            event.name = name_of(&self.events, event.id);
        }
        for parameter in &mut profile.parameters {
            parameter.name = name_of(&self.parameters, parameter.id);
        }
    }
}

/// Returns `name` if it is a usable name: `name` must not be empty, and must not be in `taken` already.
fn fresh<T>(name: &str, taken: &HashMap<String, T>) -> Result<String, BankError> {
    if name.is_empty() {
        Err(BankError::EmptyName)
    } else if taken.contains_key(name) {
        Err(BankError::DuplicateName(name.to_owned()))
    } else {
        Ok(name.to_owned())
    }
}

/// The thing that has the name `name` in `named`.
fn named<T: Copy>(name: &str, named: &HashMap<String, T>) -> Result<T, BankError> {
    named
        .get(name)
        .copied()
        .ok_or_else(|| BankError::UnknownName(name.to_owned()))
}

/// The bus that has this name.
/// An empty name means the master.
fn bus_named(name: &str, buses: &HashMap<String, BusId>) -> Result<BusId, BankError> {
    if name.is_empty() {
        Ok(BusId::MASTER)
    } else {
        named(name, buses)
    }
}

impl AudioEngine {
    pub(crate) fn banks(&self) -> MutexGuard<'_, Registry> {
        self.banks.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Loads a bank.
    /// The engine decodes the sounds of the bank.
    /// The engine makes the buses of the bank with their effects, the parameters, the events and the bindings.
    /// The engine gives each of these things its name.
    /// [`AudioEngine::find_event`] and the similar functions find a thing by its name.
    /// A bank that is loaded later can also refer to a thing by its name.
    ///
    /// ```no_run
    /// # use arioso::{AudioEngine, Bank, VoicePosition};
    /// let engine = AudioEngine::new();
    /// let bank = Bank::from_bytes(&std::fs::read("game.bank")?)?;
    /// engine.load_bank(&bank)?;
    ///
    /// // From this point, the game uses names.
    /// if let Some(footstep) = engine.find_event("footstep") {
    ///     engine.post_event(footstep, VoicePosition::Fixed);
    /// }
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// Names belong to the whole engine.
    /// Two buses cannot have the same name, even if the two buses come from different banks.
    /// The same rule applies to two events, two parameters or two streamed sounds.
    /// A bank can name a bus or a parameter of a bank that was loaded before it.
    /// In this way, one bank holds the buses, and the other banks hold the sounds that play into these buses.
    ///
    /// The engine loads a bank completely or not at all.
    /// If there is an error, the engine removes everything that the bank already added.
    /// Decoding the sounds is the part that takes time.
    /// This time is in proportion to the amount of sound.
    /// The engine decodes the sounds before it does anything else, and the decoding blocks nothing.
    pub fn load_bank(&self, bank: &Bank) -> Result<BankId, BankError> {
        // Decode the sounds first, with no lock held, because this is the slow part.
        let mut sounds: HashMap<String, EventSound> = HashMap::new();
        let mut streams: HashMap<String, VorbisDecoder> = HashMap::new();
        for sound in &bank.sounds {
            let name = fresh(&sound.name, &sounds)?;
            let failed = |error| BankError::Sound {
                name: sound.name.clone(),
                error,
            };
            let ogg = sound.data.starts_with(b"OggS");
            if sound.streamed {
                // Open the file once now.
                // In this way, the engine refuses a file that cannot be played together with its bank, and does not find the problem later when the music should start.
                // The engine keeps this opened file for all the time: each time the sound is played, the sound is played from this opened file.
                if !ogg {
                    return Err(BankError::UnknownSoundFormat(name));
                }
                let decoder = crate::open_ogg_vorbis(&sound.data).map_err(failed)?;
                sounds.insert(name.clone(), StreamSound::from(decoder.from_start()).into());
                streams.insert(name, decoder);
            } else if ogg {
                let clip = crate::parse_ogg_vorbis(&sound.data).map_err(failed)?;
                sounds.insert(name, Arc::new(clip).into());
            } else if sound.data.starts_with(b"RIFF") {
                let clip = crate::parse_wav(&sound.data).map_err(failed)?;
                sounds.insert(name, Arc::new(clip).into());
            } else {
                return Err(BankError::UnknownSoundFormat(name));
            }
        }

        let mut registry = self.banks();
        let mut loaded = Loaded::default();
        match self.build(bank, &sounds, streams, &mut registry, &mut loaded) {
            Ok(()) => {
                let id = BankId(NEXT_BANK_ID.fetch_add(1, Ordering::Relaxed));
                registry.loaded.insert(id, loaded);
                Ok(id)
            }
            Err(error) => {
                self.take_down(&mut registry, loaded);
                Err(error)
            }
        }
    }

    /// Adds to the engine the things that `bank` describes.
    /// The function records each thing in `loaded` when the thing is added.
    /// So, if there is an error, the things that were added can be removed.
    fn build(
        &self,
        bank: &Bank,
        sounds: &HashMap<String, EventSound>,
        streams: HashMap<String, VorbisDecoder>,
        registry: &mut Registry,
        loaded: &mut Loaded,
    ) -> Result<(), BankError> {
        for (name, stream) in streams {
            let name = fresh(&name, &registry.streams)?;
            registry.streams.insert(name.clone(), stream);
            loaded.streams.push(name);
        }

        for parameter in &bank.parameters {
            let name = fresh(&parameter.name, &registry.parameters)?;
            let id = self.create_parameter(parameter.value);
            registry.parameters.insert(name.clone(), id);
            loaded.parameters.push((name, id));
        }

        // The bank can hold its buses in any order.
        // The loop makes each bus when the bus that it plays into exists.
        // The loop continues as long as it still makes progress.
        let mut waiting: Vec<&BankBus> = bank.buses.iter().collect();
        while !waiting.is_empty() {
            let before = waiting.len();
            let mut still_waiting = Vec::new();
            for bus in waiting {
                let Ok(output) = bus_named(&bus.output, &registry.buses) else {
                    still_waiting.push(bus);
                    continue;
                };
                let name = fresh(&bus.name, &registry.buses)?;
                let id = self.create_bus(output)?;
                registry.buses.insert(name.clone(), id);
                loaded.buses.push((name.clone(), id));
                self.set_bus_gain(id, bus.gain);
                if let Some(limit) = bus.voice_limit {
                    self.set_bus_voice_limit(id, Some(limit as usize));
                }
                let mut effects = Vec::new();
                for effect in &bus.effects {
                    effects.push(self.add_effect(id, *effect)?);
                }
                registry.effects.insert(name, effects);
            }
            waiting = still_waiting;
            if waiting.len() == before {
                // No bus that is left plays into a bus that exists or that will exist.
                // The buses that are left play into nothing, or they play into each other.
                return Err(BankError::UnknownName(waiting[0].output.clone()));
            }
        }
        for bus in &bank.buses {
            let from = named(&bus.name, &registry.buses)?;
            for (to, gain) in &bus.sends {
                self.set_bus_send(from, named(to, &registry.buses)?, *gain)?;
            }
        }

        for event in &bank.events {
            let name = fresh(&event.name, &registry.events)?;
            let mut recordings = Vec::new();
            for sound in &event.sounds {
                match sounds.get(sound) {
                    Some(sound) => recordings.push(sound.clone()),
                    None => return Err(BankError::UnknownName(sound.clone())),
                }
            }
            let id = self.create_event(Event {
                bus: bus_named(&event.bus, &registry.buses)?,
                gain: event.gain,
                gain_variation: event.gain_variation,
                pitch: event.pitch,
                pitch_variation: event.pitch_variation,
                looping: event.looping,
                loop_region: event.loop_region,
                priority: event.priority,
                limit: event.limit.map(|limit| limit as usize),
                fade_in: event.fade_in,
                fade_out: event.fade_out,
                attenuation: event.attenuation,
                send: match &event.send {
                    Some((bus, gain)) => Some(VoiceSend::new(named(bus, &registry.buses)?, *gain)),
                    None => None,
                },
                ..Event::new(recordings)
            });
            registry.events.insert(name.clone(), id);
            loaded.events.push((name, id));
        }

        for binding in &bank.bindings {
            let parameter = named(&binding.parameter, &registry.parameters)?;
            let target = match &binding.target {
                BankTarget::BusGain(bus) => Target::BusGain(named(bus, &registry.buses)?),
                BankTarget::EventGain(event) => Target::EventGain(named(event, &registry.events)?),
                BankTarget::EventPitch(event) => {
                    Target::EventPitch(named(event, &registry.events)?)
                }
                BankTarget::Effect {
                    bus,
                    index,
                    setting,
                } => {
                    let effect = registry
                        .effects
                        .get(bus)
                        .and_then(|effects| effects.get(*index as usize))
                        .ok_or_else(|| BankError::UnknownName(bus.clone()))?;
                    Target::Effect(*effect, *setting)
                }
            };
            let id = self.bind(parameter, target, binding.curve.clone())?;
            loaded.bindings.push(id);
        }
        Ok(())
    }

    /// Removes from the engine everything that is in `loaded`.
    /// Also removes from the registry the names that these things had.
    fn take_down(&self, registry: &mut Registry, loaded: Loaded) {
        // (This function asks the control itself to do all of this.
        // The names are held here, and the functions of the engine itself ask for the names.)
        for binding in loaded.bindings {
            self.control().unbind(binding);
        }
        // The registry forgets the thing, not the name.
        // If the program removed a thing itself, the name of this thing became free.
        // Another thing may have this name now.
        for (_, event) in loaded.events {
            let mut control = self.control();
            control.stop_event(event);
            control.remove_event(event);
            drop(control);
            registry.forget_event(event);
        }
        for (_, parameter) in loaded.parameters {
            self.control().remove_parameter(parameter);
            registry.forget_parameter(parameter);
        }
        // The last bus made is the first bus removed.
        // In this way, a bus is removed before the bus that it plays into.
        for (_, bus) in loaded.buses.into_iter().rev() {
            // The bus is missing only if the program removed the bus itself.
            let _ = self.control().remove_bus(bus);
            registry.forget_bus(bus);
        }
        for name in loaded.streams {
            registry.streams.remove(&name);
        }
    }

    /// Unloads a bank.
    /// The engine removes the events of the bank (the engine stops them first), the bindings, the parameters, the buses with their effects, and the names.
    /// Voices that play the sounds of the bank directly continue to play until they end.
    /// If the bank is not loaded, there is nothing to unload.
    ///
    /// The engine also removes the things that other banks refer to.
    /// So unload the banks that name the buses or the parameters of a bank before you unload that bank.
    pub fn unload_bank(&self, bank: BankId) {
        let mut registry = self.banks();
        if let Some(loaded) = registry.loaded.remove(&bank) {
            self.take_down(&mut registry, loaded);
        }
    }

    /// Returns the event that has this name.
    /// A loaded bank gave the name, or the program gave the name (see [`AudioEngine::name_event`]).
    pub fn find_event(&self, name: &str) -> Option<EventId> {
        self.banks().events.get(name).copied()
    }

    /// Gives a name to `event`, in the same way that a sound bank gives names to its own events.
    /// After that, [`AudioEngine::find_event`] finds the event.
    /// A bank that is loaded later can use this name to make a parameter drive the gain or the pitch of the event.
    /// The profile of the engine shows the event by this name (see [`AudioEngine::profile`]).
    ///
    /// The rules are the same as for a bus (see [`AudioEngine::name_bus`]).
    /// A name belongs to the event as long as the event exists.
    /// Two events cannot have the same name.
    /// An event can be named only once.
    pub fn name_event(&self, event: EventId, name: impl Into<String>) -> Result<(), NameError> {
        // The function holds the names while it looks for the event.
        // So the event cannot be removed during this time without its name being removed after it.
        let mut registry = self.banks();
        if !self.control().has_event(event) {
            return Err(NameError::Unknown);
        }
        give(&mut registry.events, event, name.into())
    }

    /// Returns the name of `event`, if the event has a name.
    /// A loaded bank gave the name, or the program gave the name.
    pub fn event_name(&self, event: EventId) -> Option<String> {
        name_of(&self.banks().events, event)
    }

    /// Returns the bus that has this name.
    /// A loaded bank gave the name, or the program gave the name (see [`AudioEngine::name_bus`]).
    pub fn find_bus(&self, name: &str) -> Option<BusId> {
        self.banks().buses.get(name).copied()
    }

    /// Gives a name to `bus`, in the same way that a sound bank gives names to its own buses.
    /// After that, [`AudioEngine::find_bus`] finds the bus.
    /// A bank that is loaded later can play into the bus or send to the bus by this name.
    /// The profile of the engine shows the bus by this name (see [`AudioEngine::profile`]).
    ///
    /// ```no_run
    /// # use arioso::{AudioEngine, BusId};
    /// # let engine = AudioEngine::new();
    /// let music = engine.create_bus(BusId::MASTER)?;
    /// engine.name_bus(music, "music")?;
    /// assert_eq!(engine.find_bus("music"), Some(music));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// A name belongs to a bus as long as the bus exists, and the name becomes free when the bus is removed.
    /// The function returns an error in these cases: the bus does not exist any more, the name is empty, another bus has the name, or the bus already has a name.
    /// The other bus can be a bus of a bank or a bus of the program.
    /// A bus can be named only once.
    /// The master can be named like any other bus.
    /// Events and parameters are named in the same way, and each kind has its own names (see [`AudioEngine::name_event`] and [`AudioEngine::name_parameter`]).
    pub fn name_bus(&self, bus: BusId, name: impl Into<String>) -> Result<(), NameError> {
        // The function holds the names while it looks for the bus.
        // So the bus cannot be removed during this time without its name being removed after it.
        let mut registry = self.banks();
        if self.control().check_bus(bus).is_err() {
            return Err(NameError::Unknown);
        }
        give(&mut registry.buses, bus, name.into())
    }

    /// Returns the name of `bus`, if the bus has a name.
    /// A loaded bank gave the name, or the program gave the name.
    pub fn bus_name(&self, bus: BusId) -> Option<String> {
        name_of(&self.banks().buses, bus)
    }

    /// Returns the parameter that has this name.
    /// A loaded bank gave the name, or the program gave the name (see [`AudioEngine::name_parameter`]).
    pub fn find_parameter(&self, name: &str) -> Option<ParameterId> {
        self.banks().parameters.get(name).copied()
    }

    /// Gives a name to `parameter`, in the same way that a sound bank gives names to its own parameters.
    /// After that, [`AudioEngine::find_parameter`] finds the parameter.
    /// A bank that is loaded later can bind the parameter by this name.
    /// The profile of the engine shows the parameter by this name, with its value (see [`AudioEngine::profile`]).
    ///
    /// The rules are the same as for a bus (see [`AudioEngine::name_bus`]).
    /// A name belongs to the parameter as long as the parameter exists.
    /// Two parameters cannot have the same name.
    /// A parameter can be named only once.
    pub fn name_parameter(
        &self,
        parameter: ParameterId,
        name: impl Into<String>,
    ) -> Result<(), NameError> {
        // The function holds the names while it looks for the parameter.
        // So the parameter cannot be removed during this time without its name being removed after it.
        let mut registry = self.banks();
        if self.control().parameter(parameter).is_none() {
            return Err(NameError::Unknown);
        }
        give(&mut registry.parameters, parameter, name.into())
    }

    /// Returns the name of `parameter`, if the parameter has a name.
    /// A loaded bank gave the name, or the program gave the name.
    pub fn parameter_name(&self, parameter: ParameterId) -> Option<String> {
        name_of(&self.banks().parameters, parameter)
    }

    /// Opens the streamed sound that a loaded bank has under this name.
    /// The program can then play the sound with [`AudioEngine::play_stream`] or [`AudioEngine::play_stream_with`].
    /// The engine decodes the sound while the sound plays, from the data that the bank holds for this sound.
    /// Returns `None` if there is no sound with this name.
    ///
    /// An event that names the sound does the same thing each time the event is posted.
    /// This function is for playing a streamed sound without an event.
    pub fn open_stream(&self, name: &str) -> Option<VorbisDecoder> {
        self.banks()
            .streams
            .get(name)
            .map(VorbisDecoder::from_start)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clip::Clip;
    use crate::event::Shot;
    use crate::spatial::Rolloff;
    use crate::{VoicePosition, encode_wav};

    /// A WAV file that holds `frames` frames, all at the same constant `level`.
    fn level_wav(level: f32, frames: usize) -> Vec<u8> {
        encode_wav(&Clip {
            samples: vec![level; frames],
            sample_rate: 48_000,
            channels: 1,
        })
    }

    /// A real Ogg Vorbis file, about one second long.
    fn ogg() -> Vec<u8> {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/mono_8k_libvorbis_q2.ogg"
        );
        std::fs::read(path).expect("the fixture is part of the crate")
    }

    fn halving() -> Curve {
        Curve::linear((0.0, 1.0), (1.0, 0.5))
    }

    /// A bank that holds some things of every kind.
    /// The sounds of the bank are `frames` frames long.
    fn whole_bank(frames: usize) -> Bank {
        let through = Delay {
            time: 0.001,
            feedback: 0.0,
            dry: 1.0,
            wet: 0.0,
        };
        let only_wet = Reverb {
            dry: 0.0,
            wet: 1.0,
            ..Reverb::default()
        };
        let binding = |target| BankBinding {
            parameter: "depth".into(),
            target,
            curve: halving(),
        };
        Bank {
            sounds: vec![
                BankSound::new("step_a", level_wav(0.5, frames)),
                BankSound::new("step_b", level_wav(0.5, frames)),
                BankSound::streamed("music", ogg()),
            ],
            buses: vec![
                // This bus comes before the bus that it plays into, because the order is free.
                BankBus {
                    output: "world".into(),
                    voice_limit: Some(4),
                    ..BankBus::new("footsteps")
                },
                BankBus {
                    gain: 0.5,
                    effects: vec![Filter::low_pass(20_000.0).into(), through.into()],
                    sends: vec![("room".into(), 0.0)],
                    ..BankBus::new("world")
                },
                BankBus {
                    effects: vec![only_wet.into()],
                    ..BankBus::new("room")
                },
            ],
            parameters: vec![
                BankParameter::new("depth", 0.0),
                BankParameter::new("revs", 0.25),
            ],
            events: vec![
                BankEvent {
                    bus: "footsteps".into(),
                    gain: 0.5,
                    pitch: 1.5,
                    looping: true,
                    priority: Priority::HIGH,
                    limit: Some(2),
                    ..BankEvent::new("footstep", ["step_a", "step_b"])
                },
                BankEvent {
                    gain_variation: 1.0,
                    pitch_variation: 12.0,
                    fade_in: 0.25,
                    fade_out: 0.5,
                    attenuation: Some(Attenuation::inverse(2.0, 40.0).with_far_cutoff(1200.0)),
                    send: Some(("room".into(), 0.25)),
                    ..BankEvent::new("varied", ["step_b"])
                },
            ],
            bindings: vec![
                binding(BankTarget::BusGain("world".into())),
                binding(BankTarget::Effect {
                    bus: "world".into(),
                    index: 1,
                    setting: Setting::DelayDry,
                }),
                BankBinding {
                    parameter: "revs".into(),
                    target: BankTarget::EventGain("footstep".into()),
                    curve: Curve::new([(0.0, 0.5)]),
                },
                BankBinding {
                    parameter: "revs".into(),
                    target: BankTarget::EventPitch("footstep".into()),
                    curve: Curve::new([(0.0, 1.0), (10.0, 1.0)]),
                },
            ],
        }
    }

    /// The level that comes out of the engine, after the changes have settled.
    fn level(engine: &AudioEngine) -> f32 {
        let mut out = vec![0.0; 2400 * 2];
        let mixer = engine.offline.as_ref().expect("a stand-in device");
        mixer.lock().unwrap().fill_buffer(&mut out, 2, 48_000);
        out[2 * 2399]
    }

    #[test]
    fn an_event_of_a_bank_plays_a_streamed_sound_as_it_plays_any() {
        let engine = AudioEngine::with_device_at(48_000);
        let mut bank = whole_bank(4800);
        bank.events = vec![
            BankEvent {
                looping: true,
                ..BankEvent::new("theme", ["music"])
            },
            BankEvent::new("either", ["step_a", "music"]),
        ];
        bank.bindings.clear();
        let id = engine
            .load_bank(&bank)
            .expect("streamed sounds are for events too");
        let theme = engine.find_event("theme").unwrap();
        let either = engine.find_event("either").unwrap();

        // The draw gives the stream, already opened.
        // Each time, the stream is the recording from its start.
        let shot = engine.control().draw_event(theme).unwrap();
        let EventSound::Stream(stream) = &shot.plays else {
            panic!("a clip where the stream was named");
        };
        let mut first = stream.open().unwrap();
        let mut second = stream.open().unwrap();
        assert_eq!((first.sample_rate(), first.channels()), (8000, 1));
        let start = first.next_frames().unwrap().unwrap();
        first.next_frames().unwrap().unwrap();
        assert_eq!(second.next_frames().unwrap().unwrap(), start);
        // An event can also have sounds of both kinds, and then the two kinds are used one after the other.
        let kinds: Vec<bool> = (0..6)
            .map(|_| engine.control().draw_event(either).unwrap())
            .map(|shot| matches!(shot.plays, EventSound::Stream(_)))
            .collect();
        assert!(kinds.windows(2).all(|pair| pair[0] != pair[1]), "{kinds:?}");

        // When the event is posted, the sound is heard after its decoding has started.
        // Here the test asks for the sound faster than the sound can be decoded, so the sound is heard in short pieces.
        let voice = engine.post_event(theme, VoicePosition::Fixed);
        let heard = || {
            let mut out = vec![0.0; 512];
            let mixer = engine.offline.as_ref().expect("a stand-in device");
            mixer.lock().unwrap().fill_buffer(&mut out, 2, 48_000);
            out.iter().any(|&sample| sample != 0.0)
        };
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
        while !heard() {
            assert!(std::time::Instant::now() < deadline, "never heard");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert!(engine.is_voice_active(voice));
        // The voice goes away together with its bank.
        engine.unload_bank(id);
        level(&engine);
        assert!(!engine.is_voice_active(voice));

        // A sound, streamed or not, can be named only by the events of its own bank.
        bank.events.clear();
        engine.load_bank(&bank).unwrap();
        for sound in ["music", "step_a"] {
            let other = Bank {
                events: vec![BankEvent::new("late", [sound])],
                ..Bank::default()
            };
            assert_eq!(
                engine.load_bank(&other),
                Err(BankError::UnknownName(sound.into()))
            );
        }
    }

    #[test]
    fn the_fades_of_an_event_are_in_its_bank() {
        let bank = whole_bank(96_000);
        assert_eq!(Bank::from_bytes(&bank.to_bytes()), Ok(bank.clone()));

        // If no event of a bank has a fade, the file of the bank is the same as it was before fades existed.
        // The fades are stored in their own section, and this section holds only the events that have a fade.
        let mut plain = bank.clone();
        plain.events[1].fade_in = 0.0;
        plain.events[1].fade_out = 0.0;
        let has_fades = |file: &[u8]| file.windows(4).any(|tag| tag == b"FADE");
        assert!(has_fades(&bank.to_bytes()) && !has_fades(&plain.to_bytes()));
        let section = 4 + 8 + 4;
        assert_eq!(bank.to_bytes().len(), plain.to_bytes().len() + section + 12);
        // A fade in only one direction is enough for an event to have fades.
        for (event, fade_in, fade_out) in [(0, 0.5, 0.0), (1, 0.0, 0.5)] {
            let mut one = plain.clone();
            one.events[event].fade_in = fade_in;
            one.events[event].fade_out = fade_out;
            assert_eq!(one.to_bytes().len(), bank.to_bytes().len());
            assert_eq!(Bank::from_bytes(&one.to_bytes()), Ok(one));
        }

        // The section identifies each event by its position, and the section itself can be anywhere in the file.
        // The section cannot refer to an event that does not exist.
        let fades_of = |event: u32| {
            let mut section = b"ARIOBANK\x01\x00FADE".to_vec();
            section.extend_from_slice(&16u64.to_le_bytes());
            section.extend_from_slice(&1u32.to_le_bytes());
            section.extend_from_slice(&event.to_le_bytes());
            section.extend_from_slice(&1.5f32.to_le_bytes());
            section.extend_from_slice(&2.5f32.to_le_bytes());
            section.extend_from_slice(&plain.to_bytes()[10..]);
            Bank::from_bytes(&section)
        };
        let first = fades_of(0).unwrap();
        assert_eq!(
            (first.events[0].fade_in, first.events[0].fade_out),
            (1.5, 2.5)
        );
        assert_eq!(first.events[1], plain.events[1]);
        assert_eq!(
            fades_of(2),
            Err(BankError::Malformed(
                "a fade for an event that is not there"
            ))
        );

        // After the bank is loaded, the event has fades: its instances fade in...
        let engine = AudioEngine::with_device_at(48_000);
        engine.load_bank(&bank).unwrap();
        let varied = engine.find_event("varied").unwrap();
        let shot: Shot = engine.control().draw_event(varied).unwrap();
        assert_eq!(shot.fade_in, 0.25);
        // ...and, when the event is stopped, its instances fade out over half a second: 24 000 frames, which is ten of these buffers.
        let voice = engine.post_event(varied, VoicePosition::Fixed);
        level(&engine);
        engine.stop_event(varied);
        (0..9).for_each(|_| _ = level(&engine));
        assert!(engine.is_voice_active(voice), "stopped at once");
        (0..2).for_each(|_| _ = level(&engine));
        assert!(!engine.is_voice_active(voice));
    }

    #[test]
    fn the_program_names_a_bus_as_a_bank_names_its_own() {
        let engine = AudioEngine::with_device_at(48_000);
        let music = engine.create_bus(BusId::MASTER).unwrap();
        let other = engine.create_bus(BusId::MASTER).unwrap();
        assert_eq!(engine.bus_name(music), None);
        assert_eq!(engine.find_bus("music"), None);

        // After the bus is named, the engine finds the bus by its name, and the bus has this name.
        assert_eq!(engine.name_bus(music, "music"), Ok(()));
        assert_eq!(engine.find_bus("music"), Some(music));
        assert_eq!(engine.bus_name(music).as_deref(), Some("music"));
        assert_eq!(engine.bus_name(other), None);
        // The master can be named like any other bus.
        assert_eq!(engine.name_bus(BusId::MASTER, String::from("main")), Ok(()));
        assert_eq!(engine.find_bus("main"), Some(BusId::MASTER));

        // A name belongs to only one bus, a bus has only one name, and an empty text is not a name.
        assert_eq!(engine.name_bus(other, "music"), Err(NameError::Taken));
        assert_eq!(
            engine.name_bus(music, "tunes"),
            Err(NameError::AlreadyNamed)
        );
        assert_eq!(
            engine.name_bus(music, "music"),
            Err(NameError::AlreadyNamed)
        );
        assert_eq!(engine.name_bus(other, ""), Err(NameError::Empty));
        assert_eq!(engine.find_bus("tunes"), None);
        assert_eq!(engine.find_bus(""), None);
        assert_eq!(engine.bus_name(other), None);
        assert_eq!(engine.bus_name(music).as_deref(), Some("music"));

        // The profile shows the bus by its name.
        engine.name_bus(other, "the other").unwrap();
        let profile = engine.profile();
        let names: Vec<Option<&str>> = profile
            .buses
            .iter()
            .map(|bus| bus.name.as_deref())
            .collect();
        assert_eq!(names, [Some("main"), Some("music"), Some("the other")]);
        let printed = profile.to_string();
        assert!(printed.contains("\nmain "), "{printed}");
        assert!(printed.contains("\n  the other "), "{printed}");

        // When a bus is removed, its name becomes free for another bus.
        engine.remove_bus(music).unwrap();
        assert_eq!(engine.find_bus("music"), None);
        assert_eq!(engine.bus_name(music), None);
        assert_eq!(engine.name_bus(music, "music"), Err(NameError::Unknown));
        assert_eq!(engine.name_bus(music, ""), Err(NameError::Unknown));
        let again = engine.create_bus(BusId::MASTER).unwrap();
        assert_eq!(engine.name_bus(again, "music"), Ok(()));
        assert_eq!(engine.find_bus("music"), Some(again));
        assert_eq!(engine.find_bus("the other"), Some(other));
        // A bus that could not be removed keeps its name.
        assert_eq!(engine.remove_bus(BusId::MASTER), Err(BusError::Master));
        assert_eq!(engine.find_bus("main"), Some(BusId::MASTER));

        // Each error has a message that says what the error is.
        assert_eq!(
            NameError::Unknown.to_string(),
            "there is no such thing to name"
        );
        assert_eq!(NameError::Empty.to_string(), "nothing is not a name");
        assert_eq!(NameError::Taken.to_string(), "that name is taken");
        assert_eq!(NameError::AlreadyNamed.to_string(), "it has a name already");
    }

    #[test]
    fn the_program_names_its_events_and_its_parameters_too() {
        let engine = AudioEngine::with_device_at(48_000);
        let clip = Arc::new(Clip {
            samples: vec![0.25; 4800],
            sample_rate: 48_000,
            channels: 1,
        });
        let looping = || Event {
            looping: true,
            ..Event::new([clip.clone()])
        };
        let (hum, other) = (
            engine.create_event(looping()),
            engine.create_event(looping()),
        );
        let (depth, speed) = (engine.create_parameter(0.5), engine.create_parameter(2.0));
        assert_eq!(
            (engine.event_name(hum), engine.find_event("hum")),
            (None, None)
        );
        assert_eq!(engine.parameter_name(depth), None);
        assert_eq!(engine.find_parameter("depth"), None);

        // After each thing is named, the engine finds the thing by its name, and the thing has this name.
        assert_eq!(engine.name_event(hum, "hum"), Ok(()));
        assert_eq!(engine.name_parameter(depth, String::from("depth")), Ok(()));
        assert_eq!(engine.find_event("hum"), Some(hum));
        assert_eq!(engine.event_name(hum).as_deref(), Some("hum"));
        assert_eq!(engine.find_parameter("depth"), Some(depth));
        assert_eq!(engine.parameter_name(depth).as_deref(), Some("depth"));
        assert_eq!(engine.event_name(other), None);
        assert_eq!(engine.parameter_name(speed), None);

        // Each kind has its own names: a name that one kind uses can also be used in another kind.
        let bus = engine.create_bus(BusId::MASTER).unwrap();
        assert_eq!(engine.name_bus(bus, "hum"), Ok(()));
        assert_eq!(engine.name_parameter(speed, "hum"), Ok(()));
        assert_eq!(engine.name_event(other, "depth"), Ok(()));
        assert_eq!(engine.find_event("depth"), Some(other));
        assert_eq!(engine.find_parameter("hum"), Some(speed));
        assert_eq!(engine.find_bus("depth"), None);

        // Inside one kind: a name is for one thing only, a thing has one name only, and an empty text is not a name.
        let third = engine.create_event(looping());
        assert_eq!(engine.name_event(third, "hum"), Err(NameError::Taken));
        assert_eq!(
            engine.name_event(hum, "drone"),
            Err(NameError::AlreadyNamed)
        );
        assert_eq!(engine.name_event(third, ""), Err(NameError::Empty));
        let gauge = engine.create_parameter(0.0);
        assert_eq!(engine.name_parameter(gauge, "depth"), Err(NameError::Taken));
        assert_eq!(
            engine.name_parameter(depth, "deep"),
            Err(NameError::AlreadyNamed)
        );
        assert_eq!(engine.name_parameter(gauge, ""), Err(NameError::Empty));
        assert_eq!(
            (engine.event_name(third), engine.parameter_name(gauge)),
            (None, None)
        );
        assert_eq!(engine.find_event("drone"), None);
        assert_eq!(engine.find_parameter("deep"), None);

        // The profile shows these things by their names: the events that are playing, and every parameter with its value.
        engine.post_event(hum, VoicePosition::Fixed);
        engine.post_event(third, VoicePosition::Fixed);
        level(&engine);
        let profile = engine.profile();
        let playing: Vec<Option<&str>> = profile.events.iter().map(|e| e.name.as_deref()).collect();
        assert_eq!(playing, [Some("hum"), None]);
        let parameters: Vec<(Option<&str>, f32)> = profile
            .parameters
            .iter()
            .map(|parameter| (parameter.name.as_deref(), parameter.value))
            .collect();
        assert_eq!(
            parameters,
            [(Some("depth"), 0.5), (Some("hum"), 2.0), (None, 0.0)]
        );
        assert_eq!(profile.parameters[0].id, depth);
        let printed = profile.to_string();
        assert!(
            printed.contains("\nhum                            1\n"),
            "{printed}"
        );
        assert!(
            printed.contains("\ndepth                      0.500\n"),
            "{printed}"
        );
        engine.set_parameter(depth, 0.75);
        assert_eq!(engine.profile().parameters[0].value, 0.75);

        // When each thing is removed, its name becomes free for another thing.
        engine.remove_event(hum);
        engine.remove_parameter(depth);
        assert_eq!(
            (engine.find_event("hum"), engine.event_name(hum)),
            (None, None)
        );
        assert_eq!(engine.find_parameter("depth"), None);
        assert_eq!(engine.parameter_name(depth), None);
        assert_eq!(engine.name_event(hum, "hum"), Err(NameError::Unknown));
        assert_eq!(engine.name_event(hum, ""), Err(NameError::Unknown));
        assert_eq!(
            engine.name_parameter(depth, "depth"),
            Err(NameError::Unknown)
        );
        assert_eq!(engine.name_parameter(depth, ""), Err(NameError::Unknown));
        assert_eq!(engine.name_event(third, "hum"), Ok(()));
        assert_eq!(engine.name_parameter(gauge, "depth"), Ok(()));
        assert_eq!(engine.find_event("depth"), Some(other));
        assert_eq!(engine.find_parameter("hum"), Some(speed));
        assert_eq!(engine.profile().parameters.len(), 2);
    }

    #[test]
    fn banks_and_the_program_share_the_names_of_events_and_parameters() {
        let engine = AudioEngine::with_device_at(48_000);
        let steady = Arc::new(Clip {
            samples: vec![0.5; 4800],
            sample_rate: 48_000,
            channels: 1,
        });
        let hum = engine.create_event(Event {
            looping: true,
            ..Event::new([steady])
        });
        let tension = engine.create_parameter(1.0);
        engine.name_event(hum, "hum").unwrap();
        engine.name_parameter(tension, "tension").unwrap();

        // A bank binds the parameter of the program to the event of the program, by their names.
        let binding = Bank {
            bindings: vec![BankBinding {
                parameter: "tension".into(),
                target: BankTarget::EventGain("hum".into()),
                curve: halving(),
            }],
            ..Bank::default()
        };
        let id = engine.load_bank(&binding).unwrap();
        engine.post_event(hum, VoicePosition::Fixed);
        assert_eq!(level(&engine), 0.25);
        // The program named these things, so a bank cannot name them again.
        let taking = |bank: Bank| engine.load_bank(&bank).unwrap_err();
        assert_eq!(
            taking(Bank {
                events: vec![BankEvent::new("hum", [""; 0])],
                ..Bank::default()
            }),
            BankError::DuplicateName("hum".into())
        );
        assert_eq!(
            taking(Bank {
                parameters: vec![BankParameter::new("tension", 0.0)],
                ..Bank::default()
            }),
            BankError::DuplicateName("tension".into())
        );
        // When the bank is unloaded, the binding of the bank is removed, and the things of the program stay.
        engine.unload_bank(id);
        assert_eq!(level(&engine), 0.5);
        assert_eq!(engine.find_event("hum"), Some(hum));
        assert_eq!(engine.find_parameter("tension"), Some(tension));
        assert_eq!(engine.parameter(tension), Some(1.0));

        // In the same way, the program cannot name again the things that a bank named, and the program cannot take their names.
        let bank = whole_bank(100);
        let id = engine.load_bank(&bank).unwrap();
        let footstep = engine.find_event("footstep").unwrap();
        let revs = engine.find_parameter("revs").unwrap();
        assert_eq!(engine.event_name(footstep).as_deref(), Some("footstep"));
        assert_eq!(engine.parameter_name(revs).as_deref(), Some("revs"));
        assert_eq!(
            engine.name_event(footstep, "pas"),
            Err(NameError::AlreadyNamed)
        );
        assert_eq!(
            engine.name_parameter(revs, "tours"),
            Err(NameError::AlreadyNamed)
        );
        let unnamed = engine.create_event(Event::default());
        assert_eq!(
            engine.name_event(unnamed, "footstep"),
            Err(NameError::Taken)
        );
        let nameless = engine.create_parameter(0.0);
        assert_eq!(
            engine.name_parameter(nameless, "revs"),
            Err(NameError::Taken)
        );

        // The program removes things that belong to a bank while the bank is still loaded.
        // The names become free.
        // If another thing takes one of these names, the name stays with that other thing when the bank is unloaded.
        engine.remove_event(footstep);
        engine.remove_parameter(revs);
        assert_eq!(engine.find_event("footstep"), None);
        assert_eq!(engine.find_parameter("revs"), None);
        assert_eq!(engine.name_event(unnamed, "footstep"), Ok(()));
        assert_eq!(engine.name_parameter(nameless, "revs"), Ok(()));
        let varied = engine.find_event("varied").unwrap();
        let depth = engine.find_parameter("depth").unwrap();
        engine.unload_bank(id);
        assert_eq!(engine.find_event("footstep"), Some(unnamed));
        assert_eq!(engine.find_parameter("revs"), Some(nameless));
        assert_eq!(engine.find_event("varied"), None);
        // The things of the bank are removed, and not only their names.
        // Nothing is left to post, to set or to name.
        let voice = engine.post_event(varied, VoicePosition::Fixed);
        level(&engine);
        assert!(!engine.is_voice_active(voice));
        assert_eq!(engine.name_event(varied, "again"), Err(NameError::Unknown));
        assert_eq!(engine.parameter(depth), None);
        assert_eq!(
            engine.name_parameter(depth, "again"),
            Err(NameError::Unknown)
        );
        assert_eq!(engine.find_parameter("depth"), None);
        assert_eq!(engine.find_parameter("tension"), Some(tension));
    }

    #[test]
    fn banks_and_the_program_share_the_names_of_buses() {
        let engine = AudioEngine::with_device_at(48_000);
        let mix = engine.create_bus(BusId::MASTER).unwrap();
        engine.name_bus(mix, "mix").unwrap();

        // A bank plays into a bus that the program named, sends to this bus, and makes a parameter drive this bus, always by the name of the bus.
        let bank = Bank {
            buses: vec![BankBus {
                output: "mix".into(),
                sends: vec![("mix".into(), 0.5)],
                effects: vec![Filter::low_pass(900.0).into()],
                ..BankBus::new("world")
            }],
            parameters: vec![BankParameter::new("depth", 1.0)],
            bindings: vec![BankBinding {
                parameter: "depth".into(),
                target: BankTarget::BusGain("mix".into()),
                curve: halving(),
            }],
            ..Bank::default()
        };
        let id = engine.load_bank(&bank).unwrap();
        let world = engine.find_bus("world").unwrap();
        let profile = engine.profile();
        let of = |bus: BusId| profile.buses.iter().find(|shown| shown.id == bus).unwrap();
        assert_eq!(of(world).output, Some(mix));
        assert_eq!(of(mix).gain, 0.5);
        // The program cannot name again the things that the bank named.
        // The program cannot use the names of the bank, in the same way that the bank cannot use the names of the program.
        assert_eq!(
            engine.name_bus(world, "monde"),
            Err(NameError::AlreadyNamed)
        );
        let unnamed = engine.create_bus(BusId::MASTER).unwrap();
        assert_eq!(engine.name_bus(unnamed, "world"), Err(NameError::Taken));
        assert_eq!(
            engine.load_bank(&Bank {
                buses: vec![BankBus::new("mix")],
                ..Bank::default()
            }),
            Err(BankError::DuplicateName("mix".into()))
        );
        assert_eq!(engine.find_bus("mix"), Some(mix));

        // When the bank is unloaded, the things of the bank are removed, and the things of the program stay.
        engine.unload_bank(id);
        assert_eq!(engine.find_bus("world"), None);
        assert_eq!(engine.find_bus("mix"), Some(mix));
        assert_eq!(engine.bus_name(mix).as_deref(), Some("mix"));
        assert_eq!(engine.name_bus(unnamed, "world"), Ok(()));
        assert_eq!(engine.remove_bus(mix), Ok(()));
    }

    #[test]
    fn a_name_freed_by_one_bank_and_taken_by_another_is_the_others() {
        let engine = AudioEngine::with_device_at(48_000);
        let with_world = |effects: Vec<Effect>| Bank {
            buses: vec![BankBus {
                effects,
                ..BankBus::new("world")
            }],
            ..Bank::default()
        };
        // The program removes a bus of a bank while the bank is still loaded.
        // The name becomes free, and a second bank can give this name to one of its own buses.
        let first = engine
            .load_bank(&with_world(vec![Filter::low_pass(900.0).into()]))
            .unwrap();
        let gone = engine.find_bus("world").unwrap();
        engine.remove_bus(gone).unwrap();
        assert_eq!(engine.find_bus("world"), None);
        let second = engine
            .load_bank(&with_world(vec![Reverb::default().into()]))
            .unwrap();
        let kept = engine.find_bus("world").unwrap();
        assert_ne!(kept, gone);

        // The first bank is unloaded, and its bus was already removed.
        // The things of the second bank stay with the second bank: its bus, its name, and the effect that a binding would find on the bus by this name.
        engine.unload_bank(first);
        assert_eq!(engine.find_bus("world"), Some(kept));
        assert_eq!(engine.bus_name(kept).as_deref(), Some("world"));
        assert_eq!(engine.profile().buses.len(), 2);
        let driving = Bank {
            parameters: vec![BankParameter::new("size", 0.5)],
            bindings: vec![BankBinding {
                parameter: "size".into(),
                target: BankTarget::Effect {
                    bus: "world".into(),
                    index: 0,
                    setting: Setting::ReverbDecay,
                },
                curve: halving(),
            }],
            ..Bank::default()
        };
        let third = engine
            .load_bank(&driving)
            .expect("the reverb is there by that name");
        engine.unload_bank(third);
        engine.unload_bank(second);
        assert_eq!(engine.find_bus("world"), None);
        assert_eq!(engine.profile().buses.len(), 1);

        // The effects that a bank put on a bus belong to the bus, not to the name.
        // When the name is given to a bus of the program, the name refers to no effect at all.
        // The result is the same as on an engine that never had a bus of a bank with this name.
        let refused = |engine: &AudioEngine| {
            let bare = engine.create_bus(BusId::MASTER).unwrap();
            engine.name_bus(bare, "world").unwrap();
            engine
                .load_bank(&driving)
                .expect_err("there is no effect on it")
        };
        let once_a_banks = AudioEngine::with_device_at(48_000);
        once_a_banks
            .load_bank(&with_world(vec![Reverb::default().into()]))
            .unwrap();
        let gone = once_a_banks.find_bus("world").unwrap();
        once_a_banks.remove_bus(gone).unwrap();
        let never_a_banks = AudioEngine::with_device_at(48_000);
        assert_eq!(refused(&once_a_banks), refused(&never_a_banks));
    }

    #[test]
    fn a_profile_has_the_names_the_banks_gave() {
        let engine = AudioEngine::with_device_at(48_000);
        engine.set_profiling(true);
        engine.load_bank(&whole_bank(4800)).unwrap();
        let footstep = engine.find_event("footstep").unwrap();
        let nameless = engine.create_bus(BusId::MASTER).unwrap();
        engine.post_event(footstep, VoicePosition::Fixed);
        level(&engine);

        let profile = engine.profile();
        assert!(profile.profiling);
        let name_of = |id: BusId| {
            let bus = profile.buses.iter().find(|bus| bus.id == id).unwrap();
            bus.name.clone()
        };
        for name in ["world", "footsteps", "room"] {
            let id = engine.find_bus(name).unwrap();
            assert_eq!(name_of(id).as_deref(), Some(name));
        }
        assert_eq!(name_of(BusId::MASTER), None);
        assert_eq!(name_of(nameless), None);
        assert_eq!(profile.events.len(), 1);
        assert_eq!(profile.events[0].name.as_deref(), Some("footstep"));
        assert_eq!(profile.events[0].instances, 1);
        let parameters: Vec<(Option<&str>, f32)> = profile
            .parameters
            .iter()
            .map(|parameter| (parameter.name.as_deref(), parameter.value))
            .collect();
        assert_eq!(parameters, [(Some("depth"), 0.0), (Some("revs"), 0.25)]);
        // In the printed profile, each bus is shown by its name, under the bus that it plays into.
        let printed = profile.to_string();
        assert!(printed.contains("\nmaster "), "{printed}");
        assert!(printed.contains("\n  world "), "{printed}");
        assert!(printed.contains("\n    footsteps "), "{printed}");
        assert!(printed.contains("\nfootstep "), "{printed}");
    }

    #[test]
    fn where_an_event_sends_is_in_its_bank() {
        let bank = whole_bank(4800);
        assert_eq!(Bank::from_bytes(&bank.to_bytes()), Ok(bank.clone()));

        // The sends are in their own section.
        // This section exists only if at least one event sends to a bus, and the section holds only the events that send.
        let mut plain = bank.clone();
        plain.events[1].send = None;
        let has_any = |file: &[u8]| file.windows(4).any(|tag| tag == b"SEND");
        assert!(has_any(&bank.to_bytes()) && !has_any(&plain.to_bytes()));
        let section = 4 + 8 + 4;
        let entry = 4 + (2 + "room".len()) + 4;
        assert_eq!(
            bank.to_bytes().len(),
            plain.to_bytes().len() + section + entry
        );

        // The section identifies each event by its position, and the section itself can be anywhere in the file.
        // Each entry holds the event, the bus by its name, and the gain.
        let with = |event: u32| {
            let mut file = b"ARIOBANK\x01\x00SEND".to_vec();
            file.extend_from_slice(&17u64.to_le_bytes());
            file.extend_from_slice(&1u32.to_le_bytes());
            file.extend_from_slice(&event.to_le_bytes());
            file.extend_from_slice(&[3, 0, b'b', b'u', b's']);
            file.extend_from_slice(&0.75f32.to_le_bytes());
            file.extend_from_slice(&plain.to_bytes()[10..]);
            Bank::from_bytes(&file)
        };
        let read = with(0).unwrap();
        assert_eq!(read.events[0].send, Some(("bus".into(), 0.75)));
        assert_eq!(read.events[1], plain.events[1]);
        assert_eq!(
            with(2),
            Err(BankError::Malformed(
                "a send for an event that is not there"
            ))
        );

        // After the bank is loaded, the event has the send: its instances send to the bus with this name, and they are heard there.
        let engine = AudioEngine::with_device_at(48_000);
        engine.set_profiling(true);
        engine.load_bank(&bank).unwrap();
        let room = engine.find_bus("room").unwrap();
        let drawn = |name: &str| {
            let event = engine.find_event(name).unwrap();
            let shot: Shot = engine.control().draw_event(event).unwrap();
            shot.send
        };
        assert_eq!(drawn("varied"), Some(VoiceSend::new(room, 0.25)));
        assert_eq!(drawn("footstep"), None);
        engine.post_event(engine.find_event("varied").unwrap(), VoicePosition::Fixed);
        engine.profile();
        (0..12).for_each(|_| _ = level(&engine));
        let profile = engine.profile();
        let heard = profile.buses.iter().find(|bus| bus.id == room).unwrap();
        assert!(heard.peak.0 > 0.0, "nothing got to the room");

        // An event can send to a bus that the program named, or to a bus of a bank that was loaded before.
        // If the bus does not exist, the bank is not loaded.
        let sending_to = |bus: &str| Bank {
            events: vec![BankEvent {
                send: Some((bus.into(), 0.5)),
                ..BankEvent::new("late", [""; 0])
            }],
            ..Bank::default()
        };
        let id = engine.load_bank(&sending_to("room")).unwrap();
        assert_eq!(drawn_send(&engine, "late"), Some(VoiceSend::new(room, 0.5)));
        engine.unload_bank(id);
        assert_eq!(
            engine.load_bank(&sending_to("nowhere")),
            Err(BankError::UnknownName("nowhere".into()))
        );
        assert_eq!(engine.find_event("late"), None);
    }

    /// The send of the event that a bank named `name`, as the engine holds it.
    fn drawn_send(engine: &AudioEngine, name: &str) -> Option<VoiceSend> {
        let event = engine.find_event(name).unwrap();
        // (An event with no sound draws nothing, so the function asks the event itself.)
        engine.control().event_send(event)
    }

    #[test]
    fn the_attenuation_of_an_event_is_in_its_bank() {
        let bank = whole_bank(100);
        assert_eq!(Bank::from_bytes(&bank.to_bytes()), Ok(bank.clone()));

        // The attenuations are in their own section.
        // This section exists only if at least one event has an attenuation, and the section holds only the events that have one.
        let mut plain = bank.clone();
        plain.events[1].attenuation = None;
        let has_any = |file: &[u8]| file.windows(4).any(|tag| tag == b"ATTN");
        assert!(has_any(&bank.to_bytes()) && !has_any(&plain.to_bytes()));
        let section = 4 + 8 + 4;
        assert_eq!(bank.to_bytes().len(), plain.to_bytes().len() + section + 17);
        // Every rolloff, and distances of any kind, are read back the same as they were written.
        for rolloff in ROLLOFFS {
            let mut one = plain.clone();
            one.events[0].attenuation = Some(Attenuation {
                min_distance: 1.5,
                max_distance: f32::INFINITY,
                rolloff,
                far_cutoff: 440.0,
                size: None,
            });
            assert_eq!(Bank::from_bytes(&one.to_bytes()), Ok(one));
        }

        // The section identifies each event by its position, and the section itself can be anywhere in the file.
        // The section stores the rolloff as its number, between the two distances and the far cutoff.
        let with = |event: u32, rolloff: u8| {
            let mut file = b"ARIOBANK\x01\x00ATTN".to_vec();
            file.extend_from_slice(&21u64.to_le_bytes());
            file.extend_from_slice(&1u32.to_le_bytes());
            file.extend_from_slice(&event.to_le_bytes());
            file.extend_from_slice(&1.5f32.to_le_bytes());
            file.extend_from_slice(&2.5f32.to_le_bytes());
            file.push(rolloff);
            file.extend_from_slice(&800.0f32.to_le_bytes());
            file.extend_from_slice(&plain.to_bytes()[10..]);
            Bank::from_bytes(&file)
        };
        for (number, rolloff) in [
            (0, Rolloff::Linear),
            (1, Rolloff::Squared),
            (2, Rolloff::Inverse),
        ] {
            let read = with(0, number).unwrap();
            let expected = Attenuation {
                min_distance: 1.5,
                max_distance: 2.5,
                rolloff,
                far_cutoff: 800.0,
                size: None,
            };
            assert_eq!(read.events[0].attenuation, Some(expected));
            assert_eq!(read.events[1], plain.events[1]);
        }
        assert_eq!(
            with(0, 3),
            Err(BankError::Malformed("a rolloff there isn't"))
        );
        assert_eq!(
            with(2, 0),
            Err(BankError::Malformed(
                "an attenuation for an event that is not there"
            ))
        );

        // An attenuation can have its own size for the thing that it belongs to, and this size is stored in a separate section.
        // This section exists only if at least one event has a size.
        // So, without sizes, the file stays the same as it was before sizes existed.
        let has_sizes = |file: &[u8]| file.windows(4).any(|tag| tag == b"SIZE");
        assert!(!has_sizes(&bank.to_bytes()));
        let mut sized = bank.clone();
        let attenuation = sized.events[1].attenuation.unwrap();
        for size in [5.0, 0.0, f32::INFINITY, -1.0] {
            sized.events[1].attenuation = Some(attenuation.with_size(size));
            let file = sized.to_bytes();
            assert!(has_sizes(&file));
            assert_eq!(file.len(), bank.to_bytes().len() + section + 8);
            assert_eq!(Bank::from_bytes(&file), Ok(sized.clone()), "{size}");
        }
        // The section identifies the event by its position, and the section can be anywhere in the file.
        // The section can even be before the attenuation that the size is a part of.
        let size_of = |event: u32, rest: &Bank| {
            let mut file = b"ARIOBANK\x01\x00SIZE".to_vec();
            file.extend_from_slice(&12u64.to_le_bytes());
            file.extend_from_slice(&1u32.to_le_bytes());
            file.extend_from_slice(&event.to_le_bytes());
            file.extend_from_slice(&7.5f32.to_le_bytes());
            file.extend_from_slice(&rest.to_bytes()[10..]);
            Bank::from_bytes(&file)
        };
        let read = size_of(1, &bank).unwrap();
        assert_eq!(read.events[1].attenuation, Some(attenuation.with_size(7.5)));
        assert_eq!(read.events[0], bank.events[0]);
        // A size cannot be given for an event that has no attenuation, or for an event that does not exist.
        for (event, rest) in [(0, &bank), (1, &plain), (2, &bank), (u32::MAX, &bank)] {
            assert_eq!(
                size_of(event, rest),
                Err(BankError::Malformed(
                    "a size for an event that has no attenuation"
                )),
                "{event}"
            );
        }

        // After the bank is loaded, the event has the attenuation: the sound of its instances reaches that distance.
        let engine = AudioEngine::with_device_at(48_000);
        engine.load_bank(&bank).unwrap();
        let drawn = |name: &str| {
            let event = engine.find_event(name).unwrap();
            let shot: Shot = engine.control().draw_event(event).unwrap();
            shot.attenuation
        };
        assert_eq!(
            drawn("varied"),
            Some(Attenuation::inverse(2.0, 40.0).with_far_cutoff(1200.0))
        );
        assert_eq!(drawn("footstep"), None);
    }

    #[test]
    fn a_bank_is_read_back_as_it_was_written() {
        let bank = whole_bank(100);
        let file = bank.to_bytes();
        assert_eq!(Bank::from_bytes(&file), Ok(bank));
        assert_eq!(
            Bank::from_bytes(&Bank::default().to_bytes()),
            Ok(Bank::default())
        );

        // The bank has every kind of effect, every setting, and every kind of target.
        let mut bank = Bank::default();
        let mut bus = BankBus::new("all");
        for kind in FILTER_KINDS {
            let filter = Filter {
                kind,
                frequency: 321.0,
                q: 1.5,
                gain_db: -3.0,
            };
            bus.effects.push(filter.into());
        }
        bus.effects.push(Delay::default().into());
        bus.effects.push(Reverb::default().into());
        bus.effects.push(Compressor::default().into());
        bus.effects.push(Limiter::default().into());
        bank.buses.push(bus);
        for setting in SETTINGS {
            bank.bindings.push(BankBinding {
                parameter: "p".into(),
                target: BankTarget::Effect {
                    bus: "all".into(),
                    index: 200,
                    setting,
                },
                curve: Curve::new([(0.0, 1.0), (0.5, -2.0), (0.5, 3.0)]),
            });
        }
        assert_eq!(Bank::from_bytes(&bank.to_bytes()), Ok(bank));
    }

    #[test]
    fn the_file_is_laid_out_as_documented() {
        // This file is written by hand: a bank with one parameter, a section of an unknown kind, and a section that holds more data than its entries.
        let mut file = b"ARIOBANK".to_vec();
        file.extend_from_slice(&1u16.to_le_bytes());
        file.extend_from_slice(b"WHAT");
        file.extend_from_slice(&3u64.to_le_bytes());
        file.extend_from_slice(&[9, 9, 9]);
        file.extend_from_slice(b"PARM");
        file.extend_from_slice(&17u64.to_le_bytes());
        file.extend_from_slice(&1u32.to_le_bytes());
        file.extend_from_slice(&5u16.to_le_bytes());
        file.extend_from_slice(b"depth");
        file.extend_from_slice(&0.25f32.to_le_bytes());
        file.extend_from_slice(&[7, 7]);
        // Then the same kind of section comes again, and its entries are added.
        file.extend_from_slice(b"PARM");
        file.extend_from_slice(&11u64.to_le_bytes());
        file.extend_from_slice(&1u32.to_le_bytes());
        file.extend_from_slice(&1u16.to_le_bytes());
        file.extend_from_slice(b"x");
        file.extend_from_slice(&(-1.0f32).to_le_bytes());
        let expected = Bank {
            parameters: vec![
                BankParameter::new("depth", 0.25),
                BankParameter::new("x", -1.0),
            ],
            ..Bank::default()
        };
        assert_eq!(Bank::from_bytes(&file), Ok(expected.clone()));

        // The file that this crate writes for this bank starts in the same way.
        let written = Bank {
            parameters: vec![BankParameter::new("depth", 0.25)],
            ..Bank::default()
        }
        .to_bytes();
        assert_eq!(written[..10], file[..10]);
        assert!(written.windows(4).any(|tag| tag == b"PARM"));
    }

    #[test]
    fn a_file_that_is_not_a_bank_or_not_all_there_is_an_error() {
        assert_eq!(Bank::from_bytes(b""), Err(BankError::NotABank));
        assert_eq!(Bank::from_bytes(b"ARIOBAN"), Err(BankError::NotABank));
        assert_eq!(Bank::from_bytes(b"RIFF....WAVE"), Err(BankError::NotABank));
        assert_eq!(Bank::from_bytes(b"ARIOBANK\x01"), Err(BankError::Truncated));
        assert_eq!(
            Bank::from_bytes(b"ARIOBANK\x02\x00"),
            Err(BankError::UnsupportedVersion(2))
        );

        // A file that is cut at any place gives an error.
        // The exceptions are the eight places where the file is cut between two sections: there the file is a bank with fewer sections.
        let file = whole_bank(8).to_bytes();
        let mut whole = 0;
        for length in 0..file.len() {
            match Bank::from_bytes(&file[..length]) {
                Ok(_) => whole += 1,
                Err(error) => assert!(
                    matches!(error, BankError::Truncated | BankError::NotABank),
                    "cut at {length}: {error:?}"
                ),
            }
        }
        assert_eq!(whole, 8);
    }

    /// A file with one section, `tag`, that holds `payload`.
    fn file_with(tag: &[u8; 4], payload: &[u8]) -> Vec<u8> {
        let mut file = b"ARIOBANK\x01\x00".to_vec();
        file.extend_from_slice(tag);
        file.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        file.extend_from_slice(payload);
        file
    }

    #[test]
    fn what_a_file_claims_is_never_taken_at_its_word() {
        // The file says that it has four thousand million entries, but the file is only a few bytes long.
        for tag in [
            b"SNDS", b"BUSS", b"PARM", b"EVNT", b"FADE", b"ATTN", b"SEND", b"BIND",
        ] {
            let file = file_with(tag, &u32::MAX.to_le_bytes());
            assert_eq!(Bank::from_bytes(&file), Err(BankError::Truncated));
        }
        // A section, and a sound, that are longer than anything can be.
        let mut file = b"ARIOBANK\x01\x00SNDS".to_vec();
        file.extend_from_slice(&u64::MAX.to_le_bytes());
        assert_eq!(Bank::from_bytes(&file), Err(BankError::Truncated));
        let mut sound = 1u32.to_le_bytes().to_vec();
        sound.extend_from_slice(&[1, 0, b'a', 0]);
        sound.extend_from_slice(&u64::MAX.to_le_bytes());
        assert_eq!(
            Bank::from_bytes(&file_with(b"SNDS", &sound)),
            Err(BankError::Truncated)
        );

        // A name that is not text, and kinds and settings that do not exist.
        let mut name = 1u32.to_le_bytes().to_vec();
        name.extend_from_slice(&[2, 0, 0xff, 0xfe]);
        let bad_name = Bank::from_bytes(&file_with(b"PARM", &name));
        assert!(matches!(bad_name, Err(BankError::Malformed(_))));
        let bus = |effect: &[u8]| {
            let mut payload = 1u32.to_le_bytes().to_vec();
            // The bus is named "b", plays into the master, has a gain of 0, has no limit, and has one effect.
            payload.extend_from_slice(&[1, 0, b'b', 0, 0, 0, 0, 0, 0]);
            payload.extend_from_slice(&u32::MAX.to_le_bytes());
            payload.push(1);
            payload.extend_from_slice(effect);
            Bank::from_bytes(&file_with(b"BUSS", &payload))
        };
        assert!(matches!(bus(&[9]), Err(BankError::Malformed(_))));
        assert!(matches!(bus(&[0, 7]), Err(BankError::Malformed(_))));
        assert_eq!(bus(&[4, 0, 0, 0, 0]), Err(BankError::Truncated));
        let binding = |target: &[u8]| {
            let mut payload = 1u32.to_le_bytes().to_vec();
            payload.extend_from_slice(&[1, 0, b'p']);
            payload.extend_from_slice(target);
            Bank::from_bytes(&file_with(b"BIND", &payload))
        };
        assert!(matches!(binding(&[4]), Err(BankError::Malformed(_))));
        let no_such_setting = [3, 1, 0, b'b', 0, 19, 0, 0];
        assert!(matches!(
            binding(&no_such_setting),
            Err(BankError::Malformed(_))
        ));
        let last_setting = [3, 1, 0, b'b', 0, 18, 0, 0];
        assert!(binding(&last_setting).is_ok());
    }

    #[test]
    fn a_name_too_long_for_the_file_is_cut_at_a_whole_character() {
        // 65 534 bytes of letters, then a character of three bytes that would end after the largest value that a length can hold.
        let name = "a".repeat(65_534) + "\u{20ac}" + "tail";
        let bank = Bank {
            parameters: vec![BankParameter::new(name, 1.0)],
            ..Bank::default()
        };
        let read = Bank::from_bytes(&bank.to_bytes()).unwrap();
        assert_eq!(read.parameters[0].name, "a".repeat(65_534));
        assert_eq!(read.parameters[0].value, 1.0);
    }

    #[test]
    fn a_loaded_bank_is_heard_and_answers_to_its_names() {
        let engine = AudioEngine::with_device_at(48_000);
        assert_eq!(engine.find_event("footstep"), None);
        let id = engine.load_bank(&whole_bank(1000)).unwrap();

        let footstep = engine.find_event("footstep").expect("the bank's event");
        let depth = engine.find_parameter("depth").expect("its parameter");
        let footsteps = engine.find_bus("footsteps").expect("its bus");
        assert!(engine.find_bus("world").is_some());
        assert_eq!(engine.parameter(depth), Some(0.0));
        let revs = engine.find_parameter("revs");
        assert_eq!(revs.and_then(|revs| engine.parameter(revs)), Some(0.25));
        assert_eq!(engine.find_event("footsteps"), None, "that is a bus");

        // The event is what the bank says it is...
        let shot = engine
            .control()
            .draw_event(footstep)
            .expect("it has sounds");
        assert_eq!((shot.gain, shot.pitch), (0.5, 1.5));
        assert_eq!((shot.bus, shot.priority), (footsteps, Priority::HIGH));
        assert!(shot.looping);
        // ...and an event that varies does vary.
        let varied = engine.find_event("varied").expect("the bank's other event");
        let shots: Vec<Shot> = (0..20)
            .map(|_| engine.control().draw_event(varied).unwrap())
            .collect();
        assert!(shots.iter().any(|shot| shot.gain != shots[0].gain));
        assert!(shots.iter().any(|shot| shot.pitch != shots[0].pitch));
        assert!(
            shots
                .iter()
                .all(|shot| shot.bus == BusId::MASTER && !shot.looping)
        );

        // There are three instances, and the event lets two of them be heard.
        // Each instance has a level of one half, and this level is halved by the event, by the parameter that drives the gain of the event, and by the bus of the bus of the event.
        for _ in 0..3 {
            engine.post_event(footstep, VoicePosition::Fixed);
        }
        assert!((level(&engine) - 0.125).abs() < 1e-4, "{}", level(&engine));
        assert_eq!(engine.audible_voice_count(), 2);
        // The other parameter halves the bus, and also halves what the delay of the bus lets through.
        engine.set_parameter(depth, 1.0);
        assert!(
            (level(&engine) - 0.03125).abs() < 1e-4,
            "{}",
            level(&engine)
        );
        // The bus also lets four voices be heard, whatever these voices are.
        let quiet = Arc::new(Clip {
            samples: vec![0.0625; 4800],
            sample_rate: 48_000,
            channels: 1,
        });
        let direct: Vec<crate::VoiceId> = (0..5)
            .map(|_| engine.play_looping_on(footsteps, quiet.clone(), VoicePosition::Fixed, 0.5))
            .collect();
        level(&engine);
        assert_eq!(engine.audible_voice_count(), 4);
        // (These voices belong only to the program: when a bank is unloaded, these voices continue to play.)
        direct.into_iter().for_each(|voice| engine.stop(voice));
        level(&engine);

        // The streamed sound of the bank can be opened any number of times.
        assert!(engine.open_stream("music").is_some());
        assert!(engine.open_stream("music").is_some());
        assert!(
            engine.open_stream("step_a").is_none(),
            "decoded, not streamed"
        );

        // After the bank is unloaded, everything is removed: the sound, and the names.
        engine.unload_bank(id);
        assert_eq!(level(&engine), 0.0);
        assert_eq!(engine.active_voice_count(), 0);
        assert_eq!(engine.find_event("footstep"), None);
        assert_eq!(engine.find_bus("world"), None);
        assert_eq!(engine.find_parameter("depth"), None);
        assert_eq!(engine.parameter(depth), None);
        assert!(engine.open_stream("music").is_none());
        engine.unload_bank(id);

        // The bank can be loaded again any number of times.
        // Nothing of the bank stayed in the engine, so the engine does not run out of anything.
        for _ in 0..crate::MAX_BUSES {
            let again = engine.load_bank(&whole_bank(16)).unwrap();
            assert!(engine.find_event("footstep").is_some());
            engine.unload_bank(again);
        }
    }

    #[test]
    fn a_bank_can_name_what_a_bank_before_it_brought() {
        let engine = AudioEngine::with_device_at(48_000);
        let base = Bank {
            buses: vec![BankBus {
                gain: 0.5,
                ..BankBus::new("world")
            }],
            parameters: vec![BankParameter::new("depth", 1.0)],
            ..Bank::default()
        };
        let level_two = Bank {
            sounds: vec![BankSound::new("hum", level_wav(0.5, 48_000))],
            buses: vec![BankBus {
                output: "world".into(),
                ..BankBus::new("machines")
            }],
            events: vec![BankEvent {
                bus: "machines".into(),
                looping: true,
                ..BankEvent::new("hum", ["hum"])
            }],
            bindings: vec![BankBinding {
                parameter: "depth".into(),
                target: BankTarget::BusGain("world".into()),
                curve: halving(),
            }],
            ..Bank::default()
        };
        // A bank cannot be loaded before the bank that it depends on.
        assert_eq!(
            engine.load_bank(&level_two),
            Err(BankError::UnknownName("world".into()))
        );
        engine.load_bank(&base).unwrap();
        let second = engine.load_bank(&level_two).unwrap();
        let hum = engine.find_event("hum").unwrap();
        engine.post_event(hum, VoicePosition::Fixed);
        // The level is one half, and the sound goes through the bus of the first bank.
        // The parameter of the first bank halves this bus, through the binding of the second bank.
        assert!((level(&engine) - 0.125).abs() < 1e-6);

        // The engine refuses the same names a second time, in any bank.
        assert_eq!(
            engine.load_bank(&base),
            Err(BankError::DuplicateName("depth".into()))
        );
        // Unloading the second bank leaves the first bank as it was: its bus, its parameter, and no binding.
        engine.unload_bank(second);
        assert_eq!(engine.find_event("hum"), None);
        assert_eq!(engine.find_bus("machines"), None);
        let world = engine.find_bus("world").expect("the first bank's bus");
        engine.play_looping_on(
            world,
            Arc::new(Clip {
                samples: vec![0.5; 4800],
                sample_rate: 48_000,
                channels: 1,
            }),
            VoicePosition::Fixed,
            1.0,
        );
        assert!((level(&engine) - 0.25).abs() < 1e-6);
    }

    /// Returns whether `engine` has nothing under any of the names of [`whole_bank`].
    fn nothing_left(engine: &AudioEngine) -> bool {
        engine.find_event("footstep").is_none()
            && engine.find_event("varied").is_none()
            && ["footsteps", "world", "room"]
                .iter()
                .all(|bus| engine.find_bus(bus).is_none())
            && engine.find_parameter("depth").is_none()
            && engine.find_parameter("revs").is_none()
            && engine.open_stream("music").is_none()
    }

    #[test]
    fn a_bank_that_cannot_be_loaded_whole_leaves_nothing_behind() {
        let engine = AudioEngine::with_device_at(48_000);
        let broken = |change: &dyn Fn(&mut Bank)| {
            let mut bank = whole_bank(16);
            change(&mut bank);
            let result = engine.load_bank(&bank);
            assert!(nothing_left(&engine), "after {result:?}");
            result.expect_err("a bank that is not right")
        };
        let unknown = |name: &str| BankError::UnknownName(name.into());
        let twice = |name: &str| BankError::DuplicateName(name.into());

        // Names that refer to nothing, at every place where a bank has a name.
        assert_eq!(
            broken(&|b| b.buses[0].output = "nowhere".into()),
            unknown("nowhere")
        );
        assert_eq!(
            broken(&|b| b.buses[1].sends[0].0 = "nowhere".into()),
            unknown("nowhere")
        );
        assert_eq!(
            broken(&|b| b.events[0].bus = "nowhere".into()),
            unknown("nowhere")
        );
        assert_eq!(
            broken(&|b| b.events[0].sounds[1] = "nothing".into()),
            unknown("nothing")
        );
        assert_eq!(
            broken(&|b| b.bindings[0].parameter = "p".into()),
            unknown("p")
        );
        for (binding, target) in [
            (0, BankTarget::BusGain("nowhere".into())),
            (2, BankTarget::EventGain("nowhere".into())),
            (3, BankTarget::EventPitch("nowhere".into())),
        ] {
            let change = |b: &mut Bank| b.bindings[binding].target = target.clone();
            assert_eq!(broken(&change), unknown("nowhere"));
        }
        // An effect that a bus does not have, and a setting that an effect does not have.
        let effect = |bus: &str, index, setting| {
            let bus = bus.to_owned();
            move |b: &mut Bank| {
                b.bindings[1].target = BankTarget::Effect {
                    bus: bus.clone(),
                    index,
                    setting,
                }
            }
        };
        assert_eq!(
            broken(&effect("world", 2, Setting::DelayDry)),
            unknown("world")
        );
        assert_eq!(
            broken(&effect("nowhere", 0, Setting::DelayDry)),
            unknown("nowhere")
        );
        assert_eq!(
            broken(&effect("world", 0, Setting::DelayDry)),
            BankError::Parameter(ParameterError::WrongKind)
        );
        // Buses that play into each other play into nothing.
        assert_eq!(
            broken(&|b| b.buses[1].output = "footsteps".into()),
            unknown("world")
        );

        // Names that are there two times, or that are not there at all.
        assert_eq!(
            broken(&|b| b.sounds[1].name = "step_a".into()),
            twice("step_a")
        );
        assert_eq!(
            broken(&|b| b.sounds[2].name = "step_a".into()),
            twice("step_a")
        );
        assert_eq!(
            broken(&|b| b.buses[2].name = "world".into()),
            twice("world")
        );
        assert_eq!(
            broken(&|b| b.parameters[1].name = "depth".into()),
            twice("depth")
        );
        let again = |b: &mut Bank| b.events.push(b.events[0].clone());
        assert_eq!(broken(&again), twice("footstep"));
        assert_eq!(broken(&|b| b.sounds[0].name.clear()), BankError::EmptyName);
        assert_eq!(broken(&|b| b.buses[0].name.clear()), BankError::EmptyName);
        assert_eq!(
            broken(&|b| b.parameters[0].name.clear()),
            BankError::EmptyName
        );
        assert_eq!(broken(&|b| b.events[0].name.clear()), BankError::EmptyName);

        // Sounds that are not sounds, or that are not the kind that their use needs.
        assert_eq!(
            broken(&|b| b.sounds[0].data = b"neither one nor the other".to_vec()),
            BankError::UnknownSoundFormat("step_a".into())
        );
        assert_eq!(
            broken(&|b| b.sounds[0].streamed = true),
            BankError::UnknownSoundFormat("step_a".into())
        );
        for sound in [0, 2] {
            let cut = |b: &mut Bank| b.sounds[sound].data.truncate(30);
            assert!(matches!(broken(&cut), BankError::Sound { .. }));
        }

        // More than the engine can hold: too many buses, and too many effects on a bus.
        let crowd = |b: &mut Bank| {
            for n in 0..crate::MAX_BUSES {
                b.buses.push(BankBus::new(format!("bus {n}")));
            }
        };
        assert_eq!(broken(&crowd), BankError::Bus(BusError::TooManyBuses));
        let pile = |b: &mut Bank| {
            for _ in 0..crate::MAX_BUS_EFFECTS {
                b.buses[2].effects.push(Limiter::default().into());
            }
        };
        assert_eq!(
            broken(&pile),
            BankError::Effect(EffectError::TooManyEffects)
        );
        // A send that would make a bus feed itself.
        let back = |b: &mut Bank| b.buses[1].sends[0].0 = "footsteps".into();
        assert_eq!(broken(&back), BankError::Bus(BusError::WouldLoop));

        // After all these errors, the correct bank loads.
        assert!(engine.load_bank(&whole_bank(16)).is_ok());
        assert!(!nothing_left(&engine));
    }

    #[test]
    fn without_an_output_device_a_bank_is_loaded_all_the_same() {
        let engine = AudioEngine::without_output();
        let id = engine.load_bank(&whole_bank(16)).unwrap();
        let footstep = engine.find_event("footstep").unwrap();
        let voice = engine.post_event(footstep, VoicePosition::Fixed);
        assert!(!engine.is_voice_active(voice));
        assert!(engine.open_stream("music").is_some());
        engine.unload_bank(id);
        assert!(nothing_left(&engine));
    }

    #[test]
    fn a_damaged_bank_is_an_error_or_a_bank_never_a_panic() {
        // The test flips bits, overwrites bytes, and cuts off the end of the file.
        // The result, whatever it is, must be read without a panic.
        // If the result is read as a bank, the bank must be loaded without a panic.
        // All the banks are loaded into the same engine, and at the end this engine has nothing left of any of them.
        let rounds: usize = std::env::var("ARIOSO_BANK_CORRUPTION_ROUNDS")
            .ok()
            .and_then(|rounds| rounds.parse().ok())
            .unwrap_or(600);
        let engine = AudioEngine::with_device_at(48_000);
        let pristine = whole_bank(8).to_bytes();
        // The place where the definitions are, after the sounds.
        // Damage in this place passes the decoders without an error more often.
        let definitions = pristine
            .windows(4)
            .position(|tag| tag == b"BUSS")
            .expect("a section of buses");
        let mut seed = 0x9E37_79B9u32;
        let mut random = move |below: usize| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) as usize % below
        };
        let (mut read, mut loaded) = (0, 0);
        for round in 0..rounds {
            let mut file = pristine.clone();
            let from = if round % 3 == 0 { 0 } else { definitions };
            for _ in 0..1 + random(4) {
                let at = from + random(file.len() - from);
                match random(3) {
                    0 => file[at] ^= 1 << random(8),
                    1 => file[at] = random(256) as u8,
                    _ => file[at] = [0, 1, 0xff, 0x7f][random(4)],
                }
            }
            if round % 7 == 0 {
                file.truncate(random(file.len()));
            }
            let Ok(bank) = Bank::from_bytes(&file) else {
                continue;
            };
            read += 1;
            if let Ok(id) = engine.load_bank(&bank) {
                loaded += 1;
                // The test uses the bank, as far as the bank can be used.
                if let Some(event) = engine.find_event("footstep") {
                    engine.post_event(event, VoicePosition::Fixed);
                }
                if let Some(depth) = engine.find_parameter("depth") {
                    engine.set_parameter(depth, 0.5);
                }
                level(&engine);
                engine.unload_bank(id);
            }
            assert!(nothing_left(&engine) || engine.find_event("footstep").is_none());
        }
        // The damage was not fatal in all cases, and not harmless in all cases.
        assert!(
            read > rounds / 10 && read < rounds,
            "{read} of {rounds} read"
        );
        assert!(loaded > 0 && loaded < read, "{loaded} of {read} loaded");
        let id = engine
            .load_bank(&Bank::from_bytes(&pristine).unwrap())
            .unwrap();
        engine.unload_bank(id);
        assert!(nothing_left(&engine));
    }

    #[test]
    fn the_part_that_an_event_repeats_is_in_the_file_only_if_an_event_says_one() {
        let mut bank = Bank {
            events: ["a", "b", "c"]
                .map(|name| BankEvent::new(name, ["s"]))
                .into(),
            ..Bank::default()
        };
        let plain = bank.to_bytes();
        assert!(!plain.windows(4).any(|tag| tag == b"LOOP"));
        let exact = 123.456_789_012_345;
        bank.events[0].loop_region = Some(LoopRegion {
            start: exact,
            end: None,
        });
        bank.events[2].loop_region = Some(LoopRegion {
            start: 0.0,
            end: Some(2.0 * exact),
        });
        let file = bank.to_bytes();
        assert_eq!(Bank::from_bytes(&file), Ok(bank));
        // A region for an event that is not in the file.
        let tag = file.windows(4).position(|tag| tag == b"LOOP").unwrap();
        let mut forged = file.clone();
        forged[tag + 4 + 8 + 4] = 3;
        assert_eq!(
            Bank::from_bytes(&forged),
            Err(BankError::Malformed(
                "a loop region for an event that is not there"
            ))
        );
        // A program that does not know this section skips it, and the events play whole.
        let mut unknown = file;
        unknown[tag..tag + 4].copy_from_slice(b"XXXX");
        let read = Bank::from_bytes(&unknown).unwrap();
        assert!(read.events.iter().all(|event| event.loop_region.is_none()));
    }
}
