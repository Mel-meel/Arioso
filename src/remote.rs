// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
// If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! The profile of the engine, seen from outside the program that the engine runs in.
//! This module has two parts.
//! The first part is a thread of the engine that sends what the engine measures to every client that connects (see [`AudioEngine::serve_profile`](crate::AudioEngine::serve_profile)).
//! The second part is the thing that connects to that thread: [`ProfileClient`], on which the `arioso-profile` tool is built.
//!
//! The two parts exchange lines of text over TCP.
//! First comes a greeting, then one profile after another.
//! Each profile is a line of totals, then one line for each bus, each event and each parameter.
//! After the line of a bus comes one line for each effect of that bus.
//! The line of a bus has one word for the state of the bus, with one letter for each thing that is true of the bus.
//! A client reads past a letter that it does not know, so an engine can say more of a bus later without a new version of these lines.
//! A client treats what it reads as something that a stranger could have sent.
//! A line that is too long, a count that is too high, or a number that is not a number is an error.
//! The client does not try to make room for such data.
//!
//! An engine that serves its profile only writes: the engine does not read anything that is sent to it.
//! An engine that was also asked to take tuning (see [`AudioEngine::serve_tuning`](crate::AudioEngine::serve_tuning)) reads lines too.
//! The engine reads these lines from a client that has first asked to tune (see [`Tuner`]).
//! These lines can set the gain of a bus, whether a bus is on pause, whether an effect is on, what an effect is set to, and the value of a parameter, and nothing else.
//! To such a client, the engine says, before each profile, what each effect is set to.
//! The engine also treats what it reads as something that a stranger could have sent.
//! The engine reads a limited number of bytes at a time and no more.
//! The engine ignores a line that makes no sense.
//! The engine drops a client that sends a line that is longer than any line can be.
//! The engine keeps a gain within what a gain can be.

use std::collections::HashMap;
use std::fmt::Write as _;
use std::io::{self, BufRead, BufReader, ErrorKind, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream, ToSocketAddrs};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use crate::bank::{Registry, SETTINGS};
use crate::bus::{BusId, MAX_BUSES};
use crate::effect::{EFFECT_KINDS, Effect, EffectId, MAX_BUS_EFFECTS};
use crate::event::EventId;
use crate::mixer::MixerControl;
use crate::parameter::{ParameterId, Setting};
use crate::profile::{BusProfile, EffectProfile, EventProfile, ParameterProfile, Profile};

/// The address where the engine serves its profile, and where `arioso-profile` looks for the profile, unless they are told another address.
/// The address is on this machine, and it is for this machine only.
pub const DEFAULT_PROFILE_ADDRESS: &str = "127.0.0.1:7979";

/// The first thing that each side says.
/// It says what this is, and which version of it.
const GREETING: &str = "arioso-profile 2";

/// What an engine of version 0.0.3 or earlier says first.
/// A client still reads the profiles of such an engine.
const FIRST_GREETING: &str = "arioso-profile 1";

/// The two forms that the lines of a profile have had.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Form {
    /// The first form, in which the line of a bus does not say the state of the bus.
    First,
    /// The form that is written now.
    Current,
}

/// The letters of the word that says the state of a bus, and the word for a bus of which none of this is true.
const PAUSED: char = 'p';
const WAITS: char = 'w';
const NO_STATE: &str = "-";

/// How often a profile is sent.
/// So the loudest level of each bus and the worst buffer are those of a quarter of a second.
const INTERVAL: Duration = Duration::from_millis(250);

/// The time that the serving thread sleeps between two checks.
/// At each check, the serving thread looks whether a client has connected, whether a profile is due, or whether it was told to stop.
const POLL: Duration = Duration::from_millis(20);

/// The number of clients that are served at the same time.
/// Any more clients are refused.
const MAX_CLIENTS: usize = 8;

/// The time that a client has to take what is sent to it, before the engine gives up on the client.
/// A client that has stopped reading must not hold up the other clients.
const WRITE_TIMEOUT: Duration = Duration::from_millis(500);

/// What a client says to ask to tune the engine, and what an engine that allows it answers.
const ASK_TO_TUNE: &str = "tune 1";
const TUNING: &str = "tuning 1";

/// The start of a line that says, to a client that tunes, what an effect is set to.
/// The engine sends this line before the profile that the effect is in.
/// A client that does not know this line reads past it, as such a client reads past every line about tuning.
const SET_TO: &str = "tuning effect ";

/// The loudest gain that a bus can be given from outside the program.
/// It is four times what plays into the bus, which is twelve decibels over.
pub const MAX_TUNED_GAIN: f32 = 4.0;

/// The longest line that an engine takes from a client, how much the engine reads from one client at a time, and how long the engine waits for something to read.
/// The engine waits almost no time, because the engine also has the other clients to serve.
const MAX_ASKED: usize = 256;
const READ_AT_ONCE: usize = 1024;
const READ_TIMEOUT: Duration = Duration::from_millis(1);

/// The longest line that a client reads, and the highest number of events and of parameters that a client takes in one profile.
/// Anything more is not a profile.
const MAX_LINE: usize = 16 * 1024;
const MAX_EVENTS: usize = 16 * 1024;
const MAX_PARAMETERS: usize = 16 * 1024;

/// Returns a name in the form that goes on a line.
/// The result has no line break in it, and nothing that could be read as a line break.
fn escaped(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    for c in name.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            c => out.push(c),
        }
    }
    out
}

/// Returns the name that the output of [`escaped`] was made from.
/// Returns `None` if the text is not something that `escaped` makes.
fn unescaped(text: &str) -> Option<String> {
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars();
    while let Some(c) = chars.next() {
        out.push(match c {
            '\\' => match chars.next()? {
                '\\' => '\\',
                'n' => '\n',
                'r' => '\r',
                _ => return None,
            },
            c => c,
        });
    }
    Some(out)
}

/// A name, or the lack of a name, as the last thing on a line.
fn name_field(name: &Option<String>) -> String {
    match name {
        Some(name) => format!("1 {}", escaped(name)),
        None => "0".to_owned(),
    }
}

/// Returns the word that says the state of `bus`.
fn state_field(bus: &BusProfile) -> String {
    let said = [(bus.paused, PAUSED), (bus.waits, WAITS)];
    let letters: String = said
        .into_iter()
        .filter_map(|(is, letter)| is.then_some(letter))
        .collect();
    if letters.is_empty() {
        NO_STATE.to_owned()
    } else {
        letters
    }
}

/// Returns `profile` in the form of the lines that are sent.
pub(crate) fn encode(profile: &Profile) -> String {
    let mut out = String::new();
    // (Writing to a `String` cannot fail.)
    let _ = writeln!(
        out,
        "profile {} {} {} {} {} {} {} {} {} {} {} {} {}",
        profile.profiling as u8,
        profile.sample_rate.unwrap_or(0),
        profile.buffer_frames,
        profile.buffers,
        profile.load,
        profile.peak_load,
        profile.voices,
        profile.heard,
        profile.streams,
        profile.pending_commands,
        profile.buses.len(),
        profile.events.len(),
        profile.parameters.len()
    );
    for bus in &profile.buses {
        let output = match bus.output {
            Some(output) => format!("{} {}", output.slot(), output.generation()),
            None => "- -".to_owned(),
        };
        let _ = writeln!(
            out,
            "bus {} {} {output} {} {} {} {} {} {} {} {}",
            bus.id.slot(),
            bus.id.generation(),
            bus.gain,
            bus.effects.len(),
            bus.voices,
            bus.heard,
            bus.peak.0,
            bus.peak.1,
            state_field(bus),
            name_field(&bus.name)
        );
        for effect in &bus.effects {
            let _ = writeln!(
                out,
                "effect {} {} {} {}",
                effect.id.raw(),
                effect.enabled as u8,
                effect.load,
                effect.kind
            );
        }
    }
    for event in &profile.events {
        let _ = writeln!(
            out,
            "event {} {} {}",
            event.id.raw(),
            event.instances,
            name_field(&event.name)
        );
    }
    for parameter in &profile.parameters {
        let _ = writeln!(
            out,
            "parameter {} {} {}",
            parameter.id.raw(),
            parameter.value,
            name_field(&parameter.name)
        );
    }
    out
}

fn not_a_profile(what: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, format!("not a profile: {what}"))
}

/// The fields of one line, taken one at a time.
struct Fields<'a> {
    rest: &'a str,
}

impl<'a> Fields<'a> {
    /// Returns the fields of `line`, which must start with `kind`.
    fn of(line: &'a str, kind: &str) -> io::Result<Self> {
        let rest = line
            .strip_prefix(kind)
            .and_then(|rest| rest.strip_prefix(' '))
            .ok_or_else(|| not_a_profile("a line of another kind than expected"))?;
        Ok(Self { rest })
    }

    /// Returns the next field.
    /// Returns an empty word once the line has ended.
    /// An empty word is not a number, and it is not anything else that a field can be.
    fn word(&mut self) -> &'a str {
        let (word, rest) = self.rest.split_once(' ').unwrap_or((self.rest, ""));
        self.rest = rest;
        word
    }

    fn number<T: std::str::FromStr>(&mut self) -> io::Result<T> {
        self.word()
            .parse()
            .map_err(|_| not_a_profile("a number that is not one"))
    }

    /// A name, or the lack of a name: this is everything that is left of the line.
    fn name(&mut self) -> io::Result<Option<String>> {
        match self.word() {
            "0" if self.rest.is_empty() => Ok(None),
            "1" => unescaped(self.rest)
                .map(Some)
                .ok_or_else(|| not_a_profile("a name that is not one")),
            _ => Err(not_a_profile("neither a name nor the lack of one")),
        }
    }

    /// The state of a bus: whether the bus is on pause, and whether the bus waits.
    /// A letter that stands for something else is left out, because a later engine can say more than this client knows.
    fn state(&mut self) -> io::Result<(bool, bool)> {
        let word = self.word();
        if word == NO_STATE {
            return Ok((false, false));
        }
        if word.is_empty() || !word.bytes().all(|letter| letter.is_ascii_lowercase()) {
            return Err(not_a_profile("a state of a bus that is not one"));
        }
        Ok((word.contains(PAUSED), word.contains(WAITS)))
    }

    /// The id of a bus, or `-` two times when there is no bus.
    fn bus(&mut self) -> io::Result<Option<BusId>> {
        match (self.word(), self.word()) {
            ("-", "-") => Ok(None),
            (slot, generation) => {
                let slot: u16 = slot
                    .parse()
                    .map_err(|_| not_a_profile("a bus that is not one"))?;
                let generation = generation
                    .parse()
                    .map_err(|_| not_a_profile("a bus that is not one"))?;
                if slot as usize >= MAX_BUSES {
                    return Err(not_a_profile("a bus there is no place for"));
                }
                Ok(Some(BusId::from_parts(slot, generation)))
            }
        }
    }
}

/// The number that stands for a setting on a line.
/// It is the number that the setting has in the file of a bank, and this number belongs to the setting for ever.
fn number_of(setting: Setting) -> usize {
    SETTINGS
        .iter()
        .position(|&known| known == setting)
        .unwrap_or(SETTINGS.len())
}

/// Returns what each effect of `profile` is set to, as `settings` gives it, in the form of the lines that are sent to a client that tunes.
/// There is one line for each effect that has settings.
/// Each line has the form `tuning effect <id> <how many> <setting> <value>...`.
fn encode_settings(profile: &Profile, settings: impl Fn(EffectId) -> Option<Effect>) -> String {
    let mut out = String::new();
    for effect in profile.buses.iter().flat_map(|bus| &bus.effects) {
        let Some(set_to) = settings(effect.id) else {
            continue;
        };
        let of_it = Setting::of(&set_to);
        let _ = write!(out, "{SET_TO}{} {}", effect.id.raw(), of_it.len());
        for &setting in of_it {
            let value = setting.read(&set_to).unwrap_or(0.0);
            let _ = write!(out, " {} {value}", number_of(setting));
        }
        out.push('\n');
    }
    out
}

/// Reads a line that says what an effect is set to, without the start of the line.
/// Returns which effect it is, and each setting of the effect with its value.
fn decode_settings(said: &str) -> io::Result<(EffectId, Vec<(Setting, f32)>)> {
    let mut fields = Fields { rest: said };
    let effect = EffectId::from_raw(fields.number()?);
    let count: usize = fields.number()?;
    if count > SETTINGS.len() {
        return Err(not_a_profile("more settings than an effect has"));
    }
    let mut settings = Vec::with_capacity(count);
    for _ in 0..count {
        let number: usize = fields.number()?;
        let setting = SETTINGS
            .get(number)
            .ok_or_else(|| not_a_profile("a setting there is not"))?;
        settings.push((*setting, fields.number()?));
    }
    if !fields.rest.is_empty() || said.ends_with(' ') {
        return Err(not_a_profile("more on a line than there should be"));
    }
    Ok((effect, settings))
}

/// The things that a client can ask of an engine that takes tuning.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Asked {
    /// The client asks to be allowed to tune.
    ToTune,
    /// The client asks for a bus to be this loud.
    BusGain(BusId, f32),
    /// The client asks for a bus to be on pause, or to go on.
    BusPaused(BusId, bool),
    /// The client asks for an effect to be on, or off.
    EffectEnabled(EffectId, bool),
    /// The client asks for a setting of an effect to have this value.
    EffectSetting(EffectId, Setting, f32),
    /// The client asks for a parameter to have this value.
    Parameter(ParameterId, f32),
}

/// Returns what `line` asks, if `line` asks something that an engine knows.
/// A line with a number that is not a number, with a bus that there is no place for, or with one word too many asks nothing.
fn asked(line: &str) -> Option<Asked> {
    if line == ASK_TO_TUNE {
        return Some(Asked::ToTune);
    }
    let finite = |fields: &mut Fields| fields.number().ok().filter(|value: &f32| value.is_finite());
    let kind = line.split(' ').next()?;
    let mut fields = Fields::of(line, kind).ok()?;
    let asked = match kind {
        "bus" => {
            let bus = fields.bus().ok()??;
            match fields.word() {
                // The gain cannot be louder than the limit for a gain that is set from outside the program.
                "gain" => Asked::BusGain(bus, finite(&mut fields)?.clamp(0.0, MAX_TUNED_GAIN)),
                "pause" => match fields.word() {
                    "on" => Asked::BusPaused(bus, true),
                    "off" => Asked::BusPaused(bus, false),
                    _ => return None,
                },
                _ => return None,
            }
        }
        "effect" => {
            let effect = EffectId::from_raw(fields.number().ok()?);
            match fields.word() {
                "on" => Asked::EffectEnabled(effect, true),
                "off" => Asked::EffectEnabled(effect, false),
                "set" => {
                    let number: usize = fields.number().ok()?;
                    let setting = *SETTINGS.get(number)?;
                    // Keep the value inside the range of the setting.
                    // So the value that the engine shows later is the real value of the setting.
                    let (low, high) = setting.range();
                    Asked::EffectSetting(effect, setting, finite(&mut fields)?.clamp(low, high))
                }
                _ => return None,
            }
        }
        "parameter" => {
            let parameter = ParameterId::from_raw(fields.number().ok()?);
            if fields.word() != "value" {
                return None;
            }
            Asked::Parameter(parameter, finite(&mut fields)?)
        }
        _ => return None,
    };
    // Nothing can follow the last field, not even one space.
    (fields.rest.is_empty() && !line.ends_with(' ')).then_some(asked)
}

/// Reads one profile from `lines`, which are in the form `form`.
/// Each call of `lines` returns the next line of the profile, without the line break.
pub(crate) fn decode(
    form: Form,
    mut lines: impl FnMut() -> io::Result<String>,
) -> io::Result<Profile> {
    let line = lines()?;
    let mut fields = Fields::of(&line, "profile")?;
    let profiling = match fields.word() {
        "0" => false,
        "1" => true,
        _ => return Err(not_a_profile("profiling neither on nor off")),
    };
    let rate: u32 = fields.number()?;
    let mut profile = Profile {
        profiling,
        sample_rate: (rate != 0).then_some(rate),
        buffer_frames: fields.number()?,
        buffers: fields.number()?,
        load: fields.number()?,
        peak_load: fields.number()?,
        voices: fields.number()?,
        heard: fields.number()?,
        streams: fields.number()?,
        pending_commands: fields.number()?,
        buses: Vec::new(),
        events: Vec::new(),
        parameters: Vec::new(),
    };
    let buses: usize = fields.number()?;
    let events: usize = fields.number()?;
    let parameters: usize = fields.number()?;
    if !fields.rest.is_empty() {
        return Err(not_a_profile("more on a line than there should be"));
    }
    if buses > MAX_BUSES || events > MAX_EVENTS || parameters > MAX_PARAMETERS {
        return Err(not_a_profile("more of something than there can be"));
    }

    for _ in 0..buses {
        let line = lines()?;
        let mut fields = Fields::of(&line, "bus")?;
        let id = fields
            .bus()?
            .ok_or_else(|| not_a_profile("a bus that is none"))?;
        let output = fields.bus()?;
        let gain = fields.number()?;
        let effects: usize = fields.number()?;
        if effects > MAX_BUS_EFFECTS {
            return Err(not_a_profile("more effects than a bus has room for"));
        }
        let (voices, heard) = (fields.number()?, fields.number()?);
        let peak = (fields.number()?, fields.number()?);
        let (paused, waits) = match form {
            Form::First => (false, false),
            Form::Current => fields.state()?,
        };
        let mut bus = BusProfile {
            id,
            output,
            gain,
            effects: Vec::with_capacity(effects),
            voices,
            heard,
            peak,
            paused,
            waits,
            name: fields.name()?,
        };
        // The effects of the bus follow the line of the bus, each effect on its own line.
        for _ in 0..effects {
            let line = lines()?;
            let mut fields = Fields::of(&line, "effect")?;
            let id = EffectId::from_raw(fields.number()?);
            let enabled = match fields.word() {
                "0" => false,
                "1" => true,
                _ => return Err(not_a_profile("an effect neither on nor off")),
            };
            let load = fields.number()?;
            let named = fields.word();
            let kind = EFFECT_KINDS
                .into_iter()
                .find(|kind| kind.name() == named)
                .ok_or_else(|| not_a_profile("an effect of a kind there is not"))?;
            if !fields.rest.is_empty() {
                return Err(not_a_profile("more on a line than there should be"));
            }
            bus.effects.push(EffectProfile {
                id,
                kind,
                enabled,
                load,
            });
        }
        profile.buses.push(bus);
    }
    for _ in 0..events {
        let line = lines()?;
        let mut fields = Fields::of(&line, "event")?;
        profile.events.push(EventProfile {
            id: EventId::from_raw(fields.number()?),
            instances: fields.number()?,
            name: fields.name()?,
        });
    }
    for _ in 0..parameters {
        let line = lines()?;
        let mut fields = Fields::of(&line, "parameter")?;
        profile.parameters.push(ParameterProfile {
            id: ParameterId::from_raw(fields.number()?),
            value: fields.number()?,
            name: fields.name()?,
        });
    }
    Ok(profile)
}

/// Returns the next line of `input`, without the line break.
/// Returns an error at the end of the data to read, or if the line is longer than any line of a profile can be.
pub(crate) fn read_line(input: &mut impl BufRead) -> io::Result<String> {
    let mut line = Vec::new();
    let read = input
        .take(MAX_LINE as u64 + 1)
        .read_until(b'\n', &mut line)?;
    if line.pop() != Some(b'\n') {
        // The line is cut short, or there is no line at all.
        // The cause is the end of the data, or the limit of length.
        return Err(if read > MAX_LINE {
            not_a_profile("a line longer than any should be")
        } else {
            io::ErrorKind::UnexpectedEof.into()
        });
    }
    String::from_utf8(line).map_err(|_| not_a_profile("text that is not text"))
}

/// Reads the profile of the engine from outside the program that the engine runs in.
/// The client connects to an engine that serves its profile (see [`AudioEngine::serve_profile`](crate::AudioEngine::serve_profile)).
/// The client then reads one [`Profile`] after another, four profiles each second.
///
/// ```no_run
/// use arioso::{DEFAULT_PROFILE_ADDRESS, ProfileClient};
///
/// let mut game = ProfileClient::connect(DEFAULT_PROFILE_ADDRESS)?;
/// loop {
///     let profile = game.read()?;
///     println!("{profile}");
/// }
/// # Ok::<(), std::io::Error>(())
/// ```
///
/// While at least one client is connected, the engine measures itself, even if the program did not ask for this in another way.
/// Some values are measured between one profile and the next profile, for example the loudest level of each bus and the worst buffer.
/// These values are the values of that quarter of a second.
pub struct ProfileClient {
    reader: BufReader<TcpStream>,
    /// The form of the profiles that this engine sends.
    form: Form,
    /// Whether the engine has said that it takes tuning from this client.
    tunes: bool,
    /// The value of each setting of each effect, at the time of the last profile read.
    /// An engine sends these values to a client that it takes tuning from.
    settings: HashMap<EffectId, Vec<(Setting, f32)>>,
}

impl ProfileClient {
    /// Connects to an engine that serves its profile at `address`.
    /// Returns an error if there is nothing at this address, or if the program at this address is not an engine that serves its profile.
    /// Also returns an error if the engine already has all the clients that it serves.
    pub fn connect(address: impl ToSocketAddrs) -> io::Result<Self> {
        let stream = TcpStream::connect(address)?;
        let mut client = Self {
            reader: BufReader::new(stream),
            form: Form::Current,
            tunes: false,
            settings: HashMap::new(),
        };
        client.form = match client.line()?.as_str() {
            GREETING => Form::Current,
            FIRST_GREETING => Form::First,
            _ => {
                return Err(not_a_profile(
                    "what answers is not an engine of a version that this client knows",
                ));
            }
        };
        Ok(client)
    }

    fn line(&mut self) -> io::Result<String> {
        read_line(&mut self.reader)
    }

    /// Waits until the engine sends the next profile, and returns this profile.
    /// Returns an error of the kind [`io::ErrorKind::UnexpectedEof`] when the engine has stopped serving, or when the engine is gone.
    pub fn read(&mut self) -> io::Result<Profile> {
        // The engine sends its messages about tuning between two profiles, never inside one profile.
        let mut first = self.line()?;
        let mut settings = HashMap::new();
        while first.starts_with("tuning ") {
            if let Some(said) = first.strip_prefix(SET_TO) {
                let (effect, set_to) = decode_settings(said)?;
                if settings.len() >= MAX_BUSES * MAX_BUS_EFFECTS {
                    return Err(not_a_profile("more effects than there can be"));
                }
                settings.insert(effect, set_to);
            } else {
                // (Any other message about tuning is unknown to this client, and the client skips this message.)
                self.tunes |= first == TUNING;
            }
            first = self.line()?;
        }
        let mut first = Some(first);
        let profile = decode(self.form, || first.take().map_or_else(|| self.line(), Ok))?;
        self.settings = settings;
        Ok(profile)
    }

    /// Returns the settings of the effect `effect`, at the time of the last profile read.
    /// Each setting comes with its value, in the order of the fields of the effect.
    /// Returns nothing for an effect that is not in that profile.
    /// Returns nothing for an effect that has no settings, which is an effect made of code of the game.
    /// Returns nothing at all when the engine does not take tuning from this client (see [`ProfileClient::can_tune`]).
    ///
    /// These values are the values that the game, or the client that tunes the effect, last gave directly to the effect.
    /// A parameter that drives a setting still controls this setting.
    pub fn effect_settings(&self, effect: EffectId) -> &[(Setting, f32)] {
        self.settings.get(&effect).map_or(&[], Vec::as_slice)
    }

    /// Asks the engine to take tuning from this client, and returns the object to tune the engine with (see [`Tuner`]).
    /// The client knows one or two profiles later whether the engine takes tuning (see [`ProfileClient::can_tune`]).
    /// An engine that only serves its profile does not read this request, and sends no answer.
    ///
    /// Returns an error if the client can no longer write to the engine.
    pub fn tuner(&mut self) -> io::Result<Tuner> {
        let mut stream = self.reader.get_ref().try_clone()?;
        stream.write_all(format!("{ASK_TO_TUNE}\n").as_bytes())?;
        Ok(Tuner { stream })
    }

    /// Whether the engine has said that it takes tuning from this client.
    /// The answer is no until the client has asked (see [`ProfileClient::tuner`]) and has read a profile after that.
    /// The answer is always no if the engine was not started to take tuning (see [`AudioEngine::serve_tuning`](crate::AudioEngine::serve_tuning)).
    pub fn can_tune(&self) -> bool {
        self.tunes
    }
}

/// Changes things in an engine from outside the program that the engine runs in, while the game plays.
/// These things are: the gain of a bus, whether a bus is on pause, whether an effect is on, the settings of an effect, and the value of a parameter.
/// The program gets a tuner from a [`ProfileClient`].
/// The profiles of this client say what can be changed, and show the result of each change.
/// The tuner can be moved to another thread than the thread that reads the profiles.
///
/// ```no_run
/// use arioso::{BusId, DEFAULT_PROFILE_ADDRESS, ProfileClient};
///
/// let mut game = ProfileClient::connect(DEFAULT_PROFILE_ADDRESS)?;
/// let mut tuner = game.tuner()?;
/// // Make the whole mix half as loud.
/// tuner.set_bus_gain(BusId::MASTER, 0.5)?;
/// let profile = game.read()?;
/// println!("tuned: {}; master at {}", game.can_tune(), profile.buses[0].gain);
/// # Ok::<(), std::io::Error>(())
/// ```
///
/// A request to an engine that does not take tuning does nothing.
/// A request for a bus, an effect or a parameter that is gone also does nothing.
/// The tuner sends the request to the engine and does not wait for the engine.
/// So each of these methods returns an error only if the tuner can no longer send anything to the engine.
pub struct Tuner {
    stream: TcpStream,
}

impl Tuner {
    fn ask(&mut self, line: String) -> io::Result<()> {
        self.stream.write_all(line.as_bytes())
    }

    /// Sets the gain of a bus.
    /// The gain goes from 0 to [`MAX_TUNED_GAIN`].
    /// A gain outside this range becomes the nearest of these two limits (see [`AudioEngine::set_bus_gain`](crate::AudioEngine::set_bus_gain)).
    pub fn set_bus_gain(&mut self, bus: BusId, gain: f32) -> io::Result<()> {
        self.ask(format!(
            "bus {} {} gain {gain}\n",
            bus.slot(),
            bus.generation()
        ))
    }

    /// Puts a bus on pause, or lets the bus go on (see [`AudioEngine::set_bus_paused`](crate::AudioEngine::set_bus_paused)).
    /// The next profiles say which buses are on pause, and which buses wait (see [`BusProfile`]).
    ///
    /// The engine does not keep who put a bus on pause.
    /// So the last request counts, whether it comes from the game or from a tuner, and a bus stays on pause after the tuner is gone.
    ///
    /// An engine of version 0.0.3 or earlier does not know this request, and does nothing.
    pub fn set_bus_paused(&mut self, bus: BusId, paused: bool) -> io::Result<()> {
        let to = if paused { "on" } else { "off" };
        self.ask(format!(
            "bus {} {} pause {to}\n",
            bus.slot(),
            bus.generation()
        ))
    }

    /// Turns an effect on or off (see [`AudioEngine::set_effect_enabled`](crate::AudioEngine::set_effect_enabled)).
    pub fn set_effect_enabled(&mut self, effect: EffectId, enabled: bool) -> io::Result<()> {
        let to = if enabled { "on" } else { "off" };
        self.ask(format!("effect {} {to}\n", effect.raw()))
    }

    /// Gives one setting to an effect, and does not change the other settings of the effect.
    /// The engine brings the value inside the range of the setting (see [`Setting::range`]).
    /// The request does nothing if the kind of the effect does not have this setting.
    /// The engine sends the settings of the effect with each profile (see [`ProfileClient::effect_settings`]).
    pub fn set_effect_setting(
        &mut self,
        effect: EffectId,
        setting: Setting,
        value: f32,
    ) -> io::Result<()> {
        self.ask(format!(
            "effect {} set {} {value}\n",
            effect.raw(),
            number_of(setting)
        ))
    }

    /// Sets the value of a parameter (see [`AudioEngine::set_parameter`](crate::AudioEngine::set_parameter)).
    /// When a game sets the same parameter itself while the game plays, the value from the game replaces this value.
    pub fn set_parameter(&mut self, parameter: ParameterId, value: f32) -> io::Result<()> {
        self.ask(format!("parameter {} value {value}\n", parameter.raw()))
    }
}

/// The thread that serves the profile of an engine, for as long as the program keeps this value.
/// When this value is dropped, the thread is stopped, and the drop waits for the thread to end.
pub(crate) struct Server {
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
    address: SocketAddr,
}

impl Server {
    /// Starts to serve the profile of an engine at `address`.
    /// `control` and `banks` are the two halves of this engine.
    /// If `tuning` says so, the server also takes the changes that clients ask to make in the engine.
    pub fn start(
        address: impl ToSocketAddrs,
        control: Arc<Mutex<MixerControl>>,
        banks: Arc<Mutex<Registry>>,
        tuning: bool,
    ) -> io::Result<Self> {
        let listener = TcpListener::bind(address)?;
        // The thread asks from time to time whether a new client is there.
        // The thread does not block to wait for a client, because the thread has other work to do.
        listener.set_nonblocking(true)?;
        let address = listener.local_addr()?;
        let stop = Arc::new(AtomicBool::new(false));
        let told = stop.clone();
        let thread = thread::Builder::new()
            .name("arioso-profile".to_owned())
            .spawn(move || serve(&listener, &control, &banks, &told, tuning))?;
        Ok(Self {
            stop,
            thread: Some(thread),
            address,
        })
    }

    /// The address where the profile is served.
    /// This is the address that was asked for, with the port that was given if no port was asked for.
    pub fn address(&self) -> SocketAddr {
        self.address
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(thread) = self.thread.take() {
            // If the thread panicked, there is nothing left to stop.
            let _ = thread.join();
        }
    }
}

/// A client that has connected.
/// Holds the stream that the server writes to the client through, and the bytes that the client has sent of a line that is not ended yet.
struct Client {
    stream: TcpStream,
    asked: Vec<u8>,
    /// Whether the client has asked to tune, on an engine that takes tuning.
    tunes: bool,
}

impl Client {
    /// Makes a client from a connection that just arrived.
    /// Sends the greeting to the client and makes the stream ready to write to.
    /// Also makes the stream ready to read from, if the engine takes `tuning`.
    /// Returns `None` if this is not possible.
    fn welcomed(stream: TcpStream, tuning: bool) -> Option<Self> {
        let mut stream = stream;
        stream.set_nonblocking(false).ok()?;
        stream.set_write_timeout(Some(WRITE_TIMEOUT)).ok()?;
        if tuning {
            stream.set_read_timeout(Some(READ_TIMEOUT)).ok()?;
        }
        // The messages are small and must go now, so the system must not hold them back to send them together.
        stream.set_nodelay(true).ok()?;
        stream.write_all(format!("{GREETING}\n").as_bytes()).ok()?;
        Some(Self {
            stream,
            asked: Vec::new(),
            tunes: false,
        })
    }

    /// Takes what the client has sent since the last call, and does what the client asks of the engine.
    /// `control` gives access to this engine.
    /// Returns whether the server must still serve the client.
    /// The answer is no if the client is gone, or if the client has sent a line that is longer than any line can be.
    fn heard(&mut self, control: &Mutex<MixerControl>) -> bool {
        let mut read = [0; READ_AT_ONCE];
        let count = match self.stream.read(&mut read) {
            // The client closed its end of the connection.
            Ok(0) => return false,
            Ok(count) => count,
            // The client sent nothing.
            // This is the normal case.
            Err(error)
                if matches!(
                    error.kind(),
                    ErrorKind::WouldBlock | ErrorKind::TimedOut | ErrorKind::Interrupted
                ) =>
            {
                return true;
            }
            Err(_) => return false,
        };
        self.asked.extend_from_slice(&read[..count]);
        let mut lines = Vec::new();
        let mut taken = 0;
        while let Some(length) = self.asked[taken..].iter().position(|&byte| byte == b'\n') {
            let line = &self.asked[taken..taken + length];
            // A line that is not text asks nothing.
            // A line that asks for something unknown also asks nothing.
            lines.extend(std::str::from_utf8(line).ok().and_then(asked));
            taken += length + 1;
        }
        self.asked.drain(..taken);
        if self.asked.len() > MAX_ASKED {
            return false;
        }

        for line in lines {
            if line == Asked::ToTune {
                if self
                    .stream
                    .write_all(format!("{TUNING}\n").as_bytes())
                    .is_err()
                {
                    return false;
                }
                self.tunes = true;
            } else if self.tunes {
                // The server does this only for a client that has asked to tune and that was told that it may tune.
                let mut control = control.lock().unwrap_or_else(PoisonError::into_inner);
                match line {
                    Asked::BusGain(bus, gain) => control.set_bus_gain(bus, gain),
                    Asked::BusPaused(bus, paused) => control.set_bus_paused(bus, paused),
                    Asked::EffectEnabled(effect, enabled) => {
                        // If the effect is gone, there is nothing to turn on or off.
                        let _ = control.set_effect_enabled(effect, enabled);
                    }
                    Asked::EffectSetting(effect, setting, value) => {
                        // In the same way, there is nothing to set if the effect is gone or if the effect is of another kind.
                        let _ = control.set_effect_setting(effect, setting, value);
                    }
                    Asked::Parameter(parameter, value) => control.set_parameter(parameter, value),
                    Asked::ToTune => {}
                }
            }
        }
        true
    }
}

/// The work that the serving thread does until `stop` tells the thread to stop.
fn serve(
    listener: &TcpListener,
    control: &Mutex<MixerControl>,
    banks: &Mutex<Registry>,
    stop: &AtomicBool,
    tuning: bool,
) {
    let mut clients: Vec<Client> = Vec::new();
    let mut watched = false;
    let mut sent = Instant::now();
    while !stop.load(Ordering::Relaxed) {
        // Take in the clients that have connected since the last look.
        // (Any error ends the looking for now: there is no new client, or no client that the server can take in.)
        while let Ok((stream, _)) = listener.accept() {
            if clients.len() < MAX_CLIENTS {
                clients.extend(Client::welcomed(stream, tuning));
            }
        }
        // If this server takes tuning, read what each client asks to change.
        // The server never reads from a client that only looks.
        if tuning {
            clients.retain_mut(|client| client.heard(control));
        }
        if watched == clients.is_empty() {
            // The engine measures itself for as long as a client is looking.
            // After that, the engine no longer measures itself for this reason.
            watched = !clients.is_empty();
            let mut control = control.lock().unwrap_or_else(PoisonError::into_inner);
            control.watch_profile(watched);
            sent = Instant::now();
        }
        if watched && sent.elapsed() >= INTERVAL {
            sent = Instant::now();
            // The thread releases each lock before it asks for the other lock.
            // The two locks are held together only in the opposite order, never in this order.
            let (mut profile, settings) = {
                let mut control = control.lock().unwrap_or_else(PoisonError::into_inner);
                let profile = control.profile();
                // The settings of each effect, for the clients that tune.
                let settings = if clients.iter().any(|client| client.tunes) {
                    encode_settings(&profile, |effect| control.effect_settings(effect))
                } else {
                    String::new()
                };
                (profile, settings)
            };
            banks
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .name(&mut profile);
            let message = encode(&profile);
            let tuned = format!("{settings}{message}");
            // The server drops a client that is gone, or that no longer reads.
            clients.retain_mut(|client| {
                let message = if client.tunes { &tuned } else { &message };
                client.stream.write_all(message.as_bytes()).is_ok()
            });
        }
        thread::sleep(POLL);
    }
    if watched {
        let mut control = control.lock().unwrap_or_else(PoisonError::into_inner);
        control.watch_profile(false);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::effect::EffectKind;
    use crate::{AudioEngine, Bank, BankBus, BankEvent, BankSound, Clip, VoicePosition};

    /// A profile that has some of every kind of thing.
    /// The names contain characters that a line cannot contain.
    fn profile() -> Profile {
        let bus = |slot, output: Option<BusId>, name: Option<&str>| BusProfile {
            id: BusId::from_parts(slot, 7 * slot as u32),
            name: name.map(str::to_owned),
            output,
            gain: 0.5 / (slot as f32 + 1.0),
            effects: (0..slot.min(3))
                .map(|place| EffectProfile {
                    id: EffectId::from_raw(1000 * slot as u64 + place as u64),
                    kind: EFFECT_KINDS[(slot as usize + 2 * place as usize) % EFFECT_KINDS.len()],
                    enabled: place != 1,
                    load: 0.001 / (place as f32 + 1.0),
                })
                .collect(),
            voices: 100 + slot as usize,
            heard: slot as usize + 3,
            peak: (0.25 * slot as f32, f32::INFINITY),
            // Each of the four states that a bus can be in, over the slots 0, 1, 2 and 63.
            paused: slot == 1 || slot == 63,
            waits: slot == 2 || slot == 63,
        };
        let master = BusId::MASTER;
        Profile {
            profiling: true,
            sample_rate: Some(44_100),
            buffer_frames: 441,
            buffers: u64::MAX,
            load: 0.019_531_25,
            peak_load: 3.5e-9,
            voices: 1024,
            heard: 64,
            streams: 3,
            pending_commands: 17,
            buses: vec![
                bus(0, None, None),
                bus(1, Some(master), Some("world")),
                bus(
                    63,
                    Some(BusId::from_parts(1, 7)),
                    Some("two words\\and\nlines\r, 1 0"),
                ),
                bus(2, Some(master), Some("")),
            ],
            events: vec![
                EventProfile {
                    id: EventId::from_raw(u64::MAX),
                    name: Some("pas dans l'herbe \u{1f33f}".to_owned()),
                    instances: 12,
                },
                EventProfile {
                    id: EventId::from_raw(0),
                    name: None,
                    instances: 0,
                },
            ],
            parameters: vec![
                ParameterProfile {
                    id: ParameterId::from_raw(u64::MAX),
                    name: Some("how deep \\ under".to_owned()),
                    value: -0.000_123,
                },
                ParameterProfile {
                    id: ParameterId::from_raw(1),
                    name: None,
                    value: f32::MAX,
                },
            ],
        }
    }

    /// Returns the result of decoding `text`, which is in the first form.
    fn decoded(text: &str) -> io::Result<Profile> {
        decoded_as(Form::First, text)
    }

    fn decoded_as(form: Form, text: &str) -> io::Result<Profile> {
        let mut lines = text.split('\n').map(str::to_owned);
        decode(form, || {
            lines
                .next()
                .ok_or_else(|| io::ErrorKind::UnexpectedEof.into())
        })
    }

    #[test]
    fn a_name_goes_on_one_line_and_comes_back_as_it_was() {
        for name in [
            "",
            "world",
            "a b",
            "\\",
            "\n",
            "\r\n",
            "\\n",
            "x\\\\n\ny",
            "é\u{1f33f}",
        ] {
            let line = escaped(name);
            assert!(!line.contains('\n') && !line.contains('\r'), "{name:?}");
            assert_eq!(unescaped(&line).as_deref(), Some(name), "{name:?}");
        }
        assert_eq!(escaped("a\\b\nc"), "a\\\\b\\nc");
        // Text that `escaped` never produces is not a valid name.
        for never in ["\\", "a\\", "\\x", "\\ n"] {
            assert_eq!(unescaped(never), None, "{never:?}");
        }
    }

    #[test]
    fn a_profile_comes_back_from_its_lines_as_it_was() {
        let sent = profile();
        let lines = encode(&sent);
        // Four buses, with zero, one, three and two effects.
        assert_eq!(lines.lines().count(), 1 + 4 + 6 + 2 + 2);
        assert!(lines.ends_with('\n'));
        assert_eq!(decoded_as(Form::Current, &lines).unwrap(), sent);
        // An empty profile: no sample rate yet, nothing measured, and no bus except the master.
        let bare = Profile {
            profiling: false,
            sample_rate: None,
            buses: profile().buses[..1].to_vec(),
            events: Vec::new(),
            parameters: Vec::new(),
            ..profile()
        };
        assert_eq!(decoded_as(Form::Current, &encode(&bare)).unwrap(), bare);
        // The profiles come one after another, and each profile is read from the place where the previous profile ended.
        let both = encode(&sent) + &encode(&bare);
        let mut lines = both.split('\n').map(str::to_owned);
        let mut next = || {
            decode(Form::Current, || {
                lines
                    .next()
                    .ok_or_else(|| io::ErrorKind::UnexpectedEof.into())
            })
        };
        assert_eq!(next().unwrap(), sent);
        assert_eq!(next().unwrap(), bare);
        assert_eq!(next().unwrap_err().kind(), io::ErrorKind::InvalidData);
    }

    #[test]
    fn lines_that_are_not_a_profile_are_an_error() {
        let good = "profile 1 48000 512 9 0.5 0.75 3 2 1 0 1 1 0\nbus 0 0 - - 1 0 3 2 0.5 0.25 0\nevent 4 2 1 step\n";
        let read = decoded(good).unwrap();
        assert_eq!((read.buses.len(), read.events.len()), (1, 1));
        assert_eq!(read.events[0].name.as_deref(), Some("step"));
        let wrong = [
            // Text that is not a profile at all, or a profile that is not complete.
            "",
            "hello\n",
            "status 1 48000 512 9 0.5 0.75 3 2 1 0 0 0\n",
            "profile1 48000 512 9 0.5 0.75 3 2 1 0 0 0 0\n",
            "profile 1 48000 512 9 0.5 0.75 3 2 1 0 1 0 0\nsub 0 0 - - 1 0 3 2 0.5 0.25 0\n",
            "profile 1 48000 512 9 0.5 0.75 3 2 1 0 0 1 0\nevents 4 2 0\n",
            "profile\n",
            "profile 1 48000 512\n",
            "bus 0 0 - - 1 0 3 2 0.5 0.25 0\n",
            // Fields that must be numbers and are not numbers, or numbers with a value that is not allowed.
            "profile 2 48000 512 9 0.5 0.75 3 2 1 0 0 0 0\n",
            "profile 1 48000 512 9 half 0.75 3 2 1 0 0 0 0\n",
            "profile 1 -48000 512 9 0.5 0.75 3 2 1 0 0 0 0\n",
            "profile 1 48000 512 9 0.5 0.75 3 2 1 0 0 0 0 0\n",
            "profile 1 48000 512 9 0.5 0.75 3 2 1 0 65 0 0\n",
            "profile 1 48000 512 9 0.5 0.75 3 2 1 0 0 16385 0\n",
            "profile 1 48000 512 9 0.5 0.75 3 2 1 0 0 18446744073709551616 0\n",
            // Fewer lines than the profile announced, or lines of another kind.
            "profile 1 48000 512 9 0.5 0.75 3 2 1 0 2 0 0\nbus 0 0 - - 1 0 3 2 0.5 0.25 0\n",
            "profile 1 48000 512 9 0.5 0.75 3 2 1 0 1 0 0\nevent 4 2 0\n",
            "profile 1 48000 512 9 0.5 0.75 3 2 1 0 0 1 0\nbus 0 0 - - 1 0 3 2 0.5 0.25 0\n",
            // A bus id that is absent, a bus id that there is no place for, or half of a bus id.
            "profile 1 48000 512 9 0.5 0.75 3 2 1 0 1 0 0\nbus - - - - 1 0 3 2 0.5 0.25 0\n",
            "profile 1 48000 512 9 0.5 0.75 3 2 1 0 1 0 0\nbus 64 0 - - 1 0 3 2 0.5 0.25 0\n",
            "profile 1 48000 512 9 0.5 0.75 3 2 1 0 1 0 0\nbus 1 0 0 - 1 0 3 2 0.5 0.25 0\n",
            "profile 1 48000 512 9 0.5 0.75 3 2 1 0 1 0 0\nbus 1 0 64 0 1 0 3 2 0.5 0.25 0\n",
            // A name that is not a valid name.
            "profile 1 48000 512 9 0.5 0.75 3 2 1 0 0 1 0\nevent 4 2\n",
            "profile 1 48000 512 9 0.5 0.75 3 2 1 0 0 1 0\nevent 4 2 2 x\n",
            "profile 1 48000 512 9 0.5 0.75 3 2 1 0 0 1 0\nevent 4 2 0 x\n",
            "profile 1 48000 512 9 0.5 0.75 3 2 1 0 0 1 0\nevent 4 2 1 a\\qb\n",
        ];
        for text in wrong {
            let error = decoded(text).expect_err(text);
            let kind = error.kind();
            assert!(
                kind == io::ErrorKind::InvalidData || kind == io::ErrorKind::UnexpectedEof,
                "{text:?}: {error}"
            );
        }
        // A profile can have as many buses as an engine has, and as many events as the reader accepts.
        // One more bus or one more event is not a profile, even if the text is well written.
        let with = |buses: usize, events: usize, parameters: usize| {
            let mut text =
                format!("profile 1 48000 512 9 0.5 0.75 3 2 1 0 {buses} {events} {parameters}\n");
            text += &"bus 0 0 - - 1 0 3 2 0.5 0.25 0\n".repeat(buses);
            text += &"event 4 2 0\n".repeat(events);
            text += &"parameter 7 0.5 0\n".repeat(parameters);
            decoded(&text)
        };
        let read = with(MAX_BUSES, 3, 2).unwrap();
        assert_eq!((read.buses.len(), read.events.len()), (MAX_BUSES, 3));
        assert_eq!(read.parameters.len(), 2);
        assert_eq!(with(2, MAX_EVENTS, 0).unwrap().events.len(), MAX_EVENTS);
        let read = with(0, 0, MAX_PARAMETERS).unwrap();
        assert_eq!(read.parameters.len(), MAX_PARAMETERS);
        for too_many in [
            with(MAX_BUSES + 1, 0, 0),
            with(0, MAX_EVENTS + 1, 0),
            with(0, 0, MAX_PARAMETERS + 1),
        ] {
            assert_eq!(too_many.unwrap_err().kind(), io::ErrorKind::InvalidData);
        }
        // A bus with its effects.
        // The bus can have as many effects as it has room for, each effect of a kind that exists, and each effect on or off.
        let with_effects = |count: usize, effect: &str| {
            let mut text = format!(
                "profile 1 48000 512 9 0.5 0.75 3 2 1 0 1 0 0\nbus 0 0 - - 1 {count} 3 2 0.5 0.25 0\n"
            );
            text += &format!("{effect}\n").repeat(count);
            decoded(&text)
        };
        let read = with_effects(MAX_BUS_EFFECTS, "effect 5 1 0.25 reverb").unwrap();
        assert_eq!(read.buses[0].effects.len(), MAX_BUS_EFFECTS);
        let effect = &read.buses[0].effects[0];
        assert_eq!(
            (effect.id, effect.enabled, effect.load),
            (EffectId::from_raw(5), true, 0.25)
        );
        assert_eq!(effect.kind.to_string(), "reverb");
        let off = with_effects(1, "effect 5 0 0 custom").unwrap();
        assert!(!off.buses[0].effects[0].enabled);
        for (count, effect) in [
            (MAX_BUS_EFFECTS + 1, "effect 5 1 0.25 reverb"),
            (1, "effect 5 1 0.25 chorus"),
            (1, "effect 5 1 0.25 Reverb"),
            (1, "effect 5 1 0.25"),
            (1, "effect 5 2 0.25 reverb"),
            (1, "effect 5 1 much reverb"),
            (1, "effect 5 1 0.25 reverb 1"),
            (1, "event 4 2 0"),
            (1, "bus 0 0 - - 1 0 3 2 0.5 0.25 0"),
        ] {
            let error = with_effects(count, effect).expect_err(effect);
            assert_eq!(error.kind(), io::ErrorKind::InvalidData, "{effect}");
        }
        // Fewer effects than the bus announced: the line that follows is not an effect.
        let short = "profile 1 48000 512 9 0.5 0.75 3 2 1 0 1 1 0\nbus 0 0 - - 1 1 3 2 0.5 0.25 0\nevent 4 2 0\n";
        assert_eq!(
            decoded(short).unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );

        // Lines of one kind in the place where another kind is expected are not a profile.
        let mixed = "profile 1 48000 512 9 0.5 0.75 3 2 1 0 0 0 1\nevent 4 2 0\n";
        assert_eq!(
            decoded(mixed).unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );
        let short = "profile 1 48000 512 9 0.5 0.75 3 2 1 0 0 0 1\nparameter 7\n";
        assert_eq!(
            decoded(short).unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );

        // An empty name is still a name.
        let unnamed = "profile 1 48000 512 9 0.5 0.75 3 2 1 0 0 1 0\nevent 4 2 1 \n";
        assert_eq!(
            decoded(unnamed).unwrap().events[0].name.as_deref(),
            Some("")
        );
    }

    #[test]
    fn a_bus_says_its_state_in_one_word_that_can_say_more_later() {
        let bus = |state: &str| {
            let text = format!(
                "profile 1 48000 512 9 0.5 0.75 3 2 1 0 1 0 0\nbus 0 0 - - 1 0 3 2 0.5 0.25{state} 1 a b\n"
            );
            decoded_as(Form::Current, &text)
        };
        for (word, state) in [
            (" -", (false, false)),
            (" p", (true, false)),
            (" w", (false, true)),
            (" pw", (true, true)),
            (" wp", (true, true)),
            // Letters that this version does not know: a later engine says something more.
            (" m", (false, false)),
            (" mpsw", (true, true)),
        ] {
            let read = bus(word).unwrap().buses.remove(0);
            assert_eq!((read.paused, read.waits), state, "{word:?}");
            assert_eq!(read.name.as_deref(), Some("a b"));
        }
        // The word is not there, or it is not a word of letters.
        for wrong in ["", " ", " P", " 0", " --", " -p", " p-", " p1", " \u{e9}"] {
            let error = bus(wrong).expect_err(wrong);
            assert_eq!(error.kind(), io::ErrorKind::InvalidData, "{wrong:?}");
        }
        // The first form has no such word.
        let old =
            "profile 1 48000 512 9 0.5 0.75 3 2 1 0 1 0 0\nbus 0 0 - - 1 0 3 2 0.5 0.25 1 pw\n";
        let read = decoded(old).unwrap().buses.remove(0);
        assert_eq!((read.paused, read.waits), (false, false));
        assert_eq!(read.name.as_deref(), Some("pw"));
        assert!(decoded_as(Form::Current, old).is_err());
    }

    #[test]
    fn a_client_still_reads_an_engine_that_speaks_the_first_form() {
        let sent = b"arioso-profile 1\nprofile 1 48000 512 9 0.5 0.75 3 2 1 0 1 0 0\nbus 0 0 - - 1 0 3 2 0.5 0.25 1 world\n";
        let mut client = connected_to(sent).unwrap();
        let read = client.read().unwrap().buses.remove(0);
        assert_eq!(read.name.as_deref(), Some("world"));
        assert_eq!((read.paused, read.waits), (false, false));
        // An engine is held to the form that it announced.
        let mixed = String::from_utf8(sent.to_vec())
            .unwrap()
            .replace("arioso-profile 1", GREETING);
        let mut client = connected_to(mixed.as_bytes()).unwrap();
        assert_eq!(
            client.read().unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );
    }

    #[test]
    fn a_client_that_tunes_puts_a_bus_on_pause_and_sees_which_buses_wait() {
        let (engine, world, ..) = engine_to_tune();
        let steps = engine.create_bus(world).unwrap();
        let address = engine.serve_tuning("127.0.0.1:0").unwrap();
        let mut client = ProfileClient::connect(address).unwrap();
        let mut tuner = client.tuner().unwrap();
        // Reads profiles until the master, world and steps are in these states: on pause, and waiting.
        let mut until_held = |what: &str, states: [(bool, bool); 3]| {
            until(what, || {
                let profile = client.read().unwrap();
                let state = |id| {
                    let bus = profile.buses.iter().find(|bus| bus.id == id).unwrap();
                    (bus.paused, bus.waits)
                };
                [BusId::MASTER, world, steps].map(state) == states
            });
        };
        let (goes_on, held, waits) = ((false, false), (true, true), (false, true));
        until_held("nothing on pause", [goes_on; 3]);
        tuner.set_bus_paused(world, true).unwrap();
        until_held("world on pause", [goes_on, held, waits]);
        assert!(engine.is_bus_paused(world) && !engine.is_bus_paused(steps));
        tuner.set_bus_paused(BusId::MASTER, true).unwrap();
        tuner.set_bus_paused(world, false).unwrap();
        until_held("the master on pause", [held, waits, waits]);
        // What the game does counts in the same way, and it can end a pause that came from outside.
        engine.set_bus_paused(BusId::MASTER, false);
        until_held("nothing on pause again", [goes_on; 3]);
        // A bus that does not exist is not put on pause.
        let gone = BusId::from_parts(9, 9);
        tuner.set_bus_paused(gone, true).unwrap();
        tuner.set_bus_paused(steps, true).unwrap();
        until_held("steps on pause", [goes_on, goes_on, held]);
        assert!(!engine.is_bus_paused(gone));
        // The pause stays after the tuner and its client are gone.
        drop(tuner);
        drop(client);
        thread::sleep(3 * POLL);
        assert!(engine.is_bus_paused(steps));
    }

    #[test]
    fn damaged_lines_are_an_error_or_a_profile_never_a_panic() {
        // The lines of a profile, changed at each place in turn.
        // At each place, one character is removed, doubled, or replaced by a character that has a meaning.
        let text = encode(&profile());
        let places: Vec<(usize, char)> = text.char_indices().collect();
        let (mut profiles, mut errors) = (0, 0);
        for (round, &(at, c)) in places.iter().enumerate() {
            let after = at + c.len_utf8();
            let replacement = [' ', '\n', '-', '0', '9', '\\', '.', 'e', 'x', '1'][round % 10];
            for damaged in [
                format!("{}{}", &text[..at], &text[after..]),
                format!("{}{c}{}", &text[..after], &text[after..]),
                format!("{}{replacement}{}", &text[..at], &text[after..]),
            ] {
                match decoded_as(Form::Current, &damaged) {
                    Ok(_) => profiles += 1,
                    Err(_) => errors += 1,
                }
            }
        }
        assert!(
            profiles > 100 && errors > 100,
            "{profiles} profiles, {errors} errors"
        );
    }

    /// Returns a client connected to a server that sends `bytes` and then closes the connection.
    /// Returns the error of the connection, if the connection fails.
    fn connected_to(bytes: &[u8]) -> io::Result<ProfileClient> {
        let listener = TcpListener::bind("127.0.0.1:0")?;
        let address = listener.local_addr()?;
        let bytes = bytes.to_vec();
        let other = thread::spawn(move || {
            let (mut stream, _) = listener.accept().expect("someone connects");
            // (The client may close the connection because this server sent too much.)
            let _ = stream.write_all(&bytes);
        });
        let client = ProfileClient::connect(address);
        other.join().expect("it sent what it had to");
        client
    }

    #[test]
    fn a_client_takes_what_answers_for_what_a_stranger_might_send() {
        let kind = |bytes: &[u8]| match connected_to(bytes) {
            Ok(mut client) => client.read().expect_err("no profile was sent").kind(),
            Err(error) => error.kind(),
        };
        // The server sends nothing, or only the start of something.
        assert_eq!(kind(b""), io::ErrorKind::UnexpectedEof);
        assert_eq!(kind(b"aria-pro"), io::ErrorKind::UnexpectedEof);
        // The server sends something else, or another version of this protocol.
        assert_eq!(
            kind(b"220 mail.example.org ESMTP\r\n"),
            io::ErrorKind::InvalidData
        );
        assert_eq!(kind(b"arioso-profile 3\n"), io::ErrorKind::InvalidData);
        assert_eq!(kind(b"arioso-profile 1\r\n"), io::ErrorKind::InvalidData);
        // A line that never ends: the client reads no more than the longest line that is allowed.
        let endless = vec![b'a'; 4 * MAX_LINE];
        assert_eq!(kind(&endless), io::ErrorKind::InvalidData);
        // After the greeting, the server sends nothing, or half a profile, or bytes that are not text.
        assert_eq!(kind(b"arioso-profile 1\n"), io::ErrorKind::UnexpectedEof);
        let half = b"arioso-profile 1\nprofile 1 48000 512 9 0.5 0.75 3 2 1 0 1 0 0\nbus 0 0 -";
        assert_eq!(kind(half), io::ErrorKind::UnexpectedEof);
        assert_eq!(
            kind(b"arioso-profile 1\nprofile \xff\xfe\n"),
            io::ErrorKind::InvalidData
        );
        let mut long = b"arioso-profile 1\nprofile ".to_vec();
        long.extend(vec![b'1'; 4 * MAX_LINE]);
        assert_eq!(kind(&long), io::ErrorKind::InvalidData);

        // And the client reads a line that is as long as a line can be.
        let mut sent = format!("{GREETING}\n").into_bytes();
        let mut named = Profile {
            buses: Vec::new(),
            ..profile()
        };
        named.events.truncate(1);
        named.events[0].name =
            Some("n".repeat(MAX_LINE - "event 18446744073709551615 12 1 ".len()));
        sent.extend(encode(&named).into_bytes());
        let mut client = connected_to(&sent).unwrap();
        assert_eq!(client.read().unwrap(), named);
        named.events[0].name.as_mut().unwrap().push('n');
        let mut sent = format!("{GREETING}\n").into_bytes();
        sent.extend(encode(&named).into_bytes());
        let mut client = connected_to(&sent).unwrap();
        assert_eq!(
            client.read().unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );
    }

    #[test]
    fn a_client_is_told_it_may_tune_in_so_many_words_between_two_profiles() {
        let profile = profile();
        let mut sent = format!("{GREETING}\n").into_bytes();
        for said in ["tuning 2\n", "tuning 0\n", "tuning 1 \n", "tuning \n"] {
            sent.extend(said.as_bytes());
        }
        sent.extend(encode(&profile).into_bytes());
        sent.extend(format!("{TUNING}\n").as_bytes());
        sent.extend(encode(&profile).into_bytes());
        sent.extend(encode(&profile).into_bytes());
        let mut client = connected_to(&sent).unwrap();
        assert!(!client.can_tune());
        // A message about tuning that is not the expected message: the client skips this message and does nothing more.
        assert_eq!(client.read().unwrap(), profile);
        assert!(!client.can_tune());
        assert_eq!(client.read().unwrap(), profile);
        assert!(client.can_tune());
        // After the engine has said it once, the client can tune from then on.
        assert_eq!(client.read().unwrap(), profile);
        assert!(client.can_tune());
    }

    /// An engine with a stand-in device, which plays a steady signal of one half.
    fn playing_engine() -> AudioEngine {
        let engine = AudioEngine::with_device_at(48_000);
        let steady = Arc::new(Clip {
            samples: vec![0.5; 4800],
            sample_rate: 48_000,
            channels: 1,
        });
        engine.play_looping(steady, VoicePosition::Fixed, 1.0);
        engine
    }

    /// Makes the stand-in device ask for one buffer.
    fn mix(engine: &AudioEngine) {
        let mut out = vec![0.0; 960];
        let mixer = engine.offline.as_ref().expect("a stand-in device");
        mixer.lock().unwrap().fill_buffer(&mut out, 2, 48_000);
    }

    /// Waits until `done` is true, and checks from time to time.
    /// Waits for as long as a slow machine may need.
    fn until(what: &str, mut done: impl FnMut() -> bool) {
        let deadline = Instant::now() + Duration::from_secs(20);
        while !done() {
            assert!(Instant::now() < deadline, "never: {what}");
            thread::sleep(Duration::from_millis(5));
        }
    }

    #[test]
    fn an_engine_serves_its_profile_to_whoever_connects() {
        let engine = playing_engine();
        let bank = Bank {
            sounds: vec![BankSound::new(
                "beep",
                crate::encode_wav(&Clip {
                    samples: vec![0.0; 4800],
                    sample_rate: 48_000,
                    channels: 1,
                }),
            )],
            buses: vec![BankBus::new("world")],
            events: vec![BankEvent {
                bus: "world".into(),
                looping: true,
                ..BankEvent::new("beeping", ["beep"])
            }],
            ..Bank::default()
        };
        engine.load_bank(&bank).unwrap();
        let world = engine.find_bus("world").unwrap();
        let filter = engine
            .add_effect(world, crate::Filter::low_pass(900.0))
            .unwrap();
        let beeping = engine.find_event("beeping").unwrap();
        engine.post_event(beeping, VoicePosition::Fixed);
        let tension = engine.create_parameter(0.75);
        engine.name_parameter(tension, "tension").unwrap();

        // The engine serves at the address that was asked for, on the port that was given.
        let address = engine.serve_profile("127.0.0.1:0").unwrap();
        assert!(address.ip().is_loopback() && address.port() != 0);
        // When no client looks, the engine measures nothing.
        mix(&engine);
        assert!(!engine.profile().profiling);

        // A client looks: the engine measures, and says what it measures.
        let mut client = ProfileClient::connect(address).unwrap();
        let mut seen = client.read().unwrap();
        until("a profile of buffers filled", || {
            mix(&engine);
            seen = client.read().unwrap();
            seen.buffers > 0 && seen.voices == 2
        });
        assert!(seen.profiling && engine.profile().profiling);
        assert_eq!(seen.sample_rate, Some(48_000));
        assert_eq!((seen.buffer_frames, seen.heard, seen.streams), (480, 2, 0));
        // The buses and the events of the engine, with the names that its banks gave.
        assert_eq!(seen.buses.len(), 2);
        assert_eq!(
            (seen.buses[0].id, &seen.buses[0].name),
            (BusId::MASTER, &None)
        );
        assert_eq!(seen.buses[0].peak, (0.5, 0.5));
        assert_eq!(seen.buses[1].id, world);
        assert_eq!(seen.buses[1].name.as_deref(), Some("world"));
        assert_eq!(seen.buses[1].output, Some(BusId::MASTER));
        // The effects of the engine, and the cost of each effect.
        assert_eq!(seen.buses[1].effects.len(), 1);
        assert_eq!(seen.buses[1].effects[0].id, filter);
        assert_eq!(seen.buses[1].effects[0].kind.to_string(), "filter");
        assert!(seen.buses[1].effects[0].enabled);
        assert_eq!((seen.buses[1].voices, seen.buses[1].heard), (1, 1));
        assert_eq!(seen.events.len(), 1);
        assert_eq!(seen.events[0].id, beeping);
        assert_eq!(seen.events[0].name.as_deref(), Some("beeping"));
        assert_eq!(seen.events[0].instances, 1);
        // And the parameters of the game, named by a bank or by the program.
        assert_eq!(seen.parameters.len(), 1);
        assert_eq!(seen.parameters[0].id, tension);
        assert_eq!(seen.parameters[0].name.as_deref(), Some("tension"));
        assert_eq!(seen.parameters[0].value, 0.75);
        // The profiles come one after another, for as long as the client looks.
        let later = client.read().unwrap();
        assert!(later.profiling);

        // When no client looks any more, the engine measures nothing any more.
        drop(client);
        until("the engine noticing that nobody looks", || {
            !engine.profile().profiling
        });
        // Unless the program wants the measures for itself, with or without a client.
        engine.set_profiling(true);
        let client = ProfileClient::connect(address).unwrap();
        drop(client);
        thread::sleep(4 * INTERVAL);
        assert!(engine.profile().profiling);
    }

    #[test]
    fn what_an_effect_is_set_to_goes_on_one_line_and_comes_back_as_it_was() {
        let effects: [(EffectId, Effect); 5] = [
            (EffectId::from_raw(1), crate::Filter::low_pass(900.0).into()),
            (
                EffectId::from_raw(2),
                crate::Delay {
                    time: 0.125,
                    feedback: 0.5,
                    dry: 1.0,
                    wet: 0.25,
                }
                .into(),
            ),
            (
                EffectId::from_raw(u64::MAX),
                crate::Reverb::default().into(),
            ),
            (EffectId::from_raw(4), crate::Compressor::default().into()),
            (EffectId::from_raw(5), crate::Limiter::default().into()),
        ];
        // A profile with those effects on a bus, after an effect that has no settings.
        // The effect that has no settings is code of the game.
        let mut profile = profile();
        profile.buses.truncate(1);
        profile.buses[0].effects = vec![EffectProfile {
            id: EffectId::from_raw(6),
            kind: EffectKind::Custom,
            enabled: true,
            load: 0.0,
        }];
        let with_settings = effects.iter().map(|&(id, effect)| EffectProfile {
            id,
            kind: EffectKind::of(Some(&effect)),
            enabled: true,
            load: 0.0,
        });
        profile.buses[0].effects.extend(with_settings);
        let settings = |id| {
            effects
                .iter()
                .find(|(known, _)| *known == id)
                .map(|found| found.1)
        };
        let lines = encode_settings(&profile, settings);
        assert_eq!(
            lines,
            "tuning effect 1 3 0 900 1 0.70710677 2 0\n\
             tuning effect 2 4 3 0.125 4 0.5 5 1 6 0.25\n\
             tuning effect 18446744073709551615 4 7 1.5 8 0.5 9 1 10 0.3\n\
             tuning effect 4 6 11 -18 12 4 13 6 14 0.01 15 0.15 16 0\n\
             tuning effect 5 2 17 -1 18 0.1\n"
        );
        for (line, (id, effect)) in lines.lines().zip(effects) {
            let (read, set_to) = decode_settings(line.strip_prefix(SET_TO).unwrap()).unwrap();
            assert_eq!(read, id);
            let wanted: Vec<(Setting, f32)> = Setting::of(&effect)
                .iter()
                .map(|&setting| (setting, setting.read(&effect).unwrap()))
                .collect();
            assert_eq!(set_to, wanted, "{line}");
        }
        // Each setting has its own number, and keeps this number for ever.
        let numbers: Vec<usize> = SETTINGS.iter().map(|&setting| number_of(setting)).collect();
        assert_eq!(numbers, (0..19).collect::<Vec<_>>());

        for wrong in [
            "",
            "1",
            "x 0",
            "1 1",
            "1 1 0",
            "1 1 0 x",
            "1 1 19 0.5",
            "1 1 -1 0.5",
            "1 2 0 900",
            "1 0 0 900",
            "1 1 0 900 1 0.5",
            "1 20 0 900",
            "1 18446744073709551615",
            "1 18446744073709551615 0 900",
            "1 1 0 900 ",
            "-1 1 0 900",
        ] {
            let read = decode_settings(wrong);
            assert_eq!(
                read.unwrap_err().kind(),
                io::ErrorKind::InvalidData,
                "{wrong:?}"
            );
        }
        // A message with no settings at all is still a valid message about an effect.
        assert_eq!(
            decode_settings("7 0").unwrap(),
            (EffectId::from_raw(7), Vec::new())
        );
    }

    #[test]
    fn a_client_keeps_what_the_effects_of_the_last_profile_are_set_to() {
        let profile = profile();
        let mut sent = format!("{GREETING}\n{TUNING}\n").into_bytes();
        sent.extend(b"tuning effect 1000 1 0 900\ntuning effect 2000 2 3 0.125 4 0.5\n");
        sent.extend(encode(&profile).into_bytes());
        sent.extend(b"tuning effect 1000 1 0 450\ntuning something else\n");
        sent.extend(encode(&profile).into_bytes());
        sent.extend(encode(&profile).into_bytes());
        sent.extend(b"tuning effect 1000 1 19 450\n");
        sent.extend(encode(&profile).into_bytes());
        let mut client = connected_to(&sent).unwrap();
        let (filter, delay) = (EffectId::from_raw(1000), EffectId::from_raw(2000));
        assert!(client.effect_settings(filter).is_empty());

        client.read().unwrap();
        assert!(client.can_tune());
        assert_eq!(
            client.effect_settings(filter),
            [(Setting::FilterFrequency, 900.0)]
        );
        assert_eq!(
            client.effect_settings(delay),
            [(Setting::DelayTime, 0.125), (Setting::DelayFeedback, 0.5)]
        );
        assert!(client.effect_settings(EffectId::from_raw(3)).is_empty());
        // The settings are those of the last profile, and of that profile only.
        client.read().unwrap();
        assert_eq!(
            client.effect_settings(filter),
            [(Setting::FilterFrequency, 450.0)]
        );
        assert!(client.effect_settings(delay).is_empty());
        client.read().unwrap();
        assert!(client.effect_settings(filter).is_empty());
        // A message about an effect that makes no sense is not a profile.
        assert_eq!(
            client.read().unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );

        // More effects than an engine has room for is not a profile either.
        let mut sent = format!("{GREETING}\n").into_bytes();
        for effect in 0..=MAX_BUSES * MAX_BUS_EFFECTS {
            sent.extend(format!("tuning effect {effect} 0\n").into_bytes());
        }
        sent.extend(encode(&profile).into_bytes());
        let mut client = connected_to(&sent).unwrap();
        assert_eq!(
            client.read().unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );
    }

    /// A playing engine that has a parameter and a bus under the master.
    /// This bus has an effect.
    fn engine_to_tune() -> (AudioEngine, BusId, EffectId, ParameterId) {
        let engine = playing_engine();
        // This bus is not the first bus that has its place.
        // A bus is told from another bus by more than the place where the bus is kept.
        let before = engine.create_bus(BusId::MASTER).unwrap();
        engine.remove_bus(before).unwrap();
        let world = engine.create_bus(BusId::MASTER).unwrap();
        assert_eq!((world.slot(), world.generation()), (before.slot(), 1));
        let filter = engine
            .add_effect(world, crate::Filter::low_pass(900.0))
            .unwrap();
        let tension = engine.create_parameter(0.75);
        (engine, world, filter, tension)
    }

    /// Returns four values as `profile` has them: the gain of the master, the gain of the bus under the master, whether the effect of that bus is on, and the value of the parameter.
    fn tuned(profile: &Profile) -> (f32, f32, bool, f32) {
        (
            profile.buses[0].gain,
            profile.buses[1].gain,
            profile.buses[1].effects[0].enabled,
            profile.parameters[0].value,
        )
    }

    /// Reads profiles from `client`, while the engine mixes, until one profile shows the values of `wanted`.
    fn until_tuned(
        engine: &AudioEngine,
        client: &mut ProfileClient,
        wanted: (f32, f32, bool, f32),
    ) {
        let mut seen = None;
        until(&format!("{wanted:?}"), || {
            mix(engine);
            seen = Some(tuned(&client.read().unwrap()));
            seen == Some(wanted)
        });
    }

    #[test]
    fn what_a_client_asks_is_taken_word_for_word_or_not_at_all() {
        let bus = BusId::from_parts(3, 7);
        let effect = EffectId::from_raw(12);
        let parameter = ParameterId::from_raw(u64::MAX);
        for (line, is) in [
            ("tune 1", Asked::ToTune),
            ("bus 3 7 gain 0.25", Asked::BusGain(bus, 0.25)),
            ("bus 3 7 gain 0", Asked::BusGain(bus, 0.0)),
            ("bus 0 0 gain 1e0", Asked::BusGain(BusId::MASTER, 1.0)),
            ("bus 3 7 pause on", Asked::BusPaused(bus, true)),
            ("bus 0 0 pause off", Asked::BusPaused(BusId::MASTER, false)),
            // The gain is not higher than the highest gain that can be set from outside, and not lower than silence.
            ("bus 3 7 gain 4", Asked::BusGain(bus, 4.0)),
            ("bus 3 7 gain 4.5", Asked::BusGain(bus, MAX_TUNED_GAIN)),
            ("bus 3 7 gain 1e30", Asked::BusGain(bus, MAX_TUNED_GAIN)),
            ("bus 3 7 gain -0.5", Asked::BusGain(bus, 0.0)),
            ("effect 12 on", Asked::EffectEnabled(effect, true)),
            ("effect 12 off", Asked::EffectEnabled(effect, false)),
            // A setting is named by the number that it has in the file of a bank.
            // The value goes no further than the range of the setting.
            (
                "effect 12 set 0 900",
                Asked::EffectSetting(effect, Setting::FilterFrequency, 900.0),
            ),
            (
                "effect 12 set 0 1e9",
                Asked::EffectSetting(effect, Setting::FilterFrequency, 22_000.0),
            ),
            (
                "effect 12 set 4 -1",
                Asked::EffectSetting(effect, Setting::DelayFeedback, 0.0),
            ),
            (
                "effect 12 set 18 0.25",
                Asked::EffectSetting(effect, Setting::LimiterRelease, 0.25),
            ),
            (
                "effect 12 set 11 -100",
                Asked::EffectSetting(effect, Setting::CompressorThresholdDb, -80.0),
            ),
            (
                "parameter 18446744073709551615 value -3.5",
                Asked::Parameter(parameter, -3.5),
            ),
            (
                "parameter 18446744073709551615 value 1e30",
                Asked::Parameter(parameter, 1e30),
            ),
        ] {
            assert_eq!(asked(line), Some(is), "{line}");
        }
        assert_eq!(MAX_TUNED_GAIN, 4.0);
        for nothing in [
            "",
            " ",
            "tune",
            "tune 2",
            "tune 1 ",
            " tune 1",
            "tuning 1",
            "profile 1 48000 480 1 0 0 0 0 0 0 0 0 0",
            "bus",
            "bus 3 7",
            "bus 3 7 gain",
            "bus 3 7 gain loud",
            "bus 3 7 gain NaN",
            "bus 3 7 gain inf",
            "bus 3 7 gain -inf",
            "bus 3 7 gain 0.5 ",
            "bus 3 7 gain 0.5 0.5",
            "bus 3 7 loud 0.5",
            "bus 3 7 pause",
            "bus 3 7 pause 1",
            "bus 3 7 pause On",
            "bus 3 7 pause on ",
            "bus 3 7 pause on now",
            "bus 64 0 pause on",
            "bus - - pause on",
            "bus 3 gain 0.5",
            "bus - - gain 0.5",
            "bus 64 0 gain 0.5",
            "bus -1 0 gain 0.5",
            "bus 3 -7 gain 0.5",
            "bus  3 7 gain 0.5",
            "Bus 3 7 gain 0.5",
            "effect 12",
            "effect 12 1",
            "effect 12 On",
            "effect 12 on now",
            "effect 12 set",
            "effect 12 set 0",
            "effect 12 set 19 0.5",
            "effect 12 set -1 0.5",
            "effect 12 set frequency 900",
            "effect 12 set 0 NaN",
            "effect 12 set 0 inf",
            "effect 12 set 0 900 ",
            "effect 12 set 0 900 1",
            "effect 12 put 0 900",
            "effect twelve on",
            "effect -12 on",
            "parameter 1",
            "parameter 1 value",
            "parameter 1 value NaN",
            "parameter 1 value inf",
            "parameter 1 value 0.5 more",
            "parameter 1 0.5",
            "parameter 1 put 0.5",
            "bus 3 7 put 0.5",
            "parameter x value 0.5",
            "event 1 play",
            "stop",
            "bus 3 7 gain 0.5\r",
        ] {
            assert_eq!(asked(nothing), None, "{nothing:?}");
        }
    }

    #[test]
    fn an_engine_that_takes_tuning_is_changed_by_a_client_that_asks_to() {
        let (engine, world, filter, tension) = engine_to_tune();
        let address = engine.serve_tuning("127.0.0.1:0").unwrap();
        assert!(address.ip().is_loopback() && address.port() != 0);
        let mut client = ProfileClient::connect(address).unwrap();
        assert!(!client.can_tune());
        mix(&engine);
        assert_eq!(tuned(&client.read().unwrap()), (1.0, 1.0, true, 0.75));
        assert!(!client.can_tune());

        // When the client asks, the engine says that it can be tuned, and the client then tunes the engine.
        let mut tuner = client.tuner().unwrap();
        tuner.set_bus_gain(world, 0.25).unwrap();
        tuner.set_bus_gain(BusId::MASTER, 100.0).unwrap();
        tuner.set_effect_enabled(filter, false).unwrap();
        tuner.set_parameter(tension, -3.5).unwrap();
        until_tuned(&engine, &mut client, (MAX_TUNED_GAIN, 0.25, false, -3.5));
        assert!(client.can_tune());
        assert_eq!(engine.parameter(tension), Some(-3.5));

        // The engine sends the settings of its effects to a client that tunes, and the client sets them from there.
        // The client sets one setting, and the other settings stay as they are.
        // No setting goes further than its range.
        let q = std::f32::consts::FRAC_1_SQRT_2;
        let set_to = |frequency: f32, q: f32| {
            [
                (Setting::FilterFrequency, frequency),
                (Setting::FilterQ, q),
                (Setting::FilterGainDb, 0.0),
            ]
        };
        assert_eq!(client.effect_settings(filter), set_to(900.0, q));
        tuner
            .set_effect_setting(filter, Setting::FilterFrequency, 450.0)
            .unwrap();
        tuner
            .set_effect_setting(filter, Setting::FilterQ, 1e9)
            .unwrap();
        // This is not a setting of a filter, so the request does nothing.
        tuner
            .set_effect_setting(filter, Setting::DelayTime, 1.0)
            .unwrap();
        until("the filter to be set", || {
            mix(&engine);
            client.read().unwrap();
            client.effect_settings(filter) == set_to(450.0, 40.0)
        });
        // The game also sets the effect, and the engine keeps the value that was set last.
        engine
            .set_effect(filter, crate::Filter::low_pass(2000.0))
            .unwrap();
        until("the filter as the game set it", || {
            mix(&engine);
            client.read().unwrap();
            client.effect_settings(filter) == set_to(2000.0, q)
        });

        // The game and the client set the same things, and the engine keeps the value that was set last.
        engine.set_bus_gain(BusId::MASTER, 1.0);
        engine.set_parameter(tension, 0.5);
        until_tuned(&engine, &mut client, (1.0, 0.25, false, 0.5));
        // From another thread than the thread that reads, if this is needed.
        thread::spawn(move || {
            tuner.set_effect_enabled(filter, true).unwrap();
            tuner.set_bus_gain(world, 0.0).unwrap();
            // Something that is gone cannot be set, and this is not a reason to stop.
            tuner.set_bus_gain(BusId::from_parts(9, 9), 0.5).unwrap();
            tuner
                .set_effect_enabled(EffectId::from_raw(u64::MAX), false)
                .unwrap();
            tuner
                .set_parameter(ParameterId::from_raw(u64::MAX), 1.0)
                .unwrap();
            tuner.set_parameter(tension, 2.0).unwrap();
        })
        .join()
        .unwrap();
        until_tuned(&engine, &mut client, (1.0, 0.0, true, 2.0));

        // A client that only looks is served as before, sees what the other client did, and receives nothing about tuning.
        let mut looking = ProfileClient::connect(address).unwrap();
        until_tuned(&engine, &mut looking, (1.0, 0.0, true, 2.0));
        assert!(!looking.can_tune());
        assert!(looking.effect_settings(filter).is_empty());
    }

    #[test]
    fn an_engine_that_only_serves_its_profile_takes_nothing_from_outside() {
        let (engine, world, filter, tension) = engine_to_tune();
        let address = engine.serve_profile("127.0.0.1:0").unwrap();
        let mut client = ProfileClient::connect(address).unwrap();
        let mut tuner = client.tuner().unwrap();
        tuner.set_bus_gain(world, 0.25).unwrap();
        tuner.set_effect_enabled(filter, false).unwrap();
        tuner.set_parameter(tension, -3.5).unwrap();
        // More than one second of profiles: the engine read nothing of the requests.
        for _ in 0..5 {
            mix(&engine);
            assert_eq!(tuned(&client.read().unwrap()), (1.0, 1.0, true, 0.75));
        }
        assert!(!client.can_tune());

        // When the engine is then asked to take tuning, the engine takes tuning.
        // The engine takes tuning from that moment, and from the clients that connect from that moment.
        let address = engine.serve_tuning(address).unwrap();
        let mut client = ProfileClient::connect(address).unwrap();
        let mut tuner = client.tuner().unwrap();
        tuner.set_bus_gain(world, 0.5).unwrap();
        until_tuned(&engine, &mut client, (1.0, 0.5, true, 0.75));
        // And the engine no longer takes tuning when it goes back to serving its profile only.
        let address = engine.serve_profile(address).unwrap();
        let mut client = ProfileClient::connect(address).unwrap();
        let mut tuner = client.tuner().unwrap();
        tuner.set_bus_gain(world, 0.125).unwrap();
        for _ in 0..3 {
            mix(&engine);
            assert_eq!(tuned(&client.read().unwrap()), (1.0, 0.5, true, 0.75));
        }
        assert!(!client.can_tune());
    }

    #[test]
    fn tuning_is_taken_only_from_one_that_asked_to_and_only_what_makes_sense() {
        let (engine, world, _, _) = engine_to_tune();
        let address = engine.serve_tuning("127.0.0.1:0").unwrap();
        let mut looking = ProfileClient::connect(address).unwrap();
        // A client that has not asked to tune: the engine does not listen to this client.
        let mut stranger = TcpStream::connect(address).unwrap();
        let world_gain =
            |gain: f32| format!("bus {} {} gain {gain}\n", world.slot(), world.generation());
        stranger.write_all(world_gain(0.25).as_bytes()).unwrap();
        for _ in 0..3 {
            mix(&engine);
            assert_eq!(tuned(&looking.read().unwrap()).1, 1.0);
        }

        // After the client has asked, the engine listens to the client, for the lines that make sense.
        // The client sends these lines in pieces, among lines that make no sense, and the engine reads one line at a time.
        stranger
            .write_all(b"tune 1\nbus what\n\xff\xfe\n\n")
            .unwrap();
        let line = world_gain(0.5);
        let (start, end) = line.split_at(7);
        stranger.write_all(start.as_bytes()).unwrap();
        thread::sleep(Duration::from_millis(100));
        stranger.write_all(end.as_bytes()).unwrap();
        stranger.write_all(b"play everything\n").unwrap();
        until_tuned(&engine, &mut looking, (1.0, 0.5, true, 0.75));
        // The engine told the client that it may tune, between two profiles.
        let mut reader = BufReader::new(stranger.try_clone().unwrap());
        assert_eq!(read_line(&mut reader).unwrap(), GREETING);
        let mut told = false;
        for _ in 0..200 {
            let line = read_line(&mut reader).unwrap();
            if line == TUNING {
                told = true;
                break;
            }
        }
        assert!(told);

        // A line longer than any line can be: the server drops this client, and serves the other clients as before.
        stranger.write_all(&[b'9'; 2 * MAX_ASKED]).unwrap();
        until("the stranger to be let go of", || {
            mix(&engine);
            read_line(&mut reader).is_err()
        });
        stranger.write_all(world_gain(0.125).as_bytes()).ok();
        for _ in 0..3 {
            mix(&engine);
            assert_eq!(tuned(&looking.read().unwrap()).1, 0.5);
        }
        // A line as long as a line can be is still a line, even when its end takes a long time to arrive.
        let mut patient = ProfileClient::connect(address).unwrap();
        let mut tuner = patient.tuner().unwrap();
        thread::sleep(Duration::from_millis(100));
        tuner.ask("9".repeat(MAX_ASKED)).unwrap();
        thread::sleep(Duration::from_millis(100));
        tuner.ask("\n".to_owned()).unwrap();
        tuner.set_bus_gain(world, 0.75).unwrap();
        until_tuned(&engine, &mut patient, (1.0, 0.75, true, 0.75));
        assert!(patient.can_tune());
    }

    #[test]
    fn an_engine_serves_so_many_clients_and_turns_the_others_away() {
        let engine = playing_engine();
        let address = engine.serve_profile("127.0.0.1:0").unwrap();
        let mut clients: Vec<ProfileClient> = (0..MAX_CLIENTS)
            .map(|_| ProfileClient::connect(address).unwrap())
            .collect();
        // Each client receives every profile.
        for _ in 0..2 {
            mix(&engine);
            let seen: Vec<Profile> = clients.iter_mut().map(|c| c.read().unwrap()).collect();
            assert!(seen.iter().all(|profile| profile.voices == seen[0].voices));
        }
        // One more client is one too many: the server answers this client and then closes the connection.
        let refused = ProfileClient::connect(address).map(|_| ()).unwrap_err();
        assert_eq!(refused.kind(), io::ErrorKind::UnexpectedEof);
        // Until one of the clients leaves.
        clients.pop();
        until("there being room for one more", || {
            ProfileClient::connect(address).is_ok_and(|mut client| client.read().is_ok())
        });
        assert!(clients[0].read().is_ok());
    }

    #[test]
    fn an_engine_stops_serving_when_told_to_or_when_it_goes() {
        let engine = playing_engine();
        let gone = |client: &mut ProfileClient| {
            // The client can still read what the server had already sent.
            // After that, there is nothing more to read.
            let ended = (0..100).find_map(|_| client.read().err());
            ended.expect("it ends").kind()
        };

        // The engine is told to stop serving.
        let first = engine.serve_profile("127.0.0.1:0").unwrap();
        let mut client = ProfileClient::connect(first).unwrap();
        client.read().unwrap();
        engine.stop_serving_profile();
        assert_eq!(gone(&mut client), io::ErrorKind::UnexpectedEof);
        assert!(ProfileClient::connect(first).is_err());
        assert!(!engine.profile().profiling, "nobody looks any more");
        engine.stop_serving_profile();

        // The engine is told to serve at another address: it serves there, and no longer here.
        let second = engine.serve_profile("127.0.0.1:0").unwrap();
        let mut client = ProfileClient::connect(second).unwrap();
        let third = engine.serve_profile("127.0.0.1:0").unwrap();
        assert_eq!(gone(&mut client), io::ErrorKind::UnexpectedEof);
        assert!(ProfileClient::connect(second).is_err());
        let mut client = ProfileClient::connect(third).unwrap();
        client.read().unwrap();

        // An address that is already taken gives an error, and leaves the engine serving nowhere.
        // The reason is that the old server was stopped first to make room.
        let taken = TcpListener::bind("127.0.0.1:0").unwrap();
        assert!(engine.serve_profile(taken.local_addr().unwrap()).is_err());
        assert_eq!(gone(&mut client), io::ErrorKind::UnexpectedEof);
        assert!(ProfileClient::connect(third).is_err());

        // And when the engine is gone, the profile that it served is gone too.
        let last = engine.serve_profile("127.0.0.1:0").unwrap();
        let mut client = ProfileClient::connect(last).unwrap();
        drop(engine);
        assert_eq!(gone(&mut client), io::ErrorKind::UnexpectedEof);
        assert!(ProfileClient::connect(last).is_err());
    }

    #[test]
    fn an_engine_with_nobody_to_play_to_serves_what_little_it_knows() {
        let engine = AudioEngine::without_output();
        let address = engine.serve_profile("127.0.0.1:0").unwrap();
        let mut client = ProfileClient::connect(address).unwrap();
        let seen = client.read().unwrap();
        assert!(seen.profiling);
        assert_eq!((seen.sample_rate, seen.buffers, seen.voices), (None, 0, 0));
        assert_eq!(seen.buses.len(), 1);
    }
}
