// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
// If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! An audio middleware for games, written from the beginning in this crate.
//! File parsing, decoding, resampling, mixing, stereo panning and distance attenuation are all written here.
//! The rule is: "build it, don't bind it".
//! `cpal` is the one exception, and `cpal` is the only dependency of this crate.
//! Only `output.rs` uses `cpal`.
//! `cpal` is a low-level system input and output layer that talks to the audio device of the operating system.
//! `cpal` does no decoding and no mixing.
//! Positions and directions are two small types of this crate ([`Position`], [`Direction`]).
//! So a program that uses this crate does not depend on any maths library.
//!
//! ```no_run
//! use std::sync::Arc;
//! use arioso::{AudioEngine, Listener, Position, VoicePosition};
//!
//! let engine = AudioEngine::new();
//! let clip = Arc::new(arioso::parse_wav(&std::fs::read("thud.wav")?)?);
//!
//! // Once per frame: tell the engine where the listener is.
//! engine.set_listener(Listener::default());
//! // Play a sound ten units in front of the listener, at full gain.
//! let at = VoicePosition::Spatial(Position::new(10.0, 0.0, 0.0));
//! engine.play_one_shot(clip, at, 1.0);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! This crate implements the Ogg *container*: page framing, packet reassembly and CRC-32 (see [`ogg::packets`]).
//! This crate also implements the Vorbis *codec*, which turns these packets into PCM: Huffman-coded VQ codebooks, floor curves, residues and inverse MDCT (see [`vorbis`]).
//! [`parse_ogg_vorbis`] does both steps for the common case: the program has the raw bytes of an `.ogg` file, and the program wants a [`Clip`].
//! [`open_ogg_vorbis`] does both steps for a file that is too long to keep decoded in memory.
//! The program plays such a file with [`AudioEngine::play_stream`], and a background thread decodes the file while the file plays.
//! A WAV file ([`parse_wav`]) works in the same way.
//! [`synth`] also works in the same way.
//! [`synth`] makes a few placeholder sounds with code, for a program that has no audio files yet.
//!
//! A sound can have any sample rate.
//! If the sample rate of a sound is not the sample rate of the output device, the engine converts the sound before the mixer gets the sound.
//! The engine converts a clip one time only, the first time the clip is played (`prepared.rs`).
//! The engine converts a stream on the thread that decodes the stream (`stream.rs`).
//! So the audio thread never does this work.
//!
//! A sound can have a position in the world.
//! The position decides how loud the sound is, and from which direction the listener hears the sound (`spatial.rs`; see [`VoicePosition`], [`Listener`] and [`Attenuation`]).
//! A sound can be hidden from the listener, or an object can be between the sound and the listener.
//! The sound is then quieter and duller ([`AudioEngine::set_voice_occlusion`], [`AudioEngine::set_voice_obstruction`]).
//! A sound can have a velocity.
//! Because of the velocity, the listener hears the sound higher or lower: this is the Doppler effect ([`AudioEngine::set_speed_of_sound`]).
//!
//! The engine mixes sounds through buses (`bus.rs`; see [`AudioEngine::create_bus`]).
//! A bus is a sub-mix, such as "music" or "effects", and each bus has its own gain.
//! A bus plays into another bus, and the last bus is [`BusId::MASTER`].
//! A bus can be put on pause, and everything that plays into the bus then waits and continues later from the same place ([`AudioEngine::set_bus_paused`]).
//! A bus can have effects, and an effect processes everything that is mixed into the bus.
//! An effect can be a [`Filter`], a [`Delay`], a [`Reverb`], a [`Compressor`], a [`Limiter`], or code that the caller writes (`effect/`; see [`AudioEngine::add_effect`]).
//!
//! A game can start any number of sounds, up to [`MAX_VOICES`] at the same time.
//! The number of sounds that are *heard* at the same time has a limit.
//! There is a limit for all sounds together and a limit for each bus ([`AudioEngine::set_bus_voice_limit`]), and a limit for each clip ([`AudioEngine::set_clip_voice_limit`]).
//! When there are more sounds than a limit allows, the listener hears the most important sounds (`voices.rs`).
//! The engine chooses these sounds by [`Priority`] first, and then by how loud each sound is at the position of the listener.
//! The other sounds continue to play in silence, at almost no cost, until there is room for them.
//!
//! A game does not need to say which sound to play.
//! The game only says what happened.
//! An [`Event`] says what sound this makes, with its variations (`event.rs`; see [`AudioEngine::post_event`]).
//! An [`Event`] can also be music, and the sound of the music is then decoded while it plays ([`StreamSound`]).
//! The engine tells the game which sounds have ended, and why ([`AudioEngine::ended_voices`]), and how far each sound has come ([`AudioEngine::voice_progress`]).
//! A game also does not need to say how loud or how muffled the sounds must be.
//! The game only gives the current value of a few numbers, for example a speed or a depth.
//! Curves turn these numbers into gains and effect settings (`parameter.rs`; see [`AudioEngine::bind`]).
//!
//! The engine can say what all of this costs, and what the listener hears of it (`profile.rs`; see [`AudioEngine::profile`]).
//! The engine gives the time that the audio thread takes, the voices, and the level of each bus.
//! The engine gives this information to the program itself, or to the `arioso-profile` tool, which looks at the engine from outside the program (`remote.rs`; see [`AudioEngine::serve_profile`]).
//! A [`ProfileHistory`] holds what the engine did some time ago, and a file can keep this history (`history.rs`).
//! A tool outside the program can also tune the engine, but only when the program asks for this ([`AudioEngine::serve_tuning`], [`Tuner`]).
//! The tool then changes a gain, an effect or a parameter while the game plays.
//!
//! The output device can appear and disappear at any time.
//! Without an output device, the engine continues to work, but nobody hears the engine.
//! The engine then uses the next output device that appears.
//! Nothing described here needs a device to be present (`output.rs`; see [`AudioEngine::new`], [`AudioEngine::has_output_device`]).
//!
//! All of these things can come from one file, a sound [`Bank`] (`bank.rs`; see [`AudioEngine::load_bank`]).
//! These things are the recordings, the buses and their effects, the events, the parameters, and what the parameters control.
//! In a bank, each of these things has a name.
//! A person writes a bank by hand as a text (`description.rs`).
//! A tool can change one value of this text at a time, and the tool leaves the rest of the text as the person wrote it (`edit.rs`; see [`Description`]).
//!
//! The audio thread is the callback of the device, and the audio thread only mixes.
//! The audio thread takes no lock, and the audio thread does not allocate or free memory (`mixer.rs`).
//! What the audio thread needs from the other threads, and what the audio thread gives back to them, goes through queues (`spsc.rs`).
//! Neither side ever waits on these queues.

#[cfg(test)]
mod alloc_count;
mod bank;
mod bus;
mod clip;
mod cue;
mod description;
mod downmix;
mod edit;
mod effect;
mod emitter;
mod ended;
mod error;
mod event;
mod history;
mod memory;
mod mixer;
pub mod ogg;
mod output;
mod parameter;
mod prepared;
mod profile;
mod progress;
mod reader;
mod remote;
mod resample;
mod ron;
mod space;
mod spatial;
mod spsc;
mod stream;
pub mod synth;
mod voices;
pub mod vorbis;
mod warning;
mod wav;

use std::io;
use std::net::{SocketAddr, ToSocketAddrs};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

pub use bank::{
    Bank, BankBinding, BankBus, BankError, BankEvent, BankId, BankParameter, BankSound, BankTarget,
    NameError,
};
pub use bus::{BusError, BusId, MAX_BUS_SENDS, MAX_BUSES};
pub use clip::Clip;
pub use cue::LoopRegion;
pub use description::DescriptionError;
pub use edit::{Description, Step};
pub use effect::{
    Compressor, Delay, Effect, EffectError, EffectId, EffectKind, Filter, FilterKind, Limiter,
    MAX_BUS_EFFECTS, Processor, Reverb,
};
pub use emitter::EmitterId;
pub use ended::{EndReason, EndedVoice, MAX_ENDED_VOICES};
pub use error::AudioError;
pub use event::{Event, EventId, EventSound, StreamSound};
pub use history::{
    BusSummary, EffectSummary, EventSummary, ParameterSummary, ProfileHistory, ProfileRecorder,
    ProfileSummary, Spread,
};
use mixer::{AudioCommand, Cue, Mixer, MixerControl, Playing};
pub use mixer::{MAX_PITCH, MAX_VOICES, MIN_PITCH, Playback, VoiceId, VoicePosition, VoiceSend};
pub use ogg::packets as parse_ogg_packets;
pub use parameter::{BindingId, Curve, ParameterError, ParameterId, Setting, Target};
use prepared::PreparedClips;
pub use profile::{BusProfile, EffectProfile, EventProfile, ParameterProfile, Profile};
pub use progress::VoiceProgress;
pub use remote::{DEFAULT_PROFILE_ADDRESS, MAX_TUNED_GAIN, ProfileClient, Tuner};
pub use space::{Direction, Position, Velocity};
pub use spatial::{
    Attenuation, DEFAULT_MAX_DISTANCE, DEFAULT_SPEED_OF_SOUND, Listener, Muffling, OPEN_CUTOFF,
    Rolloff, doppler,
};
pub use stream::FrameSource;
use stream::Route;
pub use voices::{DEFAULT_VOICE_LIMIT, Priority};
pub use vorbis::Decoder as VorbisDecoder;
pub use vorbis::decode as decode_vorbis;
pub use warning::set_warning_handler;
pub use wav::encode as encode_wav;
pub use wav::parse as parse_wav;

/// Splits the raw bytes of an `.ogg` file into packets (demuxing) and decodes the packets as Vorbis, in one step.
/// This is the common case, when the program does not need to handle the container and the codec separately.
pub fn parse_ogg_vorbis(data: &[u8]) -> Result<Clip, AudioError> {
    let stream = ogg::demux(data)?;
    vorbis::decode(&stream.packets, stream.final_granule_position)
}

/// Splits the raw bytes of an `.ogg` file into packets (demuxing) and prepares the packets so that they can be decoded a small part at a time.
/// This is for [`AudioEngine::play_stream`].
/// This function decodes only the headers of the stream.
/// The decoder keeps the compressed packets, which are about one tenth of the size of the audio that they hold.
pub fn open_ogg_vorbis(data: &[u8]) -> Result<VorbisDecoder, AudioError> {
    let stream = ogg::demux(data)?;
    VorbisDecoder::new(stream.packets, stream.final_granule_position)
}

/// The sample rates that an engine can have when the program plays the engine itself (see [`AudioEngine::offline`]).
pub const MIN_OFFLINE_SAMPLE_RATE: u32 = 8_000;
pub const MAX_OFFLINE_SAMPLE_RATE: u32 = 384_000;

/// The public handle of the engine.
/// The handle sends playback commands to a mixer that the real-time audio callback owns (see `output.rs`).
/// The callback never waits for the caller, and the caller never waits for the callback (see `mixer.rs`).
/// The creation of an engine never fails and never panics.
/// If no audio device is available, the engine runs in the same way, but nobody hears the engine.
/// So callers do not need to pass an `Option` to every place that calls the engine, only because a device can be missing.
/// The sounds that play continue to play, and the listener hears them again when there is a device again.
pub struct AudioEngine {
    /// The access to the mixer.
    /// The lock is only between the callers of this engine.
    /// The audio thread never takes this lock.
    control: Arc<Mutex<MixerControl>>,
    /// The thing that plays the mixer.
    /// When there is a device, this is the stream of the device.
    /// When there is no device, this is the part that mixes without being heard.
    output: Option<output::AudioOutput>,
    /// The mixer itself, when the program plays the engine in place of a device (see [`AudioEngine::offline`]).
    offline: Option<Mutex<Mixer>>,
    /// The sample rate at which the engine mixes.
    /// This is the sample rate of the output device that the engine started with, or the sample rate of the thing that replaces a device.
    /// The value is `None` for an engine that mixes nothing (see [`AudioEngine::without_output`]).
    device_sample_rate: Option<u32>,
    /// The clips that the engine has played until now and that were not at that sample rate, converted to that sample rate.
    prepared: PreparedClips,
    /// The sound banks that are loaded, and the names that these banks gave to things (see `bank.rs`).
    banks: Arc<Mutex<bank::Registry>>,
    /// The thread that serves the profile of the engine to anyone who looks at the engine from outside the program (see `remote.rs`).
    /// This thread exists only if the program asked for it.
    server: Mutex<Option<remote::Server>>,
}

impl AudioEngine {
    /// Opens the default audio output device, if there is one.
    /// The engine is ready to use in both cases.
    /// If there is no device, the engine sends a warning (see [`set_warning_handler`]).
    /// The program can also ask the engine with [`AudioEngine::has_output_device`].
    ///
    /// With no device, the engine works as it does with a device, at the speed of the clock, but nobody hears the engine.
    /// Sounds start, loop and end, and the engine counts the voices.
    /// The engine looks for a device again after two seconds, then less and less often, down to two times per minute.
    /// When a device appears, the listener hears each playing sound from the point that the sound has reached.
    /// The same thing happens when the device is lost while the program runs, or when the device stops asking for sound.
    /// The engine continues without being heard, and the engine uses the next device that appears.
    ///
    /// A device that is present is open immediately.
    /// The system can hold a device back: a sound server can keep a stream waiting until there is something to play the stream to.
    /// The engine waits for such a device for five seconds and not longer.
    /// After five seconds, the engine continues without the device and says so in a warning.
    /// The engine uses the device later, when the device does open.
    ///
    /// The engine mixes at the sample rate of the device that the engine starts with, or at 48 000 Hz if there is no device.
    /// The engine keeps this sample rate for as long as the engine exists (see [`AudioEngine::device_sample_rate`]).
    /// The engine asks a later device to play at this sample rate.
    /// If a later device cannot play at this sample rate, the engine converts what it mixes to the sample rate of that device.
    /// This conversion costs a little quality at the highest frequencies of the spectrum.
    pub fn new() -> Self {
        Self::played_by(output::start)
    }

    /// Makes an engine, and `start` finds an output for the mixer of this engine.
    /// [`AudioEngine::new`] does this with the default device of the system.
    /// A test does this with something that takes the place of a device.
    pub(crate) fn played_by(start: impl FnOnce(Mixer) -> Option<output::AudioOutput>) -> Self {
        let (mixer, mut control) = Mixer::new();
        let output = start(mixer);
        match output.as_ref().map(output::AudioOutput::found) {
            Some(output::Found::Device) => {}
            Some(output::Found::None) => warning::warn(format_args!(
                "no audio output device available; going on unheard until there is one"
            )),
            Some(output::Found::Late) => warning::warn(format_args!(
                "the audio output device did not open within {} seconds; going on unheard \
                 until it does",
                output::OPEN_WITHIN.as_secs()
            )),
            None => {
                warning::warn(format_args!(
                    "no thread to play audio with; sounds will be silently no-op'd"
                ));
                control.detach();
            }
        }
        Self {
            control: Arc::new(Mutex::new(control)),
            device_sample_rate: output.as_ref().map(output::AudioOutput::sample_rate),
            output,
            offline: None,
            prepared: PreparedClips::default(),
            banks: Arc::default(),
            server: Mutex::new(None),
        }
    }

    /// Makes an engine that has no output at all, and that does not look for an output.
    /// Every call works, but the engine mixes nothing, and no voice is ever active.
    /// This engine is for a tool that only needs to know that a sound bank loads (see [`AudioEngine::load_bank`]).
    /// This engine is also for a program that runs where nobody can hear it, and where nothing needs to be known about what would be heard.
    pub fn without_output() -> Self {
        let (_, mut control) = Mixer::new();
        control.detach();
        Self {
            control: Arc::new(Mutex::new(control)),
            output: None,
            offline: None,
            device_sample_rate: None,
            prepared: PreparedClips::default(),
            banks: Arc::default(),
            server: Mutex::new(None),
        }
    }

    /// Makes an engine that no device plays.
    /// The program plays the engine: the program asks the engine for sound with [`AudioEngine::render`], as a device at `sample_rate` would do.
    /// The sample rate can be from [`MIN_OFFLINE_SAMPLE_RATE`] to [`MAX_OFFLINE_SAMPLE_RATE`].
    /// If `sample_rate` is outside these two limits, the engine uses the nearest of the two limits.
    /// Everything else works as it does with a device.
    ///
    /// This engine is useful to write the sound of a game to a file, faster than the game would play the sound.
    /// This engine is also useful for a tool that measures sound that nobody listens to.
    /// This engine is also useful for a test that needs to know what sound came out.
    ///
    /// ```
    /// use arioso::{AudioEngine, VoicePosition, synth};
    /// use std::sync::Arc;
    ///
    /// let engine = AudioEngine::offline(48_000);
    /// let hum = Arc::new(synth::engine_hum(48_000));
    /// engine.play_looping(hum, VoicePosition::Fixed, 1.0);
    ///
    /// // One tenth of a second of this sound: one left sample, then one right sample, and so on.
    /// let mut sound = vec![0.0; 4800 * 2];
    /// engine.render(&mut sound);
    /// assert!(sound.iter().any(|&sample| sample.abs() > 0.01));
    /// assert_eq!(engine.active_voice_count(), 1);
    /// ```
    pub fn offline(sample_rate: u32) -> Self {
        let (mixer, control) = Mixer::new();
        Self {
            control: Arc::new(Mutex::new(control)),
            offline: Some(Mutex::new(mixer)),
            device_sample_rate: Some(
                sample_rate.clamp(MIN_OFFLINE_SAMPLE_RATE, MAX_OFFLINE_SAMPLE_RATE),
            ),
            ..Self::without_output()
        }
    }

    /// Mixes the next part of the sound into `out`, on an engine made by [`AudioEngine::offline`].
    /// The sound is stereo: one left sample, then one right sample, and so on.
    /// The engine mixes as many frames as `out` holds pairs of samples.
    /// Everything that the program asked of the engine since the last call takes effect at the start of this call, as it does at the start of the buffer of a device.
    /// The profile counts the time that this call takes as the time to mix a buffer (see [`AudioEngine::profile`]).
    ///
    /// On any other engine, a device plays the engine or nothing plays the engine, so this call fills `out` with silence.
    pub fn render(&self, out: &mut [f32]) {
        match (&self.offline, self.device_sample_rate) {
            (Some(mixer), Some(sample_rate)) => mixer
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .fill_buffer(out, 2, sample_rate),
            _ => out.fill(0.0),
        }
    }

    /// Makes an engine that behaves as if a device at `sample_rate` played the engine, but there is no device.
    /// Commands reach the mixer.
    /// A test takes the place of the callback of the device: the test calls [`Mixer::fill_buffer`] itself.
    #[cfg(test)]
    fn with_device_at(sample_rate: u32) -> Self {
        Self::offline(sample_rate)
    }

    /// Returns whether something plays the output of this engine at this moment.
    /// This can be an audio device, or the program itself (see [`AudioEngine::offline`]).
    /// An engine made by [`AudioEngine::new`] answers for the current state of its device.
    /// The answer is no while there is no device, and yes again when there is a device.
    pub fn has_output_device(&self) -> bool {
        match &self.output {
            Some(output) => output.is_playing(),
            None => self.offline.is_some(),
        }
    }

    /// The sample rate at which the engine mixes.
    /// This is the sample rate of the output device that the engine started with, or 48 000 Hz if the engine started with no device.
    /// Or this is the sample rate that the engine was made for (see [`AudioEngine::offline`]).
    /// The value is `None` for an engine that mixes nothing (see [`AudioEngine::without_output`]).
    ///
    /// A sound at this sample rate costs the least to play.
    /// The engine first converts a sound at another sample rate to this sample rate (see [`AudioEngine::prepare_clip`]).
    /// Sometimes the program can choose the sample rate freely, for example for a [`synth`] sound.
    /// If the program then chooses this sample rate, there is no conversion at all.
    pub fn device_sample_rate(&self) -> Option<u32> {
        self.device_sample_rate
    }

    /// Converts `clip` to the sample rate of the device now, and not the first time the clip is played.
    /// `looping` says whether the clip will be played as a loop or not.
    /// The engine converts the two cases differently: the engine converts a loop across the point where the end of the loop joins its start.
    ///
    /// When the program plays a clip for the first time, the engine does this conversion by itself, on the calling thread.
    /// The conversion takes some tens of milliseconds for each second of clip, and several times more in an unoptimized build.
    /// If the program calls this function while it loads, the conversion does not happen in the frame that first plays the sound.
    /// The engine does the conversion only one time for each clip.
    /// A loop that repeats only a part of the clip (see [`LoopRegion`]) has a conversion of its own, and this function does not do it.
    /// The engine recognises the clip by its `Arc`, so keep that `Arc` and clone it to play the clip.
    /// This function does nothing for a clip that is already at that sample rate, or on an engine that mixes nothing.
    pub fn prepare_clip(&self, clip: &Arc<Clip>, looping: bool) {
        if let Some(sample_rate) = self.device_sample_rate {
            let region = looping.then(|| (0, clip.frame_count()));
            self.prepared.get(clip, region, sample_rate);
        }
    }

    /// Returns the number of voices (one-shot, looping and streams) that play or that will play very soon.
    /// These are the voices that are started and not yet finished, whether they are heard or not (see [`AudioEngine::audible_voice_count`]).
    /// This function is public so that a debug menu can show this number on the screen (HUD).
    /// A screenshot can confirm what the game shows, but a screenshot cannot confirm the audio output.
    pub fn active_voice_count(&self) -> usize {
        self.control().active_voice_count()
    }

    /// Returns the number of voices that the engine mixed the last time the device asked for sound.
    /// These are the voices that are heard.
    /// The other voices that play cannot be heard at the position of the listener, or a limit left them out (see [`AudioEngine::set_bus_voice_limit`]).
    /// For a short moment, this number can be a little higher than the limit, while the voices that have just lost their place fade out.
    pub fn audible_voice_count(&self) -> usize {
        self.control().audible_voice_count()
    }

    /// Returns whether the voice `id` still plays, or will play very soon.
    /// The answer is `false` when a one-shot or a non-looping stream has played to its end, or after [`AudioEngine::stop`] has taken effect.
    /// With this function, a caller learns that one piece of music has ended and that it is time to start the next piece.
    /// To learn this without asking for each voice, see [`AudioEngine::ended_voices`].
    pub fn is_voice_active(&self, id: VoiceId) -> bool {
        self.control().has_voice(id)
    }

    /// Returns how far the voice `id` has come through its sound, and how long the sound is, in seconds (see [`VoiceProgress`]).
    /// Returns `None` for a voice that has ended, or that never played.
    ///
    /// ```
    /// use arioso::{AudioEngine, Clip, VoicePosition};
    /// use std::sync::Arc;
    ///
    /// let engine = AudioEngine::offline(48_000);
    /// let clip = Clip { samples: vec![0.0; 48_000], sample_rate: 48_000, channels: 1 };
    /// let voice = engine.play_one_shot(Arc::new(clip), VoicePosition::Fixed, 1.0);
    /// // A quarter of a second, in stereo.
    /// engine.render(&mut vec![0.0; 2 * 12_000]);
    /// let progress = engine.voice_progress(voice).unwrap();
    /// assert_eq!((progress.position, progress.length), (0.25, Some(1.0)));
    /// ```
    ///
    /// The position is the place that the engine had mixed at the end of its last buffer.
    /// So it goes forward in steps of one buffer, a few milliseconds each, and it is a little ahead of what the listener hears, by the time that the device takes to play what it was given.
    /// A program that draws the position more often than this can add the time that passed since the position last changed.
    pub fn voice_progress(&self, id: VoiceId) -> Option<VoiceProgress> {
        self.control().voice_progress(id)
    }

    /// Returns the voices that have ended since the last call, oldest first.
    /// Each voice comes with its event, its emitter, and the reason why it ended (see [`EndedVoice`]).
    /// A game calls this function when it wants, most often one time per frame, for example to say the next line of a dialogue after the line that has just ended:
    ///
    /// ```no_run
    /// # use arioso::{AudioEngine, EndReason, Event, VoicePosition};
    /// # let engine = AudioEngine::new();
    /// # let (question, answer) = (engine.create_event(Event::default()), engine.create_event(Event::default()));
    /// engine.post_event(question, VoicePosition::Fixed);
    /// // Then, at each frame:
    /// for ended in engine.ended_voices() {
    ///     if ended.event == Some(question) && ended.why != EndReason::Stopped {
    ///         engine.post_event(answer, VoicePosition::Fixed);
    ///     }
    /// }
    /// ```
    ///
    /// Every voice that the engine gives out comes here one time, also a voice that never played (see [`EndReason::NotPlayed`]).
    /// So a game that waits for the end of a sound does not wait for ever, even on a machine that has no sound at all.
    /// A sound that loops comes here only when it is stopped, and not each time it starts again.
    ///
    /// The engine learns that a voice has ended at the end of the buffer in which it ended, a few milliseconds later at most.
    /// The voices that ended in the same buffer come in no particular order.
    /// [`AudioEngine::is_voice_active`] is already `false` for each voice that comes here.
    ///
    /// Each voice is given one time only, so one part of the program must call this function, and tell the other parts.
    /// A program that does not need this can leave it: the engine keeps the last [`MAX_ENDED_VOICES`] voices that ended, and forgets the others.
    pub fn ended_voices(&self) -> Vec<EndedVoice> {
        self.control().take_ended()
    }

    /// The access to the mixer.
    /// If a caller panics while the caller holds this access, the access stays usable.
    /// This is safe because nothing inside is ever left half-done.
    fn control(&self) -> MutexGuard<'_, MixerControl> {
        self.control.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Gives a command to the mixer.
    /// On an engine that mixes nothing, the command is dropped (see [`AudioEngine::without_output`]).
    /// The mixer takes commands from its queue only while the mixer mixes.
    /// So on an engine that mixes nothing, the commands would collect in the queue for the whole session.
    /// The listener update alone adds one command for each rendered frame.
    fn send(&self, command: AudioCommand) {
        self.control().queue(command);
    }

    /// Adds a bus that plays into `output`, with a gain of 1.
    /// A bus is a sub-mix: the program plays voices into the bus (see [`AudioEngine::play_one_shot_on`] and the similar functions), and the program makes all these voices louder or quieter together.
    ///
    /// ```no_run
    /// # use arioso::{AudioEngine, BusId};
    /// let engine = AudioEngine::new();
    /// let music = engine.create_bus(BusId::MASTER)?;
    /// engine.set_bus_gain(music, 0.5);
    /// # Ok::<(), arioso::BusError>(())
    /// ```
    ///
    /// A bus can play into another bus, and there can be [`MAX_BUSES`] buses in total.
    /// Without an output device, the engine still makes the bus, and the bus plays nothing.
    /// The program can give a name to a bus (see [`AudioEngine::name_bus`]).
    pub fn create_bus(&self, output: BusId) -> Result<BusId, BusError> {
        self.control().create_bus(output)
    }

    /// Removes a bus.
    /// From then on, the voices and the buses that played into the removed bus play into the output of the removed bus.
    /// This change happens immediately, without a fade.
    /// So bring the gain of the bus to 0 first if sound goes through the bus.
    /// The sends of the bus, the sends to the bus and the effects of the bus end with the bus.
    /// If the bus had a name, another bus can now take that name.
    pub fn remove_bus(&self, bus: BusId) -> Result<(), BusError> {
        // Release the control before asking for the names.
        // The control and the names are held together only in the other order: the names first, then the control.
        self.control().remove_bus(bus)?;
        self.banks().forget_bus(bus);
        Ok(())
    }

    /// Changes the gain of a bus, over a few milliseconds and not immediately.
    /// The gain scales everything that plays into the bus, directly or through other buses.
    /// If a game parameter is bound to this gain, the parameter also changes the result (see [`AudioEngine::bind`]).
    /// On [`BusId::MASTER`], this gain is the master volume.
    /// As for a voice, a gain that is not a finite number mutes the bus.
    /// The engine ignores a bus that no longer exists.
    pub fn set_bus_gain(&self, bus: BusId, gain: f32) {
        self.control().set_bus_gain(bus, gain);
    }

    /// Puts a bus on pause, or lets the bus go on.
    /// A game uses this when the game itself is on pause: the sounds of the world stop, and the sounds of the menu, which play into another bus, continue.
    ///
    /// ```no_run
    /// # use arioso::{AudioEngine, BusId};
    /// let engine = AudioEngine::new();
    /// let world = engine.create_bus(BusId::MASTER)?;
    /// let menu = engine.create_bus(BusId::MASTER)?;
    /// // The player opens the menu: the sounds of the world stop, and the sounds of the menu continue.
    /// engine.set_bus_paused(world, true);
    /// // The player closes the menu: each sound of the world continues from the place where it stopped.
    /// engine.set_bus_paused(world, false);
    /// # Ok::<(), arioso::BusError>(())
    /// ```
    ///
    /// On pause, time stops for the bus.
    /// The voices that play into the bus do not move forward: a sound stays at the frame that it has reached, a fade stays at its level, and a stream is not decoded any further.
    /// The effects of the bus keep what they hold, for example the tail of a reverb.
    /// The buses that play into the bus stop in the same way, with their voices and their effects.
    /// When the bus goes on, all of this continues from the same place, and no part of any sound is lost.
    /// On [`BusId::MASTER`], the pause stops everything.
    ///
    /// The bus does not stop at once, and it does not come back at once: both take a few milliseconds, so that the listener hears no click.
    /// What the bus sends to other buses stops with the bus.
    /// What other buses and other voices send to the bus during the pause is lost.
    ///
    /// A voice that is started on a bus on pause starts when the bus goes on.
    /// A voice on such a bus is still active ([`AudioEngine::is_voice_active`]) and still counts for [`MAX_VOICES`].
    /// But nobody hears the voice, so the voice does not count for the limits on the voices that are heard ([`AudioEngine::set_bus_voice_limit`]).
    /// When the program stops such a voice, or fades it out, the voice ends at once, because there is nothing to fade.
    /// The engine keeps the values that the program sets during the pause (a gain, a position, a parameter), and the sounds move to these values when the bus goes on.
    ///
    /// A pause on a bus that is already on pause changes nothing, and the pauses are not counted: one call lets the bus go on.
    /// The engine ignores a bus that no longer exists.
    pub fn set_bus_paused(&self, bus: BusId, paused: bool) {
        self.control().set_bus_paused(bus, paused);
    }

    /// Returns whether the program put `bus` on pause, and did not let the bus go on since (see [`AudioEngine::set_bus_paused`]).
    /// The answer is about this bus only.
    /// A bus that plays into a bus on pause is stopped too, but the answer for it is `false` if the program did not put it on pause itself.
    /// The answer is `false` for a bus that no longer exists.
    pub fn is_bus_paused(&self, bus: BusId) -> bool {
        self.control().is_bus_paused(bus)
    }

    /// Limits the number of voices that play into `bus` and that are heard at the same time.
    /// This counts the voices that play into `bus` directly, and the voices that play through the buses that play into `bus`.
    /// `None` means no limit.
    /// On [`BusId::MASTER`], this is the limit for all voices, and it is [`DEFAULT_VOICE_LIMIT`] until the program sets it.
    ///
    /// ```no_run
    /// # use arioso::{AudioEngine, BusId};
    /// let engine = AudioEngine::new();
    /// // The engine never mixes more than 32 voices, whatever the game starts.
    /// engine.set_bus_voice_limit(BusId::MASTER, Some(32));
    /// // Of these voices, never more than four are footsteps.
    /// let footsteps = engine.create_bus(BusId::MASTER)?;
    /// engine.set_bus_voice_limit(footsteps, Some(4));
    /// # Ok::<(), arioso::BusError>(())
    /// ```
    ///
    /// When there are more voices than the limit, the listener hears the most important voices.
    /// The engine chooses first by [`Priority`].
    /// Among voices with the same priority, the engine chooses by how loud each voice is at the position of the listener.
    /// This loudness uses the gain of the voice and the distance of the voice, and it does not use the gains of the buses that the voice goes through.
    /// When everything else is equal, the engine chooses the voices that started last.
    /// The engine does not drop a voice that is heard for a voice that is only a little louder.
    /// The engine drops a voice that is heard only for a voice that is one and a half times as loud, or for a voice that has just started and is at least as loud.
    /// The engine does not stop the other voices.
    /// The other voices continue to play in silence, which costs almost nothing.
    /// The listener hears them again as soon as there is room, from the point that they have reached, with a short fade.
    /// So when the listener walks away from a loop and then comes back, the loop is still there.
    /// A one-shot that nobody could hear ends without being heard.
    ///
    /// A voice that cannot be heard in any case, because its gain is 0 or because it is too far from the listener, is treated in the same way and takes no room.
    /// The engine ignores a bus that no longer exists.
    pub fn set_bus_voice_limit(&self, bus: BusId, limit: Option<usize>) {
        self.control().set_bus_voice_limit(bus, limit);
    }

    /// Limits the number of voices that play `clip` and that are heard at the same time, on any bus.
    /// `None` means no limit.
    /// This limit is for a sound that the game starts again and again, such as gunfire, footsteps or impacts.
    /// Twelve of these sounds at the same time are only louder, not better.
    ///
    /// ```no_run
    /// # use std::sync::Arc;
    /// # use arioso::{AudioEngine, VoicePosition};
    /// # let engine = AudioEngine::new();
    /// let shot = Arc::new(arioso::synth::impact_thud(48_000));
    /// engine.set_clip_voice_limit(&shot, Some(3));
    /// // Three shots are heard, however fast the game fires: the last three shots.
    /// engine.play_one_shot(shot.clone(), VoicePosition::Fixed, 1.0);
    /// ```
    ///
    /// The engine decides which voices are heard in the same way as for the limit of a bus (see [`AudioEngine::set_bus_voice_limit`]).
    /// The other voices also continue to play without being heard.
    /// So a new voice that is as loud as the voices that are heard takes the place of the oldest voice, and the oldest voice fades out.
    /// A new voice that is quieter, because it is further away, does not take a place.
    ///
    /// The engine recognises the clip by its `Arc`, as for [`AudioEngine::prepare_clip`]: keep the `Arc` and clone it to play the clip.
    /// The engine counts all the voices of the clip together, whether they loop or not.
    /// Give a clip its limit before playing it, because the engine counts only the voices that start after the clip gets a limit for the first time.
    /// A stream has no limit of this kind.
    /// The program can give a stream its own bus, and give that bus a limit.
    pub fn set_clip_voice_limit(&self, clip: &Arc<Clip>, limit: Option<usize>) {
        self.control().set_clip_voice_limit(clip, limit);
    }

    /// Makes `bus` play into `output`, and no longer into its old output.
    /// The engine refuses this change if the change would make a bus play into itself.
    pub fn set_bus_output(&self, bus: BusId, output: BusId) -> Result<(), BusError> {
        self.control().set_bus_output(bus, output)
    }

    /// Sends the sound that comes out of `from`, after the effects and the gain of `from`, to `to` at `gain`.
    /// The sound still goes to the output of `from` too.
    /// If this send already exists, this call changes the gain of the send.
    /// A bus can have up to [`MAX_BUS_SENDS`] sends.
    /// The engine refuses the send if the send would make a bus play into itself.
    pub fn set_bus_send(&self, from: BusId, to: BusId, gain: f32) -> Result<(), BusError> {
        self.control().set_bus_send(from, to, gain)
    }

    /// Ends the send from `from` to `to`, if this send exists.
    pub fn remove_bus_send(&self, from: BusId, to: BusId) -> Result<(), BusError> {
        self.control().remove_bus_send(from, to)
    }

    /// Adds an effect to `bus`, after the effects that `bus` already has.
    /// From then on, everything that is mixed into the bus goes through the effect, before the gain of the bus and before the sends of the bus.
    /// This function accepts the settings of any built-in effect.
    ///
    /// ```no_run
    /// # use arioso::{AudioEngine, BusId, Filter, Limiter, Reverb};
    /// let engine = AudioEngine::new();
    /// // On the master: no sound leaves the engine above the ceiling.
    /// engine.add_effect(BusId::MASTER, Limiter::default())?;
    ///
    /// // One room for every sound of the world.
    /// // This bus holds only the reverberation, and the other buses send to it.
    /// let world = engine.create_bus(BusId::MASTER)?;
    /// let room = engine.create_bus(BusId::MASTER)?;
    /// engine.add_effect(room, Reverb { dry: 0.0, wet: 1.0, ..Reverb::default() })?;
    /// engine.set_bus_send(world, room, 0.4)?;
    ///
    /// // When the camera goes under water, the sound of the world is muffled.
    /// let muffle = engine.add_effect(world, Filter::low_pass(20_000.0))?;
    /// engine.set_effect(muffle, Filter::low_pass(500.0))?;
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// A bus can have up to [`MAX_BUS_EFFECTS`] effects.
    /// This function allocates all the memory that the effect works with, on the calling thread.
    /// On the master, be careful: the effects come before the master volume.
    /// A limiter on the master keeps under its ceiling the sound that it gives to the master volume.
    /// But a master volume above 1 can still push the sound past full scale.
    ///
    /// Without an output device, the engine still makes the effect, and the effect does nothing.
    pub fn add_effect(
        &self,
        bus: BusId,
        effect: impl Into<Effect>,
    ) -> Result<EffectId, EffectError> {
        // On an engine that mixes nothing, no effect is built.
        // So any sample rate is good here.
        let sample_rate = self.device_sample_rate.unwrap_or(48_000);
        self.control().add_effect(bus, effect.into(), sample_rate)
    }

    /// Adds an effect that the caller wrote to `bus`, after the effects that `bus` already has (see [`Processor`]).
    /// The effect is dropped on the thread of the first call into the engine that comes after the removal of the effect, and never on the audio thread.
    /// On an engine that mixes nothing, the effect is dropped here, immediately.
    pub fn add_custom_effect(
        &self,
        bus: BusId,
        processor: Box<dyn Processor>,
    ) -> Result<EffectId, EffectError> {
        self.control().add_custom_effect(bus, processor)
    }

    /// Gives new settings to a built-in effect.
    /// The effect moves to the new settings over one fiftieth of a second, and does not jump to them.
    /// So a game can set the settings every frame, as it sets a position.
    /// The new settings must be of the same kind as the settings that the effect was added with.
    /// A filter can become any other filter, but a filter cannot become a reverb.
    pub fn set_effect(&self, id: EffectId, effect: impl Into<Effect>) -> Result<(), EffectError> {
        self.control().set_effect(id, effect.into())
    }

    /// Switches an effect off, or on again.
    /// There is a short fade between the sound that enters the effect and the sound that leaves the effect.
    /// When the effect is off, the engine does not run the effect at all.
    /// The effect also forgets what it remembered of the sound, such as echoes or a reverberation.
    /// If the program gives settings to the effect while the effect is off, the effect uses these settings when it is switched on again.
    pub fn set_effect_enabled(&self, id: EffectId, enabled: bool) -> Result<(), EffectError> {
        self.control().set_effect_enabled(id, enabled)
    }

    /// Removes an effect from its bus, immediately and without a fade.
    /// So switch the effect off first if sound goes through the effect.
    pub fn remove_effect(&self, id: EffectId) -> Result<(), EffectError> {
        self.control().remove_effect(id)
    }

    /// Plays `clip` in the way that `playback` says.
    /// `playback` says on which bus, at which position, how loud, looping or not, and how important the sound is.
    /// [`AudioEngine::play_one_shot`], [`AudioEngine::play_looping`] and their `_on` variants are short forms of this function, with [`Priority::NORMAL`].
    ///
    /// ```no_run
    /// # use std::sync::Arc;
    /// # use arioso::{AudioEngine, Playback, Priority};
    /// # let engine = AudioEngine::new();
    /// # let alarm = Arc::new(arioso::synth::ui_click(48_000));
    /// let urgent = Playback { priority: Priority::HIGH, ..Playback::default() };
    /// engine.play_clip_with(alarm, urgent);
    /// ```
    ///
    /// If a clip is not at the sample rate of the device, the engine converts the clip the first time the clip is played.
    /// The conversion happens here, before this function returns.
    /// See [`AudioEngine::prepare_clip`] to do the conversion earlier.
    ///
    /// No more than [`MAX_VOICES`] voices play at the same time, of any kind, heard or not.
    /// A sound that starts above this number takes the place of the voice with the lowest priority, if that priority is lower than the priority of the new sound.
    /// If not, the new sound is not played, and its voice is reported as finished (see [`AudioEngine::is_voice_active`]).
    pub fn play_clip_with(&self, clip: Arc<Clip>, playback: Playback) -> VoiceId {
        let id = VoiceId::new();
        let Some(sample_rate) = self.device_sample_rate else {
            // There is nothing to play the clip to, so do not convert the clip without need.
            self.control().never_plays(id, None, None);
            return id;
        };
        // The mixer gets a clip at the sample rate of the device, so that the audio thread only copies the clip (see `prepared.rs`).
        let region = playback.looping.then(|| {
            LoopRegion::within(playback.loop_region, clip.sample_rate, clip.frame_count())
        });
        let (prepared, region) = self.prepared.get(&clip, region, sample_rate);
        let start = usable_start(playback.start);
        let mut control = self.control();
        // The clip that the caller holds is the clip that has a limit.
        // This is true whichever copy of the clip is played.
        let sound = control.sound_of(&clip);
        let command = AudioCommand::Play {
            id,
            clip: prepared,
            position: playback.position,
            looping: playback.looping,
            gain: playback.gain,
            bus: playback.bus,
            priority: playback.priority,
            sound,
            pitch: playback.pitch,
            fade_in: playback.fade_in,
            attenuation: playback.attenuation,
            occlusion: playback.occlusion,
            obstruction: playback.obstruction,
            send: playback.send,
        };
        control.queue_cued(command, Cue { start, region });
        id
    }

    fn play(
        &self,
        bus: BusId,
        clip: Arc<Clip>,
        position: VoicePosition,
        looping: bool,
        gain: f32,
    ) -> VoiceId {
        let playback = Playback {
            bus,
            position,
            gain,
            looping,
            ..Playback::default()
        };
        self.play_clip_with(clip, playback)
    }

    /// Plays `clip` one time, spatialized at `position`, and then forgets the voice.
    /// The mixer drops the voice by itself when the voice finishes.
    /// Use this function for impacts, for UI clicks, and for similar sounds that the game starts and then does not follow.
    /// For UI clicks, pass [`VoicePosition::Fixed`]: the sound is centered, and distance does not make the sound quieter.
    ///
    /// A clip that is not at the sample rate of the device is converted to that sample rate the first time the clip is played.
    /// The conversion happens here, before this function returns.
    /// See [`AudioEngine::prepare_clip`] to do the conversion earlier.
    ///
    /// To set more than that (a priority), see [`AudioEngine::play_clip_with`].
    pub fn play_one_shot(&self, clip: Arc<Clip>, position: VoicePosition, gain: f32) -> VoiceId {
        self.play(BusId::MASTER, clip, position, false, gain)
    }

    /// Does the same as [`AudioEngine::play_one_shot`], but plays into `bus` and not into the master.
    /// If `bus` is gone, the sound plays into the master.
    pub fn play_one_shot_on(
        &self,
        bus: BusId,
        clip: Arc<Clip>,
        position: VoicePosition,
        gain: f32,
    ) -> VoiceId {
        self.play(bus, clip, position, false, gain)
    }

    /// Starts `clip` as a loop, spatialized at `position`, and returns a handle.
    /// The caller must keep the handle, and later pass the handle to [`AudioEngine::update_voice_position`] or to [`AudioEngine::stop`].
    /// Use this function for sources that last, like the thrust of a rocket engine or the roar of a reentry.
    /// These sources must keep playing, and keep moving, from one frame to the next, and the game must not start them again at each frame.
    ///
    /// The clip is converted to the sample rate of the device the first time the clip is played, like a clip that is played one time, but the clip is converted as a loop.
    /// The conversion goes across the seam of the loop, and gives the loop a whole number of frames (see [`AudioEngine::prepare_clip`]).
    pub fn play_looping(&self, clip: Arc<Clip>, position: VoicePosition, gain: f32) -> VoiceId {
        self.play(BusId::MASTER, clip, position, true, gain)
    }

    /// Does the same as [`AudioEngine::play_looping`], but plays into `bus` and not into the master.
    /// If `bus` is gone, the sound plays into the master.
    pub fn play_looping_on(
        &self,
        bus: BusId,
        clip: Arc<Clip>,
        position: VoicePosition,
        gain: f32,
    ) -> VoiceId {
        self.play(bus, clip, position, true, gain)
    }

    /// Plays audio that `source` produces while the audio plays.
    /// Use this function for anything that is too long to decode completely into a [`Clip`] first, which means music.
    /// A background thread keeps about one second of audio decoded ahead (see `stream.rs`).
    /// So playback starts at once, and the memory use stays the same whatever the length.
    /// That thread also converts the audio to the sample rate of the device, if the source has another sample rate.
    /// So there is nothing to prepare, whatever the source.
    /// With `looping`, the source is rewound each time the source ends, and the voice plays until [`AudioEngine::stop`] stops the voice.
    /// Without `looping`, the voice ends when the source ends (see [`AudioEngine::is_voice_active`]).
    ///
    /// The returned handle works like the handle of any other voice.
    /// If the decoding thread cannot be started, the voice never makes a sound, and the engine logs this.
    /// The rest of this engine behaves in the same way.
    pub fn play_stream(
        &self,
        source: impl FrameSource,
        position: VoicePosition,
        looping: bool,
        gain: f32,
    ) -> VoiceId {
        self.play_stream_on(BusId::MASTER, source, position, looping, gain)
    }

    /// Does the same as [`AudioEngine::play_stream`], but plays into `bus` and not into the master.
    /// If `bus` is gone, the sound plays into the master.
    pub fn play_stream_on(
        &self,
        bus: BusId,
        source: impl FrameSource,
        position: VoicePosition,
        looping: bool,
        gain: f32,
    ) -> VoiceId {
        let playback = Playback {
            bus,
            position,
            gain,
            looping,
            ..Playback::default()
        };
        self.play_stream_with(source, playback)
    }

    /// Does the same as [`AudioEngine::play_stream`], in the way that `playback` says (see [`AudioEngine::play_clip_with`]).
    /// Music needs a high priority.
    /// If music has the same priority as everything else, a quiet passage of the music can lose its place to louder sounds.
    ///
    /// The engine continues to decode a stream that is not heard.
    /// So the stream is at the right place when the stream is heard again.
    pub fn play_stream_with(&self, source: impl FrameSource, playback: Playback) -> VoiceId {
        let id = VoiceId::new();
        let Some(sample_rate) = self.device_sample_rate else {
            // There is nothing to decode the stream for, so do not start the thread.
            self.control().never_plays(id, None, None);
            return id;
        };
        let start = usable_start(playback.start);
        let route = Route {
            start,
            looping: playback.looping.then_some(playback.loop_region),
        };
        match stream::spawn_feeder(source, route, sample_rate) {
            Ok(reader) => {
                let command = AudioCommand::PlayStream {
                    id,
                    reader,
                    position: playback.position,
                    gain: playback.gain,
                    bus: playback.bus,
                    priority: playback.priority,
                    pitch: playback.pitch,
                    sound: None,
                    fade_in: playback.fade_in,
                    attenuation: playback.attenuation,
                    occlusion: playback.occlusion,
                    obstruction: playback.obstruction,
                    send: playback.send,
                };
                self.control().queue_cued(
                    command,
                    Cue {
                        start,
                        region: None,
                    },
                );
            }
            Err(err) => {
                warning::warn(format_args!("cannot start an audio stream thread: {err}"));
                self.control().never_plays(id, None, None);
            }
        }
        id
    }

    /// Makes the voice `id` go on from another place in its sound, `seconds` from the start of the recording.
    ///
    /// ```no_run
    /// # use arioso::{AudioEngine, Event, VoicePosition};
    /// # let engine = AudioEngine::new();
    /// # let theme = engine.create_event(Event::default());
    /// // The player leaves the village, and the music of the village stops.
    /// let music = engine.post_event(theme, VoicePosition::Fixed);
    /// let place = engine.voice_progress(music).map_or(0.0, |progress| progress.position);
    /// engine.stop(music);
    /// // The player comes back: the music goes on from the place where it was.
    /// let music = engine.post_event(theme, VoicePosition::Fixed);
    /// engine.seek(music, place);
    /// ```
    ///
    /// The voice fades out where it is and fades in at the new place, each in a few milliseconds, so there is no click.
    /// A voice that nobody has heard yet goes there directly, so the example above does not play the start of the music.
    /// The place is exact to one frame of the recording.
    ///
    /// A sound that is decoded while it plays must first be decoded there, and the voice is silent until then.
    /// This takes some tens of milliseconds for Ogg Vorbis, wherever the place is.
    ///
    /// In a loop, a place after the end of the part that repeats is a place in a later lap.
    /// In another sound, a place after the end of the sound ends the voice.
    /// A time that is not a finite number is ignored, and so is a voice that has ended.
    pub fn seek(&self, id: VoiceId, seconds: f64) {
        if seconds.is_finite() {
            self.send(AudioCommand::Seek(id, seconds.max(0.0)));
        }
    }

    pub fn stop(&self, id: VoiceId) {
        self.send(AudioCommand::Stop(id));
    }

    /// Fades voice `id` out over `seconds`, and stops the voice at the end of the fade.
    /// [`AudioEngine::stop`] does the same thing in a few milliseconds, and nobody hears these milliseconds.
    /// This function does it in a time that the listener hears.
    /// The voice is active until the fade is finished.
    /// If there is no time to take (`seconds` is 0, less than 0, or not a finite number), the voice is stopped in the same way as `stop` stops a voice.
    ///
    /// If this function is called again for a voice that is fading out, the function sets the time that is left for the fade, starting from the level that the voice has reached.
    /// `stop` still stops the voice at once.
    ///
    /// A fade uses equal power.
    /// When one sound fades out while another sound fades in over the same time (see [`Playback::fade_in`]), what the listener hears stays as loud during the whole time.
    ///
    /// ```no_run
    /// # use arioso::{AudioEngine, Playback};
    /// # let engine = AudioEngine::new();
    /// # let calm = arioso::open_ogg_vorbis(&[]).unwrap();
    /// # let battle = arioso::open_ogg_vorbis(&[]).unwrap();
    /// let music = Playback { looping: true, ..Playback::default() };
    /// let playing = engine.play_stream_with(calm, music);
    /// // Later, one music replaces the other music over four seconds.
    /// engine.fade_out(playing, 4.0);
    /// engine.play_stream_with(battle, Playback { fade_in: 4.0, ..music });
    /// ```
    pub fn fade_out(&self, id: VoiceId, seconds: f32) {
        self.control().fade_out(id, seconds);
    }

    /// Moves voice `id` to `position`, from the place where the voice was.
    /// If the voice had no place, the voice gets one: a [`VoicePosition::Fixed`] voice becomes a spatial voice.
    /// The velocity of the voice, if the voice has one, does not change.
    pub fn update_voice_position(&self, id: VoiceId, position: impl Into<Position>) {
        self.send(AudioCommand::SetVoicePosition(id, position.into()));
    }

    /// Says how much voice `id` is hidden from the listener, from 0 (not hidden at all) to 1 (completely hidden).
    /// A wall, a door, or a corner that the voice is behind can hide the voice.
    /// A value less than 0 counts as 0, a value more than 1 counts as 1, and a value that is not a number counts as 0.
    ///
    /// The engine knows nothing about walls.
    /// The program must find out what is between a sound and the listener, in the same way as the program finds out what is between any two things, and the program must say the result here.
    /// The more a voice is hidden, the quieter the voice is, and the less of the high part of its sound remains, as [`AudioEngine::set_occlusion`] defines.
    /// The voice reaches the new amount over a tenth of a second, and not all at once, because the program finds out the amount from one frame to the next.
    ///
    /// A voice can start hidden (see [`Playback::occlusion`]).
    /// A voice that is posted on an emitter is as hidden as its emitter (see [`AudioEngine::set_emitter_occlusion`]).
    /// A voice that is hidden costs a little more to mix, like a voice that distance makes dull.
    /// A voice that is not hidden costs nothing more.
    pub fn set_voice_occlusion(&self, id: VoiceId, amount: f32) {
        self.send(AudioCommand::SetVoiceOcclusion(id, amount));
    }

    /// Says how fast voice `id` moves, and in which direction, for the Doppler effect (see [`AudioEngine::set_speed_of_sound`]).
    /// The velocity does not move the voice.
    /// The voice stays where [`AudioEngine::update_voice_position`] last put the voice.
    /// A voice that has no place ([`VoicePosition::Fixed`]) has no velocity, and this function does nothing to that voice.
    pub fn set_voice_velocity(&self, id: VoiceId, velocity: impl Into<Velocity>) {
        self.send(AudioCommand::SetVoiceVelocity(id, velocity.into()));
    }

    /// Changes the gain of voice `id`, over a few milliseconds and not at once.
    /// A gain that is not a finite number mutes that voice, as 0 does, until the voice gets a real gain.
    /// This is true for a gain that is given here, and for a gain that was given when the voice was started.
    /// The other voices are not affected.
    ///
    /// For an instance of an event, the parameters that drive the gain of the event multiply this gain (see [`Target::EventGain`]).
    pub fn set_voice_gain(&self, id: VoiceId, gain: f32) {
        self.control().set_voice_gain(id, gain);
    }

    /// Changes the pitch of voice `id`.
    /// The pitch says how many times faster the voice is played than it was recorded, and so how much higher the voice sounds.
    /// A pitch of 2 is one octave up, and a pitch of 0.5 is one octave down.
    /// The pitch goes from [`MIN_PITCH`] to [`MAX_PITCH`].
    /// The voice glides to the new pitch over a fiftieth of a second.
    /// So when the game sets a pitch at every frame, for example for the sound of a motor that follows the rotation speed of the motor, the listener hears one smooth sweep.
    ///
    /// A voice with a changed pitch costs about twice as much to mix as a voice that plays as it was recorded.
    /// A voice with a changed pitch is also not quite as clean at the very top of the spectrum, and the more the pitch is raised, the less clean the voice is.
    ///
    /// For an instance of an event, the parameters that drive the pitch of the event multiply this pitch (see [`Target::EventPitch`]).
    pub fn set_voice_pitch(&self, id: VoiceId, pitch: f32) {
        self.control().set_voice_pitch(id, pitch);
    }

    /// Adds an event.
    /// An event is something that happens in the game, together with how it sounds: which clips, on which bus, how loud, and how important it is.
    /// After that, the game only has to say that the event happened (see [`AudioEngine::post_event`]).
    ///
    /// ```no_run
    /// # use std::sync::Arc;
    /// # use arioso::{AudioEngine, Event, Position, VoicePosition};
    /// # let engine = AudioEngine::new();
    /// # let recordings: Vec<Arc<arioso::Clip>> = Vec::new();
    /// // One time, when the game loads its sounds:
    /// let footstep = engine.create_event(Event {
    ///     gain_variation: 0.3,
    ///     limit: Some(4),
    ///     ..Event::new(recordings)
    /// });
    /// // Each time a foot touches the ground, at the place where the foot touches the ground:
    /// let at = VoicePosition::Spatial(Position::new(3.0, 0.0, 0.0));
    /// engine.post_event(footstep, at);
    /// ```
    pub fn create_event(&self, event: Event) -> EventId {
        self.control().create_event(event)
    }

    /// Says that `event` has happened at `position`.
    /// The engine plays one of the sounds of the event there, in the way that the event says.
    /// Returns the voice, which is a voice like any other voice: the caller can move the voice, make the voice quieter, or stop the voice.
    /// An event that is gone, or an event that has no sounds, makes no sound, and the engine reports the returned voice as finished.
    ///
    /// A clip that is not at the sample rate of the device is converted the first time the clip is played, as when a clip is played directly (see [`AudioEngine::prepare_clip`]).
    /// A sound that is decoded while it plays (see [`StreamSound`]) is opened here, and the engine starts a thread to decode the sound, as [`AudioEngine::play_stream`] does.
    /// Such a sound is for music, and not for something that happens ten times a second.
    /// A sound that cannot be opened makes no sound, and the engine sends a warning.
    pub fn post_event(&self, event: EventId, position: VoicePosition) -> VoiceId {
        let id = VoiceId::new();
        let Some(sample_rate) = self.device_sample_rate else {
            // There is nothing to play the event to.
            self.control().never_plays(id, Some(event), None);
            return id;
        };
        self.start_instance(id, event, position, None, sample_rate);
        id
    }

    /// Does the same as [`AudioEngine::post_event`], but on an emitter.
    /// The listener hears the event from the place of the emitter, and the event follows the emitter when the emitter moves.
    /// The event uses the values that the emitter has of its own for the parameters that drive the event (see [`AudioEngine::create_emitter`]).
    /// An event that is posted on an emitter that is gone makes no sound.
    pub fn post_event_on(&self, emitter: EmitterId, event: EventId) -> VoiceId {
        let id = VoiceId::new();
        // The code releases the access to the mixer here, and takes the access again later to start the instance.
        let place = self.control().emitter_place(emitter);
        let (Some(sample_rate), Some(position)) = (self.device_sample_rate, place) else {
            self.control().never_plays(id, Some(event), Some(emitter));
            return id;
        };
        self.start_instance(id, event, position, Some(emitter), sample_rate);
        id
    }

    fn start_instance(
        &self,
        id: VoiceId,
        event: EventId,
        position: VoicePosition,
        emitter: Option<EmitterId>,
        sample_rate: u32,
    ) {
        let never_plays = || self.control().never_plays(id, Some(event), emitter);
        // The code releases the access to the mixer before `never_plays` takes it.
        let drawn = self.control().draw_event(event);
        let Some(shot) = drawn else {
            return never_plays();
        };
        // The sound is made ready here without blocking the calls of the other threads into the engine.
        // A clip is converted, if the clip needs it.
        // A stream is opened, and the thread that decodes the stream is started.
        let playing = match &shot.plays {
            EventSound::Clip(clip) => {
                let region = shot.looping.then(|| {
                    LoopRegion::within(shot.loop_region, clip.sample_rate, clip.frame_count())
                });
                let (clip, region) = self.prepared.get(clip, region, sample_rate);
                Playing::Clip(clip, region)
            }
            EventSound::Stream(stream) => {
                let source = match stream.open() {
                    Ok(source) => source,
                    Err(error) => {
                        warning::warn(format_args!("cannot open an event's stream: {error:?}"));
                        return never_plays();
                    }
                };
                let route = Route {
                    start: 0.0,
                    looping: shot.looping.then_some(shot.loop_region),
                };
                match stream::spawn_feeder(source, route, sample_rate) {
                    Ok(reader) => Playing::Stream(reader),
                    Err(error) => {
                        warning::warn(format_args!("cannot start an audio stream thread: {error}"));
                        return never_plays();
                    }
                }
            }
        };
        self.control()
            .start_instance(id, event, shot, playing, position, emitter);
    }

    /// Adds an emitter at `position`.
    /// An emitter is a thing in the world of the game that makes sound: a vehicle, a creature, a door.
    ///
    /// ```no_run
    /// # use arioso::{AudioEngine, Curve, Event, Position, Target};
    /// # let engine = AudioEngine::new();
    /// # let engine_sound = engine.create_event(Event::default());
    /// // First, say one time what the revs (the rotation speed) do to the sound of a car engine.
    /// let revs = engine.create_parameter(0.0);
    /// let rising = Curve::linear((0.0, 0.8), (1.0, 2.5));
    /// engine.bind(revs, Target::EventPitch(engine_sound), rising)?;
    ///
    /// // Then, each car has its own value of the revs.
    /// let car = engine.create_emitter(Position::new(30.0, 0.0, 0.0));
    /// engine.post_event_on(car, engine_sound);
    /// // At every frame, give the position of the car and the revs of the car.
    /// engine.set_emitter_position(car, Position::new(31.0, 0.5, 0.0));
    /// engine.set_emitter_parameter(car, revs, 0.6);
    /// # Ok::<(), arioso::ParameterError>(())
    /// ```
    ///
    /// With an emitter, the game does not have to keep track of voices.
    /// An emitter has one position for all the sounds that a thing makes.
    /// An emitter also has its own values for the parameters that drive the gain and the pitch of the events of these sounds.
    /// Until an emitter gets its own value for a parameter, the emitter uses the common value (the value for everyone), which is set with [`AudioEngine::set_parameter`].
    /// What a parameter does to a bus or to an effect is the same for all emitters, so the own value of an emitter changes nothing there.
    pub fn create_emitter(&self, position: impl Into<Position>) -> EmitterId {
        self.control().create_emitter(position.into())
    }

    /// Moves an emitter, and moves every voice that is posted on the emitter with it.
    pub fn set_emitter_position(&self, emitter: EmitterId, position: impl Into<Position>) {
        self.control()
            .set_emitter_position(emitter, position.into());
    }

    /// Says how much an emitter is hidden from the listener, from 0 (not hidden at all) to 1 (completely hidden).
    /// Every voice that is posted on the emitter, now or later, is quieter and duller because of this (see [`AudioEngine::set_voice_occlusion`]).
    /// An emitter is not hidden at all until the program says that it is hidden.
    pub fn set_emitter_occlusion(&self, emitter: EmitterId, amount: f32) {
        self.control().set_emitter_occlusion(emitter, amount);
    }

    /// Says how fast an emitter moves, and in which direction.
    /// Every voice that is posted on the emitter, now or later, is heard higher or lower because of this (see [`AudioEngine::set_speed_of_sound`]).
    /// The velocity does not move the emitter.
    /// The emitter stays where [`AudioEngine::set_emitter_position`] last put the emitter.
    /// An emitter has no velocity until the program gives it one.
    pub fn set_emitter_velocity(&self, emitter: EmitterId, velocity: impl Into<Velocity>) {
        self.control()
            .set_emitter_velocity(emitter, velocity.into());
    }

    /// Gives an emitter its own value for a parameter.
    /// The voices that are posted on the emitter use this value in place of the common value (the value for everyone).
    pub fn set_emitter_parameter(&self, emitter: EmitterId, parameter: ParameterId, value: f32) {
        self.control()
            .set_emitter_parameter(emitter, parameter, value);
    }

    /// Stops every voice that is posted on an emitter.
    /// Each voice stops over the time that its event gives to its instances to fade out (see [`Event::fade_out`]).
    /// By default, this time is the short fade of [`AudioEngine::stop`].
    pub fn stop_emitter(&self, emitter: EmitterId) {
        self.control().stop_emitter(emitter);
    }

    /// Removes an emitter.
    /// The voices that are posted on the emitter continue to play at the place where the emitter was.
    /// Stop these voices first if they must not continue.
    /// From then on, these voices use the common values of the parameters (the values for everyone).
    pub fn remove_emitter(&self, emitter: EmitterId) {
        self.control().remove_emitter(emitter);
    }

    /// Stops every instance of `event` that is playing.
    /// Each instance stops over the time that the event gives to its instances to fade out (see [`Event::fade_out`]).
    /// By default, this time is the short fade of [`AudioEngine::stop`].
    pub fn stop_event(&self, event: EventId) {
        self.control().stop_event(event);
    }

    /// Stops every instance of `event` that is playing, over `seconds`, whatever fade time the event says (see [`AudioEngine::fade_out`]).
    pub fn fade_out_event(&self, event: EventId, seconds: f32) {
        self.control().fade_out_event(event, seconds);
    }

    /// Removes an event.
    /// The instances of the event play on to their end.
    /// Stop the instances first if they must not play on (see [`AudioEngine::stop_event`]).
    /// The parameters that are bound to the gain of the event no longer drive the instances.
    /// The name of the event, if the event had one, is free for another event to use.
    pub fn remove_event(&self, event: EventId) {
        // The code releases the control before it asks for the names.
        // The code holds the control and the names together only in the opposite order: first the names, then the control.
        self.control().remove_event(event);
        self.banks().forget_event(event);
    }

    /// Adds a game parameter with the value `value`.
    /// A game parameter is a number that the game keeps up to date with [`AudioEngine::set_parameter`].
    /// The parameter drives everything that it is bound to (see [`AudioEngine::bind`]).
    pub fn create_parameter(&self, value: f32) -> ParameterId {
        self.control().create_parameter(value)
    }

    /// Sets a game parameter.
    /// Everything that is bound to the parameter moves to the value that its curve gives for `value`.
    /// The move is a glide, as for gains and for settings of effects, so the game can set a parameter at every frame.
    /// A value that is not a finite number is ignored.
    /// A parameter that is gone is also ignored.
    pub fn set_parameter(&self, parameter: ParameterId, value: f32) {
        self.control().set_parameter(parameter, value);
    }

    /// Returns the value of a game parameter, or `None` if the parameter is gone.
    pub fn parameter(&self, parameter: ParameterId) -> Option<f32> {
        self.control().parameter(parameter)
    }

    /// Removes a game parameter and its bindings.
    /// Everything that the parameter drove goes back to what it is without the parameter.
    /// The name of the parameter, if the parameter had one, is free for another parameter to use.
    pub fn remove_parameter(&self, parameter: ParameterId) {
        self.control().remove_parameter(parameter);
        self.banks().forget_parameter(parameter);
    }

    /// Makes `parameter` drive `target` through `curve`.
    /// From now on, and each time the parameter is set, the target has the value that the curve gives for the value of the parameter.
    ///
    /// ```no_run
    /// # use arioso::{AudioEngine, BusId, Curve, Filter, Setting, Target};
    /// let engine = AudioEngine::new();
    /// let world = engine.create_bus(BusId::MASTER)?;
    /// let muffle = engine.add_effect(world, Filter::low_pass(20_000.0))?;
    ///
    /// // This parameter says how far under water the camera is, from 0 to 1.
    /// // The deeper the camera is, the more muffled and the quieter the world is.
    /// let depth = engine.create_parameter(0.0);
    /// let cutoff = Curve::new([(0.0, 20_000.0), (0.1, 2000.0), (1.0, 300.0)]);
    /// engine.bind(depth, Target::Effect(muffle, Setting::FilterFrequency), cutoff)?;
    /// engine.bind(depth, Target::BusGain(world), Curve::linear((0.0, 1.0), (1.0, 0.6)))?;
    ///
    /// // Then, at every frame:
    /// engine.set_parameter(depth, 0.35);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    ///
    /// On a gain (the gain of a bus, or the gain of the instances of an event), the value of the curve multiplies the gain that was given directly to the target.
    /// The value of the curve also multiplies the values of the other parameters that are bound to the same gain.
    /// On a setting of an effect, the value of the curve is the setting, whatever [`AudioEngine::set_effect`] says about the setting in the meantime.
    /// If several parameters drive the same setting, the binding that was made last decides.
    ///
    /// A binding ends with [`AudioEngine::unbind`], or when its parameter or its target is removed.
    pub fn bind(
        &self,
        parameter: ParameterId,
        target: Target,
        curve: Curve,
    ) -> Result<BindingId, ParameterError> {
        self.control().bind(parameter, target, curve)
    }

    /// Removes a binding.
    /// The target of the binding goes back to what it is without the binding.
    pub fn unbind(&self, binding: BindingId) {
        self.control().unbind(binding);
    }

    /// Changes how important voice `id` is when not every voice can be heard (see [`AudioEngine::set_bus_voice_limit`]).
    pub fn set_voice_priority(&self, id: VoiceId, priority: Priority) {
        self.send(AudioCommand::SetVoicePriority(id, priority));
    }

    /// Updates the pose of the listener (the position and the orientation of the camera).
    /// Every [`VoicePosition::Spatial`] voice is panned and attenuated relative to this pose.
    /// Call this function one time per rendered frame.
    /// The velocity of the listener, if the listener has one, shifts the pitch of every such voice (see [`AudioEngine::set_speed_of_sound`]).
    pub fn set_listener(&self, listener: Listener) {
        self.send(AudioCommand::SetListener(listener));
    }

    /// Says how sounds that have a place get quieter with their distance from the listener.
    /// This applies to all these sounds, except the sounds that have their own attenuation: the instances of an event that says one ([`Event::attenuation`]), and a sound that is played with one ([`Playback::attenuation`]).
    ///
    /// Until this function is called, the sounds get quieter evenly, out to [`DEFAULT_MAX_DISTANCE`].
    /// This distance was chosen for sounds that are heard across a landscape.
    /// A world that is measured in metres, where things are heard from a few tens of metres, needs another attenuation:
    ///
    /// ```no_run
    /// # use arioso::{Attenuation, AudioEngine};
    /// # let engine = AudioEngine::new();
    /// // Sounds keep their gain within one metre, and are silent at eighty metres.
    /// engine.set_attenuation(Attenuation::inverse(1.0, 80.0));
    /// // Sounds are also muffled with distance, as air muffles what is far.
    /// engine.set_attenuation(Attenuation::inverse(1.0, 80.0).with_far_cutoff(2000.0));
    /// ```
    ///
    /// The engine glides to a change, as for any change of gain.
    /// Sounds that distance makes dull (see [`Attenuation::far_cutoff`]) cost a little more to mix than the other sounds.
    /// Sounds that distance does not make dull cost nothing more.
    pub fn set_attenuation(&self, attenuation: Attenuation) {
        self.send(AudioCommand::SetAttenuation(attenuation));
    }

    /// Makes the engine measure itself, or stop measuring.
    /// The engine measures how long the audio thread takes for each buffer, how many voices there are, how many of these voices the engine mixes, and how loud the output of each bus is.
    /// The measuring is off until the program asks for it.
    /// When the measuring is on, it costs almost nothing: one look at the clock before and after each buffer, and one more pass over the output of each bus.
    pub fn set_profiling(&self, on: bool) {
        self.control().set_profiling(on);
    }

    /// Returns what the engine is doing, as the engine last measured it (see [`AudioEngine::set_profiling`]).
    /// The program can print the result, or look into it:
    ///
    /// ```no_run
    /// # let engine = arioso::AudioEngine::new();
    /// engine.set_profiling(true);
    /// // Later, and then from time to time:
    /// let profile = engine.profile();
    /// println!("{profile}");
    /// if profile.peak_load > 0.5 {
    ///     // The worst buffer took half of the time that the engine has.
    ///     // The program asks too much of the engine.
    /// }
    /// ```
    ///
    /// ```text
    /// 48000 Hz, buffers of 512 frames, 931 filled; mixing takes 1.9 % of the time, 3.4 % at worst
    /// 212 voices, 16 heard, 1 streamed; commands waiting: 0
    /// bus                       gain  voices  heard       left      right  effects
    /// master                    1.00       1      1    -6.2 dB    -5.8 dB        1
    ///   - limiter                                                           0.08 %
    ///   world                   0.50     200     12   -11.4 dB   -12.0 dB        2
    ///     - filter                                                          0.02 %
    ///     - compressor                                                      0.11 %
    ///     footsteps             1.00      11      3   -19.7 dB   -21.3 dB        0
    ///   room                    1.00       0      0   -30.1 dB   -30.1 dB        1
    ///     - reverb                                                          0.31 %
    /// event                    playing
    /// footstep                      11
    /// ```
    ///
    /// Under each bus are its effects, in the order in which they run.
    /// Each effect shows the part of the time that it takes.
    /// These parts are shares of the total time that mixing takes, and the rest of that time goes to the voices and to the buses themselves.
    /// An effect that is switched off shows `off`.
    ///
    /// The loudest level of each bus and the worst buffer are measured since the last time this function was called.
    /// If the function is called one time per second, these values are for that second.
    /// Buses and events have the names that the loaded banks gave them, or the names that the program gave them (see [`AudioEngine::name_bus`]).
    /// The parameters of the game come last, each with its value.
    pub fn profile(&self) -> Profile {
        // The code releases the control before it asks the banks.
        // The code holds the control and the banks together only in the opposite order: first the banks, then the control.
        let mut profile = self.control().profile();
        self.banks().name(&mut profile);
        profile
    }

    /// Serves the profile of the engine at `address` to any client that connects there: the `arioso-profile` tool, or a program of your own (see [`ProfileClient`]).
    /// Returns the address where the profile is served, with its port if `address` left the port to be chosen.
    ///
    /// ```no_run
    /// # use arioso::{AudioEngine, DEFAULT_PROFILE_ADDRESS};
    /// # let engine = AudioEngine::new();
    /// // In a build for the people who make the game:
    /// engine.serve_profile(DEFAULT_PROFILE_ADDRESS)?;
    /// # Ok::<(), std::io::Error>(())
    /// ```
    ///
    /// ```sh
    /// # Then, while the game runs:
    /// cargo run --release --bin arioso-profile
    /// ```
    ///
    /// A thread of the engine sends a profile four times a second to each client.
    /// There can be eight clients at the same time.
    /// While there is at least one client, the engine measures itself, even if [`AudioEngine::set_profiling`] did not ask for it.
    /// When there is no client, the thread only waits for a client.
    /// The thread stops when the engine stops, or when [`AudioEngine::stop_serving_profile`] says so.
    /// If the engine is asked to serve again, the engine serves at the new address and no longer at the old address.
    ///
    /// Anyone who can reach the address can read what is served, and what is served says a lot about the program.
    /// [`DEFAULT_PROFILE_ADDRESS`] can be reached from the same machine only.
    /// An address that can be reached from other machines is for a trusted network.
    /// The engine never reads anything that is sent *to* the engine in this way.
    /// Tuning the engine from outside is a different thing, and the program must ask for it by its own name (see [`AudioEngine::serve_tuning`]).
    ///
    /// Returns an error if the engine cannot listen at `address`: the address is already taken, or the address does not belong to this machine.
    pub fn serve_profile(&self, address: impl ToSocketAddrs) -> io::Result<SocketAddr> {
        self.serve(address, false)
    }

    /// Serves the profile of the engine as [`AudioEngine::serve_profile`] does, and also accepts tuning.
    /// Any client that connects and asks for tuning (see [`Tuner`]; the studio does this) can change these things while the game plays: the gain of a bus, whether a bus is on pause, whether an effect is on, the settings of an effect, and the value of a parameter.
    /// This function is for a build that the people who make the game use to tune the game, and for no other build.
    ///
    /// ```no_run
    /// # use arioso::{AudioEngine, DEFAULT_PROFILE_ADDRESS};
    /// # let engine = AudioEngine::new();
    /// # let tuned_from_outside = true;
    /// if tuned_from_outside {
    ///     engine.serve_tuning(DEFAULT_PROFILE_ADDRESS)?;
    /// }
    /// # Ok::<(), std::io::Error>(())
    /// ```
    ///
    /// **Anyone who can reach the address can change how the game sounds**: there is no password.
    /// [`DEFAULT_PROFILE_ADDRESS`] can be reached from the same machine only, by any program on that machine.
    /// An address that can be reached from other machines is for a network where everyone is trusted.
    /// A client can do from outside only what is listed above, and no more.
    /// Nothing is played or stopped, and nothing is loaded or read.
    /// A gain goes no higher than [`MAX_TUNED_GAIN`], and a setting goes no further than its range (see [`Setting::range`]).
    /// The engine reads what is sent a limited amount at a time, and no faster.
    /// The engine ignores what makes no sense.
    ///
    /// The game and the client that tunes the game set the same things, and the value that was set last is the value that applies.
    /// A parameter that the game sets at every frame stays under the control of the game.
    ///
    /// The engine serves either the profile alone or the profile with tuning, not both.
    /// If this function is called after [`AudioEngine::serve_profile`], or with another address, the engine serves this and no longer serves the earlier one.
    /// [`AudioEngine::stop_serving_profile`] ends the serving.
    pub fn serve_tuning(&self, address: impl ToSocketAddrs) -> io::Result<SocketAddr> {
        self.serve(address, true)
    }

    fn serve(&self, address: impl ToSocketAddrs, tuning: bool) -> io::Result<SocketAddr> {
        let mut serving = self.server.lock().unwrap_or_else(PoisonError::into_inner);
        // Stop the old server first, because the old server may use the same address.
        *serving = None;
        let (control, banks) = (self.control.clone(), self.banks.clone());
        let server = remote::Server::start(address, control, banks, tuning)?;
        let address = server.address();
        *serving = Some(server);
        Ok(address)
    }

    /// Stops serving the profile of the engine, and stops taking tuning (see [`AudioEngine::serve_profile`], [`AudioEngine::serve_tuning`]).
    /// Every client that was connected is disconnected.
    pub fn stop_serving_profile(&self) {
        *self.server.lock().unwrap_or_else(PoisonError::into_inner) = None;
    }

    /// Sets what happens to a sound when the sound is hidden from the listener (see [`Muffling`]).
    /// The setting says how much of the sound is left when the sound is wholly hidden, and which part of the sound is left.
    /// Until the program sets another value, the sound keeps a third of its gain and the part of the sound that is under 800 Hz.
    ///
    /// ```no_run
    /// # use arioso::{AudioEngine, Muffling, Position};
    /// # let engine = AudioEngine::new();
    /// // The walls are thin, so more sound passes through the walls.
    /// engine.set_occlusion(Muffling { gain: 0.6, cutoff: 2500.0 });
    /// // The radio is in the next room, and the door is half open.
    /// let radio = engine.create_emitter(Position::new(4.0, 2.0, 0.0));
    /// engine.set_emitter_occlusion(radio, 0.5);
    /// ```
    pub fn set_occlusion(&self, occlusion: Muffling) {
        self.send(AudioCommand::SetOcclusion(occlusion));
    }

    /// Sets what happens to the part that comes straight from a sound when the sound is obstructed (see [`Muffling`]).
    /// Until the program sets another value, the value is [`Muffling::OBSTRUCTION`].
    pub fn set_obstruction(&self, obstruction: Muffling) {
        self.send(AudioCommand::SetObstruction(obstruction));
    }

    /// Sets how obstructed the voice `id` is, from 0 (nothing is in the way) to 1 (wholly obstructed).
    /// When a voice is obstructed, the part that comes straight from the voice is quieter and duller.
    /// The part that the voice sends to another bus (see [`VoiceSend`]) does not change.
    /// The reason is this: when something is in the way of a sound, in the room where the listener is, that thing cuts off the sound, but that thing does not cut off the answer of the room to the sound.
    ///
    /// This is the only difference from a voice that is *occluded* (see [`AudioEngine::set_voice_occlusion`]).
    /// An occluded voice has something between the voice and the listener, and every part of the sound must pass through that thing.
    /// A voice can be obstructed and occluded at the same time, and then the two effects add up.
    ///
    /// ```no_run
    /// # use arioso::{AudioEngine, BusId, Position, VoiceSend};
    /// # let engine = AudioEngine::new();
    /// # let room = engine.create_bus(BusId::MASTER)?;
    /// // The guard is behind a pillar, in the room where the listener is.
    /// let guard = engine.create_emitter(Position::new(6.0, -2.0, 0.0));
    /// engine.set_emitter_send(guard, Some(VoiceSend::new(room, 0.4)));
    /// engine.set_emitter_obstruction(guard, 1.0);
    /// # Ok::<(), arioso::BusError>(())
    /// ```
    ///
    /// Obstruction works like occlusion in three ways.
    /// The program must find out how obstructed a voice is, and the program must tell the engine.
    /// The voice reaches the new amount over a tenth of a second.
    /// The effect of obstruction is the effect that the program gives to the engine ([`AudioEngine::set_obstruction`]).
    /// A voice can start obstructed ([`Playback::obstruction`]).
    /// A voice that is posted on an emitter is as obstructed as its emitter.
    pub fn set_voice_obstruction(&self, id: VoiceId, amount: f32) {
        self.send(AudioCommand::SetVoiceObstruction(id, amount));
    }

    /// Sets how obstructed an emitter is.
    /// The same amount applies to every voice that is posted on the emitter, now or later.
    pub fn set_emitter_obstruction(&self, emitter: EmitterId, amount: f32) {
        self.control().set_emitter_obstruction(emitter, amount);
    }

    /// Makes the voice `id` send to a bus, in addition to the bus that the voice plays into (see [`VoiceSend`]).
    /// With `None`, the voice sends to no bus.
    /// When the send changes to another bus, the voice goes out of the old bus and comes into the new bus over a few milliseconds.
    /// When the bus of the send no longer exists, the voice sends nowhere.
    /// A voice that sends costs a little more to mix than a voice that does not send.
    pub fn set_voice_send(&self, id: VoiceId, send: Option<VoiceSend>) {
        self.control().queue(AudioCommand::SetVoiceSend(id, send));
    }

    /// Sets the bus that the voices posted on an emitter send to, in addition to the bus that the voices play into.
    /// The setting applies to the voices posted now and to the voices posted later.
    /// This bus is the room that the thing is in, and the program sets it again when the thing goes into another room.
    /// The instances of an event that sets its own send (see [`Event::send`]) keep the send of the event.
    pub fn set_emitter_send(&self, emitter: EmitterId, send: Option<VoiceSend>) {
        self.control().set_emitter_send(emitter, send);
    }

    /// Sets the speed of sound, in units of the world per second.
    /// Until the program sets another value, the speed is [`DEFAULT_SPEED_OF_SOUND`], which is right for a world measured in metres.
    ///
    /// The engine measures the Doppler effect against this speed.
    /// Some sounds have a place and a velocity.
    /// Such a sound is a voice started at a [`VoicePosition::Moving`], or a voice that received a velocity with [`AudioEngine::set_voice_velocity`], or a voice posted on an emitter that has a velocity (see [`AudioEngine::set_emitter_velocity`]).
    /// The listener hears such a sound higher while the sound and the listener come closer to each other, and lower while they move apart.
    /// The same is true for every sound that has a place, when the listener is the one that moves (see [`Listener::velocity`]).
    /// At a tenth of the speed of sound, the change is about one tone up or one tone down.
    /// The engine does not change a sound that has no velocity, and by default nothing has a velocity.
    ///
    /// The velocities are in the frame of reference of the world.
    /// Any frame of reference is correct, as long as the velocity of the listener is in the same frame of reference.
    /// Only the movement of a sound relative to the listener counts (see [`doppler`]).
    /// Some worlds are carried along as a whole, for example a deck or a planet.
    /// Such a world can give the velocities as the world has them.
    ///
    /// A lower speed of sound makes the Doppler effect stronger, and a higher speed of sound makes the Doppler effect weaker.
    /// A value that is not a speed turns the Doppler effect off: zero, a value less than zero, or a value that is not a finite number, such as `f32::INFINITY`.
    /// The engine applies the Doppler shift in addition to the pitch of the voice itself.
    /// The Doppler shift costs the same as a pitch.
    ///
    /// ```no_run
    /// # use arioso::{AudioEngine, Event, Position, Velocity};
    /// # let engine = AudioEngine::new();
    /// # let siren = engine.create_event(Event::default());
    /// // Each frame, the game says where the ambulance is and how the ambulance moves.
    /// let ambulance = engine.create_emitter(Position::new(-200.0, 5.0, 0.0));
    /// engine.post_event_on(ambulance, siren);
    /// engine.set_emitter_position(ambulance, Position::new(-199.5, 5.0, 0.0));
    /// engine.set_emitter_velocity(ambulance, Velocity::new(30.0, 0.0, 0.0));
    /// ```
    pub fn set_speed_of_sound(&self, units_per_second: f32) {
        self.send(AudioCommand::SetSpeedOfSound(units_per_second));
    }
}

impl Default for AudioEngine {
    fn default() -> Self {
        Self::new()
    }
}

/// The place that a sound starts from: a place that is not one, or that is before the start of the sound, is the start.
fn usable_start(seconds: f64) -> f64 {
    if seconds.is_finite() {
        seconds.max(0.0)
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spatial::AT_THE_LEFT_EAR;

    #[test]
    fn without_an_output_device_commands_are_dropped_not_hoarded() {
        // Without this, nothing would ever take the commands off the queue.
        // In the past, one hour of listener updates, one update per frame, stayed in memory.
        let engine = AudioEngine::without_output();
        let clip = Arc::new(Clip {
            samples: vec![0.0; 8],
            sample_rate: 44_100,
            channels: 1,
        });
        let voice = engine.play_looping(clip, VoicePosition::Fixed, 1.0);
        for _ in 0..1000 {
            engine.set_listener(Listener::default());
            engine.set_voice_gain(voice, 0.5);
        }
        assert_eq!(engine.control.lock().unwrap().pending_command_count(), 0);
        assert!(!engine.is_voice_active(voice));
        assert_eq!(engine.active_voice_count(), 0);
    }

    /// Returns why each voice of `ended` ended, for the voices of `voices`, in this order.
    /// Checks that `ended` holds these voices, each one time, and no other voice.
    fn reasons(ended: &[EndedVoice], voices: &[VoiceId]) -> Vec<EndReason> {
        assert_eq!(ended.len(), voices.len(), "{ended:?}");
        let why = |voice| ended.iter().find(|ended| ended.voice == voice).unwrap().why;
        voices.iter().map(|&voice| why(voice)).collect()
    }

    #[test]
    fn the_engine_says_which_voices_ended_and_why() {
        use EndReason::{Finished, NotPlayed, Stopped};
        let engine = AudioEngine::offline(48_000);
        // A sound of 100 frames.
        let clip = Arc::new(Clip {
            samples: vec![0.5; 100],
            sample_rate: 48_000,
            channels: 1,
        });
        let mix = |frames: usize| engine.render(&mut vec![0.0; 2 * frames]);
        let fixed = VoicePosition::Fixed;
        assert_eq!(engine.ended_voices(), []);

        let short = engine.play_one_shot(clip.clone(), fixed, 1.0);
        let unheard = engine.play_one_shot(clip.clone(), fixed, 0.0);
        let stopped = engine.play_looping(clip.clone(), fixed, 1.0);
        let faded = engine.play_looping(clip.clone(), fixed, 1.0);
        let hum = engine.play_looping(clip.clone(), fixed, 1.0);
        mix(50);
        assert_eq!(engine.ended_voices(), []);
        engine.stop(stopped);
        engine.fade_out(faded, 0.01);
        mix(60);
        // The two sounds have played to their end, and the fade of 480 frames is not over.
        let ended = engine.ended_voices();
        assert_eq!(
            reasons(&ended, &[short, unheard, stopped]),
            [Finished, Finished, Stopped]
        );
        assert!(
            ended
                .iter()
                .all(|ended| ended.event.is_none() && ended.emitter.is_none())
        );
        // Each voice is given one time.
        assert_eq!(engine.ended_voices(), []);
        mix(480);
        assert_eq!(reasons(&engine.ended_voices(), &[faded]), [Stopped]);

        // A sound that ends before its fade out does was still stopped by the program.
        let fading = engine.play_one_shot(clip.clone(), fixed, 1.0);
        mix(50);
        engine.fade_out(fading, 10.0);
        mix(60);
        assert_eq!(reasons(&engine.ended_voices(), &[fading]), [Stopped]);
        // And a sound that ends during its fade in played to its end.
        let rising = Playback {
            fade_in: 10.0,
            ..Playback::default()
        };
        let rising = engine.play_clip_with(clip.clone(), rising);
        mix(110);
        assert_eq!(reasons(&engine.ended_voices(), &[rising]), [Finished]);

        // The voices of events come with their event and their emitter.
        let step = engine.create_event(Event {
            sounds: vec![clip.clone().into()],
            ..Event::default()
        });
        let npc = engine.create_emitter(Position::ZERO);
        let voice = engine.post_event_on(npc, step);
        mix(110);
        let expected = EndedVoice {
            voice,
            event: Some(step),
            emitter: Some(npc),
            why: Finished,
        };
        assert_eq!(engine.ended_voices(), [expected]);
        // An emitter that is removed while its voice plays is no longer named.
        let voice = engine.post_event_on(npc, step);
        mix(50);
        engine.remove_emitter(npc);
        mix(60);
        let expected = EndedVoice {
            voice,
            emitter: None,
            ..expected
        };
        assert_eq!(engine.ended_voices(), [expected]);

        // What cannot play is said at once, before the engine mixes anything.
        let silent = engine.create_event(Event::default());
        let voices = [
            engine.post_event(silent, fixed),
            engine.post_event_on(npc, step),
        ];
        let ended = engine.ended_voices();
        assert_eq!(reasons(&ended, &voices), [NotPlayed, NotPlayed]);
        assert_eq!(ended[0].event, Some(silent));
        assert_eq!((ended[1].event, ended[1].emitter), (Some(step), None));
        assert!(engine.is_voice_active(hum));
    }

    #[test]
    fn an_engine_with_no_output_says_that_nothing_played() {
        let engine = AudioEngine::without_output();
        let clip = Arc::new(Clip {
            samples: vec![0.5; 100],
            sample_rate: 48_000,
            channels: 1,
        });
        let event = engine.create_event(Event {
            sounds: vec![clip.clone().into()],
            ..Event::default()
        });
        let npc = engine.create_emitter(Position::ZERO);
        let fixed = VoicePosition::Fixed;
        let voices = [
            engine.play_one_shot(clip.clone(), fixed, 1.0),
            engine.play_stream(synth_stream(), fixed, false, 1.0),
            engine.post_event(event, fixed),
            engine.post_event_on(npc, event),
        ];
        let ended = engine.ended_voices();
        assert_eq!(reasons(&ended, &voices), [EndReason::NotPlayed; 4]);
        assert_eq!((ended[3].event, ended[3].emitter), (Some(event), Some(npc)));
        assert_eq!(engine.ended_voices(), []);
    }

    /// A stream that ends at once.
    fn synth_stream() -> impl FrameSource {
        struct Empty;
        impl FrameSource for Empty {
            fn channels(&self) -> u16 {
                1
            }
            fn sample_rate(&self) -> u32 {
                48_000
            }
            fn next_frames(&mut self) -> Result<Option<Vec<f32>>, AudioError> {
                Ok(None)
            }
            fn rewind(&mut self) {}
        }
        Empty
    }

    #[test]
    fn a_voice_with_no_room_and_a_voice_that_made_room_say_so() {
        let engine = AudioEngine::offline(48_000);
        let clip = Arc::new(Clip {
            samples: vec![0.5; 4800],
            sample_rate: 48_000,
            channels: 1,
        });
        let play = |priority| {
            let playback = Playback {
                priority,
                looping: true,
                ..Playback::default()
            };
            engine.play_clip_with(clip.clone(), playback)
        };
        let mix = || engine.render(&mut [0.0; 64]);
        let full: Vec<VoiceId> = (0..MAX_VOICES).map(|_| play(Priority::NORMAL)).collect();
        mix();
        assert_eq!(engine.ended_voices(), []);
        let refused = play(Priority::NORMAL);
        let taken = play(Priority::HIGH);
        mix();
        let ended = engine.ended_voices();
        assert_eq!(ended.len(), 2);
        let why = |voice| {
            ended
                .iter()
                .find(|ended| ended.voice == voice)
                .map(|e| e.why)
        };
        assert_eq!(why(refused), Some(EndReason::NotPlayed));
        assert_eq!(why(taken), None);
        let cut = ended.iter().find(|ended| ended.voice != refused).unwrap();
        assert!(full.contains(&cut.voice));
        assert_eq!(cut.why, EndReason::Replaced);
    }

    #[test]
    fn every_voice_ends_one_time_and_not_before_it_is_over() {
        let engine = AudioEngine::offline(48_000);
        // Numbers that look random and are the same at every run.
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let mut random = move |below: u64| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 33) % below
        };
        let clip = |frames| {
            Arc::new(Clip {
                samples: vec![0.25; frames],
                sample_rate: 48_000,
                channels: 1,
            })
        };
        let clips = [clip(1), clip(300), clip(5000)];
        let world = engine.create_bus(BusId::MASTER).unwrap();
        let event = engine.create_event(Event {
            sounds: vec![clips[1].clone().into()],
            bus: world,
            ..Event::default()
        });
        let empty = engine.create_event(Event::default());
        engine.set_bus_voice_limit(BusId::MASTER, Some(4));
        let mut playing: Vec<VoiceId> = Vec::new();
        let (mut given, mut ended) = (0, 0);
        let mut take = |playing: &mut Vec<VoiceId>| {
            for over in engine.ended_voices() {
                assert!(!engine.is_voice_active(over.voice));
                let place = playing.iter().position(|&voice| voice == over.voice);
                playing.swap_remove(place.expect("a voice that has not ended yet"));
                ended += 1;
            }
            // Every other voice is still active.
            assert_eq!(engine.active_voice_count(), playing.len());
            ended
        };
        for _ in 0..3000 {
            let position = VoicePosition::Fixed;
            match random(10) {
                9 if !playing.is_empty() => {
                    let voice = playing[random(playing.len() as u64) as usize];
                    engine.seek(voice, random(6000) as f64 / 48_000.0);
                }
                0 | 1 => {
                    let playback = Playback {
                        looping: random(4) == 0,
                        bus: if random(2) == 0 { world } else { BusId::MASTER },
                        ..Playback::default()
                    };
                    let clip = clips[random(3) as usize].clone();
                    playing.push(engine.play_clip_with(clip, playback));
                    given += 1;
                }
                2 => {
                    playing.push(engine.post_event(event, position));
                    given += 1;
                }
                3 => {
                    playing.push(engine.post_event(empty, position));
                    given += 1;
                }
                4 if !playing.is_empty() => {
                    engine.stop(playing[random(playing.len() as u64) as usize]);
                }
                5 if !playing.is_empty() => {
                    let voice = playing[random(playing.len() as u64) as usize];
                    engine.fade_out(voice, random(10) as f32 / 1000.0);
                }
                6 => engine.set_bus_paused(world, random(2) == 0),
                7 => {
                    take(&mut playing);
                }
                _ => engine.render(&mut vec![0.0; 2 * random(600) as usize]),
            }
        }
        engine.set_bus_paused(world, false);
        for &voice in &playing {
            engine.stop(voice);
        }
        engine.render(&mut [0.0; 1024]);
        assert_eq!(take(&mut playing), given);
        assert!(playing.is_empty() && given > 1000, "{given}");
    }

    #[test]
    fn a_sound_played_on_a_bus_is_scaled_by_it_and_by_the_master() {
        let engine = AudioEngine::with_device_at(48_000);
        let music = engine.create_bus(BusId::MASTER).unwrap();
        let clip = Arc::new(Clip {
            samples: vec![1.0; 4800],
            sample_rate: 48_000,
            channels: 1,
        });
        engine.set_bus_gain(music, 0.5);
        engine.play_looping_on(music, clip.clone(), VoicePosition::Fixed, 0.5);
        engine.play_one_shot_on(music, clip.clone(), VoicePosition::Fixed, 0.25);
        engine.play_looping(clip, VoicePosition::Fixed, 0.125);
        assert_eq!(mix_left(&engine, 16, 48_000), [0.5; 16]);

        engine.set_bus_gain(BusId::MASTER, 0.5);
        assert_eq!(mix_left(&engine, 480, 48_000)[479], 0.25);

        // The caller arranges the graph as the caller wants, within the limits of what the graph can be.
        let reverb = engine.create_bus(BusId::MASTER).unwrap();
        assert_eq!(engine.set_bus_send(music, reverb, 1.0), Ok(()));
        assert_eq!(
            engine.set_bus_output(reverb, music),
            Err(BusError::WouldLoop)
        );
        assert_eq!(mix_left(&engine, 480, 48_000)[479], 0.25 + 0.1875);
        assert_eq!(engine.remove_bus_send(music, reverb), Ok(()));
        assert_eq!(engine.remove_bus(reverb), Ok(()));
        assert_eq!(engine.remove_bus(BusId::MASTER), Err(BusError::Master));
        assert_eq!(mix_left(&engine, 480, 48_000)[479], 0.25);
    }

    #[test]
    fn without_an_output_device_buses_are_made_all_the_same() {
        let engine = AudioEngine::without_output();
        let music = engine.create_bus(BusId::MASTER).unwrap();
        let nested = engine.create_bus(music).unwrap();
        for _ in 0..1000 {
            engine.set_bus_gain(music, 0.5);
        }
        assert_eq!(
            engine.set_bus_output(music, nested),
            Err(BusError::WouldLoop)
        );
        assert_eq!(engine.remove_bus(music), Ok(()));
        assert_eq!(engine.remove_bus(music), Err(BusError::UnknownBus));
        assert_eq!(engine.control.lock().unwrap().pending_command_count(), 0);
    }

    #[test]
    fn past_a_bus_limit_the_sounds_that_matter_most_are_the_ones_heard() {
        let engine = AudioEngine::with_device_at(48_000);
        let clip = Arc::new(Clip {
            samples: vec![1.0; 4800],
            sample_rate: 48_000,
            channels: 1,
        });
        // A hundred sounds play at the same time, and each sound is a little quieter than the sound before.
        // By default the 64 loudest sounds are heard, and all the sounds play.
        let gain = |n: usize| 1.0 / 128.0 - n as f32 / 32_768.0;
        let voices: Vec<VoiceId> = (0..100)
            .map(|n| engine.play_looping(clip.clone(), VoicePosition::Fixed, gain(n)))
            .collect();
        let loudest = |count: usize| (0..count).map(gain).sum::<f32>();
        assert_eq!(DEFAULT_VOICE_LIMIT, 64);
        assert_eq!(mix_left(&engine, 16, 48_000), [loudest(64); 16]);
        assert_eq!(engine.audible_voice_count(), 64);
        assert_eq!(engine.active_voice_count(), 100);

        // With a lower limit, fewer sounds are heard.
        engine.set_bus_voice_limit(BusId::MASTER, Some(10));
        assert_eq!(mix_left(&engine, 480, 48_000)[479], loudest(10));
        assert_eq!(mix_left(&engine, 16, 48_000), [loudest(10); 16]);
        assert_eq!(engine.audible_voice_count(), 10);

        // The sounds that are heard now include the quietest sound of all, after its priority becomes higher, and a sound that starts with a higher priority.
        engine.set_voice_priority(voices[99], Priority::HIGH);
        let urgent = Playback {
            priority: Priority::HIGHEST,
            looping: true,
            gain: 1.0 / 1024.0,
            ..Playback::default()
        };
        let alarm = engine.play_clip_with(clip.clone(), urgent);
        let expected = loudest(8) + gain(99) + 1.0 / 1024.0;
        assert!((mix_left(&engine, 480, 48_000)[479] - expected).abs() < 1e-6);
        assert_eq!(engine.active_voice_count(), 101);

        // With no limit at all, all the sounds are heard.
        engine.set_bus_voice_limit(BusId::MASTER, None);
        engine.stop(alarm);
        let all = mix_left(&engine, 480, 48_000)[479];
        assert!((all - loudest(100)).abs() < 1e-5, "{all}");
        assert_eq!(mix_left(&engine, 16, 48_000).len(), 16);
        assert_eq!(engine.audible_voice_count(), 100);
        assert!(!engine.is_voice_active(alarm));

        // A limit on one bus applies to that bus only.
        // Of two sounds on that bus, the louder sound is heard, and all the other sounds are still heard.
        let few = engine.create_bus(BusId::MASTER).unwrap();
        engine.set_bus_voice_limit(few, Some(1));
        engine.play_looping_on(few, clip.clone(), VoicePosition::Fixed, 1.0 / 512.0);
        engine.play_looping_on(few, clip, VoicePosition::Fixed, 1.0 / 256.0);
        let with_one_more = mix_left(&engine, 480, 48_000)[479];
        assert!(
            (with_one_more - all - 1.0 / 256.0).abs() < 1e-5,
            "{with_one_more}"
        );
        assert_eq!(engine.audible_voice_count(), 101);
        assert_eq!(engine.active_voice_count(), 102);
    }

    #[test]
    fn a_clip_given_a_limit_is_heard_that_many_times_whichever_way_it_is_played() {
        // The clip is at 44.1 kHz and the device is at 48 kHz.
        // So the mixer plays a copy of the clip, and the copy for a loop is not the same copy as the copy for a one-shot.
        // The limit is the limit of the clip that the caller holds.
        let engine = AudioEngine::with_device_at(48_000);
        let clip = Arc::new(Clip {
            samples: vec![0.25; 44_100],
            sample_rate: 44_100,
            channels: 1,
        });
        engine.set_clip_voice_limit(&clip, Some(2));
        engine.play_looping(clip.clone(), VoicePosition::Fixed, 1.0);
        engine.play_one_shot(clip.clone(), VoicePosition::Fixed, 0.5);
        engine.play_looping(clip.clone(), VoicePosition::Fixed, 0.25);
        // Another clip with exactly the same samples is another sound.
        let twin = Arc::new(Clip::clone(&clip));
        engine.play_looping(twin, VoicePosition::Fixed, 0.125);

        // The two loudest of the three sounds are heard, and the twin is heard.
        let out = mix_left(&engine, 2400, 48_000);
        let expected = 0.25 * (1.0 + 0.5 + 0.125);
        assert!((out[2000] - expected).abs() < 1e-3, "{}", out[2000]);
        assert_eq!(engine.audible_voice_count(), 3);
        assert_eq!(engine.active_voice_count(), 4);

        // Without the limit, all four sounds are heard.
        engine.set_clip_voice_limit(&clip, None);
        let out = mix_left(&engine, 2400, 48_000);
        let expected = 0.25 * (1.0 + 0.5 + 0.25 + 0.125);
        assert!((out[2000] - expected).abs() < 1e-3, "{}", out[2000]);
        assert_eq!(engine.audible_voice_count(), 4);
    }

    #[test]
    fn without_an_output_device_a_clip_limit_is_nothing_to_send() {
        let engine = AudioEngine::without_output();
        let clip = Arc::new(Clip {
            samples: vec![0.0; 8],
            sample_rate: 48_000,
            channels: 1,
        });
        for limit in 0..1000 {
            engine.set_clip_voice_limit(&clip, Some(limit));
        }
        engine.play_one_shot(clip.clone(), VoicePosition::Fixed, 1.0);
        engine.set_clip_voice_limit(&clip, None);
        assert_eq!(engine.control.lock().unwrap().pending_command_count(), 0);
    }

    #[test]
    fn an_event_posted_through_the_engine_is_heard_as_its_parameters_have_it() {
        // The clip is at 44.1 kHz and the device is at 48 kHz.
        // So an instance plays the copy that was made for the device.
        let engine = AudioEngine::with_device_at(48_000);
        let bus = engine.create_bus(BusId::MASTER).unwrap();
        let clip = Arc::new(Clip {
            samples: vec![0.25; 44_100],
            sample_rate: 44_100,
            channels: 1,
        });
        let event = engine.create_event(Event {
            bus,
            looping: true,
            limit: Some(2),
            ..Event::new([clip])
        });
        let tension = engine.create_parameter(0.0);
        let halve = || Curve::linear((0.0, 1.0), (1.0, 0.5));
        engine
            .bind(tension, Target::EventGain(event), halve())
            .unwrap();
        engine.bind(tension, Target::BusGain(bus), halve()).unwrap();

        // There are three instances, and the event lets two of them be heard.
        let voices: Vec<VoiceId> = (0..3)
            .map(|_| engine.post_event(event, VoicePosition::Fixed))
            .collect();
        let out = mix_left(&engine, 2400, 48_000);
        assert!((out[2000] - 0.5).abs() < 2e-3, "{}", out[2000]);
        assert_eq!(engine.audible_voice_count(), 2);
        assert_eq!(engine.active_voice_count(), 3);
        assert_eq!(engine.prepared.len(), 1, "converted, and once");

        // The parameter makes each instance half as loud, and also makes the bus of the instances half as loud.
        engine.set_parameter(tension, 1.0);
        assert_eq!(engine.parameter(tension), Some(1.0));
        let out = mix_left(&engine, 2400, 48_000);
        assert!((out[2000] - 0.125).abs() < 1e-3, "{}", out[2000]);

        // The event stops all its instances together.
        // After the event is removed, posting the event posts nothing.
        engine.stop_event(event);
        mix_left(&engine, 480, 48_000);
        assert!(voices.iter().all(|&voice| !engine.is_voice_active(voice)));

        // An instance is a voice like any other voice.
        // The caller can set the gain of the instance itself, separately from the share that the parameter gives.
        let alone = engine.post_event(event, VoicePosition::Fixed);
        engine.set_voice_gain(alone, 0.5);
        let out = mix_left(&engine, 2400, 48_000);
        assert!((out[2000] - 0.03125).abs() < 1e-3, "{}", out[2000]);
        engine.stop(alone);
        mix_left(&engine, 480, 48_000);
        engine.remove_event(event);
        let none = engine.post_event(event, VoicePosition::Fixed);
        assert!(!engine.is_voice_active(none));
        assert_eq!(
            engine.bind(tension, Target::EventGain(event), halve()),
            Err(ParameterError::UnknownEvent)
        );
        engine.remove_parameter(tension);
        assert_eq!(engine.parameter(tension), None);
        let out = mix_left(&engine, 2400, 48_000);
        assert_eq!(out[2000], 0.0);
    }

    #[test]
    fn without_an_output_device_events_and_parameters_are_kept_all_the_same() {
        let engine = AudioEngine::without_output();
        let clip = Arc::new(Clip {
            samples: vec![0.0; 8],
            sample_rate: 44_100,
            channels: 1,
        });
        let event = engine.create_event(Event::new([clip]));
        let parameter = engine.create_parameter(1.0);
        let line = Curve::linear((0.0, 0.0), (1.0, 1.0));
        let binding = engine
            .bind(parameter, Target::EventGain(event), line.clone())
            .unwrap();
        engine
            .bind(parameter, Target::BusGain(BusId::MASTER), line)
            .unwrap();
        for frame in 0..1000 {
            engine.set_parameter(parameter, frame as f32);
            let voice = engine.post_event(event, VoicePosition::Fixed);
            assert!(!engine.is_voice_active(voice));
        }
        assert_eq!(engine.parameter(parameter), Some(999.0));
        engine.unbind(binding);
        engine.stop_event(event);
        assert_eq!(engine.prepared.len(), 0, "nothing was converted for nobody");
        assert_eq!(engine.control.lock().unwrap().pending_command_count(), 0);
    }

    #[test]
    fn a_clip_played_at_another_pitch_is_the_devices_copy_played_faster() {
        // The clip is a tenth of a second at 44.1 kHz.
        // This is 4800 frames after the clip is converted to the 48 kHz of the device.
        // One octave up, the clip lasts half that time.
        let engine = AudioEngine::with_device_at(48_000);
        let clip = Arc::new(Clip {
            samples: tone_at_44k(),
            sample_rate: 44_100,
            channels: 1,
        });
        let octave_up = Playback {
            pitch: 2.0,
            ..Playback::default()
        };
        let voice = engine.play_clip_with(clip.clone(), octave_up);
        let out = mix_left(&engine, 2390, 48_000);
        assert_eq!(engine.prepared.len(), 1);
        // The output is every second frame of the converted clip, exact to the bit.
        let converted = engine.prepared.get(&clip, None, 48_000).0;
        for (frame, &sample) in out.iter().enumerate() {
            assert_eq!(sample, converted.samples[2 * frame], "frame {frame}");
        }
        assert!(engine.is_voice_active(voice));
        mix_left(&engine, 20, 48_000);
        assert!(!engine.is_voice_active(voice));

        // A pitch can also be set while the voice plays: from that moment, the voice plays at half the speed.
        let voice = engine.play_one_shot(clip, VoicePosition::Fixed, 1.0);
        mix_left(&engine, 2400, 48_000);
        engine.set_voice_pitch(voice, 0.5);
        mix_left(&engine, 4000, 48_000);
        assert!(
            engine.is_voice_active(voice),
            "2400 frames left, at half speed"
        );
        mix_left(&engine, 1000, 48_000);
        assert!(!engine.is_voice_active(voice));
    }

    #[test]
    fn a_pitch_given_to_an_instance_or_to_a_stream_through_the_engine_is_heard() {
        let engine = AudioEngine::with_device_at(48_000);
        let clip = Arc::new(Clip {
            samples: tone_at_44k(),
            sample_rate: 44_100,
            channels: 1,
        });
        // This is an instance of an event, and a parameter doubles the pitch of the event.
        // The pitch of the instance itself is 1, but the instance still plays twice as fast.
        let event = engine.create_event(Event::new([clip]));
        let revs = engine.create_parameter(1.0);
        let doubled = Curve::new([(1.0, 2.0)]);
        engine
            .bind(revs, Target::EventPitch(event), doubled)
            .unwrap();
        let instance = engine.post_event(event, VoicePosition::Fixed);
        engine.set_voice_pitch(instance, 1.0);
        mix_left(&engine, 2300, 48_000);
        assert!(engine.is_voice_active(instance));
        mix_left(&engine, 200, 48_000);
        assert!(
            !engine.is_voice_active(instance),
            "4800 frames, twice as fast"
        );

        // A stream plays one octave up: a tenth of a second of sound is heard in a twentieth of a second.
        let source = Tone {
            samples: tone_at_44k(),
            next: 0,
        };
        let octave_up = Playback {
            pitch: 2.0,
            ..Playback::default()
        };
        let voice = engine.play_stream_with(source, octave_up);
        let mut played = 0;
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while engine.is_voice_active(voice) {
            assert!(
                std::time::Instant::now() < deadline,
                "stream still playing after 10 s"
            );
            let buffer = mix_left(&engine, 256, 48_000);
            // No frame of the tone is zero.
            played += buffer.iter().filter(|&&sample| sample != 0.0).count();
            std::thread::yield_now();
        }
        assert!((2390..=2410).contains(&played), "{played} frames");
    }

    #[test]
    fn an_event_posted_on_an_emitter_is_heard_from_there_by_its_own_parameters() {
        let engine = AudioEngine::with_device_at(48_000);
        let clip = Arc::new(Clip {
            samples: vec![0.25; 44_100],
            sample_rate: 44_100,
            channels: 1,
        });
        let event = engine.create_event(Event {
            looping: true,
            ..Event::new([clip])
        });
        let revs = engine.create_parameter(0.0);
        let halve = Curve::linear((0.0, 1.0), (1.0, 0.5));
        engine.bind(revs, Target::EventGain(event), halve).unwrap();

        // Two cars are at the left ear of the listener, and one car is too far away to be heard.
        let near = engine.create_emitter(AT_THE_LEFT_EAR);
        let also_near = engine.create_emitter(AT_THE_LEFT_EAR);
        let far = engine.create_emitter([1e9, 0.0, 0.0]);
        let voices = [near, also_near, far].map(|car| engine.post_event_on(car, event));
        let level = |engine: &AudioEngine| mix_left(engine, 2400, 48_000)[2000];
        assert!((level(&engine) - 0.5).abs() < 1e-3);
        assert_eq!(engine.prepared.len(), 1, "converted, and once");

        // The revs value of one car belongs to that car only.
        engine.set_emitter_parameter(near, revs, 1.0);
        assert!((level(&engine) - 0.375).abs() < 1e-3);
        // The third car comes close enough to be heard, and the third car uses the revs value that is common to all cars.
        engine.set_emitter_position(far, AT_THE_LEFT_EAR);
        assert!((level(&engine) - 0.625).abs() < 1e-3);

        // The cars are stopped one by one.
        // Nothing is posted on a car that no longer exists.
        engine.stop_emitter(near);
        assert!((level(&engine) - 0.5).abs() < 1e-3);
        assert!(!engine.is_voice_active(voices[0]) && engine.is_voice_active(voices[1]));
        engine.remove_emitter(near);
        let none = engine.post_event_on(near, event);
        assert!(!engine.is_voice_active(none));
        assert!((level(&engine) - 0.5).abs() < 1e-3);
    }

    #[test]
    fn without_an_output_device_emitters_are_kept_all_the_same() {
        let engine = AudioEngine::without_output();
        let clip = Arc::new(Clip {
            samples: vec![0.0; 8],
            sample_rate: 44_100,
            channels: 1,
        });
        let event = engine.create_event(Event::new([clip]));
        let revs = engine.create_parameter(0.0);
        let car = engine.create_emitter([1.0, 0.0, 0.0]);
        for frame in 0..1000 {
            engine.set_emitter_position(car, [frame as f64, 0.0, 0.0]);
            engine.set_emitter_parameter(car, revs, frame as f32);
            let voice = engine.post_event_on(car, event);
            assert!(!engine.is_voice_active(voice));
        }
        engine.stop_emitter(car);
        engine.remove_emitter(car);
        assert_eq!(engine.prepared.len(), 0);
        assert_eq!(engine.control.lock().unwrap().pending_command_count(), 0);
    }

    #[test]
    fn a_stream_played_with_a_priority_keeps_its_place() {
        let engine = AudioEngine::with_device_at(48_000);
        engine.set_bus_voice_limit(BusId::MASTER, Some(1));
        // The music is at a tenth of the gain of the sound that plays over the music.
        let music = Tone {
            samples: vec![0.5; 4410],
            next: 0,
        };
        let important = Playback {
            priority: Priority::HIGH,
            looping: true,
            gain: 0.1,
            ..Playback::default()
        };
        let voice = engine.play_stream_with(music, important);
        let clip = Arc::new(Clip {
            samples: vec![1.0; 480],
            sample_rate: 48_000,
            channels: 1,
        });
        engine.play_looping(clip, VoicePosition::Fixed, 1.0);

        // The feeder needs a moment before it has written something.
        // At any time, the feeder may have written less than one full buffer.
        // So the test asks for two things.
        // The music must be heard as soon as there is some music.
        // The clip must never be heard, because there is no room for the clip, with music or with no music yet.
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        loop {
            assert!(
                std::time::Instant::now() < deadline,
                "the stream never played"
            );
            let out = mix_left(&engine, 256, 48_000);
            assert!(out.iter().all(|&sample| sample < 0.06), "the clip is heard");
            if out.iter().any(|&sample| sample > 0.04) {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        assert!(engine.is_voice_active(voice));
        assert_eq!(engine.active_voice_count(), 2);
    }

    #[test]
    fn without_an_output_device_limits_and_priorities_are_nothing_to_send() {
        let engine = AudioEngine::without_output();
        let clip = Arc::new(Clip {
            samples: vec![0.0; 8],
            sample_rate: 48_000,
            channels: 1,
        });
        let voice = engine.play_clip_with(clip, Playback::default());
        for limit in 0..1000 {
            engine.set_bus_voice_limit(BusId::MASTER, Some(limit));
            engine.set_voice_priority(voice, Priority::LOW);
        }
        assert_eq!(engine.control.lock().unwrap().pending_command_count(), 0);
        assert_eq!(engine.audible_voice_count(), 0);
        assert!(!engine.is_voice_active(voice));
    }

    #[test]
    fn an_effect_is_made_for_the_devices_rate_and_set_through_its_id() {
        // The device is at 96 kHz, where a hundredth of a second is 960 frames.
        let engine = AudioEngine::with_device_at(96_000);
        let bus = engine.create_bus(BusId::MASTER).unwrap();
        let echo = Delay {
            time: 0.01,
            feedback: 0.0,
            dry: 0.0,
            wet: 1.0,
        };
        let id = engine.add_effect(bus, echo).unwrap();
        let ramp: Vec<f32> = (0..4000).map(|n| n as f32 / 4000.0).collect();
        let clip = Arc::new(Clip {
            samples: ramp.clone(),
            sample_rate: 96_000,
            channels: 1,
        });
        engine.play_one_shot_on(bus, clip.clone(), VoicePosition::Fixed, 1.0);
        let out = mix_left(&engine, 4000, 96_000);
        assert_eq!(out[..960], [0.0; 960]);
        assert_eq!(out[960..], ramp[..3040]);

        // The rest of the ramp is still in the delay line of the delay.
        // With the new settings, the sound passes as it came and there is no echo.
        // So the rest of the ramp fades away within a fiftieth of a second.
        assert_eq!(
            engine.set_effect(
                id,
                Delay {
                    dry: 1.0,
                    wet: 0.0,
                    ..echo
                }
            ),
            Ok(())
        );
        assert_eq!(
            engine.set_effect(id, Reverb::default()),
            Err(EffectError::WrongKind)
        );
        let out = mix_left(&engine, 4000, 96_000);
        assert!(out[0] > 0.7, "not cut off: {}", out[0]);
        assert_eq!(out[1920..], [0.0; 2080]);

        // The effect is switched off, and then removed.
        // The bus is then the same as a bus with no effect.
        engine.play_looping_on(bus, clip, VoicePosition::Fixed, 1.0);
        assert_eq!(engine.set_effect_enabled(id, false), Ok(()));
        assert_eq!(mix_left(&engine, 4000, 96_000)[500..], ramp[500..]);
        assert_eq!(engine.remove_effect(id), Ok(()));
        assert_eq!(mix_left(&engine, 4000, 96_000), ramp);
        assert_eq!(engine.remove_effect(id), Err(EffectError::UnknownEffect));
        assert_eq!(
            engine.set_effect_enabled(id, true),
            Err(EffectError::UnknownEffect)
        );
    }

    #[test]
    fn a_limiter_on_the_master_keeps_a_loud_mix_under_its_ceiling() {
        let engine = AudioEngine::with_device_at(48_000);
        let limiter = Limiter {
            ceiling_db: -6.0,
            ..Limiter::default()
        };
        engine.add_effect(BusId::MASTER, limiter).unwrap();
        // Eight voices at 0.3 give a sum of 2.4, and the ceiling is half of full scale.
        let clip = Arc::new(Clip {
            samples: vec![0.3; 4800],
            sample_rate: 48_000,
            channels: 1,
        });
        for _ in 0..8 {
            engine.play_looping(clip.clone(), VoicePosition::Fixed, 1.0);
        }
        let out = mix_left(&engine, 4800, 48_000);
        let ceiling = 10f32.powf(-6.0 / 20.0);
        assert!(out.iter().all(|&sample| sample <= ceiling));
        // The output is held at the ceiling, and it is not clipped to a value under the ceiling.
        assert!((out[4799] - ceiling).abs() < 1e-6);
    }

    #[test]
    fn without_an_output_device_effects_are_made_all_the_same() {
        struct Held(#[allow(dead_code)] Arc<()>);
        impl Processor for Held {
            fn process(&mut self, _: &mut [f32]) {}
        }

        let engine = AudioEngine::without_output();
        let bus = engine.create_bus(BusId::MASTER).unwrap();
        let filter = engine.add_effect(bus, Filter::low_pass(800.0)).unwrap();
        for n in 0..1000 {
            let moving = Filter::low_pass(800.0 + n as f32);
            assert_eq!(engine.set_effect(filter, moving), Ok(()));
        }
        assert_eq!(
            engine.set_effect(filter, Compressor::default()),
            Err(EffectError::WrongKind)
        );
        assert_eq!(engine.set_effect_enabled(filter, false), Ok(()));

        // Nothing will ever run the effect, so the effect is dropped here, immediately.
        let held = Arc::new(());
        let custom = engine
            .add_custom_effect(bus, Box::new(Held(held.clone())))
            .unwrap();
        assert_eq!(Arc::strong_count(&held), 1);
        assert_eq!(engine.remove_effect(custom), Ok(()));

        assert_eq!(engine.remove_bus(bus), Ok(()));
        assert_eq!(
            engine.remove_effect(filter),
            Err(EffectError::UnknownEffect)
        );
        assert_eq!(
            engine.add_effect(bus, Reverb::default()),
            Err(EffectError::UnknownBus)
        );
        assert_eq!(engine.control.lock().unwrap().pending_command_count(), 0);
    }

    /// A tenth of a second, at 44.1 kHz, of a 10 kHz tone.
    /// The tone is added to a constant 0.5, so that no frame of the tone is zero.
    /// The tone is 4410 frames long, which is a whole number of periods of the tone, so the tone loops as one continuous tone.
    fn tone_at_44k() -> Vec<f32> {
        (0..4410).map(|n| tone_at(n as f64 / 44_100.0)).collect()
    }

    fn tone_at(seconds: f64) -> f32 {
        0.5 + 0.25 * (std::f64::consts::TAU * 10_000.0 * seconds).sin() as f32
    }

    /// Does the work of the callback of the device.
    /// Returns the left channel of `frames` stereo frames, mixed at `rate`.
    fn mix_left(engine: &AudioEngine, frames: usize, rate: u32) -> Vec<f32> {
        let mut out = vec![0.0; frames * 2];
        engine
            .offline
            .as_ref()
            .expect("an engine made with a stand-in device")
            .lock()
            .unwrap()
            .fill_buffer(&mut out, 2, rate);
        out.chunks(2).map(|frame| frame[0]).collect()
    }

    #[test]
    fn an_engine_the_program_plays_gives_its_sound_to_whoever_asks() {
        let engine = AudioEngine::offline(48_000);
        assert!(engine.has_output_device());
        assert_eq!(engine.device_sample_rate(), Some(48_000));
        engine.set_profiling(true);
        let ramp = Arc::new(Clip {
            samples: (0..48_000).map(|i| i as f32 / 48_000.0).collect(),
            sample_rate: 48_000,
            channels: 1,
        });
        engine.play_one_shot(ramp.clone(), VoicePosition::Fixed, 1.0);

        // The sound is stereo, with left and right samples in turn, from the point where the sound starts.
        let mut sound = vec![9.0; 2000];
        engine.render(&mut sound);
        for (frame, pair) in sound.chunks(2).enumerate() {
            let expected = frame as f32 / 48_000.0;
            assert!((pair[0] - expected).abs() < 1e-6, "frame {frame}");
            assert_eq!(pair[0], pair[1], "frame {frame}");
        }
        // The next render continues from the point where the last render ended, for any size that the caller asks for.
        // The samples that do not make a full frame are silence.
        let mut sound = vec![9.0; 7];
        engine.render(&mut sound);
        for (frame, pair) in sound.chunks_exact(2).enumerate() {
            let expected = (1000 + frame) as f32 / 48_000.0;
            assert!((pair[0] - expected).abs() < 1e-6, "frame {frame}");
        }
        assert_eq!(sound[6], 0.0);
        engine.render(&mut []);
        assert_eq!(engine.active_voice_count(), 1);

        // A change that the caller asks of the engine takes effect at the start of the next render.
        engine.set_bus_gain(BusId::MASTER, 0.0);
        let mut sound = vec![9.0; 96_000];
        engine.render(&mut sound);
        assert!(sound[0].abs() > 0.01);
        assert_eq!(sound[95_999], 0.0);
        // The ramp has reached its end, and the profile counts the time that the rendering took.
        assert_eq!(engine.active_voice_count(), 0);
        let profile = engine.profile();
        assert_eq!(profile.buffers, 4);
        assert_eq!(profile.buffer_frames, 48_000);
        assert_eq!(profile.sample_rate, Some(48_000));
    }

    #[test]
    fn an_engine_the_program_plays_is_at_a_rate_there_can_be() {
        for (asked, is) in [
            (0, 8_000),
            (7_999, 8_000),
            (8_000, 8_000),
            (44_100, 44_100),
            (384_000, 384_000),
            (384_001, 384_000),
            (u32::MAX, 384_000),
        ] {
            let engine = AudioEngine::offline(asked);
            assert_eq!(engine.device_sample_rate(), Some(is), "{asked}");
        }
        assert_eq!(MIN_OFFLINE_SAMPLE_RATE, 8_000);
        assert_eq!(MAX_OFFLINE_SAMPLE_RATE, 384_000);
        // A clip at another sample rate is converted to the sample rate of the engine, in the same way as for a device.
        // So one second of the clip is one second of sound.
        let engine = AudioEngine::offline(16_000);
        let clip = Arc::new(Clip {
            samples: vec![0.5; 8_000],
            sample_rate: 8_000,
            channels: 1,
        });
        engine.play_one_shot(clip, VoicePosition::Fixed, 1.0);
        let mut sound = vec![0.0; 2 * 15_000];
        engine.render(&mut sound);
        assert!((sound[2 * 8_000] - 0.5).abs() < 0.01);
        assert_eq!(engine.active_voice_count(), 1);
        let mut sound = vec![0.0; 2 * 2_000];
        engine.render(&mut sound);
        assert_eq!(engine.active_voice_count(), 0);
    }

    #[test]
    fn an_engine_that_something_else_plays_renders_silence() {
        let engine = AudioEngine::without_output();
        let clip = Arc::new(Clip {
            samples: vec![0.5; 4_800],
            sample_rate: 48_000,
            channels: 1,
        });
        engine.play_looping(clip, VoicePosition::Fixed, 1.0);
        let mut sound = vec![9.0; 513];
        engine.render(&mut sound);
        assert!(sound.iter().all(|&sample| sample == 0.0));
        engine.set_profiling(true);
        assert_eq!(engine.profile().buffers, 0);
    }

    #[test]
    fn without_an_output_device_no_clip_is_converted() {
        let engine = AudioEngine::without_output();
        assert_eq!(engine.device_sample_rate(), None);
        let clip = Arc::new(Clip {
            samples: tone_at_44k(),
            sample_rate: 44_100,
            channels: 1,
        });
        engine.prepare_clip(&clip, true);
        engine.play_one_shot(clip, VoicePosition::Fixed, 1.0);
        assert_eq!(engine.prepared.len(), 0);
    }

    #[test]
    fn a_clip_at_another_rate_reaches_the_mixer_already_at_the_devices() {
        let engine = AudioEngine::with_device_at(48_000);
        assert_eq!(engine.device_sample_rate(), Some(48_000));
        let clip = Arc::new(Clip {
            samples: tone_at_44k(),
            sample_rate: 44_100,
            channels: 1,
        });
        engine.play_looping(clip.clone(), VoicePosition::Fixed, 1.0);

        // After two and a half loops, the output is still the tone, also at the points where the loop starts again.
        let out = mix_left(&engine, 12_000, 48_000);
        for (n, &value) in out.iter().enumerate() {
            let error = (value - tone_at(n as f64 / 48_000.0)).abs();
            assert!(error < 1e-4, "frame {n}: off by {error}");
        }
        // The output is also equal to the converted clip, frame by frame.
        // This shows that the mixer copied the converted clip.
        // If the mixer had read the 44.1 kHz original between the frames of the original, some values would be rounded differently.
        let whole = Some((0, clip.frame_count()));
        let converted = engine.prepared.get(&clip, whole, 48_000).0;
        assert_eq!(converted.sample_rate, 48_000);
        assert_eq!(converted.frame_count(), 4800);
        for (n, &value) in out.iter().enumerate() {
            assert_eq!(value, converted.samples[n % 4800], "frame {n}");
        }
    }

    #[test]
    fn a_clip_is_converted_once_however_often_it_is_played() {
        let engine = AudioEngine::with_device_at(48_000);
        let clip = Arc::new(Clip {
            samples: tone_at_44k(),
            sample_rate: 44_100,
            channels: 1,
        });
        engine.prepare_clip(&clip, false);
        assert_eq!(engine.prepared.len(), 1);
        for _ in 0..10 {
            engine.play_one_shot(clip.clone(), VoicePosition::Fixed, 0.1);
        }
        assert_eq!(engine.prepared.len(), 1);

        // A clip at the sample rate of the device is played without any change.
        let native = Arc::new(Clip {
            samples: vec![0.1; 480],
            sample_rate: 48_000,
            channels: 1,
        });
        engine.play_one_shot(native, VoicePosition::Fixed, 0.1);
        assert_eq!(engine.prepared.len(), 1);
    }

    /// A [`FrameSource`] that gives out [`tone_at_44k`], 200 frames at a time.
    struct Tone {
        samples: Vec<f32>,
        next: usize,
    }

    impl FrameSource for Tone {
        fn sample_rate(&self) -> u32 {
            44_100
        }
        fn channels(&self) -> u16 {
            1
        }
        fn next_frames(&mut self) -> Result<Option<Vec<f32>>, AudioError> {
            if self.next >= self.samples.len() {
                return Ok(None);
            }
            let end = (self.next + 200).min(self.samples.len());
            let frames = self.samples[self.next..end].to_vec();
            self.next = end;
            Ok(Some(frames))
        }
        fn rewind(&mut self) {
            self.next = 0;
        }
    }

    /// Mixes until `done` returns true for a buffer, and returns the number of frames that were heard until then.
    /// The feeder thread of a stream writes when the system lets the feeder thread run, so nobody can know how long this takes.
    fn mix_until(engine: &AudioEngine, mut done: impl FnMut(&[f32]) -> bool) -> usize {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
        let mut heard = 0;
        loop {
            assert!(std::time::Instant::now() < deadline, "never came");
            let out = mix_left(engine, 256, 48_000);
            heard += out.iter().filter(|&&sample| sample != 0.0).count();
            if done(&out) {
                return heard;
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }

    /// A sound for an event.
    /// The sound is a constant 0.25, it is a tenth of a second long, and it counts how many times it is opened.
    fn steady_stream() -> (StreamSound, Arc<std::sync::atomic::AtomicUsize>) {
        let opened = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let count = opened.clone();
        let sound = StreamSound::new(move || {
            count.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Ok(Box::new(Tone {
                samples: vec![0.25; 4410],
                next: 0,
            }))
        });
        (sound, opened)
    }

    /// A [`FrameSource`] whose sample number `n` is `n / 262144`, so that a sample says where in the sound it was.
    struct Ramp {
        frames: u32,
        next: u32,
        sample_rate: u32,
        says_its_length: bool,
    }

    impl Ramp {
        fn of(frames: u32, sample_rate: u32) -> Self {
            Self {
                frames,
                next: 0,
                sample_rate,
                says_its_length: false,
            }
        }
    }

    impl FrameSource for Ramp {
        fn sample_rate(&self) -> u32 {
            self.sample_rate
        }
        fn channels(&self) -> u16 {
            2
        }
        fn next_frames(&mut self) -> Result<Option<Vec<f32>>, AudioError> {
            let end = (self.next + 100).min(self.frames);
            let run: Vec<f32> = (self.next..end)
                .flat_map(|n| [n as f32 / 262_144.0; 2])
                .collect();
            self.next = end;
            Ok(Some(run).filter(|run| !run.is_empty()))
        }
        fn rewind(&mut self) {
            self.next = 0;
        }
        fn frame_count(&self) -> Option<u64> {
            self.says_its_length.then_some(u64::from(self.frames))
        }
    }

    /// Mixes one buffer of an engine at 48 000 Hz that plays one ramp and nothing else.
    /// Returns the last sample that was heard, as the number of its frame in the ramp.
    fn last_frame(engine: &AudioEngine) -> Option<f64> {
        let out = mix_left(engine, 256, 48_000);
        let last = out.iter().rev().find(|&&sample| sample != 0.0)?;
        Some(f64::from(*last) * 262_144.0)
    }

    #[test]
    fn a_voice_says_how_far_it_has_come_through_a_clip() {
        let engine = AudioEngine::offline(48_000);
        // One second.
        let clip = Arc::new(Clip {
            samples: vec![0.5; 48_000],
            sample_rate: 48_000,
            channels: 1,
        });
        let mix = |frames: usize| engine.render(&mut vec![0.0; 2 * frames]);
        let at = |voice| engine.voice_progress(voice).unwrap().position;
        let world = engine.create_bus(BusId::MASTER).unwrap();
        let fixed = VoicePosition::Fixed;
        let voice = engine.play_one_shot_on(world, clip.clone(), fixed, 1.0);
        let unheard = engine.play_one_shot_on(world, clip.clone(), fixed, 0.0);
        let fast = engine.play_clip_with(
            clip.clone(),
            Playback {
                bus: world,
                pitch: 2.0,
                looping: true,
                ..Playback::default()
            },
        );
        // Before the first buffer, the voice is at its start, and its length is known.
        let start = VoiceProgress {
            position: 0.0,
            length: Some(1.0),
        };
        assert_eq!(engine.voice_progress(voice), Some(start));
        mix(12_000);
        assert_eq!((at(voice), at(unheard), at(fast)), (0.25, 0.25, 0.5));
        // On pause, the voices stay where they are.
        engine.set_bus_paused(world, true);
        mix(480);
        let held = at(voice);
        assert!((0.25..0.27).contains(&held), "{held}");
        mix(12_000);
        assert_eq!(at(voice), held);
        engine.set_bus_paused(world, false);
        mix(12_000);
        assert!((at(voice) - held - 0.25).abs() < 0.01);
        // The loop went back to its start: 1.0 seconds of it were played, and a little more.
        assert!(at(fast) < 0.1, "{}", at(fast));
        assert_eq!(engine.voice_progress(fast).unwrap().length, Some(1.0));
        // After its end, a voice has no progress any more, and a voice that never was has none either.
        mix(48_000);
        assert_eq!(engine.voice_progress(voice), None);
        assert_eq!(engine.voice_progress(VoiceId::new()), None);
        let deaf = AudioEngine::without_output();
        let voice = deaf.play_one_shot(clip, fixed, 1.0);
        assert_eq!(deaf.voice_progress(voice), None);

        // A clip that the engine converts to its own rate is still told in seconds of the recording.
        let clip = Arc::new(Clip {
            samples: vec![0.5; 22_050],
            sample_rate: 22_050,
            channels: 1,
        });
        let voice = engine.play_one_shot(clip, fixed, 1.0);
        mix(12_000);
        let progress = engine.voice_progress(voice).unwrap();
        assert!((progress.position - 0.25).abs() < 1e-9, "{progress:?}");
        assert!(
            (progress.length.unwrap() - 1.0).abs() < 1e-3,
            "{progress:?}"
        );
    }

    #[test]
    fn a_stream_that_loops_says_where_it_is_in_its_lap() {
        let engine = AudioEngine::with_device_at(48_000);
        // The lap is not a whole number of buffers, and not a whole number of runs of the source.
        let lap = 7_321;
        let voice = engine.play_stream(Ramp::of(lap, 48_000), VoicePosition::Fixed, true, 1.0);
        let (mut laps, mut before) = (0, 0.0);
        mix_until_ramp(&engine, |frame| {
            let progress = engine.voice_progress(voice).unwrap();
            // The playhead is on the frame after the last frame that was heard.
            let expected = (frame + 1.0) % f64::from(lap);
            let position = progress.position * 48_000.0;
            assert!(
                (position - expected).abs() < 1e-3,
                "{position}, not {expected}"
            );
            laps += u32::from(position < before);
            before = position;
            let length = progress.length.map(|length| (length * 48_000.0).round());
            assert!(laps == 0 || length == Some(f64::from(lap)), "{length:?}");
            laps == 5
        });
    }

    /// A clip whose sample number `n` is `(n + 1) / 262144`, so that a sample says which frame it is, and no sample is silence.
    fn numbered(frames: u32) -> Arc<Clip> {
        Arc::new(Clip {
            samples: (1..=frames).map(|n| n as f32 / 262_144.0).collect(),
            sample_rate: 48_000,
            channels: 1,
        })
    }

    /// The same sound as [`numbered`], decoded while it plays.
    struct Numbered {
        frames: u32,
        next: u32,
        /// The number of times that the source was sent to a place, if it knows how to go there.
        seeks: Option<Arc<std::sync::atomic::AtomicUsize>>,
    }

    impl FrameSource for Numbered {
        fn sample_rate(&self) -> u32 {
            48_000
        }
        fn channels(&self) -> u16 {
            // Three channels, so that a run can be cut in the middle of a frame.
            3
        }
        fn next_frames(&mut self) -> Result<Option<Vec<f32>>, AudioError> {
            let end = (self.next + 777).min(self.frames);
            // The third channel of a Vorbis stream is the right side, and the second is the middle.
            let run: Vec<f32> = (self.next + 1..=end)
                .flat_map(|n| [n as f32 / 262_144.0, 0.0, 0.0])
                .collect();
            self.next = end;
            Ok(Some(run).filter(|run| !run.is_empty()))
        }
        fn rewind(&mut self) {
            self.next = 0;
        }
        fn seek(&mut self, frame: u64) -> u64 {
            let Some(seeks) = &self.seeks else {
                self.rewind();
                return 0;
            };
            seeks.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            // To a place that is a little before.
            self.next = frame.min(u64::from(self.frames)).saturating_sub(100) as u32;
            u64::from(self.next)
        }
    }

    fn numbered_stream(frames: u32) -> Numbered {
        Numbered {
            frames,
            next: 0,
            seeks: None,
        }
    }

    /// Mixes until at least `count` frames were heard, and returns the number of each frame that was heard.
    /// `scale` is what the engine makes of a sample of 1.
    fn frames_heard(engine: &AudioEngine, count: usize, scale: f32) -> Vec<u32> {
        let mut heard = Vec::new();
        mix_until(engine, |out| {
            let sounding = out.iter().filter(|&&sample| sample != 0.0);
            heard.extend(sounding.map(|sample| (sample / scale * 262_144.0).round() as u32 - 1));
            heard.len() >= count || engine.active_voice_count() == 0
        });
        heard
    }

    /// The number of each frame that a sound of `frames` frames plays from frame `start`.
    /// `lap` is the part that repeats, if the sound loops.
    fn path(start: u32, frames: u32, lap: Option<(u32, u32)>, count: usize) -> Vec<u32> {
        let mut at = start;
        let mut path = Vec::new();
        while path.len() < count {
            match lap {
                Some((from, to)) if at >= to => at = from + (at - from) % (to - from),
                None if at >= frames => break,
                _ => {}
            }
            path.push(at);
            at += 1;
        }
        path
    }

    #[test]
    fn a_sound_starts_where_it_is_told_and_repeats_only_its_region() {
        let time = |frame: u32| f64::from(frame) / 48_000.0;
        let region = |start, end: Option<u32>| LoopRegion {
            start: time(start),
            end: end.map(time),
        };
        // How three channels are folded down to the left side, which has only the first of them here.
        let scale = {
            let engine = AudioEngine::offline(48_000);
            engine.play_stream(numbered_stream(1), VoicePosition::Fixed, false, 1.0);
            let mut scale = 0.0;
            mix_until(&engine, |out| {
                scale = out.iter().copied().fold(0.0, f32::max) * 262_144.0;
                scale != 0.0
            });
            scale
        };
        // The start, the region if the sound loops, and the lap that is expected.
        let cases = [
            (0, None, None),
            (4000, None, None),
            (4999, None, None),
            (0, Some(None), Some((0, 5000))),
            (3000, Some(None), Some((0, 5000))),
            (0, Some(Some(region(1234, None))), Some((1234, 5000))),
            (0, Some(Some(region(1234, Some(2001)))), Some((1234, 2001))),
            (
                1500,
                Some(Some(region(1234, Some(2001)))),
                Some((1234, 2001)),
            ),
            // A start after the end of the region is a place in a later lap.
            (
                4000,
                Some(Some(region(1234, Some(2001)))),
                Some((1234, 2001)),
            ),
            // A lap that is shorter than a buffer, and a lap of one frame.
            (0, Some(Some(region(700, Some(760)))), Some((700, 760))),
            (0, Some(Some(region(700, Some(701)))), Some((700, 701))),
            // An end after the end of the sound, and a region that holds nothing.
            (0, Some(Some(region(1234, Some(9000)))), Some((1234, 5000))),
            (0, Some(Some(region(2000, Some(1000)))), Some((0, 5000))),
            (0, Some(Some(region(8000, None))), Some((0, 5000))),
        ];
        for (start, looping, lap) in cases {
            let playback = Playback {
                start: time(start),
                looping: looping.is_some(),
                loop_region: looping.flatten(),
                ..Playback::default()
            };
            let expected = path(start, 5000, lap, 12_000);
            let engine = AudioEngine::offline(48_000);
            let voice = engine.play_clip_with(numbered(5000), playback);
            let position = engine.voice_progress(voice).unwrap().position;
            assert!((position - time(expected[0])).abs() < 1e-9, "{playback:?}");
            let heard = frames_heard(&engine, 12_000, 1.0);
            let both = heard.len().min(expected.len());
            assert!(heard[..both] == expected[..both], "clip, {playback:?}");
            assert!(both == expected.len() || heard.len() >= 12_000);

            let engine = AudioEngine::offline(48_000);
            let voice = engine.play_stream_with(numbered_stream(5000), playback);
            let position = engine.voice_progress(voice).unwrap().position;
            assert!((position - time(expected[0])).abs() < 1e-9, "{playback:?}");
            let heard = frames_heard(&engine, 12_000, scale);
            let both = heard.len().min(expected.len());
            assert!(heard[..both] == expected[..both], "stream, {playback:?}");
            assert_eq!(both, expected.len());
        }
        // A start that is not a time is the start of the sound.
        for start in [f64::NAN, f64::INFINITY, -1.0] {
            let engine = AudioEngine::offline(48_000);
            let playback = Playback {
                start,
                ..Playback::default()
            };
            engine.play_clip_with(numbered(300), playback);
            assert_eq!(frames_heard(&engine, 300, 1.0), path(0, 300, None, 300));
        }
    }

    #[test]
    fn a_place_that_is_out_of_all_reason_ends_the_sound_or_is_in_its_loop() {
        for seconds in [11.0, 1e14, 1e300, f64::MAX] {
            for (pitch, looping, sample_rate) in [
                (1.0, false, 48_000),
                (2.0, false, 48_000),
                (0.3, false, 44_100),
                (2.0, true, 48_000),
                (1.0, true, 44_100),
            ] {
                let clip = Arc::new(Clip {
                    samples: vec![0.5; 4800],
                    sample_rate,
                    channels: 1,
                });
                let playback = Playback {
                    pitch,
                    looping,
                    ..Playback::default()
                };
                let engine = AudioEngine::offline(48_000);
                let started = Playback {
                    start: seconds,
                    ..playback
                };
                let started = engine.play_clip_with(clip.clone(), started);
                let sent = engine.play_clip_with(clip, playback);
                for _ in 0..3 {
                    engine.render(&mut [0.0; 1024]);
                    engine.seek(sent, seconds);
                }
                engine.render(&mut [0.0; 1024]);
                for voice in [started, sent] {
                    let progress = engine.voice_progress(voice);
                    assert_eq!(progress.is_some(), looping, "{seconds}, {playback:?}");
                    assert!(progress.is_none_or(|p| p.position <= p.length.unwrap()));
                }
            }
        }
    }

    #[test]
    fn an_event_repeats_the_region_that_it_says() {
        let region = LoopRegion {
            start: 1234.0 / 48_000.0,
            end: Some(2001.0 / 48_000.0),
        };
        let stream = StreamSound::new(|| Ok(Box::new(Ramp::of(5000, 48_000))));
        for (sound, first) in [
            (EventSound::from(numbered(5000)), 0),
            // (The first sample of this ramp is 0, so the first frame that is heard is the second one.)
            (EventSound::from(stream), 1),
        ] {
            let engine = AudioEngine::offline(48_000);
            let event = engine.create_event(Event {
                looping: true,
                loop_region: Some(region),
                ..Event::new([sound])
            });
            engine.post_event(event, VoicePosition::Fixed);
            let heard: Vec<u32> = frames_heard(&engine, 5000, 1.0)
                .into_iter()
                .map(|frame| frame + first)
                .collect();
            let expected = path(first, 5000, Some((1234, 2001)), heard.len());
            assert!(heard == expected);
        }
    }

    #[test]
    fn a_voice_goes_to_another_place_in_its_sound() {
        let time = |frame: u32| f64::from(frame) / 48_000.0;
        let seeks = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        // A clip, a stream that goes back to its start each time, and a stream that knows how to go to a place.
        for kind in 0..3 {
            let engine = AudioEngine::offline(48_000);
            let playback = Playback {
                looping: true,
                loop_region: Some(LoopRegion {
                    start: time(20_000),
                    end: Some(time(150_000)),
                }),
                ..Playback::default()
            };
            let voice = match kind {
                0 => engine.play_clip_with(numbered(200_000), playback),
                _ => engine.play_stream_with(
                    Numbered {
                        seeks: (kind == 2).then(|| seeks.clone()),
                        ..numbered_stream(200_000)
                    },
                    playback,
                ),
            };
            // Before the first buffer, the voice goes there without playing its start.
            engine.seek(voice, time(5000));
            let position = || engine.voice_progress(voice).unwrap().position * 48_000.0;
            // The place that was asked for, and the place where it is in the loop.
            for (asked, place) in [
                (5000, 5000),
                (100_000, 100_000),
                (100, 100),
                (149_990, 149_990),
                (150_000, 20_000),
                (180_000, 50_000),
                (0, 0),
            ] {
                engine.seek(voice, time(asked));
                // A second seek takes the place of the first.
                if asked == 100 {
                    engine.seek(voice, time(70_000));
                    engine.seek(voice, time(asked));
                }
                // The old place fades out for one buffer.
                // Then, in one buffer or later, the new place comes up from silence.
                // (The first time, there is no old place, and this buffer already plays the new one.)
                let out = mix_left(&engine, 256, 48_000);
                let sounding = out.iter().filter(|&&sample| sample != 0.0).count();
                let mut frames = if asked == 5000 { sounding } else { 0 };
                while frames < 2000 {
                    let out = mix_left(&engine, 256, 48_000);
                    let sounding = out.iter().filter(|&&sample| sample != 0.0).count() as u32;
                    if sounding == 0 {
                        std::thread::sleep(std::time::Duration::from_millis(1));
                    }
                    // The first frame that comes up from silence has a gain of almost nothing, but it counts.
                    frames += sounding as usize;
                }
                let lap = Some((20_000, 150_000));
                let expected = path(place, 200_000, lap, frames + 1)[frames];
                assert!(
                    (position() - f64::from(expected)).abs() < 1e-3,
                    "kind {kind}, {asked}: {} and not {expected}",
                    position()
                );
                // And this is really the place that is heard.
                // (A stream can be late in any buffer, so this waits for a buffer that is heard to its end.)
                let mut out = Vec::new();
                mix_until(&engine, |mixed| {
                    out = mixed.to_vec();
                    out[254] != 0.0 && out[255] != 0.0
                });
                let ratio = out[255] / out[254];
                let last = f64::from(ratio / (ratio - 1.0));
                let heard = position();
                assert!((last / heard - 1.0).abs() < 0.1, "{last}, {heard}");
            }
            // Times that are not times are ignored.
            let before = position();
            engine.seek(voice, f64::NAN);
            engine.seek(voice, f64::INFINITY);
            let out = mix_left(&engine, 256, 48_000);
            let sounding = out.iter().filter(|&&sample| sample != 0.0).count();
            assert!((position() - before - sounding as f64).abs() < 1e-3);
            // On a bus on pause, the voice goes there at once and waits.
            engine.set_bus_paused(BusId::MASTER, true);
            engine.render(&mut [0.0; 1024]);
            engine.seek(voice, time(60_000));
            engine.render(&mut [0.0; 1024]);
            assert_eq!(position(), 60_000.0);
            engine.set_bus_paused(BusId::MASTER, false);
            mix_until(&engine, |out| out[0] != 0.0);
            assert!((60_000.0..61_000.0).contains(&position()), "{}", position());
        }
        assert!(seeks.load(std::sync::atomic::Ordering::Relaxed) >= 7);
    }

    #[test]
    fn a_sound_that_is_almost_over_can_go_back_and_a_place_past_its_end_ends_it() {
        for streamed in [false, true] {
            let engine = AudioEngine::offline(48_000);
            // Shorter than what the feeder decodes ahead, so the feeder comes to the end at once.
            let voice = if streamed {
                engine.play_stream(numbered_stream(20_000), VoicePosition::Fixed, false, 1.0)
            } else {
                engine.play_one_shot(numbered(20_000), VoicePosition::Fixed, 1.0)
            };
            let position = || {
                let progress = engine.voice_progress(voice);
                progress.map(|progress| progress.position * 48_000.0)
            };
            for _ in 0..3 {
                mix_until(&engine, |_| position().unwrap() > 18_000.0);
                engine.seek(voice, 0.0);
                engine.render(&mut [0.0; 512]);
                assert!(position().unwrap() < 1000.0);
            }
            assert_eq!(engine.ended_voices(), []);
            mix_until(&engine, |_| position().unwrap() > 1000.0);
            engine.seek(voice, 10.0);
            mix_until(&engine, |_| !engine.is_voice_active(voice));
            let why = engine.ended_voices()[0].why;
            assert_eq!(why, EndReason::Finished);
            // A voice that has ended does not come back.
            engine.seek(voice, 0.0);
            engine.render(&mut [0.0; 512]);
            assert!(!engine.is_voice_active(voice));
        }
    }

    #[test]
    fn an_introduction_and_its_loop_are_one_sound_at_another_rate_too() {
        // A tone of 441 Hz at 44 100 Hz: one period is 100 frames, so a loop of whole periods is the same tone for ever.
        let tone = |n: usize| (n as f32 * std::f32::consts::TAU / 100.0).sin() * 0.5;
        let samples: Vec<f32> = (0..44_100).map(tone).collect();
        let playback = Playback {
            looping: true,
            loop_region: Some(LoopRegion {
                start: 1025.0 / 44_100.0,
                end: Some(9025.0 / 44_100.0),
            }),
            ..Playback::default()
        };
        for streamed in [false, true] {
            let engine = AudioEngine::offline(48_000);
            let samples = samples.clone();
            if streamed {
                engine.play_stream_with(Tone { samples, next: 0 }, playback);
            } else {
                let clip = Clip {
                    samples,
                    sample_rate: 44_100,
                    channels: 1,
                };
                engine.play_clip_with(Arc::new(clip), playback);
            }
            let mut heard: Vec<f32> = Vec::new();
            mix_until(&engine, |out| {
                // A stream can start late, and then it is silent before its first frame.
                // It can also be late later, and it then goes on from the same frame.
                heard.extend(out.iter().filter(|&&sample| !streamed || sample != 0.0));
                heard.len() > 40_000
            });
            // Four laps, each of them longer than eight thousand frames.
            // The first frames come after silence, so they are not the tone yet.
            let first = heard.iter().position(|&sample| sample != 0.0).unwrap();
            let mut worst = 0.0f32;
            for (n, &sample) in heard.iter().enumerate().skip(first + 50) {
                // (The first frame of the tone is 0, and it is the frame before `first` or `first` itself.)
                let near = |start: usize| {
                    let phase = (n - start) as f64 * 441.0 / 48_000.0;
                    ((phase * std::f64::consts::TAU).sin() * 0.5) as f32 - sample
                };
                worst = worst.max(near(first).abs().min(near(first - first.min(1)).abs()));
            }
            // A clip is stretched to a whole number of frames, which moves it by less than one frame in a lap.
            let allowed = if streamed { 1e-3 } else { 0.1 };
            assert!(worst < allowed, "streamed {streamed}: {worst}");
            // And there is no jump anywhere: the tone never changes by more than its steepest slope.
            let steepest = 0.5 * std::f32::consts::TAU * 441.0 / 48_000.0;
            let jump = heard[first + 50..]
                .windows(2)
                .map(|pair| (pair[1] - pair[0]).abs())
                .fold(0.0, f32::max);
            assert!(jump < 1.02 * steepest, "{jump}, {steepest}");
        }
    }

    /// Mixes until `done` returns true for the last frame of a buffer in which something was heard (see [`last_frame`]).
    fn mix_until_ramp(engine: &AudioEngine, mut done: impl FnMut(f64) -> bool) {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
        while !last_frame(engine).is_some_and(&mut done) {
            assert!(std::time::Instant::now() < deadline, "never came");
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }

    #[test]
    fn the_length_of_a_stream_is_what_its_source_says_or_what_was_decoded() {
        let engine = AudioEngine::with_device_at(48_000);
        // Three seconds, which is more than the feeder decodes ahead.
        let play = |ramp| engine.play_stream(ramp, VoicePosition::Fixed, false, 1.0);
        let voice = play(Ramp {
            says_its_length: true,
            ..Ramp::of(3 * 22_050, 22_050)
        });
        let progress = engine.voice_progress(voice).unwrap();
        assert_eq!((progress.position, progress.length), (0.0, Some(3.0)));
        engine.stop(voice);
        mix_until(&engine, |_| !engine.is_voice_active(voice));

        // The other source does not say it, so the length is known when the feeder has come to the end.
        let voice = play(Ramp::of(3 * 48_000, 48_000));
        assert_eq!(engine.voice_progress(voice).unwrap().length, None);
        let mut learned_at = None;
        mix_until_ramp(&engine, |frame| {
            let progress = engine.voice_progress(voice).unwrap();
            assert!((progress.position * 48_000.0 - frame - 1.0).abs() < 0.1);
            if progress.length.is_some() {
                assert_eq!(progress.length, Some(3.0));
                learned_at.get_or_insert(progress.position);
            }
            progress.position > 2.9
        });
        // The feeder is about one second ahead of what is heard.
        let learned_at = learned_at.expect("the length is known before the end");
        assert!(learned_at > 1.5, "{learned_at}");

        // An Ogg Vorbis file says its length, and it is the length of the clip that the same file gives.
        let file = include_bytes!("../tests/fixtures/stereo_22k_libvorbis_q4.ogg");
        let clip = parse_ogg_vorbis(file).unwrap();
        let stream = open_ogg_vorbis(file).unwrap();
        assert_eq!(stream.frame_count(), Some(clip.frame_count() as u64));
        // An event that plays this file knows it too, before anything is decoded.
        let event = engine.create_event(Event::new([StreamSound::from(stream)]));
        let voice = engine.post_event(event, VoicePosition::Fixed);
        let length = engine.voice_progress(voice).unwrap().length;
        assert_eq!(length, Some(clip.frame_count() as f64 / 22_050.0));
    }

    #[test]
    fn what_moves_is_heard_higher_or_lower_through_the_engine() {
        let engine = AudioEngine::with_device_at(48_000);
        // A ramp that is two seconds long, placed a hundred units ahead.
        // The speed at which a voice goes through the ramp is the slope of the ramp in the output.
        let frames = 96_000;
        let ramp = Arc::new(Clip {
            samples: (0..frames).map(|n| n as f32 / frames as f32).collect(),
            sample_rate: 48_000,
            channels: 1,
        });
        let ahead = Position::new(100.0, 0.0, 0.0);
        let gain = spatial::spatialize(&Listener::default(), ahead, &Attenuation::default()).0;
        // The speed after it has become stable, a thousand frames later.
        let speed = || {
            mix_left(&engine, 1000, 48_000);
            let out = mix_left(&engine, 201, 48_000);
            (out[200] - out[0]) * frames as f32 / gain / 200.0
        };
        let near = |heard: f32, expected: f32| {
            assert!((heard - expected).abs() < 0.005, "{heard}, not {expected}");
        };
        let closing = Velocity::new(-34.3, 0.0, 0.0);

        // A voice that starts with a velocity, or a voice that receives a velocity later.
        let moving = Playback {
            position: VoicePosition::Moving(ahead, closing),
            ..Playback::default()
        };
        let voice = engine.play_clip_with(ramp.clone(), moving);
        near(speed(), 1.0 / 0.9);
        engine.set_voice_velocity(voice, [34.3, 0.0, 0.0]);
        near(speed(), 1.0 / 1.1);
        engine.update_voice_position(voice, [-100.0, 0.0, 0.0]);
        near(speed(), 1.0 / 0.9);
        // Sound that travels at another speed, or at a value that is not a speed the engine can use.
        engine.set_speed_of_sound(68.6);
        near(speed(), 2.0);
        engine.set_speed_of_sound(f32::INFINITY);
        near(speed(), 1.0);
        engine.set_speed_of_sound(DEFAULT_SPEED_OF_SOUND);
        engine.stop(voice);
        mix_left(&engine, 480, 48_000);

        // An emitter, and the sound that is posted on the emitter.
        let event = engine.create_event(Event::new([ramp]));
        let car = engine.create_emitter(ahead);
        engine.set_emitter_velocity(car, closing);
        let voice = engine.post_event_on(car, event);
        near(speed(), 1.0 / 0.9);
        engine.set_emitter_velocity(car, Velocity::ZERO);
        near(speed(), 1.0);
        // Now the listener moves towards the car.
        // The result is the same as if the car came towards the listener.
        engine.set_listener(Listener {
            velocity: Velocity::new(34.3, 0.0, 0.0),
            ..Listener::default()
        });
        near(speed(), 1.0 / 0.9);
        // The listener and the car are both carried along together, as on a planet that goes around its sun.
        // Nobody feels this movement, and in the same way nobody hears this movement.
        let carried = Velocity::new(0.0, 29_780.0, 0.0);
        engine.set_listener(Listener {
            velocity: carried,
            ..Listener::default()
        });
        engine.set_emitter_velocity(car, carried);
        near(speed(), 1.0);
        engine.set_emitter_velocity(car, Velocity::new(-34.3, 29_780.0, 0.0));
        near(speed(), 1.0 / 0.9);
        assert!(engine.is_voice_active(voice));
    }

    #[test]
    fn how_far_a_sound_carries_is_said_through_the_engine() {
        let engine = AudioEngine::with_device_at(48_000);
        let steady = Arc::new(Clip {
            samples: vec![1.0; 4800],
            sample_rate: 48_000,
            channels: 1,
        });
        // The sound is straight ahead, so each side gets half of the power.
        let ahead = VoicePosition::Spatial(Position::new(100.0, 0.0, 0.0));
        let centred = std::f32::consts::FRAC_1_SQRT_2;
        let level = || mix_left(&engine, 2400, 48_000)[2399];
        let near = |heard: f32, expected: f32| {
            assert!((heard - expected).abs() < 1e-6, "{heard}, not {expected}");
        };
        let looping = Playback {
            looping: true,
            position: ahead,
            ..Playback::default()
        };

        // Every sound uses the attenuation that the engine has.
        let voice = engine.play_clip_with(steady.clone(), looping);
        near(level(), 0.995 * centred);
        engine.set_attenuation(Attenuation::linear(200.0));
        near(level(), 0.5 * centred);
        engine.stop(voice);
        level();
        // One sound uses the attenuation that the sound has itself.
        let own = Playback {
            attenuation: Some(Attenuation::squared(200.0)),
            ..looping
        };
        let voice = engine.play_clip_with(steady.clone(), own);
        near(level(), 0.25 * centred);
        engine.stop(voice);
        level();
        // The instances of an event use the attenuation that the event has.
        let event = engine.create_event(Event {
            looping: true,
            attenuation: Some(Attenuation::linear(400.0)),
            ..Event::new([steady])
        });
        engine.post_event(event, ahead);
        near(level(), 0.75 * centred);
        engine.stop_event(event);
        level();

        // A stream is played with an attenuation of its own.
        // This attenuation leaves half of the quarter that the stream plays at.
        // The attenuation of the engine would also leave half.
        // So the test first puts the attenuation of the engine back to a value that leaves nearly all of the stream.
        engine.set_attenuation(Attenuation::default());
        let music = Tone {
            samples: vec![0.25; 4410],
            next: 0,
        };
        let own = Playback {
            attenuation: Some(Attenuation::linear(200.0)),
            ..looping
        };
        engine.play_stream_with(music, own);
        let mut loudest = 0.0f32;
        let mut frames = 0;
        mix_until(&engine, |out| {
            frames += out.len();
            loudest = out.iter().fold(loudest, |most, &sample| most.max(sample));
            frames >= 24_000 && loudest > 0.05
        });
        assert!(loudest < 0.12, "{loudest}");
    }

    #[test]
    fn what_is_hidden_is_quieter_and_duller_through_the_engine() {
        let engine = AudioEngine::with_device_at(48_000);
        let steady = Arc::new(Clip {
            samples: vec![1.0; 4800],
            sample_rate: 48_000,
            channels: 1,
        });
        // The level after it has become stable, a tenth of a second and more later.
        let level = || mix_left(&engine, 9600, 48_000)[9599];
        let near = |heard: f32, expected: f32| {
            assert!((heard - expected).abs() < 1e-4, "{heard}, not {expected}");
        };
        let hidden = Playback {
            looping: true,
            occlusion: 1.0,
            ..Playback::default()
        };

        // A sound starts hidden, then comes out, then becomes hidden again.
        // The sound uses the occlusion setting of the engine: first the default setting, and then another setting.
        let voice = engine.play_clip_with(steady.clone(), hidden);
        near(mix_left(&engine, 480, 48_000)[479], 0.3);
        engine.set_voice_occlusion(voice, 0.0);
        near(level(), 1.0);
        engine.set_occlusion(Muffling {
            gain: 0.5,
            cutoff: 2000.0,
        });
        engine.set_voice_occlusion(voice, 1.0);
        near(level(), 0.5);
        engine.stop(voice);
        level();

        // The sound of a thing, together with the thing itself.
        let event = engine.create_event(Event {
            looping: true,
            ..Event::new([steady])
        });
        let radio = engine.create_emitter(AT_THE_LEFT_EAR);
        engine.post_event_on(radio, event);
        near(level(), 1.0);
        engine.set_emitter_occlusion(radio, 0.5);
        near(level(), 0.75);
        engine.stop_emitter(radio);
        level();

        // A stream that starts hidden plays at half of its quarter.
        let music = Tone {
            samples: vec![0.25; 4410],
            next: 0,
        };
        engine.play_stream_with(music, hidden);
        let mut loudest = 0.0f32;
        let mut frames = 0;
        mix_until(&engine, |out| {
            frames += out.len();
            loudest = out.iter().fold(loudest, |most, &sample| most.max(sample));
            frames >= 24_000 && loudest > 0.05
        });
        assert!(loudest < 0.16, "{loudest}");
    }

    #[test]
    fn the_engine_says_what_it_is_doing_when_asked() {
        let engine = AudioEngine::with_device_at(48_000);
        let steady = Arc::new(Clip {
            samples: vec![0.5; 4800],
            sample_rate: 48_000,
            channels: 1,
        });
        engine.play_looping(steady.clone(), VoicePosition::Fixed, 1.0);
        mix_left(&engine, 480, 48_000);
        assert!(!engine.profile().profiling);
        assert_eq!(engine.profile().buffers, 0);

        engine.set_profiling(true);
        mix_left(&engine, 480, 48_000);
        let profile = engine.profile();
        assert!(profile.profiling);
        assert_eq!((profile.buffers, profile.voices, profile.heard), (1, 1, 1));
        assert_eq!(profile.buses[0].peak, (0.5, 0.5));
        assert!(
            profile
                .to_string()
                .starts_with("48000 Hz, buffers of 480 frames, 1 filled;")
        );
        engine.set_profiling(false);
        assert!(!engine.profile().profiling);

        // When there is nobody to play to, there is nothing to measure.
        // The caller can still ask, and asking causes no problem.
        let deaf = AudioEngine::without_output();
        deaf.set_profiling(true);
        deaf.play_looping(steady, VoicePosition::Fixed, 1.0);
        let profile = deaf.profile();
        assert!(profile.profiling);
        assert_eq!((profile.sample_rate, profile.voices), (None, 0));
        assert!(profile.to_string().starts_with("no buffer filled yet\n"));
    }

    #[test]
    fn what_is_obstructed_is_still_heard_in_its_room_through_the_engine() {
        let engine = AudioEngine::with_device_at(48_000);
        engine.set_profiling(true);
        let straight = engine.create_bus(BusId::MASTER).unwrap();
        let room = engine.create_bus(BusId::MASTER).unwrap();
        let steady = Arc::new(Clip {
            samples: vec![0.4; 4800],
            sample_rate: 48_000,
            channels: 1,
        });
        // The loudest level that comes out of each of the two buses, after the requested change has had a tenth of a second and more to take effect.
        let heard = || {
            mix_left(&engine, 9600, 48_000);
            engine.profile();
            mix_left(&engine, 480, 48_000);
            let profile = engine.profile();
            let of = |bus: BusId| profile.buses.iter().find(|shown| shown.id == bus).unwrap();
            (of(straight).peak.0, of(room).peak.0)
        };
        let near = |heard: (f32, f32), expected: (f32, f32)| {
            assert!(
                (heard.0 - expected.0).abs() < 1e-4,
                "{heard:?}, not {expected:?}"
            );
            assert!(
                (heard.1 - expected.1).abs() < 1e-4,
                "{heard:?}, not {expected:?}"
            );
        };
        let into_the_room = Some(VoiceSend::new(room, 0.5));

        // A sound starts obstructed and sends to its room.
        // Half of the sound comes straight, and the room receives its half of the whole sound.
        let obstructed = Playback {
            bus: straight,
            looping: true,
            obstruction: 1.0,
            send: into_the_room,
            ..Playback::default()
        };
        let voice = engine.play_clip_with(steady.clone(), obstructed);
        near(heard(), (0.2, 0.2));
        engine.set_voice_obstruction(voice, 0.0);
        near(heard(), (0.4, 0.2));
        // The sound uses the obstruction setting of the engine, after the test sets another value.
        engine.set_obstruction(Muffling {
            gain: 0.25,
            cutoff: f32::INFINITY,
        });
        engine.set_voice_obstruction(voice, 1.0);
        near(heard(), (0.1, 0.2));
        // The voice sends to another bus, or to no bus.
        engine.set_voice_send(voice, Some(VoiceSend::new(straight, 0.5)));
        near(heard(), (0.3, 0.0));
        engine.set_voice_send(voice, None);
        near(heard(), (0.1, 0.0));
        engine.stop(voice);
        heard();

        // The sound of a thing, together with the thing itself: the bus that the thing sends to, and how obstructed the thing is.
        let event = engine.create_event(Event {
            bus: straight,
            looping: true,
            ..Event::new([steady])
        });
        let radio = engine.create_emitter(AT_THE_LEFT_EAR);
        engine.set_emitter_send(radio, into_the_room);
        engine.set_emitter_obstruction(radio, 1.0);
        engine.post_event_on(radio, event);
        near(heard(), (0.1, 0.2));
        engine.set_emitter_obstruction(radio, 0.0);
        engine.set_emitter_send(radio, None);
        near(heard(), (0.4, 0.0));
        engine.stop_emitter(radio);
        heard();

        // A stream behaves like a clip.
        // First the stream is heard only through its room, here, at the full quarter of the stream.
        // Then the stream is heard only straight, at the quarter of that level, which is what obstruction leaves.
        let music = || Tone {
            samples: vec![0.25; 4410],
            next: 0,
        };
        let sending = Playback {
            send: Some(VoiceSend::new(room, 1.0)),
            ..obstructed
        };
        let loudest = |silenced: BusId| {
            engine.set_bus_gain(silenced, 0.0);
            // (The output must be fully silent before the music starts, and not still on its way to silence.
            // The feeder decides when the music starts.)
            mix_left(&engine, 4800, 48_000);
            let voice = engine.play_stream_with(music(), sending);
            let mut loudest = 0.0f32;
            let mut frames = 0;
            mix_until(&engine, |out| {
                frames += out.len();
                loudest = out.iter().fold(loudest, |most, &sample| most.max(sample));
                frames >= 24_000 && loudest > 0.03
            });
            engine.stop(voice);
            engine.set_bus_gain(silenced, 1.0);
            mix_left(&engine, 4800, 48_000);
            loudest
        };
        let by_its_room = loudest(straight);
        assert!(by_its_room > 0.2 && by_its_room < 0.3, "{by_its_room}");
        let straight_alone = loudest(room);
        assert!(straight_alone < 0.1, "{straight_alone}");
    }

    #[test]
    fn a_sound_is_faded_in_and_out_through_the_engine() {
        let engine = AudioEngine::with_device_at(48_000);
        let clip = Arc::new(Clip {
            samples: vec![0.5; 4800],
            sample_rate: 48_000,
            channels: 1,
        });
        // The fade takes an eighth of a second, which is 6000 frames, in each direction.
        // At the middle of a fade, the level is the square root of a half.
        let fading = Playback {
            looping: true,
            fade_in: 0.125,
            ..Playback::default()
        };
        let half_way = 0.5 * std::f32::consts::FRAC_1_SQRT_2;
        let voice = engine.play_clip_with(clip.clone(), fading);
        let out = mix_left(&engine, 6144, 48_000);
        assert!(out[0] < 0.001, "{}", out[0]);
        assert!((out[2999] - half_way).abs() < 1e-3, "{}", out[2999]);
        assert!((out[6100] - 0.5).abs() < 1e-4, "{}", out[6100]);
        engine.fade_out(voice, 0.125);
        let out = mix_left(&engine, 5632, 48_000);
        assert!((out[2999] - half_way).abs() < 1e-3, "{}", out[2999]);
        assert!(engine.is_voice_active(voice));
        mix_left(&engine, 512, 48_000);
        assert!(!engine.is_voice_active(voice));

        // The instances of an event, with the fade that the event sets or with another fade.
        let event = engine.create_event(Event {
            looping: true,
            fade_in: 0.125,
            fade_out: 0.125,
            ..Event::new([clip.clone()])
        });
        for by_the_event in [true, false] {
            let voice = engine.post_event(event, VoicePosition::Fixed);
            let out = mix_left(&engine, 6144, 48_000);
            assert!((out[2999] - half_way).abs() < 1e-3, "{}", out[2999]);
            if by_the_event {
                engine.stop_event(event);
            } else {
                engine.fade_out_event(event, 0.125);
            }
            let out = mix_left(&engine, 5632, 48_000);
            assert!((out[2999] - half_way).abs() < 1e-3, "{}", out[2999]);
            assert!(engine.is_voice_active(voice));
            mix_left(&engine, 512, 48_000);
            assert!(!engine.is_voice_active(voice));
        }
    }

    #[test]
    fn a_stream_played_through_the_engine_fades_in() {
        let engine = AudioEngine::with_device_at(48_000);
        // The music takes twenty seconds to fade in.
        // One second later, at whatever moment its decoding started, the music is still at almost nothing of its quarter.
        let music = Tone {
            samples: vec![0.25; 4410],
            next: 0,
        };
        let slowly = Playback {
            looping: true,
            fade_in: 20.0,
            ..Playback::default()
        };
        engine.play_stream_with(music, slowly);
        let mut frames = 0;
        let mut loudest = 0.0f32;
        mix_until(&engine, |out| {
            frames += out.len();
            loudest = out.iter().fold(loudest, |most, &sample| most.max(sample));
            frames >= 48_000 && loudest > 0.0
        });
        assert!(loudest < 0.05, "{loudest}");
    }

    #[test]
    fn an_event_plays_a_stream_opened_anew_at_each_post() {
        let engine = AudioEngine::with_device_at(48_000);
        let (sound, opened) = steady_stream();
        let event = engine.create_event(Event {
            looping: true,
            limit: Some(2),
            ..Event::new([sound])
        });
        let tension = engine.create_parameter(0.0);
        let halve = Curve::linear((0.0, 1.0), (1.0, 0.5));
        engine
            .bind(tension, Target::EventGain(event), halve)
            .unwrap();

        // There are three instances, and each instance opens the sound for itself.
        // The event lets two of the instances be heard.
        // The limit belongs to the event, whatever its instances play.
        let voices: Vec<VoiceId> = (0..3)
            .map(|_| engine.post_event(event, VoicePosition::Fixed))
            .collect();
        assert_eq!(opened.load(std::sync::atomic::Ordering::Relaxed), 3);
        let near = |level: f32| move |out: &[f32]| out.iter().all(|s| (s - level).abs() < 0.01);
        mix_until(&engine, near(0.5));
        assert_eq!(engine.audible_voice_count(), 2);
        assert_eq!(engine.active_voice_count(), 3);
        // The sound loops: the sound is a tenth of a second long, and it is heard for one second.
        let mut frames = 0;
        mix_until(&engine, |out| {
            assert!(out.iter().all(|&sample| sample < 0.51), "more than two");
            frames += out.iter().filter(|&&sample| sample > 0.4).count();
            frames > 48_000
        });
        assert!(voices.iter().all(|&voice| engine.is_voice_active(voice)));

        // Parameters drive the instances of this event as they drive the instances of any event.
        engine.set_parameter(tension, 1.0);
        mix_until(&engine, near(0.25));
        // The event also stops all its instances together.
        engine.stop_event(event);
        mix_until(&engine, near(0.0));
        assert!(voices.iter().all(|&voice| !engine.is_voice_active(voice)));
        assert_eq!(opened.load(std::sync::atomic::Ordering::Relaxed), 3);
        // An instance that is posted now starts at the level that the parameter gives now.
        engine.post_event(event, VoicePosition::Fixed);
        mix_until(&engine, |out| {
            assert!(out.iter().all(|&sample| sample < 0.135), "started too loud");
            near(0.125)(out)
        });
    }

    #[test]
    fn an_event_plays_its_stream_on_its_bus_with_its_priority() {
        let engine = AudioEngine::with_device_at(48_000);
        engine.set_bus_voice_limit(BusId::MASTER, Some(1));
        let bus = engine.create_bus(BusId::MASTER).unwrap();
        engine.set_bus_gain(bus, 0.5);
        mix_left(&engine, 2400, 48_000);
        // Music that has a higher priority than a sound that is twenty times as loud.
        let (sound, _) = steady_stream();
        let music = engine.create_event(Event {
            bus,
            gain: 0.4,
            priority: Priority::HIGH,
            looping: true,
            ..Event::new([sound])
        });
        engine.post_event(music, VoicePosition::Fixed);
        let clip = Arc::new(Clip {
            samples: vec![1.0; 480],
            sample_rate: 48_000,
            channels: 1,
        });
        engine.play_looping(clip, VoicePosition::Fixed, 1.0);
        // The level is a quarter, at the gain of the event, through a bus that halves the level.
        mix_until(&engine, |out| {
            assert!(
                out.iter().all(|&sample| sample < 0.06),
                "not on its bus, or not alone"
            );
            out.iter().any(|&sample| sample > 0.04)
        });
    }

    #[test]
    fn an_event_that_does_not_loop_plays_its_stream_once_at_its_pitch() {
        let engine = AudioEngine::with_device_at(48_000);
        let (sound, _) = steady_stream();
        // A tenth of a second at the sample rate of the stream is 4800 frames at the sample rate of the device.
        // One octave up, there are half as many frames.
        // This is true when the event sets the pitch, and also when a parameter drives the pitch of the event.
        let octave = engine.create_parameter(2.0);
        for (pitch, driven, frames) in [(1.0, false, 4800), (2.0, false, 2400), (1.0, true, 2400)] {
            let event = engine.create_event(Event {
                pitch,
                gain: 2.0,
                ..Event::new([sound.clone()])
            });
            if driven {
                let as_it_is = Curve::linear((0.0, 0.0), (4.0, 4.0));
                engine
                    .bind(octave, Target::EventPitch(event), as_it_is)
                    .unwrap();
            }
            let voice = engine.post_event(event, VoicePosition::Fixed);
            // (The edges of the sound ring, as the edges of a constant level do after conversion to another sample rate.
            // This is the reason for the margin.)
            let mut loudest = 0.0f32;
            let heard = mix_until(&engine, |out| {
                loudest = out.iter().fold(loudest, |most, &sample| most.max(sample));
                !engine.is_voice_active(voice)
            });
            assert!(
                (0.45..0.6).contains(&loudest),
                "{loudest}: the event's gain"
            );
            assert!(
                heard.abs_diff(frames) < 40,
                "{heard} frames at pitch {pitch}, driven: {driven}"
            );
        }
    }

    #[test]
    fn an_event_whose_stream_cannot_be_opened_makes_no_sound() {
        let engine = AudioEngine::with_device_at(48_000);
        let broken = StreamSound::new(|| Err(AudioError::MalformedVorbisHeader("gone")));
        let event = engine.create_event(Event::new([broken]));
        let voice = engine.post_event(event, VoicePosition::Fixed);
        mix_left(&engine, 256, 48_000);
        assert!(!engine.is_voice_active(voice));
        assert_eq!(engine.active_voice_count(), 0);
        let ended = engine.ended_voices();
        assert_eq!(reasons(&ended, &[voice]), [EndReason::NotPlayed]);
        assert_eq!(ended[0].event, Some(event));

        // With no device, nothing is opened at all.
        let (sound, opened) = steady_stream();
        let deaf = AudioEngine::without_output();
        let event = deaf.create_event(Event::new([sound]));
        deaf.post_event(event, VoicePosition::Fixed);
        assert_eq!(opened.load(std::sync::atomic::Ordering::Relaxed), 0);
    }

    #[test]
    fn a_stream_at_another_rate_reaches_the_mixer_already_at_the_devices() {
        // The whole path: the engine starts a feeder thread, the feeder converts 44.1 kHz to 48 kHz, and the mixer plays what the mixer finds.
        let engine = AudioEngine::with_device_at(48_000);
        let source = Tone {
            samples: tone_at_44k(),
            next: 0,
        };
        let voice = engine.play_stream(source, VoicePosition::Fixed, false, 1.0);

        // A buffer that the feeder has not filled yet ends in silence, and no frame of the tone is zero.
        // So when the test removes the zeros at the end of each buffer, exactly the sound that played is left.
        let mut played = Vec::new();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while engine.is_voice_active(voice) {
            assert!(
                std::time::Instant::now() < deadline,
                "stream still playing after 10 s"
            );
            let buffer = mix_left(&engine, 256, 48_000);
            let voiced = buffer.iter().rposition(|&s| s != 0.0).map_or(0, |n| n + 1);
            played.extend_from_slice(&buffer[..voiced]);
            std::thread::yield_now();
        }

        // A tenth of a second went in, and a tenth of a second came out.
        assert_eq!(played.len(), 4800);
        // The check stays away from the two ends, where the tone meets silence.
        for (n, &value) in played.iter().enumerate().take(4700).skip(100) {
            let error = (value - tone_at(n as f64 / 48_000.0)).abs();
            assert!(error < 1e-4, "frame {n}: off by {error}");
        }
    }

    #[test]
    fn a_game_on_pause_stops_the_sounds_of_its_world_and_keeps_the_others() {
        let engine = AudioEngine::with_device_at(48_000);
        let world = engine.create_bus(BusId::MASTER).unwrap();
        let menu = engine.create_bus(BusId::MASTER).unwrap();
        assert!(!engine.is_bus_paused(world));

        // One second of music in the world, which a thread decodes while the music plays.
        let tone = Tone {
            samples: vec![0.25; 44_100],
            next: 0,
        };
        let music = engine.play_stream_on(world, tone, VoicePosition::Fixed, false, 1.0);
        // A loop in the world, from an event that says that its instances go out over two seconds.
        let hum = Arc::new(Clip {
            samples: vec![0.125; 4800],
            sample_rate: 48_000,
            channels: 1,
        });
        let humming = engine.create_event(Event {
            bus: world,
            looping: true,
            fade_out: 2.0,
            ..Event::new([hum])
        });
        let hum = engine.post_event(humming, VoicePosition::Fixed);
        // The frames in which the music is heard are counted: the hum alone is quieter than that.
        let mut heard = 0;
        mix_until(&engine, |out| {
            heard += out.iter().filter(|&&sample| sample > 0.2).count();
            out[255] > 0.3
        });

        // The game goes on pause.
        engine.set_bus_paused(world, true);
        assert!(engine.is_bus_paused(world));
        assert!(!engine.is_bus_paused(menu) && !engine.is_bus_paused(BusId::MASTER));
        // The music plays 240 more frames, which go down to silence.
        let out = mix_left(&engine, 480, 48_000);
        assert!(out[..239].iter().all(|&sample| sample > 0.0));
        assert!(out[239..].iter().all(|&sample| sample == 0.0));
        heard += 240;

        // The menu makes its sounds, and the listener hears these sounds and nothing else.
        let click = Arc::new(Clip {
            samples: vec![0.5; 4800],
            sample_rate: 48_000,
            channels: 1,
        });
        engine.play_one_shot_on(menu, click, VoicePosition::Fixed, 1.0);
        // The pause lasts longer than the music: two seconds.
        let out = mix_left(&engine, 96_000, 48_000);
        assert!(out[..4800].iter().all(|&sample| sample == 0.5));
        assert!(out[4800..].iter().all(|&sample| sample == 0.0));
        assert!(engine.is_voice_active(music) && engine.is_voice_active(hum));
        assert_eq!(engine.audible_voice_count(), 0);

        // The player leaves the game from the menu: the hum is stopped, and it does not wait for the end of the pause to fade out.
        engine.stop_event(humming);
        mix_left(&engine, 256, 48_000);
        assert!(!engine.is_voice_active(hum));
        assert!(engine.is_voice_active(music));

        // The game goes on, and the music with it, from the place where the music stopped.
        // In the end, the listener has heard one second of music, and no part of it two times.
        engine.set_bus_paused(world, false);
        assert!(!engine.is_bus_paused(world));
        heard += mix_until(&engine, |_| !engine.is_voice_active(music));
        assert!(
            (47_900..=48_100).contains(&heard),
            "{heard} frames of music"
        );

        // A bus that does not exist is not on pause, and the engine ignores a pause for it.
        engine.set_bus_paused(menu, true);
        engine.remove_bus(menu).unwrap();
        assert!(!engine.is_bus_paused(menu));
        engine.set_bus_paused(menu, true);
        assert!(!engine.is_bus_paused(menu));
        // An engine that mixes nothing still knows what was put on pause.
        let silent = AudioEngine::without_output();
        let bus = silent.create_bus(BusId::MASTER).unwrap();
        silent.set_bus_paused(bus, true);
        assert!(silent.is_bus_paused(bus));
    }
}
