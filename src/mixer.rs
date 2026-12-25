// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
// If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! The real-time mixing engine.
//! The mixer owns every sound that plays now, and the pose of the listener, and the mixer fills an output buffer when it is asked to.
//! The mixer does not know that `cpal` exists, and this is on purpose (see `crate::output` for the one file that connects the mixer to a real device).
//! So the mixer can be fully tested: a test calls [`Mixer::fill_buffer`] directly with synthetic clips, with no device and no sound card in the test suite.
//!
//! The mixer does not mix voices straight into the buffer of the device.
//! The mixer mixes voices into buses.
//! Buses are sub-mixes that play into one another, down to a master (see `crate::bus`), and the device gets the sum of the master.
//! On the way, a bus can run effects on the sound that is mixed into the bus (see `crate::effect`).
//!
//! The mixer does not mix every voice.
//! Some voices cannot be heard: the voice is too far, or its gain is turned fully down, or there are more voices than its buses let be heard at the same time and other voices matter more (see `crate::voices`).
//! Such a voice is *virtual*.
//! A virtual voice moves forward through its sound in silence, at the cost of a few sums per buffer, and the mixer mixes the voice again when the voice can be heard.
//!
//! A bus can be on pause (see `crate::bus`).
//! A voice that plays into such a bus does not move forward at all, and nobody hears the voice.
//! The voice continues from the same frame when the pause ends.
//!
//! The mixer comes in two halves, which [`Mixer::new`] makes together:
//! - The [`Mixer`] itself belongs to the audio thread, which calls [`Mixer::fill_buffer`] from the callback of the device and calls nothing else.
//! - The [`MixerControl`] is the half that every other thread uses, to send commands and to ask which voices are still playing.
//!
//! # What the audio thread never does
//!
//! The callback must give its buffer back within a few milliseconds, every time.
//! One late buffer makes a crackle.
//! So [`Mixer::fill_buffer`] makes no call whose duration another part of the system decides:
//! - [`Mixer::fill_buffer`] takes no lock.
//!   The two halves share only two queues, one in each direction, and neither end ever waits on a queue (see `crate::spsc`).
//! - [`Mixer::fill_buffer`] allocates nothing.
//!   The voice list has its full size from the start ([`MAX_VOICES`]).
//!   The samples of a stream are read in place (see `crate::stream`).
//!   A bus arrives with the memory that the bus mixes in.
//!   An effect arrives with all the memory that the effect will ever work with.
//! - [`Mixer::fill_buffer`] also frees nothing.
//!   When a voice is over, the mixer sends the whole voice back to the [`MixerControl`], and the [`MixerControl`] drops the voice on a thread that has the time to do it.
//!   Dropping the voice drops its clip, which may be the last reference to megabytes of samples.
//!   The same is done for a bus that was removed, and for an effect.
//! - [`Mixer::fill_buffer`] is never the first to write to the memory that it is given.
//!   The first write is the moment when the system really finds that memory (see `crate::memory`).
//!   The thread that allocates the memory has already written to the memory.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::Instant;

use crate::bus::{BLOCK_FRAMES, Bus, BusError, BusId, BusTable, Buses, Flow, Gate, MAX_BUSES};
use crate::clip::Clip;
use crate::cue::{LoopRegion, frame_at};
use crate::downmix::{fold, stereo_gains};
use crate::effect::{Effect, EffectError, EffectId, EffectTable, Processor, Unit};
use crate::emitter::{EmitterId, Emitters};
use crate::ended::{EndReason, Ended, EndedVoice};
use crate::event::{Event, EventId, Events, Shot};
use crate::memory;
use crate::parameter::{
    BindingId, Curve, ParameterError, ParameterId, Parameters, Setting, Target,
};
use crate::profile::{EventProfile, Meters, ParameterProfile, Profile};
use crate::progress::{Following, SharedPlace, VoiceProgress};
use crate::resample::Kernel;
use crate::space::{Position, Velocity};
use crate::spatial::{
    Attenuation, DEFAULT_SPEED_OF_SOUND, Listener, Muffling, distance, doppler, hidden_by,
    spatialize,
};
use crate::spsc;
use crate::stream::StreamReader;
use crate::voices::{Candidate, ClipLimits, Places, Priority, Ranking, Sound};

static NEXT_VOICE_ID: AtomicU64 = AtomicU64::new(1);

/// Identifies one voice that is active, or that has finished since.
/// With the id, a caller can later `Stop` one specific sound that is still playing, or change its position, or change its gain.
/// An example is the hum of the motor of a vehicle.
/// The hum must continue and move with its vehicle across frames.
/// The hum must not be started again at each frame, as a particle is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct VoiceId(u64);

impl VoiceId {
    /// Allocates a new id that is unique in the whole program.
    /// This function is not `Default`, because a real `Default` value is always the same, and every call of this function returns a different id (the call advances a global counter).
    /// So this function is a constructor, not a value.
    #[allow(clippy::new_without_default)]
    pub fn new() -> Self {
        Self(NEXT_VOICE_ID.fetch_add(1, Ordering::Relaxed))
    }

    /// The id as a number, which is never 0.
    pub(crate) fn number(self) -> u64 {
        self.0
    }
}

/// Says whether a voice has a place in 3D space or not.
/// A voice with a place is attenuated and panned relative to the [`Listener`].
/// A voice with no place always plays at full volume, in the centre (feedback sounds of the user interface, which have no meaningful position in the world).
///
/// A voice that has a place can also have a velocity, for the Doppler effect (see [`AudioEngine::set_speed_of_sound`](crate::AudioEngine::set_speed_of_sound)).
/// [`VoicePosition::Moving`] is [`VoicePosition::Spatial`] with a velocity.
#[derive(Debug, Clone, Copy)]
pub enum VoicePosition {
    Spatial(Position),
    /// The voice is at this position, and the voice moves at this speed in this direction.
    /// Because of this movement, the voice is heard higher or lower.
    /// The voice still stays at the position where it is put.
    Moving(Position, Velocity),
    Fixed,
}

impl VoicePosition {
    /// The position and the velocity of the voice, if the voice has a place.
    fn place(self) -> Option<(Position, Velocity)> {
        match self {
            VoicePosition::Spatial(position) => Some((position, Velocity::ZERO)),
            VoicePosition::Moving(position, velocity) => Some((position, velocity)),
            VoicePosition::Fixed => None,
        }
    }
}

/// Says how a sound is played, for [`AudioEngine::play_clip_with`](crate::AudioEngine::play_clip_with) and [`AudioEngine::play_stream_with`](crate::AudioEngine::play_stream_with).
/// It holds everything that can be said about the sound, all in one value, and each field has a default.
///
/// ```
/// use arioso::{Playback, Priority};
///
/// // A line of dialogue: the line is heard, whatever else plays.
/// let line = Playback { priority: Priority::HIGHEST, ..Playback::default() };
/// assert!(!line.looping);
/// ```
#[derive(Debug, Clone, Copy)]
pub struct Playback {
    /// The bus that the sound plays into.
    /// The default is the master.
    /// The sound also plays into the master if the bus no longer exists.
    pub bus: BusId,
    /// The position of the sound: [`VoicePosition::Fixed`] by default.
    pub position: VoicePosition,
    /// 1 by default.
    pub gain: f32,
    /// Whether the sound starts again each time it ends, until it is stopped.
    /// By default it does not.
    pub looping: bool,
    /// For a sound that loops, the part that repeats, if it is not the whole sound: `None` by default.
    /// This is for a sound that has an introduction (see [`LoopRegion`]).
    pub loop_region: Option<LoopRegion>,
    /// The place in the sound that it starts from, in seconds from the start of the recording: 0 by default.
    /// A sound that starts from its middle can start with a click, and a short `fade_in` prevents this.
    pub start: f64,
    /// How much the sound matters when not every voice can be heard: [`Priority::NORMAL`] by default.
    pub priority: Priority,
    /// How many times faster the sound is played than it was recorded, and so how much higher the sound is heard.
    /// 2 is one octave up in half the time, and 0.5 is one octave down in twice the time.
    /// The value goes from [`MIN_PITCH`] to [`MAX_PITCH`], and it is 1 by default.
    pub pitch: f32,
    /// The time that the sound takes to rise from silence to its gain, in seconds (see [`AudioEngine::fade_out`](crate::AudioEngine::fade_out) for the way down).
    /// 0 by default: the sound is at its gain from its first frame.
    pub fade_in: f32,
    /// How the sound gets quieter with its distance from the listener, if the sound has a place.
    /// `None`, the default, means the attenuation that every sound uses (see [`AudioEngine::set_attenuation`](crate::AudioEngine::set_attenuation)).
    pub attenuation: Option<Attenuation>,
    /// How hidden from the listener the sound is when it starts, from 0 (fully visible, the default) to 1 (wholly hidden).
    /// A hidden sound is quieter and duller, from its first frame (see [`AudioEngine::set_voice_occlusion`](crate::AudioEngine::set_voice_occlusion)).
    pub occlusion: f32,
    /// How obstructed the sound is when it starts, from 0 (the default) to 1.
    /// The part that comes straight from the sound is quieter and duller, and the part that the sound sends to another bus does not change (see [`AudioEngine::set_voice_obstruction`](crate::AudioEngine::set_voice_obstruction)).
    pub obstruction: f32,
    /// A bus that the sound sends to, in addition to the bus that it plays into (see [`VoiceSend`]): none by default.
    pub send: Option<VoiceSend>,
}

impl Default for Playback {
    fn default() -> Self {
        Self {
            bus: BusId::MASTER,
            position: VoicePosition::Fixed,
            gain: 1.0,
            looping: false,
            loop_region: None,
            start: 0.0,
            priority: Priority::NORMAL,
            pitch: 1.0,
            fade_in: 0.0,
            attenuation: None,
            occlusion: 0.0,
            obstruction: 0.0,
            send: None,
        }
    }
}

/// A bus that a voice sends to, in addition to the bus that the voice plays into, and how much of itself the voice sends there.
/// Most often this bus is the reverberation of a room, and the sounds in the room feed it.
///
/// The sound that is sent is the voice as it is heard, with one exception: being *obstructed* takes nothing off the sent sound (see [`Muffling`]).
/// Something in the way of a sound cuts off the part that comes straight from the sound, but not the part that the room makes of the sound.
/// For this reason, it is better to feed a room from its voices, each voice for itself, than from the bus that all the voices play into.
/// In that bus, the two parts cannot be separated any more.
///
/// ```no_run
/// # use arioso::{AudioEngine, BusId, Event, Reverb, VoiceSend};
/// # let engine = AudioEngine::new();
/// // A bus that is only the room, and nothing else.
/// let room = engine.create_bus(BusId::MASTER)?;
/// engine.add_effect(room, Reverb { dry: 0.0, wet: 1.0, ..Reverb::default() })?;
/// // A sound that happens in the room is heard directly, and is also heard through the room.
/// let footstep = engine.create_event(Event {
///     send: Some(VoiceSend::new(room, 0.3)),
///     ..Event::default()
/// });
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// When the bus of the send no longer exists, the voice sends nowhere.
/// A gain that is not a finite number sends nothing.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VoiceSend {
    pub bus: BusId,
    pub gain: f32,
}

impl VoiceSend {
    pub const fn new(bus: BusId, gain: f32) -> Self {
        Self { bus, gain }
    }
}

/// A command that another thread sends through a [`MixerControl`] (typically the thread that renders a frame).
/// The audio callback thread applies the command at the start of its next buffer.
pub enum AudioCommand {
    Play {
        id: VoiceId,
        clip: Arc<Clip>,
        position: VoicePosition,
        looping: bool,
        gain: f32,
        /// The bus that the voice plays into.
        /// If this bus no longer exists when the command is sent, the bus is the master.
        bus: BusId,
        priority: Priority,
        /// The sound that the clip is, if the clip has a limit (see [`MixerControl::set_clip_voice_limit`]).
        sound: Option<Sound>,
        pitch: f32,
        /// The time that the voice takes to rise from silence, in seconds.
        /// 0 means that the voice is there at once.
        fade_in: f32,
        /// How the voice gets quieter with distance, if it does not use the attenuation that every voice uses.
        attenuation: Option<Attenuation>,
        /// How hidden from the listener the voice is when it starts, from 0 to 1.
        occlusion: f32,
        /// How obstructed the voice is when it starts, from 0 to 1.
        obstruction: f32,
        /// A bus that the voice sends to, in addition to the bus that it plays into.
        send: Option<VoiceSend>,
    },
    /// Plays audio that is still being produced (see `crate::stream`).
    /// The feeder decides whether the stream loops, not the mixer: a looping stream simply never ends.
    PlayStream {
        id: VoiceId,
        reader: StreamReader,
        position: VoicePosition,
        gain: f32,
        /// The same as for [`AudioCommand::Play`].
        bus: BusId,
        priority: Priority,
        pitch: f32,
        /// The sound that the stream is, if the stream belongs to an event.
        /// The mixer uses it for the limit of the event.
        sound: Option<Sound>,
        /// The same as for [`AudioCommand::Play`].
        fade_in: f32,
        attenuation: Option<Attenuation>,
        occlusion: f32,
        obstruction: f32,
        send: Option<VoiceSend>,
    },
    /// Fades a voice out over this number of seconds, and stops the voice at the end of the fade.
    FadeOut(VoiceId, f32),
    Stop(VoiceId),
    /// Makes a voice go on from another place in its sound, in seconds.
    Seek(VoiceId, f64),
    SetVoicePosition(VoiceId, Position),
    SetVoiceGain(VoiceId, f32),
    SetVoicePriority(VoiceId, Priority),
    SetVoicePitch(VoiceId, f32),
    SetVoiceVelocity(VoiceId, Velocity),
    /// How hidden from the listener a voice is, from 0 to 1.
    SetVoiceOcclusion(VoiceId, f32),
    /// How obstructed a voice is, from 0 to 1.
    SetVoiceObstruction(VoiceId, f32),
    /// The bus that a voice sends to, in addition to the bus that it plays into, if there is one.
    SetVoiceSend(VoiceId, Option<VoiceSend>),
    SetListener(Listener),
    SetSpeedOfSound(f32),
    /// How the voices that have no attenuation of their own become quieter with distance.
    SetAttenuation(Attenuation),
    /// What happens to a voice when the voice is hidden.
    SetOcclusion(Muffling),
    /// What happens to the sound that comes straight from a voice when the voice is obstructed.
    SetObstruction(Muffling),
    // The commands below change the bus graph.
    // The methods of the [`MixerControl`] make these commands, and these methods first check each change against the graph.
    // These commands name a bus by its slot, which is where the audio thread keeps the bus.
    // The audio thread trusts these commands.
    /// Adds `bus` in the free slot `slot`.
    CreateBus {
        slot: u16,
        bus: Bus,
    },
    RemoveBus(u16),
    SetBusGain(u16, f32),
    SetBusOutput {
        slot: u16,
        output: u16,
    },
    /// Sets the gain of the send between two buses.
    /// If there was no send, this command starts the send.
    SetBusSend {
        from: u16,
        to: u16,
        gain: f32,
    },
    RemoveBusSend {
        from: u16,
        to: u16,
    },
    /// Puts a bus on pause, or lets the bus go on.
    SetBusPaused(u16, bool),
    /// Limits how many of the voices that play into a bus are heard at the same time.
    /// With `None`, all of these voices can be heard.
    SetBusVoiceLimit(u16, Option<u16>),
    /// The same limit for the voices that play a sound.
    /// The voices that already play this sound are included.
    SetSoundLimit(Sound),
    // The commands below change the effects of a bus.
    // These commands are also checked first.
    /// Adds `unit` after the effects that the bus in slot `bus` already has.
    AddEffect {
        bus: u16,
        unit: Box<Unit>,
    },
    /// Gives an effect new settings.
    /// The effect moves to these settings.
    SetEffect {
        bus: u16,
        id: EffectId,
        effect: Effect,
    },
    SetEffectEnabled {
        bus: u16,
        id: EffectId,
        enabled: bool,
    },
    RemoveEffect {
        bus: u16,
        id: EffectId,
    },
}

impl AudioCommand {
    /// Whether this command adds or removes a bus.
    /// After such a command, a slot may no longer hold the bus that the slot held before.
    fn reuses_slots(&self) -> bool {
        matches!(
            self,
            AudioCommand::CreateBus { .. } | AudioCommand::RemoveBus(_)
        )
    }
}

/// A command on its way to the audio thread.
struct Queued {
    command: AudioCommand,
    /// For a command that starts a voice.
    cued: Option<Cued>,
}

/// Where a voice starts in its sound, and which part of the sound it repeats.
#[derive(Debug, Clone, Copy, Default)]
pub struct Cue {
    /// In seconds.
    /// For a stream, the stream already starts from there (see `crate::stream`), and this only says where it is.
    pub start: f64,
    /// For a clip that loops: the first frame of the part that repeats, and the frame after its last frame.
    /// `None` is the whole clip.
    pub region: Option<(usize, usize)>,
}

/// What a voice that starts gets from the control, in addition to its command.
struct Cued {
    cue: Cue,
    /// Where the mixer writes how far the voice has come.
    place: SharedPlace,
}

/// Where the audio of a voice comes from.
enum Source {
    /// A clip that is held completely in memory.
    Clip { clip: Arc<Clip>, lap: Option<Lap> },
    /// Audio that is decoded while it plays.
    Stream(StreamReader),
}

/// The part of a clip that repeats.
/// The range holds at least one frame, and nothing past the end of the clip, unless the clip is empty.
#[derive(Debug, Clone, Copy)]
struct Lap {
    start: usize,
    /// The frame after the last frame.
    end: usize,
    /// The voice has already gone back to `start`.
    /// The frame before `start` is then the last frame before `end`, and no longer the end of the introduction.
    repeated: bool,
}

impl Lap {
    /// Brings a playhead that is past the end back into the lap.
    /// This works for any number of laps.
    fn wrap(&mut self, playhead: f64) -> f64 {
        let start = self.start as f64;
        self.repeated = true;
        start + (playhead - start) % (self.end - self.start) as f64
    }

    /// The frame of the clip that is heard at `index`, which can be outside of the lap.
    /// Returns `None` before the start of the introduction.
    fn frame(&self, index: isize) -> Option<usize> {
        let (start, end) = (self.start as isize, self.end as isize);
        if index >= end || (index < start && (self.repeated || start == 0)) {
            return Some((start + (index - start).rem_euclid(end - start)) as usize);
        }
        usize::try_from(index).ok()
    }
}

/// A voice that goes to another place in its sound.
/// The voice first fades out where it is, over one block.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Jump {
    /// The voice is still fading out.
    /// It will go to this place, in seconds.
    Leaving(f64),
    /// The voice waits for its stream to come to this place.
    Arriving(f64),
    /// The stream is at the place, and the voice waits until it has enough frames to play.
    Filling,
}

struct Voice {
    id: VoiceId,
    source: Source,
    position: VoicePosition,
    gain: f32,
    /// The slot of the bus that the voice plays into.
    bus: u16,
    priority: Priority,
    /// The sound that the voice plays, if this sound may have a limit.
    sound: Option<Sound>,
    /// When the voice was started.
    /// This is a number that the mixer gives to the voice.
    /// The number is one more for each new voice.
    started: u32,
    /// The voice has not yet gone through one block.
    fresh: bool,
    /// The pitch that the voice was last given.
    /// The pitch says how many times faster than the recording the voice must be played.
    pitch: f32,
    /// How fast the voice goes through its sound now, while the speed moves to that pitch.
    speed: Speed,
    /// The playhead, with a fractional part, in the frame indices of the source *itself*.
    /// For each output frame, the playhead advances by `source rate / device rate`, multiplied by the pitch of the voice.
    /// When that step is not 1, the mixer reads the source *between* its frames, see [`Mixer::fill_buffer`].
    /// The playhead of a clip wraps around when the clip loops.
    /// The playhead of a stream only grows.
    playhead: f64,
    /// For a stream: a playhead, and the place in the source that it stands for, in seconds.
    /// The playhead goes on from there at the rate of the stream.
    origin: (f64, f64),
    /// The voice is going to another place in its sound.
    jump: Option<Jump>,
    /// The voice was heard before it left for another place, and it has not been heard since.
    /// So it keeps its place among the voices that are heard, and no other voice takes this place while it is silent for a moment.
    returning: bool,
    /// The voice is about to fade in, and it waits in this block because its stream has no frames yet.
    late: bool,
    /// Where the mixer writes the place of the voice at the end of each buffer, for the control.
    shared_place: Option<SharedPlace>,
    /// The left and right gains (voice gain multiplied by panning) at the end of the previous buffer.
    /// The value is `None` until the voice has been mixed one time.
    /// Each buffer moves smoothly from these gains to its own gains, see [`DECLICK_SECONDS`].
    settled_gains: Option<(f32, f32)>,
    /// The left and right gains at which the voice would be heard in the block that is being mixed, without its fade.
    /// Then the larger of these two gains, with its fade.
    /// The mixer computes these values for every voice before it mixes any voice.
    /// The mixer uses these values to choose the voices that are mixed.
    target: (f32, f32),
    audibility: f32,
    /// The voice was chosen to be heard in the block that is being mixed.
    admitted: bool,
    /// The voice was heard in the previous block.
    /// With this, if the voice must no longer be heard, the mixer mixes the voice one more time, with a fade out.
    heard: bool,
    /// Where the voice is in its fade in or in its fade out, if the voice is fading.
    fade: Fade,
    /// How the voice becomes quieter with distance, if the voice does not do this in the same way as every other voice.
    attenuation: Option<Attenuation>,
    /// How much the voice is hidden from the listener, and how much the voice is obstructed.
    hidden: Hidden,
    obstructed: Hidden,
    /// If one of these two values is changing, the number of frames of the block that is being mixed during which the value still changes.
    /// The number is 0 if neither value is changing.
    hiding: usize,
    /// What distance, being hidden and being obstructed have removed from the high part of the sound of the voice, for the sound that comes straight to the listener.
    dulling: Dulling,
    /// The bus that the voice sends to, in addition to the bus that the voice plays into, if there is one.
    send: Option<Sent>,
    /// The left and right gains at which the voice would be sent to that bus in the block that is being mixed, without its fade.
    /// Then the gains at the end of the previous block.
    /// These values work in the same way as the values for the sound that comes straight from the voice.
    send_target: (f32, f32),
    send_settled: Option<(f32, f32)>,
    /// What distance and being hidden have removed from the high part of the sound that the voice sends.
    /// Being obstructed removes nothing from the sound that the voice sends.
    send_dulling: Dulling,
    /// The bus that the voice has just stopped sending to, with the gains at which the voice was sent to that bus.
    /// The mixer sends the voice to that bus one more time, and the gains go down to silence.
    leaving: Option<(u16, (f32, f32))>,
    /// The voice was asked to stop.
    /// The voice fades out over the next buffer, and then the voice is finished.
    stopping: bool,
    /// The voice waited in the previous block, because of a pause of its bus, so the voice did not move (see `crate::bus`).
    paused: bool,
    /// The voice is finished.
    /// The mixer no longer mixes the voice.
    /// The voice is on its way back to the [`MixerControl`], which drops the voice.
    finished: bool,
}

/// The values that a voice is started with, except its source.
struct Start {
    position: VoicePosition,
    gain: f32,
    bus: BusId,
    priority: Priority,
    sound: Option<Sound>,
    pitch: f32,
    fade_in: f32,
    attenuation: Option<Attenuation>,
    occlusion: f32,
    obstruction: f32,
    send: Option<VoiceSend>,
}

/// The send of a voice, in the form that the audio thread keeps: the slot of the bus, and the gain.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Sent {
    slot: u16,
    gain: f32,
}

impl From<VoiceSend> for Sent {
    fn from(send: VoiceSend) -> Self {
        Self {
            slot: send.bus.slot(),
            gain: send.gain,
        }
    }
}

/// The time, in seconds, that a voice takes to go from not hidden at all to fully hidden, or back.
/// The thing that hides a sound comes between the sound and the listener all at once.
/// Examples are a door that closes, or a corner that something goes around.
/// The program finds this out with whatever test the program uses.
/// If the sound changed as fast, the listener would hear a jump.
const HIDING_SECONDS: f32 = 0.1;

/// How much a voice is hidden now, while this value moves to the last value that was set.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Hidden {
    /// From 0, which is not hidden at all, to 1, which is fully hidden.
    now: f32,
    target: f32,
}

impl Hidden {
    /// Hidden by `amount` immediately.
    /// A voice starts in this state.
    fn by(amount: f32) -> Self {
        let amount = hidden_by(amount);
        Self {
            now: amount,
            target: amount,
        }
    }

    /// Goes `frames` frames further, at `rate` frames per second, towards the target value.
    /// Returns the number of these frames during which the value was still moving.
    /// Returns `None` if the value is already at its target.
    fn advance(&mut self, frames: usize, rate: u32) -> Option<usize> {
        if self.now == self.target {
            return None;
        }
        let per_frame = 1.0 / (rate as f32 * HIDING_SECONDS);
        let left = (self.target - self.now).abs() / per_frame;
        if left <= frames as f32 {
            self.now = self.target;
            Some((left.ceil() as usize).clamp(1, frames))
        } else {
            self.now += per_frame * frames as f32 * (self.target - self.now).signum();
            Some(frames)
        }
    }
}

/// Where a voice is between silence and its own gain, when the voice fades in or fades out over a time that the listener can hear as a fade (see [`AudioEngine::fade_out`](crate::AudioEngine::fade_out)).
/// Every change of gain also takes a few milliseconds, but that short time is different.
/// That short time exists so that the listener does not hear the change.
///
/// The level moves at a constant speed from one end to the other end, and the gain is the sine of the level.
/// When two sounds cross, one fading out and one fading in, the powers of the two sounds then add up to the power that one sound has alone.
/// If the gains moved at a constant speed instead, the gains would add up to the gain that one sound has alone.
/// For two sounds that are not the same sound, this would make a drop in level at the middle of the crossing.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Fade {
    /// From 0, which is silence, to 1, which is the own gain of the voice.
    level: f64,
    /// How much of that range the level moves in one second.
    /// The level can move up or down.
    /// At 0, the level does not move.
    per_second: f64,
}

impl Fade {
    /// Not fading.
    /// The voice is at its own gain.
    const NONE: Fade = Fade {
        level: 1.0,
        per_second: 0.0,
    };

    /// A fade that starts from silence and reaches the own gain of the voice in `seconds`.
    /// If `seconds` is zero, or is not a valid time, the fade is already at the own gain of the voice.
    fn in_over(seconds: f32) -> Self {
        if seconds.is_finite() && seconds > 0.0 {
            Fade {
                level: 0.0,
                per_second: 1.0 / seconds as f64,
            }
        } else {
            Fade::NONE
        }
    }

    /// Starts to move to silence, from the current level, to reach silence in `seconds`.
    /// Returns `false` if the level is already at silence, or if `seconds` is not a valid time.
    /// In that case, the only thing left to do is to stop the voice.
    fn out_over(&mut self, seconds: f32) -> bool {
        if !(seconds.is_finite() && seconds > 0.0 && self.level > 0.0) {
            return false;
        }
        self.per_second = -self.level / seconds as f64;
        true
    }

    /// The fade is moving, up or down.
    fn fading(&self) -> bool {
        self.per_second != 0.0
    }

    /// Where the fade will be after `frames` more frames.
    fn after(mut self, frames: usize, rate: u32) -> Self {
        self.advance(frames, rate);
        self
    }

    /// The voice was asked to fade out: the level goes down, or it is already at silence.
    fn leaving(&self) -> bool {
        self.per_second < 0.0 || self.over()
    }

    /// Goes `frames` frames further at `rate` frames per second.
    /// Returns the number of these frames during which the fade was still moving.
    /// This number is smaller than `frames` if the fade reached its end.
    /// Returns `None` if the voice is not fading.
    fn advance(&mut self, frames: usize, rate: u32) -> Option<usize> {
        if !self.fading() {
            return None;
        }
        let end = if self.per_second > 0.0 { 1.0 } else { 0.0 };
        let per_frame = self.per_second / rate as f64;
        let left = (end - self.level) / per_frame;
        if left <= frames as f64 {
            self.level = end;
            self.per_second = 0.0;
            Some((left.ceil() as usize).clamp(1, frames))
        } else {
            self.level += per_frame * frames as f64;
            Some(frames)
        }
    }

    /// The number that the gain of the voice is multiplied by, at the place that the fade has reached.
    fn gain(&self) -> f32 {
        if self.level >= 1.0 {
            1.0
        } else {
            (self.level * std::f64::consts::FRAC_PI_2).sin() as f32
        }
    }

    /// The fade out is complete: the level is at silence and stays at silence.
    /// A fade in also starts from silence, but a fade in does not stay at silence, so a fade in is not in this state.
    fn over(&self) -> bool {
        self.level <= 0.0 && !self.fading()
    }
}

/// The filter that dulls a voice that is far away (see [`Attenuation::far_cutoff`](crate::Attenuation::far_cutoff)).
/// The filter has one pole.
/// The filter lets the sound under its cutoff pass, and removes half of the sound above its cutoff for each octave.
/// This is the gentle slope of a sound that is heard through a large amount of air.
///
/// The mixer runs the filter on the sound of a voice before the mixer applies the gains of the voice, not after.
/// So a voice that is brought down to silence is silent, whatever part of a sound the filter still holds.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Dulling {
    /// At each frame, the output of the filter moves from its last output towards the input.
    /// This value says how much of that distance the output moves at each frame.
    /// At 1, the output moves all of the distance, and nothing is dulled.
    /// The lower the cutoff is, the smaller this value is.
    pace: f32,
    /// The pace that the cutoff of the block that is being mixed requires.
    /// `pace` reaches this value over the block.
    target: f32,
    /// The last output of the filter, left and right.
    last: (f32, f32),
}

/// The number of frames of a voice that the filter dulls in one step.
/// Between two steps, the filter checks whether the sound that the filter holds has faded to nothing (see [`Dulling::run`]).
const DULLING_CHUNK: usize = 32;

/// Under this value, the sound that the filter holds counts as nothing.
/// This value is far below any sound that can be heard.
/// This value is also far above the very small float numbers that make a processor slow.
const DULLING_SILENCE: f32 = 1e-15;

impl Dulling {
    /// Nothing is dulled.
    const OPEN: Dulling = Dulling {
        pace: 1.0,
        target: 1.0,
        last: (0.0, 0.0),
    };

    /// The pace for a cutoff of `cutoff` hertz at `rate` frames per second.
    /// The pace is 1 when there is no cutoff.
    fn pace_for(cutoff: Option<f32>, rate: u32) -> f32 {
        match cutoff {
            Some(hertz) => 1.0 - (-std::f32::consts::TAU * hertz / rate as f32).exp(),
            None => 1.0,
        }
    }

    /// The filter dulls nothing, and the filter is not going to dull anything.
    /// The mixer mixes the voice as if the filter did not exist.
    fn idle(&self) -> bool {
        self.pace == 1.0 && self.target == 1.0
    }

    /// Dulls the stereo `frames` in place.
    /// At each frame, the pace moves by `step` towards its target, and never past its target.
    /// At a pace of 1, the output is the same as the input, whatever the filter held.
    /// So a voice moves smoothly into the dulled state, and out of the dulled state, with no jump in either direction.
    fn run(&mut self, frames: &mut [f32], step: f32) {
        for chunk in frames.chunks_mut(DULLING_CHUNK * 2) {
            for frame in chunk.chunks_exact_mut(2) {
                // (The sum of the steps is not exactly equal to the value that was divided to make the steps.)
                self.pace = if step > 0.0 {
                    (self.pace + step).min(self.target)
                } else {
                    (self.pace + step).max(self.target)
                };
                let left = self.last.0 + self.pace * (frame[0] - self.last.0);
                let right = self.last.1 + self.pace * (frame[1] - self.last.1);
                // Two samples that are as large as a float can hold, and that have opposite signs, are further apart than a float can hold.
                self.last = (finite_or_zero(left), finite_or_zero(right));
                frame[0] = self.last.0;
                frame[1] = self.last.1;
            }
            // When a sound stops coming in, the sound that the filter holds becomes smaller for ever.
            // The numbers become too small for the processor to work with them fast.
            if self.last.0.abs() < DULLING_SILENCE {
                self.last.0 = 0.0;
            }
            if self.last.1.abs() < DULLING_SILENCE {
                self.last.1 = 0.0;
            }
        }
    }
}

/// Mixes one block of what a voice plays, whatever kind of source that is.
/// Returns whether the voice has finished.
fn mix_source(
    source: &mut Source,
    playhead: &mut f64,
    speed: &mut Speed,
    kernel: &Kernel,
    device_sample_rate: u32,
    output: &mut Output,
) -> bool {
    match source {
        Source::Clip { clip, lap } => mix_clip(
            clip,
            lap,
            playhead,
            speed,
            kernel,
            device_sample_rate,
            output,
        ),
        Source::Stream(reader) => {
            mix_stream(reader, playhead, speed, kernel, device_sample_rate, output)
        }
    }
}

impl Voice {
    fn new(id: VoiceId, source: Source, start: Start) -> Self {
        let Start {
            position,
            gain,
            bus,
            priority,
            sound,
            pitch,
            fade_in,
            attenuation,
            occlusion,
            obstruction,
            send,
        } = start;
        let fade = Fade::in_over(fade_in);
        Self {
            pitch,
            speed: Speed::at(pitch),
            id,
            source,
            position,
            gain,
            bus: bus.slot(),
            priority,
            sound,
            started: 0,
            fresh: true,
            playhead: 0.0,
            origin: (0.0, 0.0),
            jump: None,
            returning: false,
            late: false,
            shared_place: None,
            // A voice that fades in does start from silence.
            settled_gains: (fade != Fade::NONE).then_some((0.0, 0.0)),
            target: (0.0, 0.0),
            audibility: 0.0,
            admitted: false,
            heard: false,
            fade,
            attenuation,
            hidden: Hidden::by(occlusion),
            obstructed: Hidden::by(obstruction),
            hiding: 0,
            dulling: Dulling::OPEN,
            send: send.map(Sent::from),
            send_target: (0.0, 0.0),
            // This is the same as for the sound that comes straight from the voice: the send starts from silence if the voice fades in.
            send_settled: (fade != Fade::NONE).then_some((0.0, 0.0)),
            send_dulling: Dulling::OPEN,
            leaving: None,
            stopping: false,
            paused: false,
            finished: false,
        }
    }

    /// Whether the voice waits in a block in which its bus runs as `flow` says: the voice does not move, and nobody hears it.
    /// A voice waits on a frozen bus.
    /// A voice that has not played any frame yet also waits on a bus that stops.
    /// Its first frames would only be heard for a few milliseconds, as the bus goes down to silence.
    /// So a sound that is started at the moment of a pause starts when the pause ends, from its first frame.
    fn waits(&self, flow: Flow) -> bool {
        flow == Flow::Frozen || (self.fresh && flow == Flow::Stopping)
    }

    /// Puts the voice where `cue` says, before its first block.
    fn cue(&mut self, cue: Cue) {
        match &mut self.source {
            Source::Clip { clip, lap } => {
                if let (Some(lap), Some((start, end))) = (lap.as_mut(), cue.region) {
                    (lap.start, lap.end) = (start, end);
                }
                self.playhead = clip_place(clip, lap.as_mut(), cue.start);
            }
            Source::Stream(_) => self.origin = (0.0, cue.start),
        }
    }

    /// Goes to the place `seconds` in the sound.
    /// Nobody hears the voice at this moment.
    /// A stream first has to decode this place, and the voice waits for it.
    fn jump_to(&mut self, seconds: f64) {
        match &mut self.source {
            Source::Clip { clip, lap } => {
                if let Some(lap) = lap {
                    lap.repeated = false;
                }
                self.playhead = clip_place(clip, lap.as_mut(), seconds);
                self.jump = None;
            }
            Source::Stream(reader) => {
                reader.seek(seconds);
                self.jump = Some(Jump::Arriving(seconds));
            }
        }
        self.heard = false;
        if !self.fresh {
            // The voice glides in at the new place, so there is no click.
            self.settled_gains = Some((0.0, 0.0));
            self.send_settled = Some((0.0, 0.0));
            self.leaving = None;
        }
    }

    /// Ends the wait of [`Jump::Arriving`] if the stream has come to the place, and the wait of [`Jump::Filling`] if there is enough to play.
    fn arrive(&mut self) {
        if let (Some(Jump::Arriving(seconds)), Source::Stream(reader)) =
            (self.jump, &mut self.source)
        {
            if let Some(first) = reader.arrived() {
                self.playhead = first as f64;
                self.origin = (self.playhead, seconds);
                self.jump = Some(Jump::Filling);
            }
        }
        if let (Some(Jump::Filling), Source::Stream(reader)) = (self.jump, &self.source) {
            if reader.is_ready() {
                self.jump = None;
            }
        }
    }

    /// Whether the voice is about to start with a fade in, and its stream has no frames yet.
    /// The fade waits with the voice, or a part of it would pass in silence and the sound would start in the middle of the fade.
    fn is_late(&self) -> bool {
        self.fresh
            && self.fade.per_second > 0.0
            && !self.stopping
            && matches!(&self.source, Source::Stream(reader) if !reader.is_ready())
    }

    /// The place that the voice has reached in its sound, in seconds.
    /// A voice that is going to another place is already told as there.
    /// For a stream that loops, the laps are not taken off.
    fn place(&self) -> f64 {
        if let Some(Jump::Leaving(seconds) | Jump::Arriving(seconds)) = self.jump {
            return seconds;
        }
        let (rate, (from, seconds)) = match &self.source {
            Source::Clip { clip, .. } => (clip.sample_rate, (0.0, 0.0)),
            Source::Stream(reader) => (reader.sample_rate(), self.origin),
        };
        seconds + (self.playhead - from) / f64::from(rate.max(1))
    }

    /// Why the mixer sent this voice back.
    fn why_it_ended(&self) -> EndReason {
        if self.finished {
            if self.stopping || self.fade.leaving() {
                EndReason::Stopped
            } else {
                EndReason::Finished
            }
        } else if self.fresh {
            // The list of voices was full, and the voice did not get a place, or lost its place before the first block.
            EndReason::NotPlayed
        } else {
            EndReason::Replaced
        }
    }
}

/// The time that a voice takes to move from one gain to another gain (or to silence, when the voice is stopped), instead of jumping to the new gain.
/// A jump in gain is a jump in the waveform, and the listener hears a click.
/// This click happens when the game mutes the music, or cuts a loop.
/// A fainter click happens on every buffer when a moving listener changes the panning of a voice.
/// Five milliseconds is too short to hear as a fade, and long enough to leave no click.
/// This time is limited by the length of the buffer that is being filled: a change always completes inside the buffer that applies the change.
const DECLICK_SECONDS: f64 = 0.005;

/// The largest number of voices that play at the same time, heard or not heard (see [`AudioEngine::set_bus_voice_limit`](crate::AudioEngine::set_bus_voice_limit) for how many voices are heard).
/// The list that holds the voices is allocated at this size and never grows, because growing the list would be an allocation on the audio thread.
/// When the list is full and a new voice is started, the new voice takes the place of the voice that matters least, if that voice matters less than the new voice (see [`Priority`]).
/// Otherwise the mixer refuses the new voice, and reports the new voice as finished immediately.
pub const MAX_VOICES: usize = 1024;

/// The number of commands that can be on their way to the audio thread at the same time.
/// The audio thread takes all the commands at each buffer, every few milliseconds.
/// The [`MixerControl`] keeps any commands that do not fit.
const COMMAND_QUEUE: usize = 1024;

/// The number of finished voices that can be on their way back at the same time.
/// The finished voices that do not fit wait in the mixer, without being mixed, for the next buffer.
const RETIRED_QUEUE: usize = 1024;

/// The things that the mixer has finished with and sends back to be dropped.
// (A voice is much larger than the other things, and goes back as it is.
// To go back in a box, the voice would have to be put in a box here, on the audio thread.)
#[allow(clippy::large_enum_variant)]
enum Retired {
    Voice(Voice),
    /// With the effects that the bus had.
    Bus(Bus),
    Effect(Box<Unit>),
}

/// The half of the mixer that makes the sound.
/// This half belongs to the audio thread (see the documentation of the module).
pub struct Mixer {
    /// The list never holds more than [`MAX_VOICES`] voices.
    voices: Vec<Voice>,
    /// The place of each voice in that list, found by the id of the voice.
    /// The mixer uses this to find the voice that a command is for (see `crate::voices`).
    places: Places,
    /// Chooses the voices that are heard (see `crate::voices`).
    ranking: Ranking,
    /// The number of voices that have been started.
    started: u32,
    /// The number of voices that were mixed in the last block, for any code that asks the [`MixerControl`].
    heard: Arc<AtomicUsize>,
    /// What the voices are mixed into (see `crate::bus`).
    buses: Buses,
    listener: Listener,
    /// How a voice becomes quieter with distance, unless the voice has its own way to do this.
    attenuation: Attenuation,
    /// What happens to a voice when the voice is hidden from the listener, and what happens to the sound that comes straight from a voice when the voice is obstructed.
    occlusion: Muffling,
    obstruction: Muffling,
    /// How fast sound travels, in units of the world per second.
    /// The Doppler effect is measured against this speed.
    speed_of_sound: f32,
    /// Reads a source between its frames when the rate of the source is not the rate of the device.
    /// This is built one time here, never on the audio thread.
    kernel: Kernel,
    /// The place where the mixer first mixes a voice that is dulled, or that sends to a bus in addition to its own bus, before the mixer mixes the voice into a bus.
    /// This place is one block of stereo frames, with the voice as it is recorded.
    scratch: Box<[f32]>,
    /// A second block of the same kind, for the sound that comes straight from the voice, when that sound is not the sound that the voice sends.
    direct: Box<[f32]>,
    /// What the mixer measures about itself for any code that asks, if any code has asked (see `crate::profile`).
    meters: Arc<Meters>,
    /// Whether any code has asked.
    /// The mixer finds this out one time for each buffer.
    profiling: bool,
    /// For the block that is being mixed: the number of voices that play into each bus, the number of these voices that are mixed, and the number of voices that are streams.
    tally: [(u32, u32); MAX_BUSES],
    streams: u32,
    /// The commands that the [`MixerControl`] sends.
    commands: spsc::Receiver<Queued>,
    /// The voices that are finished, and the buses and effects that were removed.
    /// The mixer sends them back to the [`MixerControl`].
    retired: spsc::Sender<Retired>,
}

/// What an instance of an event plays, ready for the mixer.
/// This is either the clip that the event selected, at the rate of the device, or the stream that the instance opened, with the feeder of the stream running.
pub(crate) enum Playing {
    /// With the part of the clip that repeats, if the clip loops (see [`Cue::region`]).
    Clip(Arc<Clip>, Option<(usize, usize)>),
    Stream(StreamReader),
}

/// A voice that is an instance of an event, in the form that the control tracks.
/// The control keeps the values that the voice was given before any parameter changed them.
struct Instance {
    event: EventId,
    gain: f32,
    pitch: f32,
    /// The emitter that the instance was posted on, if the instance was posted on an emitter and this emitter still exists.
    emitter: Option<EmitterId>,
}

/// The half of the mixer that every thread except the audio thread talks to.
/// This half sends commands to the mixer, and knows which voices are still playing.
pub struct MixerControl {
    commands: spsc::Sender<Queued>,
    /// The commands that the queue had no room for, oldest first.
    /// The control sends these commands, in order, as soon as the queue has room.
    backlog: VecDeque<Queued>,
    /// The things that the mixer has finished with, which are dropped here.
    retired: spsc::Receiver<Retired>,
    /// The voices that came back, for the program to ask for (see `crate::ended`).
    ended: Ended,
    /// The voices that were started and have not yet come back.
    /// These voices are playing, are about to play, or are fading out after a `Stop`.
    /// Each voice comes with what tells how far the voice has come (see `crate::progress`).
    live: HashMap<VoiceId, Following>,
    /// The bus graph, in the state that the commands sent until now have made.
    buses: BusTable,
    /// The effects on those buses.
    effects: EffectTable,
    /// The clips that have a limit of their own.
    clips: ClipLimits,
    /// What the events of the game sound like (see `crate::event`).
    events: Events,
    /// Among the voices that were started and have not yet come back, the voices that are instances of an event.
    instances: HashMap<VoiceId, Instance>,
    /// The parameters of the game and the things that the parameters drive (see `crate::parameter`).
    parameters: Parameters,
    /// The gain that each bus was given directly, when this gain is not 1.
    /// The parameters that are bound to the gain of the bus multiply this gain.
    bus_gains: HashMap<BusId, f32>,
    /// The buses that were put on pause and that have not gone on since.
    paused: HashSet<BusId>,
    /// The things that make sound in the world of the game (see `crate::emitter`).
    emitters: Emitters,
    /// The number of voices that the mixer mixed in its last block.
    heard: Arc<AtomicUsize>,
    /// What the mixer measures about itself, when the mixer is asked to measure (see `crate::profile`).
    meters: Arc<Meters>,
    /// Nothing fills buffers.
    /// Commands are dropped and not sent (see [`MixerControl::detach`]).
    detached: bool,
}

impl MixerControl {
    /// Sends a command, which is applied at the start of the next [`Mixer::fill_buffer`] call.
    /// This thread never waits for the audio thread, and the audio thread never waits for this thread.
    ///
    /// The queue to the mixer can be full: the callback of the mixer has stopped coming, or a thousand commands were sent within one buffer.
    /// In that case, the command is kept here and sent with a later command.
    /// Among the kept commands, a command that only sets a value replaces a command that sets the same value, because only the last one can matter.
    /// The render thread sends the pose of the listener every frame, and these commands must not accumulate without limit behind a device that went away.
    pub fn queue(&mut self, command: AudioCommand) {
        self.queue_cued(command, Cue::default());
    }

    /// Sends a command that starts a voice at the place that `cue` says (see [`MixerControl::queue`]).
    pub fn queue_cued(&mut self, mut command: AudioCommand, cue: Cue) {
        self.collect();
        if self.detached {
            return;
        }
        let started = match &command {
            AudioCommand::Play { id, clip, .. } => {
                Some((*id, Following::clip(clip, cue.region, cue.start)))
            }
            AudioCommand::PlayStream { id, reader, .. } => {
                Some((*id, Following::stream(reader, cue.start)))
            }
            _ => None,
        };
        let cued = started.map(|(id, following)| {
            let place = following.place();
            self.live.insert(id, following);
            Cued { cue, place }
        });
        // A voice for a bus that no longer exists plays into the master.
        if let AudioCommand::Play { bus, .. } | AudioCommand::PlayStream { bus, .. } = &mut command
        {
            if self.buses.slot(*bus).is_err() {
                *bus = BusId::MASTER;
            }
        }
        // And a voice sends to a bus that exists, or to no bus.
        if let AudioCommand::Play { send, .. }
        | AudioCommand::PlayStream { send, .. }
        | AudioCommand::SetVoiceSend(_, send) = &mut command
        {
            if send.is_some_and(|send| self.buses.slot(send.bus).is_err()) {
                *send = None;
            }
        }

        let supersedes = |kept: &Queued| match (&command, &kept.command) {
            (AudioCommand::SetListener(_), AudioCommand::SetListener(_))
            | (AudioCommand::SetSpeedOfSound(_), AudioCommand::SetSpeedOfSound(_))
            | (AudioCommand::SetAttenuation(_), AudioCommand::SetAttenuation(_))
            | (AudioCommand::SetOcclusion(_), AudioCommand::SetOcclusion(_))
            | (AudioCommand::SetObstruction(_), AudioCommand::SetObstruction(_)) => true,
            (AudioCommand::Seek(a, _), AudioCommand::Seek(b, _))
            | (AudioCommand::SetVoicePosition(a, _), AudioCommand::SetVoicePosition(b, _))
            | (AudioCommand::SetVoiceVelocity(a, _), AudioCommand::SetVoiceVelocity(b, _))
            | (AudioCommand::SetVoiceOcclusion(a, _), AudioCommand::SetVoiceOcclusion(b, _))
            | (AudioCommand::SetVoiceObstruction(a, _), AudioCommand::SetVoiceObstruction(b, _))
            | (AudioCommand::SetVoiceSend(a, _), AudioCommand::SetVoiceSend(b, _))
            | (AudioCommand::SetVoiceGain(a, _), AudioCommand::SetVoiceGain(b, _))
            | (AudioCommand::SetVoicePriority(a, _), AudioCommand::SetVoicePriority(b, _))
            | (AudioCommand::SetVoicePitch(a, _), AudioCommand::SetVoicePitch(b, _)) => a == b,
            (AudioCommand::SetSoundLimit(a), AudioCommand::SetSoundLimit(b)) => a.key == b.key,
            (AudioCommand::SetBusGain(a, _), AudioCommand::SetBusGain(b, _))
            | (AudioCommand::SetBusPaused(a, _), AudioCommand::SetBusPaused(b, _))
            | (AudioCommand::SetBusVoiceLimit(a, _), AudioCommand::SetBusVoiceLimit(b, _)) => {
                a == b
            }
            (
                AudioCommand::SetBusSend { from, to, .. },
                AudioCommand::SetBusSend {
                    from: kept_from,
                    to: kept_to,
                    ..
                },
            ) => (from, to) == (kept_from, kept_to),
            (AudioCommand::SetEffect { id, .. }, AudioCommand::SetEffect { id: kept, .. })
            | (
                AudioCommand::SetEffectEnabled { id, .. },
                AudioCommand::SetEffectEnabled { id: kept, .. },
            ) => id == kept,
            _ => false,
        };
        // The command is replaced in place, so the backlog keeps its order: the `Play` of a voice still comes before the settings that follow it.
        // A command is never replaced across a command that adds or removes a bus.
        // A setting that was kept from before such a command names a slot, and that slot may hold another bus after the command.
        let recent = self
            .backlog
            .iter()
            .rposition(|kept| kept.command.reuses_slots())
            .map_or(0, |index| index + 1);
        let superseded = self.backlog.iter().skip(recent).position(supersedes);
        let queued = Queued { command, cued };
        match superseded {
            Some(index) => self.backlog[recent + index] = queued,
            None => self.backlog.push_back(queued),
        }
        while let Some(command) = self.backlog.pop_front() {
            if let Err(command) = self.commands.push(command) {
                self.backlog.push_front(command);
                break;
            }
        }
    }

    /// Takes back the things that the mixer has finished with, and drops them.
    /// The memory of a clip is freed here, a stream is shut down here, and a [`Processor`] of the caller is dropped here, not on the audio thread.
    fn collect(&mut self) {
        while let Some(retired) = self.retired.pop() {
            match retired {
                Retired::Voice(voice) => {
                    self.live.remove(&voice.id);
                    let instance = self.instances.remove(&voice.id);
                    self.ended.add(EndedVoice {
                        voice: voice.id,
                        event: instance.as_ref().map(|instance| instance.event),
                        emitter: instance.and_then(|instance| instance.emitter),
                        why: voice.why_it_ended(),
                    });
                }
                // The bus is dropped with the memory that the bus mixed in, and with its effects.
                Retired::Bus(bus) => drop(bus),
                Retired::Effect(unit) => drop(unit),
            }
        }
    }

    /// From now on, every command is dropped and not sent.
    /// This is for a control whose mixer nothing runs, which is the case of an engine that was made to mix nothing.
    /// In that case, the commands would only accumulate.
    /// Buses can still be created and arranged, so that a caller does not need to know whether there is sound.
    pub fn detach(&mut self) {
        self.detached = true;
    }

    /// Adds a bus that plays into `output`, at a gain of 1.
    pub fn create_bus(&mut self, output: BusId) -> Result<BusId, BusError> {
        let (id, slot, output) = self.buses.create(output)?;
        if !self.detached {
            // The memory that the bus mixes in is allocated here, by `Bus::new`, not on the audio thread.
            let bus = Bus::new(Some(output));
            self.queue(AudioCommand::CreateBus { slot, bus });
        }
        Ok(id)
    }

    /// Removes a bus.
    /// From then on, the voices and the buses that played into the removed bus play into the output of the removed bus.
    /// This change happens at once, without a fade: bring the gain of the bus to 0 first if sound is going through the bus.
    /// The effects of the bus are removed with the bus.
    pub fn remove_bus(&mut self, bus: BusId) -> Result<(), BusError> {
        let slot = self.buses.remove(bus)?;
        self.effects.remove_bus(slot);
        // Nothing drives a thing that no longer exists: not the gain of the bus, and not the settings of the effects that were removed with the bus.
        self.bus_gains.remove(&bus);
        self.paused.remove(&bus);
        let effects = &self.effects;
        self.parameters.forget(|target| match target {
            Target::BusGain(gone) => *gone == bus,
            Target::Effect(id, _) => effects.bus_of(*id).is_err(),
            Target::EventGain(_) | Target::EventPitch(_) => false,
        });
        self.queue(AudioCommand::RemoveBus(slot));
        Ok(())
    }

    /// Where the instances of `event` send because the event itself says so.
    #[cfg(test)]
    pub fn event_send(&self, event: EventId) -> Option<VoiceSend> {
        self.events.send_of(event)
    }

    /// Whether `event` is an event that exists.
    pub fn has_event(&self, event: EventId) -> bool {
        self.events.contains(event)
    }

    /// Checks whether `bus` is a bus that exists.
    /// Returns an error if `bus` does not exist.
    pub fn check_bus(&self, bus: BusId) -> Result<(), BusError> {
        self.buses.slot(bus).map(|_| ())
    }

    /// Sets the gain of a bus.
    /// The bus moves smoothly to this gain.
    /// If the bus no longer exists, nothing is set.
    pub fn set_bus_gain(&mut self, bus: BusId, gain: f32) {
        if self.buses.slot(bus).is_ok() {
            self.bus_gains.insert(bus, gain);
            // This gain is multiplied by the result of the parameters that are bound to the gain of the bus.
            self.refresh(Target::BusGain(bus));
        }
    }

    /// Puts a bus on pause, or lets the bus go on.
    /// On pause, the bus stops: its voices, its effects and the buses that play into it stay as they are, and they continue from there when the bus goes on.
    /// If the bus no longer exists, nothing is set.
    pub fn set_bus_paused(&mut self, bus: BusId, paused: bool) {
        if let Ok(slot) = self.buses.slot(bus) {
            if paused {
                self.paused.insert(bus);
            } else {
                self.paused.remove(&bus);
            }
            self.queue(AudioCommand::SetBusPaused(slot, paused));
        }
    }

    /// Whether `bus` itself was put on pause, and has not gone on since.
    /// The answer is `false` for a bus that is only held by a pause on a bus that it plays through, and for a bus that no longer exists.
    pub fn is_bus_paused(&self, bus: BusId) -> bool {
        self.paused.contains(&bus)
    }

    /// Whether `bus` waits: it was put on pause itself, or it plays through a bus that was put on pause.
    /// `outputs` gives the bus that each bus plays into.
    fn bus_waits(&self, bus: BusId, outputs: &HashMap<BusId, Option<BusId>>) -> bool {
        // The buses never play into each other in a circle, so this ends at the master.
        let mut next = Some(bus);
        while let Some(bus) = next {
            if self.is_bus_paused(bus) {
                return true;
            }
            next = outputs.get(&bus).copied().flatten();
        }
        false
    }

    /// Limits how many of the voices that play into `bus`, directly or through other buses, are heard at the same time.
    /// With `None`, all of these voices can be heard.
    /// If the bus no longer exists, nothing is set.
    pub fn set_bus_voice_limit(&mut self, bus: BusId, limit: Option<usize>) {
        if let Ok(slot) = self.buses.slot(bus) {
            let limit = limit.map(|limit| limit.min(u16::MAX as usize) as u16);
            self.queue(AudioCommand::SetBusVoiceLimit(slot, limit));
        }
    }

    /// Limits how many of the voices that play `clip` are heard at the same time, on any bus.
    /// With `None`, all of these voices can be heard.
    /// The clip is identified by its `Arc`.
    /// The limit counts the voices that are started from the first time the clip is given a limit.
    pub fn set_clip_voice_limit(&mut self, clip: &Arc<Clip>, limit: Option<usize>) {
        let limit = limit.map(|limit| limit.min(u16::MAX as usize) as u16);
        let sound = self.clips.set(clip, limit);
        self.queue(AudioCommand::SetSoundLimit(sound));
    }

    /// The sound that `clip` is, for a voice that is about to play the clip.
    /// This is the value to give to [`AudioCommand::Play`].
    /// Returns `None` for a clip that was never given a limit.
    pub fn sound_of(&self, clip: &Arc<Clip>) -> Option<Sound> {
        self.clips.of(clip)
    }

    /// Makes `bus` play into `output` instead of its previous output.
    pub fn set_bus_output(&mut self, bus: BusId, output: BusId) -> Result<(), BusError> {
        let (slot, output) = self.buses.set_output(bus, output)?;
        self.queue(AudioCommand::SetBusOutput { slot, output });
        Ok(())
    }

    /// Also sends the output of `from` to `to`, at `gain`.
    /// If this send already exists, changes the gain of this send.
    pub fn set_bus_send(&mut self, from: BusId, to: BusId, gain: f32) -> Result<(), BusError> {
        let (from, to) = self.buses.add_send(from, to)?;
        self.queue(AudioCommand::SetBusSend { from, to, gain });
        Ok(())
    }

    /// Ends the send from `from` to `to`, if this send exists.
    pub fn remove_bus_send(&mut self, from: BusId, to: BusId) -> Result<(), BusError> {
        let (from, to) = self.buses.remove_send(from, to)?;
        self.queue(AudioCommand::RemoveBusSend { from, to });
        Ok(())
    }

    /// Adds `effect` to `bus`, after the effects that the bus already has, for a device at `sample_rate`.
    pub fn add_effect(
        &mut self,
        bus: BusId,
        effect: Effect,
        sample_rate: u32,
    ) -> Result<EffectId, EffectError> {
        let slot = self.bus_for_effects(bus)?;
        let id = self.effects.add(slot, Some(&effect))?;
        if !self.detached {
            // All the memory that the effect will ever use is allocated here, by `Unit::new`, not on the audio thread.
            let unit = Box::new(Unit::new(id, &effect, sample_rate));
            self.queue(AudioCommand::AddEffect { bus: slot, unit });
        }
        Ok(id)
    }

    /// Adds an effect that the caller made to `bus`, after the effects that the bus already has.
    pub fn add_custom_effect(
        &mut self,
        bus: BusId,
        processor: Box<dyn Processor>,
    ) -> Result<EffectId, EffectError> {
        let slot = self.bus_for_effects(bus)?;
        let id = self.effects.add(slot, None)?;
        if !self.detached {
            let unit = Box::new(Unit::custom(id, processor));
            self.queue(AudioCommand::AddEffect { bus: slot, unit });
        }
        Ok(id)
    }

    fn bus_for_effects(&self, bus: BusId) -> Result<u16, EffectError> {
        self.buses.slot(bus).map_err(|_| EffectError::UnknownBus)
    }

    /// Gives the effect `id` new settings.
    /// The effect moves to these settings.
    /// The settings must be settings for the kind of effect that the effect `id` is.
    pub fn set_effect(&mut self, id: EffectId, mut effect: Effect) -> Result<(), EffectError> {
        let bus = self.effects.set(id, effect)?;
        // A setting that a parameter drives still belongs to the parameter.
        self.parameters.settle(id, &mut effect);
        self.queue(AudioCommand::SetEffect { bus, id, effect });
        Ok(())
    }

    /// The settings that the effect `id` was last given directly.
    /// Returns `None` for an effect that has no settings because the effect is code of the program, and for an effect that does not exist.
    pub fn effect_settings(&self, id: EffectId) -> Option<Effect> {
        self.effects.settings(id)
    }

    /// Gives the effect `id` one setting, and leaves the other settings of the effect unchanged.
    /// Returns an error if no such effect exists, or if the effect is not of the kind that has this setting.
    pub fn set_effect_setting(
        &mut self,
        id: EffectId,
        setting: Setting,
        value: f32,
    ) -> Result<(), EffectError> {
        let mut effect = self
            .effects
            .settings(id)
            .ok_or(EffectError::UnknownEffect)?;
        if !setting.apply(&mut effect, value) {
            return Err(EffectError::WrongKind);
        }
        self.set_effect(id, effect)
    }

    /// Switches the effect `id` off, or back on.
    /// When the effect is off, the sound goes through the bus of the effect as if the effect were not there.
    pub fn set_effect_enabled(&mut self, id: EffectId, enabled: bool) -> Result<(), EffectError> {
        let bus = self.effects.set_enabled(id, enabled)?;
        self.queue(AudioCommand::SetEffectEnabled { bus, id, enabled });
        Ok(())
    }

    /// Removes the effect `id` from its bus.
    /// The removal happens at once, without a fade: switch the effect off first if sound is going through the effect.
    pub fn remove_effect(&mut self, id: EffectId) -> Result<(), EffectError> {
        let bus = self.effects.remove(id)?;
        self.parameters
            .forget(|target| matches!(target, Target::Effect(gone, _) if *gone == id));
        self.queue(AudioCommand::RemoveEffect { bus, id });
        Ok(())
    }

    /// Adds a game parameter, with the value `value`.
    pub fn create_parameter(&mut self, value: f32) -> ParameterId {
        self.parameters.create(value)
    }

    /// The value of parameter `id`, if such a parameter exists.
    pub fn parameter(&self, id: ParameterId) -> Option<f32> {
        self.parameters.value(id)
    }

    /// Sets parameter `id`.
    /// Everything that the parameter drives moves to the result that the curves of the parameter give for `value`.
    /// A parameter that no longer exists, or a value that is not a finite number, is ignored.
    pub fn set_parameter(&mut self, id: ParameterId, value: f32) {
        if self.parameters.set(id, value) {
            for target in self.parameters.targets_of(id) {
                self.refresh(target);
            }
        }
    }

    /// Removes parameter `id`.
    /// Each thing that the parameter drove goes back to the value that it has without the parameter.
    pub fn remove_parameter(&mut self, id: ParameterId) {
        self.emitters.forget_parameter(id);
        for target in self.parameters.remove(id) {
            self.refresh(target);
        }
    }

    /// From now on, `parameter` drives `target` through `curve`.
    pub fn bind(
        &mut self,
        parameter: ParameterId,
        target: Target,
        curve: Curve,
    ) -> Result<BindingId, ParameterError> {
        match target {
            Target::BusGain(bus) => {
                self.buses
                    .slot(bus)
                    .map_err(|_| ParameterError::UnknownBus)?;
            }
            Target::EventGain(event) | Target::EventPitch(event) => {
                if !self.events.contains(event) {
                    return Err(ParameterError::UnknownEvent);
                }
            }
            Target::Effect(id, setting) => {
                if self.effects.bus_of(id).is_err() {
                    return Err(ParameterError::UnknownEffect);
                }
                // The setting is a setting of the kind of effect that this effect is, or it is a setting of nothing.
                let has_it = |mut effect: Effect| setting.apply(&mut effect, 0.0);
                if !self.effects.settings(id).is_some_and(has_it) {
                    return Err(ParameterError::WrongKind);
                }
            }
        }
        let binding = self.parameters.bind(parameter, target, curve)?;
        self.refresh(target);
        Ok(binding)
    }

    /// Removes a binding.
    /// The target of the binding goes back to the value that it has without the binding.
    /// If the binding no longer exists, there is nothing to remove.
    pub fn unbind(&mut self, binding: BindingId) {
        if let Some(target) = self.parameters.unbind(binding) {
            self.refresh(target);
        }
    }

    /// Tells the audio thread the value that `target` must have now.
    /// This value comes from the value that `target` was given directly, and from the result of the parameters that are bound to `target`.
    fn refresh(&mut self, target: Target) {
        match target {
            Target::BusGain(bus) => {
                if let Ok(slot) = self.buses.slot(bus) {
                    let gain = self.bus_gains.get(&bus).copied().unwrap_or(1.0);
                    let gain = gain * self.parameters.factor(target);
                    self.queue(AudioCommand::SetBusGain(slot, gain));
                }
            }
            Target::EventGain(event) | Target::EventPitch(event) => {
                let playing: Vec<AudioCommand> = self
                    .instances
                    .iter()
                    .filter(|(_, instance)| instance.event == event)
                    .map(|(&voice, instance)| self.drive(voice, instance, target))
                    .collect();
                for command in playing {
                    self.queue(command);
                }
            }
            Target::Effect(id, _) => {
                let (Ok(bus), Some(mut effect)) =
                    (self.effects.bus_of(id), self.effects.settings(id))
                else {
                    return;
                };
                self.parameters.settle(id, &mut effect);
                self.queue(AudioCommand::SetEffect { bus, id, effect });
            }
        }
    }

    /// Adds an event.
    /// An event is something that happens in the game, together with what it sounds like.
    pub fn create_event(&mut self, event: Event) -> EventId {
        // The instances of the event count as one sound, whichever clip each instance plays.
        let key = self.clips.new_key();
        self.events.create(event, key)
    }

    /// Removes event `id`.
    /// The instances of the event continue to play.
    /// Nothing drives the gain of these instances any more.
    pub fn remove_event(&mut self, id: EventId) {
        if self.events.remove(id) {
            self.parameters
                .forget(|target| [Target::EventGain(id), Target::EventPitch(id)].contains(target));
        }
    }

    /// Selects what one more instance of event `id` must be played with (see [`MixerControl::start_instance`]).
    /// Returns `None` for an event that no longer exists or that has no clips.
    pub fn draw_event(&mut self, id: EventId) -> Option<Shot> {
        self.events.draw(id)
    }

    /// Starts `voice` as an instance of `event`.
    /// The voice plays `playing`, which is what `shot` selected, made ready to play.
    /// The voice plays at `position`.
    /// The voice is on `emitter`, if the instance is posted on an emitter.
    pub fn start_instance(
        &mut self,
        voice: VoiceId,
        event: EventId,
        shot: Shot,
        playing: Playing,
        position: VoicePosition,
        emitter: Option<EmitterId>,
    ) {
        // The instance is as hidden and as obstructed as the emitter that the instance is posted on.
        // The instance sends to the same place as that emitter, unless the event of the instance says where to send.
        let on = emitter.and_then(|id| self.emitters.get(id));
        let occlusion = on.map_or(0.0, |emitter| emitter.occlusion);
        let obstruction = on.map_or(0.0, |emitter| emitter.obstruction);
        let send = shot.send.or(on.and_then(|emitter| emitter.send));
        let own = self.emitters.own(emitter);
        let gain = shot.gain * self.parameters.factor_with(Target::EventGain(event), own);
        let pitch = shot.pitch * self.parameters.factor_with(Target::EventPitch(event), own);
        let mut cue = Cue::default();
        if let Playing::Clip(_, region) = &playing {
            cue.region = *region;
        }
        let command = match playing {
            Playing::Clip(clip, _) => AudioCommand::Play {
                id: voice,
                clip,
                position,
                looping: shot.looping,
                gain,
                bus: shot.bus,
                priority: shot.priority,
                sound: Some(shot.sound),
                pitch,
                fade_in: shot.fade_in,
                attenuation: shot.attenuation,
                occlusion,
                obstruction,
                send,
            },
            // The feeder of the stream decides whether the stream loops.
            Playing::Stream(reader) => AudioCommand::PlayStream {
                id: voice,
                reader,
                position,
                gain,
                bus: shot.bus,
                priority: shot.priority,
                pitch,
                sound: Some(shot.sound),
                fade_in: shot.fade_in,
                attenuation: shot.attenuation,
                occlusion,
                obstruction,
                send,
            },
        };
        if !self.detached {
            let instance = Instance {
                event,
                gain: shot.gain,
                pitch: shot.pitch,
                emitter: emitter.filter(|&id| self.emitters.get(id).is_some()),
            };
            self.instances.insert(voice, instance);
        }
        self.queue_cued(command, cue);
    }

    /// Makes the command that tells `voice`, an instance of an event, the current result of `target` for this voice.
    /// `target` is the gain or the pitch of that event.
    /// If the voice is on an emitter, the result uses the values that this emitter has of its own.
    /// Otherwise, the result uses the values that are shared by all.
    fn drive(&self, voice: VoiceId, instance: &Instance, target: Target) -> AudioCommand {
        let own = self.emitters.own(instance.emitter);
        let factor = self.parameters.factor_with(target, own);
        match target {
            Target::EventPitch(_) => AudioCommand::SetVoicePitch(voice, instance.pitch * factor),
            _ => AudioCommand::SetVoiceGain(voice, instance.gain * factor),
        }
    }

    /// Tells every instance for which `concerned` is true the current result of the parameters for the gain and for the pitch of the instance.
    fn drive_instances(&mut self, concerned: impl Fn(&Instance) -> bool) {
        let commands: Vec<AudioCommand> = self
            .instances
            .iter()
            .filter(|(_, instance)| concerned(instance))
            .flat_map(|(&voice, instance)| {
                let gain = Target::EventGain(instance.event);
                let pitch = Target::EventPitch(instance.event);
                [
                    self.drive(voice, instance, gain),
                    self.drive(voice, instance, pitch),
                ]
            })
            .collect();
        for command in commands {
            self.queue(command);
        }
    }

    /// Adds an emitter at `position`.
    /// An emitter is a thing that makes sound in the world of the game.
    pub fn create_emitter(&mut self, position: Position) -> EmitterId {
        self.emitters.create(position)
    }

    /// The place and the movement of emitter `id`, in the form that a voice posted on the emitter starts with.
    /// Returns `None` if no such emitter exists.
    pub fn emitter_place(&self, id: EmitterId) -> Option<VoicePosition> {
        let emitter = self.emitters.get(id)?;
        Some(VoicePosition::Moving(emitter.position, emitter.velocity))
    }

    /// Where emitter `id` is, if such an emitter exists.
    #[cfg(test)]
    pub fn emitter_position(&self, id: EmitterId) -> Option<Position> {
        self.emitters.get(id).map(|emitter| emitter.position)
    }

    /// The voices posted on emitter `id`.
    fn voices_on(&self, id: EmitterId) -> Vec<VoiceId> {
        self.instances
            .iter()
            .filter(|(_, instance)| instance.emitter == Some(id))
            .map(|(&voice, _)| voice)
            .collect()
    }

    /// Sets how fast emitter `id` moves and in which direction.
    /// Every voice posted on the emitter gets the same movement.
    pub fn set_emitter_velocity(&mut self, id: EmitterId, velocity: Velocity) {
        let Some(emitter) = self.emitters.get_mut(id) else {
            return;
        };
        emitter.velocity = velocity;
        for voice in self.voices_on(id) {
            self.queue(AudioCommand::SetVoiceVelocity(voice, velocity));
        }
    }

    /// Sets how much emitter `id` is hidden from the listener.
    /// Every voice posted on the emitter is hidden by the same amount.
    pub fn set_emitter_occlusion(&mut self, id: EmitterId, amount: f32) {
        let Some(emitter) = self.emitters.get_mut(id) else {
            return;
        };
        emitter.occlusion = amount;
        for voice in self.voices_on(id) {
            self.queue(AudioCommand::SetVoiceOcclusion(voice, amount));
        }
    }

    /// Sets how much emitter `id` is obstructed.
    /// Every voice posted on the emitter is obstructed by the same amount.
    pub fn set_emitter_obstruction(&mut self, id: EmitterId, amount: f32) {
        let Some(emitter) = self.emitters.get_mut(id) else {
            return;
        };
        emitter.obstruction = amount;
        for voice in self.voices_on(id) {
            self.queue(AudioCommand::SetVoiceObstruction(voice, amount));
        }
    }

    /// Sets where the voices posted on emitter `id` send to, in addition to the bus that they play into.
    /// This applies to the voices that exist now and to the voices that come later.
    /// This does not apply to the instances of events that themselves say where to send.
    pub fn set_emitter_send(&mut self, id: EmitterId, send: Option<VoiceSend>) {
        let Some(emitter) = self.emitters.get_mut(id) else {
            return;
        };
        emitter.send = send;
        let following: Vec<VoiceId> = self
            .instances
            .iter()
            .filter(|(_, instance)| instance.emitter == Some(id))
            .filter(|(_, instance)| self.events.send_of(instance.event).is_none())
            .map(|(&voice, _)| voice)
            .collect();
        for voice in following {
            self.queue(AudioCommand::SetVoiceSend(voice, send));
        }
    }

    /// Moves emitter `id`, and moves every voice posted on the emitter with it.
    pub fn set_emitter_position(&mut self, id: EmitterId, position: Position) {
        let Some(emitter) = self.emitters.get_mut(id) else {
            return;
        };
        emitter.position = position;
        for voice in self.voices_on(id) {
            self.queue(AudioCommand::SetVoicePosition(voice, position));
        }
    }

    /// Gives emitter `id` a value of its own for `parameter`.
    /// For the voices posted on the emitter, this value replaces the value that is shared by all.
    /// An emitter or a parameter that no longer exists, or a value that is not a finite number, is ignored.
    pub fn set_emitter_parameter(&mut self, id: EmitterId, parameter: ParameterId, value: f32) {
        if !value.is_finite() || self.parameters.value(parameter).is_none() {
            return;
        }
        let Some(emitter) = self.emitters.get_mut(id) else {
            return;
        };
        if emitter.own.insert(parameter, value) == Some(value) {
            // Nothing has changed.
            return;
        }
        // Only the voices of the emitter, and among them only the voices of events that the parameter drives.
        let driven = self.parameters.targets_of(parameter);
        self.drive_instances(|instance| {
            instance.emitter == Some(id)
                && (driven.contains(&Target::EventGain(instance.event))
                    || driven.contains(&Target::EventPitch(instance.event)))
        });
    }

    /// Stops `voice` at once, or over `seconds` if `seconds` is a valid time.
    fn release(&mut self, voice: VoiceId, seconds: f32) {
        self.queue(if seconds > 0.0 {
            AudioCommand::FadeOut(voice, seconds)
        } else {
            AudioCommand::Stop(voice)
        });
    }

    /// Fades `voice` out over `seconds`.
    /// The voice stops at the end of this time.
    pub fn fade_out(&mut self, voice: VoiceId, seconds: f32) {
        self.queue(AudioCommand::FadeOut(voice, seconds));
    }

    /// Stops every voice posted on emitter `id`.
    /// Each voice stops in the way that its event says its instances stop.
    pub fn stop_emitter(&mut self, id: EmitterId) {
        let on_it: Vec<(VoiceId, EventId)> = self
            .instances
            .iter()
            .filter(|(_, instance)| instance.emitter == Some(id))
            .map(|(&voice, instance)| (voice, instance.event))
            .collect();
        for (voice, event) in on_it {
            self.release(voice, self.events.fade_out(event));
        }
    }

    /// Removes emitter `id`.
    /// The voices posted on the emitter continue to play at the place where the emitter was, on no emitter.
    /// From now on, these voices use the parameter values that are shared by all.
    pub fn remove_emitter(&mut self, id: EmitterId) {
        if !self.emitters.remove(id) {
            return;
        }
        // The emitter is gone from the table.
        // The voices of the emitter no longer have what belonged to the emitter: its values and its movement.
        // The voices continue to play at the place where the emitter was.
        self.drive_instances(|instance| instance.emitter == Some(id));
        for voice in self.voices_on(id) {
            self.queue(AudioCommand::SetVoiceVelocity(voice, Velocity::ZERO));
        }
        for instance in self.instances.values_mut() {
            if instance.emitter == Some(id) {
                instance.emitter = None;
            }
        }
    }

    /// Stops every instance of event `id` that is playing, in the way that the event says its instances stop.
    pub fn stop_event(&mut self, id: EventId) {
        self.fade_out_event(id, self.events.fade_out(id));
    }

    /// Stops every instance of event `id` that is playing.
    /// The instances stop over `seconds`, or at once if `seconds` is not a valid time.
    pub fn fade_out_event(&mut self, id: EventId, seconds: f32) {
        let playing: Vec<VoiceId> = self
            .instances
            .iter()
            .filter(|(_, instance)| instance.event == id)
            .map(|(&voice, _)| voice)
            .collect();
        for voice in playing {
            self.release(voice, seconds);
        }
    }

    /// Sets the gain of `voice`.
    /// The voice moves smoothly to this gain.
    /// For an instance of an event, this gain is the gain that the parameters bound to the gain of the event multiply.
    pub fn set_voice_gain(&mut self, voice: VoiceId, gain: f32) {
        let gain = match self.instances.get_mut(&voice) {
            Some(instance) => {
                instance.gain = gain;
                let own = self.emitters.own(instance.emitter);
                let target = Target::EventGain(instance.event);
                gain * self.parameters.factor_with(target, own)
            }
            None => gain,
        };
        self.queue(AudioCommand::SetVoiceGain(voice, gain));
    }

    /// Sets the pitch of `voice`.
    /// The voice moves smoothly to this pitch.
    /// For an instance of an event, this pitch is the pitch that the parameters bound to the pitch of the event multiply.
    pub fn set_voice_pitch(&mut self, voice: VoiceId, pitch: f32) {
        let pitch = match self.instances.get_mut(&voice) {
            Some(instance) => {
                instance.pitch = pitch;
                let own = self.emitters.own(instance.emitter);
                let target = Target::EventPitch(instance.event);
                pitch * self.parameters.factor_with(target, own)
            }
            None => pitch,
        };
        self.queue(AudioCommand::SetVoicePitch(voice, pitch));
    }

    /// The number of voices that are playing or about to play: the voices that were started and are not yet finished.
    pub fn active_voice_count(&mut self) -> usize {
        self.collect();
        self.live.len()
    }

    /// Whether voice `id` is playing or about to play.
    /// Returns `false` once the voice is finished and the mixer has sent the voice back.
    /// A voice is finished when the voice played to its end, or when a `Stop` reached the mixer and the voice has faded out.
    pub fn has_voice(&mut self, id: VoiceId) -> bool {
        self.collect();
        self.live.contains_key(&id)
    }

    /// How far voice `id` has come through its sound, if the voice is playing or about to play.
    pub fn voice_progress(&mut self, id: VoiceId) -> Option<VoiceProgress> {
        self.collect();
        self.live.get(&id).map(Following::progress)
    }

    /// Writes down that `voice` will never play, because the control has nothing to send to the mixer for it.
    /// `event` and `emitter` are what the program asked for.
    pub fn never_plays(
        &mut self,
        voice: VoiceId,
        event: Option<EventId>,
        emitter: Option<EmitterId>,
    ) {
        self.ended.add(EndedVoice {
            voice,
            event,
            emitter: emitter.filter(|&id| self.emitters.get(id).is_some()),
            why: EndReason::NotPlayed,
        });
    }

    /// The voices that have ended since the last call, oldest first.
    pub fn take_ended(&mut self) -> Vec<EndedVoice> {
        self.collect();
        self.ended.take()
    }

    /// The number of voices that the mixer mixed in the last block that the mixer filled.
    /// These are the voices that are heard, not all the voices that are playing.
    pub fn audible_voice_count(&self) -> usize {
        self.heard.load(Ordering::Relaxed)
    }

    /// The number of commands that the mixer has not yet taken.
    pub fn pending_command_count(&self) -> usize {
        self.backlog.len() + (COMMAND_QUEUE - self.commands.room())
    }

    /// Makes the mixer measure itself, or stop measuring.
    pub fn set_profiling(&mut self, on: bool) {
        self.meters.turn(on);
    }

    /// Makes the mixer measure itself for as long as something outside the program is watching (see `crate::remote`).
    pub fn watch_profile(&mut self, watched: bool) {
        self.meters.watch(watched);
    }

    /// What the mixer is doing, as the mixer last measured it, and what the control knows about the rest.
    /// The loudest level of each bus, and the worst buffer, are counted again from the start after this call.
    pub fn profile(&mut self) -> Profile {
        self.collect();
        let mut profile = self.meters.read();
        profile.pending_commands = self.pending_command_count();
        let buses = self.buses.all();
        let outputs: HashMap<BusId, Option<BusId>> = buses.iter().copied().collect();
        for (id, output) in buses {
            let gain = self.bus_gains.get(&id).copied().unwrap_or(1.0)
                * self.parameters.factor(Target::BusGain(id));
            let effects = self.effects.on(id.slot());
            let held = (self.is_bus_paused(id), self.bus_waits(id, &outputs));
            profile
                .buses
                .push(self.meters.read_bus(id, output, gain, effects, held));
        }
        let mut playing: HashMap<EventId, usize> = HashMap::new();
        for instance in self.instances.values() {
            *playing.entry(instance.event).or_default() += 1;
        }
        profile.events = playing
            .into_iter()
            .map(|(id, instances)| EventProfile {
                id,
                name: None,
                instances,
            })
            .collect();
        profile.events.sort_by_key(|event| event.id);
        profile.parameters = self
            .parameters
            .all()
            .into_iter()
            .map(|(id, value)| ParameterProfile {
                id,
                name: None,
                value,
            })
            .collect();
        profile
    }
}

/// The stereo contribution of one voice to one block.
/// The contribution is scaled by the gains of the voice and added to the bus that the voice plays into.
struct Output<'a> {
    /// The stereo frames of the bus, interleaved.
    out: &'a mut [f32],
    /// The (left, right) gains that the block starts from, and the gains that the block reaches after `glide` frames.
    /// The block keeps these last gains from there on.
    from: (f32, f32),
    to: (f32, f32),
    glide: usize,
}

/// `value`, or 0 if `value` is a NaN or an infinity.
fn finite_or_zero(value: f32) -> f32 {
    if value.is_finite() { value } else { 0.0 }
}

impl Output<'_> {
    fn frames(&self) -> usize {
        self.out.len() / 2
    }

    /// Adds one stereo frame.
    ///
    /// What a voice adds is always a finite number.
    /// A NaN in the sum would also turn the sound of every other voice in that frame into NaN.
    /// A sample can come out of this voice as a NaN or an infinity, because the sample was one in the source, or because the arithmetic overflowed on the way.
    /// Such a sample is left out, so only this voice is silent in that frame.
    fn add(&mut self, frame: usize, (left, right): (f32, f32)) {
        let (gain_l, gain_r) = if frame >= self.glide {
            self.to
        } else {
            let along = (frame + 1) as f32 / self.glide as f32;
            (
                self.from.0 + (self.to.0 - self.from.0) * along,
                self.from.1 + (self.to.1 - self.from.1) * along,
            )
        };
        self.out[frame * 2] += finite_or_zero(left * gain_l);
        self.out[frame * 2 + 1] += finite_or_zero(right * gain_r);
    }
}

/// Adds the stereo frames `raw` to `output`, one for one, through `gate`.
/// `first` is the place in the block of the first of these frames.
/// The gate knows how much passes at each frame of the block.
fn add_through(output: &mut Output, raw: &[f32], gate: Gate, first: usize) {
    if gate.is_open() {
        for (frame, pair) in raw.chunks_exact(2).enumerate() {
            output.add(frame, (pair[0], pair[1]));
        }
    } else {
        for (frame, pair) in raw.chunks_exact(2).enumerate() {
            let level = gate.at(first + frame);
            output.add(frame, (pair[0] * level, pair[1] * level));
        }
    }
}

/// The slowest and the fastest speed at which a voice can be played: three octaves down and three octaves up.
/// A pitch outside this range is brought inside the range.
/// A pitch that is not a number counts as 1.
pub const MIN_PITCH: f32 = 0.125;
/// See [`MIN_PITCH`].
pub const MAX_PITCH: f32 = 8.0;

/// The time, in seconds, that a voice takes to move from one pitch to another pitch.
/// This time is longer than a rendered frame.
/// So a pitch that is set at every frame, for example for the sound of a motor that follows the rotation speed of the motor, makes one smooth sweep and not a series of steps.
const PITCH_GLIDE_SECONDS: f64 = 0.02;

/// How fast a voice goes through its sound, as a multiple of the speed at which the sound was recorded.
/// This is the pitch of the voice, while the pitch moves to the last pitch that the voice was given.
struct Speed {
    now: f64,
    target: f64,
    /// The number of frames left before `now` is equal to `target`.
    left: u32,
    /// Whether the voice has ever been played at a speed other than its own speed.
    /// From then on, the playhead of the voice lies between two frames of its source, and stays there.
    /// The voice is read between frames (see [`between`]) even when the voice is back at a pitch of 1.
    /// At a pitch of 1, reading whole frames again would make a jump of a part of a frame.
    bent: bool,
}

impl Speed {
    /// The pitch, corrected to a value that a voice can have.
    fn clean(pitch: f32) -> f64 {
        if pitch.is_nan() {
            1.0
        } else {
            pitch.clamp(MIN_PITCH, MAX_PITCH) as f64
        }
    }

    /// At `pitch` immediately.
    /// A voice starts in this state.
    fn at(pitch: f32) -> Self {
        let pitch = Self::clean(pitch);
        Self {
            now: pitch,
            target: pitch,
            left: 0,
            bent: pitch != 1.0,
        }
    }

    /// Starts to move toward `pitch`, to reach `pitch` in `frames` frames.
    /// Does nothing if `pitch` is already the target.
    fn aim(&mut self, pitch: f32, frames: u32) {
        let pitch = Self::clean(pitch);
        if pitch != self.target {
            self.target = pitch;
            self.left = frames.max(1);
            self.bent = true;
        }
    }

    /// Returns the speed for the next frame.
    fn advance(&mut self) -> f64 {
        if self.left > 0 {
            self.now += (self.target - self.now) / self.left as f64;
            self.left -= 1;
            if self.left == 0 {
                self.now = self.target;
            }
        }
        self.now
    }

    /// Puts the speed at its target at once.
    /// This is for a voice that nobody hears while the speed changes.
    fn settle(&mut self) {
        self.now = self.target;
        self.left = 0;
    }
}

/// Returns the stereo signal at a point between the second frame and the third frame of four consecutive frames.
/// `along` (in `0.0..1.0`) says how far the point is on the way from the second frame to the third frame.
/// The point is on the smooth curve that goes through all four frames (a Catmull-Rom spline).
///
/// The mixer reads a voice with this function when the pitch of the voice has been changed.
/// This function uses four frames and twelve multiplications.
/// The kernel that converts sample rates (see `crate::resample`) uses thirty-two frames and takes thirty times as long.
/// This low cost has a price.
/// The result is exact for any signal that changes slowly.
/// The result is a little dull and a little dirty at the very top of the spectrum, and more so when the pitch is raised more.
/// The conversion of sample rates is done once and ahead of time, so the conversion can use a better and more costly method.
/// A hundred voices whose pitch changes all the time cannot use the more costly method.
fn between(frames: [(f32, f32); 4], along: f32) -> (f32, f32) {
    let curve = |p0: f32, p1: f32, p2: f32, p3: f32| {
        let c1 = 0.5 * (p2 - p0);
        let c2 = p0 - 2.5 * p1 + 2.0 * p2 - 0.5 * p3;
        let c3 = 0.5 * (p3 - p0) + 1.5 * (p1 - p2);
        ((c3 * along + c2) * along + c1) * along + p1
    };
    let [a, b, c, d] = frames;
    (curve(a.0, b.0, c.0, d.0), curve(a.1, b.1, c.1, d.1))
}

/// The frame of a clip that is heard at `index`, which can be before the first frame or after the last frame.
/// A clip that loops continues from the other end of its lap.
/// In the other cases, there is nothing there.
fn frame_of(index: isize, lap: &Option<Lap>, frame_count: usize) -> Option<usize> {
    match lap {
        Some(lap) => lap.frame(index),
        None => usize::try_from(index)
            .ok()
            .filter(|&index| index < frame_count),
    }
}

/// The playhead for the place `seconds` in `clip`.
/// A place past the end of a loop is a place in a later lap.
/// In another clip, a place past the end is the end, whatever the time is, so that the arithmetic on the frames around it cannot overflow.
fn clip_place(clip: &Clip, lap: Option<&mut Lap>, seconds: f64) -> f64 {
    let frame = frame_at(seconds, clip.sample_rate) as f64;
    match lap {
        Some(lap) if frame >= lap.end as f64 && lap.end > lap.start => lap.wrap(frame),
        _ => frame.min(clip.frame_count() as f64),
    }
}

/// Mixes one buffer of a clip voice.
/// The return value says if the voice has finished.
fn mix_clip(
    clip: &Clip,
    lap: &mut Option<Lap>,
    playhead: &mut f64,
    speed: &mut Speed,
    kernel: &Kernel,
    device_sample_rate: u32,
    output: &mut Output,
) -> bool {
    let clip_channels = clip.channels as usize;
    // The frame where the voice ends, or where it goes back.
    let frame_count = lap.map_or(clip.frame_count(), |lap| lap.end);
    // A clip with a sample rate of 0 cannot play.
    // The playhead would never leave the first frame.
    // A one-shot voice would keep the level of that frame for ever.
    if clip_channels == 0 || frame_count == 0 || clip.sample_rate == 0 {
        return true;
    }
    // The number of frames of the clip that one frame of output covers, when the clip plays at the speed of its recording.
    let step = clip.sample_rate as f64 / device_sample_rate as f64;
    if speed.bent {
        // The voice with a changed pitch has its own function.
        // A voice that plays as it was recorded is by far the most common kind.
        // With a separate function, the compiler builds the common kind as if the other kind did not exist.
        // So the common kind pays no cost for the other kind.
        return mix_bent_clip(clip, lap, playhead, speed, step, output);
    }

    // A mono clip feeds both output channels equally, before panning.
    // A stereo clip keeps its own left and right channels.
    // A clip with more channels is folded down (see `crate::downmix`).
    // An index outside the clip wraps around for a loop.
    // In the other cases, an index outside the clip gives silence.
    let gains = stereo_gains(clip_channels);
    let frame_at = |index: isize, lap: &Option<Lap>| -> (f32, f32) {
        let Some(index) = frame_of(index, lap, frame_count) else {
            return (0.0, 0.0);
        };
        let frame = &clip.samples[index * clip_channels..(index + 1) * clip_channels];
        fold(gains, frame.iter().copied())
    };

    for frame in 0..output.frames() {
        let base = *playhead as isize;
        let stereo = if step == 1.0 {
            frame_at(base, lap)
        } else {
            kernel.interpolate(playhead.fract(), step, |k| frame_at(base + k, lap))
        };
        output.add(frame, stereo);

        // Advance the playhead first, *then* check.
        // A one-shot voice that has just played its very last frame must be reported as finished in this same call.
        // Then the mixer drops the voice immediately.
        // Otherwise the voice would stay until one more `fill_buffer` call finds that the playhead is already at the end.
        *playhead += step;
        if *playhead as usize >= frame_count {
            let Some(lap) = lap else {
                return true;
            };
            *playhead = lap.wrap(*playhead);
        }
    }
    false
}

/// Does the work of [`mix_clip`] for a voice whose pitch has been changed.
/// The function reads between the frames of the clip with the cheap method (see [`between`]).
/// At a pitch of 1, one frame of output covers `ratio` frames of the clip.
/// Here the clip always has frames and a sample rate.
#[inline(never)]
fn mix_bent_clip(
    clip: &Clip,
    lap: &mut Option<Lap>,
    playhead: &mut f64,
    speed: &mut Speed,
    ratio: f64,
    output: &mut Output,
) -> bool {
    let clip_channels = clip.channels as usize;
    let frame_count = lap.map_or(clip.frame_count(), |lap| lap.end);
    let gains = stereo_gains(clip_channels);
    let inside = |index: usize| -> (f32, f32) {
        let frame = &clip.samples[index * clip_channels..(index + 1) * clip_channels];
        fold(gains, frame.iter().copied())
    };
    // This works as in `mix_clip`.
    // For a loop, an index past one end of the clip continues from the other end.
    // In the other cases, an index past an end gives silence.
    let frame_at = |index: isize, lap: &Option<Lap>| -> (f32, f32) {
        frame_of(index, lap, frame_count).map_or((0.0, 0.0), inside)
    };

    for frame in 0..output.frames() {
        // The four frames around the playhead.
        // When none of the four frames is past an end of the clip, the code takes the frames directly from the clip.
        let base = *playhead as isize;
        let first = match lap {
            Some(lap) if lap.repeated => lap.start as isize,
            _ => 0,
        };
        let around = if base > first && base + 2 < frame_count as isize {
            let base = base as usize;
            [
                inside(base - 1),
                inside(base),
                inside(base + 1),
                inside(base + 2),
            ]
        } else {
            [
                frame_at(base - 1, lap),
                frame_at(base, lap),
                frame_at(base + 1, lap),
                frame_at(base + 2, lap),
            ]
        };
        output.add(frame, between(around, playhead.fract() as f32));

        *playhead += ratio * speed.advance();
        if *playhead as usize >= frame_count {
            let Some(lap) = lap else {
                return true;
            };
            *playhead = lap.wrap(*playhead);
        }
    }
    false
}

/// The number of frames of a stream that must be available on each side of the playhead, for a voice that is read between frames by [`between`].
/// The voice needs one frame behind the playhead and two frames ahead.
const BETWEEN_REACH: u64 = 2;

/// Mixes one buffer of a stream voice.
/// The return value says if the voice has finished.
///
/// A stream is different from a clip: a stream may not have the next frames yet.
/// This happens when the feeder thread of the stream is late, or has only just started.
/// In that case the voice leaves the rest of the buffer silent and keeps its playhead where it is.
/// So the voice continues later from the exact frame where it stopped.
fn mix_stream(
    reader: &mut StreamReader,
    playhead: &mut f64,
    speed: &mut Speed,
    kernel: &Kernel,
    device_sample_rate: u32,
    output: &mut Output,
) -> bool {
    if reader.channels() == 0 || reader.sample_rate() == 0 {
        return true;
    }
    let ratio = reader.sample_rate() as f64 / device_sample_rate as f64;
    // The number of frames that a read reaches on each side of the playhead.
    let reach = if speed.bent {
        BETWEEN_REACH
    } else if ratio == 1.0 {
        0
    } else {
        kernel.reach(ratio) as u64
    };

    // Take out of the shared queue, in one step, all the frames that this buffer can possibly read.
    // The count uses the faster of two speeds: the current speed of the voice and the target speed of the voice.
    let frames = output.frames();
    let fastest = ratio * speed.now.max(speed.target);
    reader.fetch((*playhead + frames as f64 * fastest) as u64 + reach + 2);

    let ended_at = |reader: &StreamReader, playhead: f64| {
        reader.end().is_some_and(|end| playhead as u64 >= end)
    };

    for frame in 0..frames {
        let base = *playhead as u64;
        if ended_at(reader, *playhead) {
            break;
        }
        // Past its end, a finished stream reads as silence.
        // Before the stream is finished, a frame that is missing has only not arrived yet.
        if reader.end().is_none() && base + reach >= reader.window_end() {
            break;
        }
        let base = base as i64;
        let step = if speed.bent {
            let around = [
                reader.frame(base - 1),
                reader.frame(base),
                reader.frame(base + 1),
                reader.frame(base + 2),
            ];
            output.add(frame, between(around, playhead.fract() as f32));
            ratio * speed.advance()
        } else {
            let stereo = if ratio == 1.0 {
                reader.frame(base)
            } else {
                kernel.interpolate(playhead.fract(), ratio, |k| reader.frame(base + k as i64))
            };
            output.add(frame, stereo);
            ratio
        };
        *playhead += step;
    }

    // The reader always keeps one frame behind the playhead.
    // If the pitch changes, the curve through four frames starts with the frame before the playhead.
    reader.discard_before((*playhead as u64).saturating_sub(reach.max(1)));
    ended_at(reader, *playhead)
}

/// Moves a voice that is not heard forward through its sound by `frames` output frames.
/// The voice moves as far as it would move if the mixer mixed it.
/// The function does not read any sample.
/// The return value says if the voice has finished.
fn skip(
    source: &mut Source,
    playhead: &mut f64,
    speed: &mut Speed,
    frames: usize,
    kernel: &Kernel,
    device_sample_rate: u32,
) -> bool {
    // A voice that is not heard reaches its target pitch at once.
    speed.settle();
    match source {
        Source::Clip { clip, lap } => {
            let frame_count = lap.map_or(clip.frame_count(), |lap| lap.end);
            if clip.channels == 0 || frame_count == 0 || clip.sample_rate == 0 {
                return true;
            }
            let step = clip.sample_rate as f64 / device_sample_rate as f64 * speed.now;
            *playhead += frames as f64 * step;
            if *playhead as usize >= frame_count {
                let Some(lap) = lap else {
                    return true;
                };
                *playhead = lap.wrap(*playhead);
            }
            false
        }
        Source::Stream(reader) => {
            if reader.channels() == 0 || reader.sample_rate() == 0 {
                return true;
            }
            let ratio = reader.sample_rate() as f64 / device_sample_rate as f64;
            let step = ratio * speed.now;
            let reach = if speed.bent {
                BETWEEN_REACH
            } else if ratio == 1.0 {
                0
            } else {
                kernel.reach(ratio) as u64
            };
            let wanted = *playhead + frames as f64 * step;
            reader.fetch(wanted as u64 + reach + 2);
            // The place where a voice that is heard stops reading.
            // This place is the end of the stream, when the end is known.
            // Until then, this place is the last frame that the feeder of the stream has reached (see `mix_stream`).
            let limit = match reader.end() {
                Some(end) => end,
                None => reader.window_end().saturating_sub(reach),
            };
            let steps = if (wanted as u64) < limit {
                frames as f64
            } else {
                // The number of steps that the playhead needs to reach the limit, and no more.
                ((limit as f64 - *playhead) / step).ceil().max(0.0)
            };
            *playhead += steps * step;
            reader.discard_before((*playhead as u64).saturating_sub(reach.max(1)));
            reader.end().is_some_and(|end| *playhead as u64 >= end)
        }
    }
}

impl Mixer {
    /// Creates a mixer and the control that drives the mixer.
    pub fn new() -> (Mixer, MixerControl) {
        let (command_sender, command_receiver) = spsc::channel(COMMAND_QUEUE);
        let (retired_sender, retired_receiver) = spsc::channel(RETIRED_QUEUE);
        let heard = Arc::new(AtomicUsize::new(0));
        let meters = Arc::new(Meters::new());
        let mixer = Mixer {
            voices: memory::list(MAX_VOICES),
            places: Places::new(),
            ranking: Ranking::new(),
            started: 0,
            heard: heard.clone(),
            buses: Buses::new(),
            listener: Listener::default(),
            attenuation: Attenuation::default(),
            occlusion: Muffling::OCCLUSION,
            obstruction: Muffling::OBSTRUCTION,
            speed_of_sound: DEFAULT_SPEED_OF_SOUND,
            kernel: Kernel::new(),
            scratch: memory::silence(BLOCK_FRAMES * 2),
            direct: memory::silence(BLOCK_FRAMES * 2),
            meters: meters.clone(),
            profiling: false,
            tally: [(0, 0); MAX_BUSES],
            streams: 0,
            commands: command_receiver,
            retired: retired_sender,
        };
        let control = MixerControl {
            commands: command_sender,
            backlog: VecDeque::new(),
            retired: retired_receiver,
            ended: Ended::default(),
            live: HashMap::new(),
            buses: BusTable::new(),
            effects: EffectTable::new(),
            clips: ClipLimits::new(),
            events: Events::new(),
            instances: HashMap::new(),
            parameters: Parameters::new(),
            bus_gains: HashMap::new(),
            paused: HashSet::new(),
            emitters: Emitters::new(),
            heard,
            meters,
            detached: false,
        };
        (mixer, control)
    }

    /// Takes every command that was sent since the last buffer, and applies each command.
    fn apply_commands(&mut self) {
        loop {
            // Some commands can leave the mixer with something to send back.
            // This thing can be a voice that the full list refuses, a bus or an effect that is removed, or an effect that has no place.
            // Such a command needs room in the return queue.
            // If there is no room, the command stays in its queue until the next buffer.
            // The commands behind it also stay, so that the mixer applies all commands in order.
            let way_back = self.retired.room() > 0;
            let voices_full = self.voices.len() >= MAX_VOICES;
            let buses = &self.buses;
            let Some(Queued { command, cued }) = self.commands.pop_if(|queued| {
                way_back
                    || match &queued.command {
                        AudioCommand::Play { .. } | AudioCommand::PlayStream { .. } => !voices_full,
                        AudioCommand::CreateBus { slot, .. } => buses.is_free(*slot),
                        AudioCommand::RemoveBus(_)
                        | AudioCommand::AddEffect { .. }
                        | AudioCommand::RemoveEffect { .. } => false,
                        _ => true,
                    }
            }) else {
                break;
            };
            self.apply(command, cued);
        }
    }

    fn apply(&mut self, command: AudioCommand, cued: Option<Cued>) {
        match command {
            AudioCommand::Play {
                id,
                clip,
                position,
                looping,
                gain,
                bus,
                priority,
                sound,
                pitch,
                fade_in,
                attenuation,
                occlusion,
                obstruction,
                send,
            } => {
                let start = Start {
                    position,
                    gain,
                    bus,
                    priority,
                    sound,
                    pitch,
                    fade_in,
                    attenuation,
                    occlusion,
                    obstruction,
                    send,
                };
                let lap = looping.then(|| Lap {
                    start: 0,
                    end: clip.frame_count(),
                    repeated: false,
                });
                self.start_cued(Voice::new(id, Source::Clip { clip, lap }, start), cued);
            }
            AudioCommand::PlayStream {
                id,
                reader,
                position,
                gain,
                bus,
                priority,
                pitch,
                sound,
                fade_in,
                attenuation,
                occlusion,
                obstruction,
                send,
            } => {
                let start = Start {
                    position,
                    gain,
                    bus,
                    priority,
                    sound,
                    pitch,
                    fade_in,
                    attenuation,
                    occlusion,
                    obstruction,
                    send,
                };
                self.start_cued(Voice::new(id, Source::Stream(reader), start), cued);
            }
            AudioCommand::FadeOut(id, seconds) => {
                // On a bus that is held, time does not pass, so a fade would only start when the bus goes on.
                // Nobody hears the voice until then, so the voice has nothing to fade out: it stops.
                let held = self
                    .voice_mut(id)
                    .map(|v| v.bus)
                    .is_some_and(|bus| self.buses.is_held(bus));
                if let Some(v) = self.voice_mut(id) {
                    // If the fade has no time, or if there is no level to bring down, this is a stop like any other stop.
                    if held || !v.fade.out_over(seconds) {
                        v.stopping = true;
                    }
                }
            }
            AudioCommand::Stop(id) => {
                // The voice is not finished yet.
                // The next `fill_buffer` call fades the voice out first.
                // That call is the same call that applies this command.
                if let Some(v) = self.voice_mut(id) {
                    v.stopping = true;
                }
            }
            AudioCommand::Seek(id, seconds) => {
                // The mixer cuts a voice off only where nobody hears the cut: on a bus that is held, or before the voice was ever heard.
                // A bus that was put on pause since the last block is still heard, so this looks at how the bus ran in the last block.
                let held = self
                    .voice_mut(id)
                    .map(|v| v.bus)
                    .is_some_and(|bus| self.buses.flow(bus).held());
                if let Some(v) = self.voice_mut(id) {
                    v.returning |= v.heard;
                    if held || !v.heard {
                        v.jump_to(seconds);
                    } else {
                        v.jump = Some(Jump::Leaving(seconds));
                    }
                }
            }
            AudioCommand::SetVoicePosition(id, pos) => {
                if let Some(v) = self.voice_mut(id) {
                    // The voice is at a new position, and keeps the velocity that it had.
                    let velocity = v.position.place().map_or(Velocity::ZERO, |place| place.1);
                    v.position = VoicePosition::Moving(pos, velocity);
                }
            }
            AudioCommand::SetVoiceVelocity(id, velocity) => {
                if let Some(v) = self.voice_mut(id) {
                    // A voice that has no position cannot move.
                    if let Some((position, _)) = v.position.place() {
                        v.position = VoicePosition::Moving(position, velocity);
                    }
                }
            }
            AudioCommand::SetVoiceGain(id, gain) => {
                if let Some(v) = self.voice_mut(id) {
                    v.gain = gain;
                }
            }
            AudioCommand::SetVoicePriority(id, priority) => {
                if let Some(v) = self.voice_mut(id) {
                    v.priority = priority;
                }
            }
            AudioCommand::SetVoicePitch(id, pitch) => {
                if let Some(v) = self.voice_mut(id) {
                    v.pitch = pitch;
                }
            }
            AudioCommand::SetListener(listener) => {
                self.listener = listener;
            }
            AudioCommand::SetSpeedOfSound(speed) => {
                self.speed_of_sound = speed;
            }
            AudioCommand::SetAttenuation(attenuation) => {
                self.attenuation = attenuation;
            }
            AudioCommand::SetOcclusion(occlusion) => {
                self.occlusion = occlusion;
            }
            AudioCommand::SetVoiceOcclusion(id, amount) => {
                if let Some(v) = self.voice_mut(id) {
                    v.hidden.target = hidden_by(amount);
                }
            }
            AudioCommand::SetObstruction(obstruction) => {
                self.obstruction = obstruction;
            }
            AudioCommand::SetVoiceObstruction(id, amount) => {
                if let Some(v) = self.voice_mut(id) {
                    v.obstructed.target = hidden_by(amount);
                }
            }
            AudioCommand::SetVoiceSend(id, send) => {
                if let Some(v) = self.voice_mut(id) {
                    let send = send.map(Sent::from);
                    if send.map(|send| send.slot) != v.send.map(|sent| sent.slot) {
                        // The voice now sends to another bus, or to no bus, or to a bus when it sent to no bus before.
                        // The signal that the voice sent leaves the old bus over a few frames.
                        // The signal comes into the new bus from silence over the same number of frames.
                        let gains = v.send_settled.replace((0.0, 0.0));
                        v.leaving = v.send.zip(gains).map(|(sent, gains)| (sent.slot, gains));
                    }
                    v.send = send;
                }
            }
            AudioCommand::CreateBus { slot, bus } => {
                if let Some(displaced) = self.buses.insert(slot, bus) {
                    self.retire(Retired::Bus(displaced));
                }
            }
            AudioCommand::RemoveBus(slot) => {
                if let Some(bus) = self.buses.remove(slot) {
                    // The voices of the removed bus go to the output of the removed bus.
                    // The buses that fed the removed bus went to the same place.
                    let output = bus.output().unwrap_or(0);
                    for voice in self.voices.iter_mut().filter(|v| v.bus == slot) {
                        voice.bus = output;
                    }
                    // A voice that sent to the removed bus now sends to no bus.
                    // The voice does not send to the output of the removed bus.
                    // The voice does not send to a bus that takes the place of the removed bus.
                    for voice in &mut self.voices {
                        if voice.send.is_some_and(|sent| sent.slot == slot) {
                            voice.send = None;
                        }
                        if voice.leaving.is_some_and(|(left, _)| left == slot) {
                            voice.leaving = None;
                        }
                    }
                    self.retire(Retired::Bus(bus));
                }
            }
            AudioCommand::SetBusGain(slot, gain) => self.buses.set_gain(slot, gain),
            AudioCommand::SetBusPaused(slot, paused) => self.buses.set_paused(slot, paused),
            AudioCommand::SetBusOutput { slot, output } => self.buses.set_output(slot, output),
            AudioCommand::SetBusSend { from, to, gain } => self.buses.set_send(from, to, gain),
            AudioCommand::RemoveBusSend { from, to } => self.buses.remove_send(from, to),
            AudioCommand::SetBusVoiceLimit(slot, limit) => {
                self.buses.set_voice_limit(slot, limit);
            }
            AudioCommand::SetSoundLimit(sound) => {
                // Each voice carries the limit of its sound.
                // So the mixer gives a new limit to every voice that plays the sound.
                // This does not happen often.
                for voice in &mut self.voices {
                    if voice.sound.is_some_and(|playing| playing.key == sound.key) {
                        voice.sound = Some(sound);
                    }
                }
            }
            AudioCommand::AddEffect { bus, unit } => {
                // The bus of the effect is gone, or the bus is full.
                // Neither case should happen.
                if let Some(unplaced) = self.buses.add_effect(bus, unit) {
                    self.retire(Retired::Effect(unplaced));
                }
            }
            AudioCommand::SetEffect { bus, id, effect } => {
                self.buses.set_effect(bus, id, &effect);
            }
            AudioCommand::SetEffectEnabled { bus, id, enabled } => {
                self.buses.set_effect_enabled(bus, id, enabled);
            }
            AudioCommand::RemoveEffect { bus, id } => {
                if let Some(unit) = self.buses.remove_effect(bus, id) {
                    self.retire(Retired::Effect(unit));
                }
            }
        }
    }

    /// Returns the voice `id`, if the voice is still playing.
    fn voice_mut(&mut self, id: VoiceId) -> Option<&mut Voice> {
        let place = self.places.get(id)?;
        self.voices
            .get_mut(place as usize)
            .filter(|voice| voice.id == id)
    }

    /// Adds a voice to the voices that play, at the place in its sound that `cued` says.
    fn start_cued(&mut self, mut voice: Voice, cued: Option<Cued>) {
        if let Some(Cued { cue, place }) = cued {
            voice.cue(cue);
            voice.shared_place = Some(place);
        }
        self.start(voice);
    }

    /// Adds a voice to the voices that play.
    /// When [`MAX_VOICES`] voices play already, the new voice takes the place of the least important voice, if that voice is less important than the new voice.
    /// Otherwise the mixer refuses the new voice.
    fn start(&mut self, mut voice: Voice) {
        voice.started = self.started;
        // The counter goes back to 0 after four thousand million voices.
        // For a short time after that, the mixer takes the oldest of some equal voices for the newest.
        self.started = self.started.wrapping_add(1);
        if self.voices.len() < MAX_VOICES {
            self.places.set(voice.id, self.voices.len() as u16);
            self.voices.push(voice);
            return;
        }
        // The mixer looks for the lowest priority that is below the priority of the new voice.
        // Among the voices with that priority, the mixer takes a voice that is not heard before a voice that is heard.
        // A voice that is heard is cut off, because there is no room to let that voice fade out.
        // Among these voices, the mixer takes the quietest voice.
        let least = self
            .voices
            .iter()
            .enumerate()
            .filter(|(_, held)| !held.finished && held.priority < voice.priority)
            .min_by(|(_, a), (_, b)| {
                (a.priority, a.heard)
                    .cmp(&(b.priority, b.heard))
                    .then(a.audibility.total_cmp(&b.audibility))
            })
            .map(|(index, _)| index);
        match least {
            Some(index) => {
                self.places.remove(self.voices[index].id, index as u16);
                self.places.set(voice.id, index as u16);
                let replaced = std::mem::replace(&mut self.voices[index], voice);
                self.retire(Retired::Voice(replaced));
            }
            None => self.retire(Retired::Voice(voice)),
        }
    }

    /// Sends back a voice that is finished, or a bus or an effect that was removed, so that it can be dropped.
    /// For a stream voice, the function also tells the feeder of the stream at once that nobody listens any more.
    /// The caller has checked that there is room in the return queue.
    fn retire(&mut self, retired: Retired) {
        if let Retired::Voice(Voice {
            source: Source::Stream(reader),
            ..
        }) = &retired
        {
            reader.close();
        }
        // There is room, so there is no `Err`.
        // An `Err` would hold the retired thing, and the retired thing would be dropped here, at once.
        let _ = self.retired.push(retired);
    }

    /// Sends back the finished voices, as many as there is room for.
    /// Then the function closes the gaps in the list, and does not change the order of the other voices.
    /// The mixer mixes the voices in that order, and floating-point sums depend on the order.
    fn retire_finished(&mut self) {
        let mut room = self.retired.room();
        let mut kept = 0;
        for index in 0..self.voices.len() {
            if self.voices[index].finished && room > 0 {
                room -= 1;
                self.places.remove(self.voices[index].id, index as u16);
            } else {
                if kept != index {
                    self.voices.swap(kept, index);
                    self.places.set(self.voices[kept].id, kept as u16);
                }
                kept += 1;
            }
        }
        while self.voices.len() > kept {
            if let Some(voice) = self.voices.pop() {
                self.retire(Retired::Voice(voice));
            }
        }
    }

    /// Fills `out` with one buffer of sound.
    /// `out` is interleaved and has `channels` samples per frame.
    /// The mixer first takes all commands that were queued since the last call.
    /// Then the mixer sets `out` to zero and mixes every active voice into `out`.
    /// The `cpal` audio callback calls this function once per buffer (see `crate::output`).
    /// Tests also call this function directly, with synthetic clips and commands.
    ///
    /// A voice whose source is already at the sample rate of the device is copied frame for frame.
    /// Any other voice is resampled during mixing by a windowed-sinc kernel (see [`crate::resample`]).
    /// The kernel reads at the fractional playhead of the voice.
    /// This lets a 44.1 kHz piece of music play cleanly on a 48 kHz device.
    /// Past the ends of a clip, the kernel sees silence for a one-shot, and sees the other end for a loop.
    /// So the seam of a loop is interpolated like any other point.
    /// The seam of a looping stream is not even visible from here (see [`AudioCommand::PlayStream`]).
    ///
    /// That resampling is a fallback, and it is costly on this thread.
    /// The engine gives the mixer clips and streams that the engine has already brought to the sample rate of the device (see `crate::prepared` and `crate::stream`).
    /// These clips and streams take the frame-for-frame path.
    ///
    /// Nothing in this function waits, allocates or frees (see the documentation of the module).
    pub fn fill_buffer(&mut self, out: &mut [f32], channels: u16, device_sample_rate: u32) {
        // The mixer measures the time of this call from its first instruction to its last instruction, if someone has asked what the call costs.
        let started = self.meters.is_on().then(Instant::now);
        self.profiling = started.is_some();
        self.buses.meter(self.profiling);
        self.apply_commands();

        out.fill(0.0);
        let channels = channels as usize;
        if channels == 0 || device_sample_rate == 0 {
            return;
        }
        // The mixer mixes no more frames at one time than the buffer of a bus holds.
        let mut mixed = 0;
        for block in out.chunks_mut(BLOCK_FRAMES * channels) {
            mixed = self.mix_block(block, channels, device_sample_rate);
        }
        self.heard.store(mixed, Ordering::Relaxed);
        for voice in &self.voices {
            if let Some(shared) = &voice.shared_place {
                shared.write(voice.place());
            }
        }
        self.retire_finished();

        // The device gets numbers in range, whatever was mixed.
        // Each voice added only finite numbers (see `Output::add`).
        // No bus passes an infinity on (see `crate::bus`).
        // No effect passes on a NaN or an infinity (see `crate::effect`).
        // So the output of the master cannot be a NaN.
        // But a NaN would pass through `clamp` unchanged and reach the device.
        // So this code still turns a NaN into silence.
        for s in out.iter_mut() {
            *s = if s.is_nan() { 0.0 } else { s.clamp(-1.0, 1.0) };
        }

        if let Some(started) = started {
            let (mut voices, mut heard) = (0, 0);
            for (slot, &(into_it, mixed)) in self.tally.iter().enumerate() {
                voices += into_it;
                heard += mixed;
                let peak = self.buses.take_peak(slot);
                self.meters.bus(slot, into_it, mixed, peak);
                let costs = self.buses.take_costs(slot);
                self.meters
                    .effects(slot, &costs, out.len() / channels, device_sample_rate);
            }
            self.meters.voices(voices, heard, self.streams);
            let nanos = started.elapsed().as_nanos() as u64;
            self.meters
                .buffer(nanos, out.len() / channels, device_sample_rate);
        }
    }

    /// Mixes one block.
    /// First the mixer mixes every voice that is heard into its bus.
    /// Then the mixer mixes the buses down into `out`, each bus through its effects.
    /// Returns the number of voices that were mixed.
    fn mix_block(&mut self, out: &mut [f32], channels: usize, device_sample_rate: u32) -> usize {
        let frames = out.len() / channels;
        if frames == 0 {
            return 0;
        }
        let declick = ((device_sample_rate as f64 * DECLICK_SECONDS) as usize).clamp(1, frames);
        let pitch_glide = (device_sample_rate as f64 * PITCH_GLIDE_SECONDS) as u32;
        // Find out which buses run in this block, and which buses a pause holds.
        self.buses.settle_flows();

        // Work out the level at which each voice would be heard.
        // The voices that would be heard at all are the candidates...
        self.ranking.clear();
        for (index, voice) in self.voices.iter_mut().enumerate() {
            voice.admitted = false;
            voice.late = false;
            if voice.finished {
                // This voice has been finished since an earlier block.
                // Either the return queue was full and the voice stayed here, or the voice ended in the middle of this buffer.
                continue;
            }
            // A voice that waits stays exactly as it is, and it is not a candidate.
            // A voice that has not started yet stays a voice that has not started yet, so the second pass over the voices also finds that it waits.
            let flow = self.buses.flow(voice.bus);
            if voice.waits(flow) {
                continue;
            }
            voice.arrive();
            voice.late = voice.is_late();
            if voice.late {
                continue;
            }
            // On a bus that stops, the voice only moves through the first frames of the block.
            let span = flow.span(frames, declick);
            // The pitch at which the voice is heard is its own pitch and, if the voice has a position, the change that movement makes to the pitch.
            // The voice glides to a new pitch, from the pitch that it has now on its way to the previous pitch.
            // But a voice starts directly at its pitch.
            // When something that moves starts a voice, the listener does not hear the voice slide to its pitch.
            let place = voice.position.place();
            let pitch = match place {
                Some((at, velocity)) => {
                    let moving = doppler(&self.listener, at, velocity, self.speed_of_sound);
                    Speed::clean(voice.pitch) as f32 * moving
                }
                None => voice.pitch,
            };
            if voice.fresh {
                voice.speed = Speed::at(pitch);
            } else {
                voice.speed.aim(pitch, pitch_glide);
            }
            // How the voice carries over distance: with its own attenuation, or with the attenuation of every voice.
            let attenuation = voice.attenuation.as_ref().unwrap_or(&self.attenuation);
            // How much the voice is hidden and how much the voice is obstructed.
            // The voice reaches each of these two values in its own time.
            let hiding = voice.hidden.advance(span, device_sample_rate);
            let obstructing = voice.obstructed.advance(span, device_sample_rate);
            voice.hiding = hiding.unwrap_or(0).max(obstructing.unwrap_or(0));
            // Distance removes the highest frequencies of the voice, if the attenuation of the voice asks for this.
            // Being hidden removes more in addition.
            // The voice glides to the new value over the block.
            // But a voice that starts does not glide: it starts as it is heard.
            let by_distance = match place {
                Some((at, _)) if attenuation.dulls() => {
                    attenuation.cutoff_at(distance(&self.listener, at))
                }
                _ => None,
            };
            // The signal that the voice sends elsewhere is dulled by distance and by being hidden.
            // The signal that comes directly from the voice is also dulled by being obstructed.
            let sent_cutoff = self.occlusion.cutoff_with(by_distance, voice.hidden.now);
            let cutoff = self
                .obstruction
                .cutoff_with(sent_cutoff, voice.obstructed.now);
            voice.dulling.target = Dulling::pace_for(cutoff, device_sample_rate);
            voice.send_dulling.target = Dulling::pace_for(sent_cutoff, device_sample_rate);
            if voice.fresh {
                voice.dulling.pace = voice.dulling.target;
                voice.send_dulling.pace = voice.send_dulling.target;
            }
            (voice.target, voice.send_target) = if voice.stopping {
                ((0.0, 0.0), (0.0, 0.0))
            } else {
                let (pan_l, pan_r) = match place {
                    Some((at, _)) => spatialize(&self.listener, at, attenuation),
                    None => (1.0, 1.0),
                };
                // A gain that is not a number mutes the voice like a gain of 0, with the same glide, until the voice gets a real gain.
                // An example is a volume that was computed as 0.0 / 0.0.
                let gain = finite_or_zero(voice.gain) * self.occlusion.gain_at(voice.hidden.now);
                // Being obstructed reduces the signal that comes directly from the voice.
                // Being obstructed does not reduce the signal that the voice sends elsewhere.
                let direct = gain * self.obstruction.gain_at(voice.obstructed.now);
                let sent = match voice.send {
                    Some(send) => gain * finite_or_zero(send.gain),
                    None => 0.0,
                };
                (
                    (direct * pan_l, direct * pan_r),
                    (sent * pan_l, sent * pan_r),
                )
            };
            // A voice that is fading counts with its loudest level in the block.
            // So a voice that fades out is heard down to its last frame.
            // A voice that fades in is heard from its first frame.
            let later = voice.fade.after(span, device_sample_rate);
            let faded = voice.fade.gain().max(later.gain());
            // The voice counts with the loudest level at which it is heard anywhere: directly, or through what it sends.
            // A voice that is fully obstructed may be heard only through its room.
            let loudest = [voice.target, voice.send_target]
                .iter()
                .fold(0.0f32, |most, gains| {
                    most.max(gains.0.abs()).max(gains.1.abs())
                });
            voice.audibility = loudest * faded;
            if voice.audibility > 0.0 {
                self.ranking.push(Candidate {
                    voice: index as u16,
                    priority: voice.priority,
                    audibility: voice.audibility,
                    // A voice that has only just started does not count as a voice that was left out.
                    heard: voice.heard || voice.fresh || voice.returning,
                    started: voice.started,
                    bus: self.buses.resolve(voice.bus),
                    sound: voice.sound,
                });
            }
            voice.fresh = false;
            voice.returning &= voice.jump.is_some();
        }
        // ...and among the candidates, the limits of the buses leave room for these voices (see `crate::voices`).
        let voices = &mut self.voices;
        self.ranking.admit(&self.buses, |index| {
            if let Some(voice) = voices.get_mut(index as usize) {
                // A voice that is going to another place keeps its place among the voices that are heard, but it is silent.
                voice.admitted = voice.jump.is_none();
            }
        });

        self.buses.clear(frames);
        if self.profiling {
            self.tally = [(0, 0); MAX_BUSES];
            self.streams = 0;
        }
        let mut mixed = 0;
        for voice in &mut self.voices {
            if voice.finished {
                continue;
            }
            // The voice is counted on the bus where it plays, if someone is counting.
            let counted = self
                .profiling
                .then(|| self.buses.resolve(voice.bus) as usize);
            if let Some(slot) = counted {
                self.tally[slot].0 += 1;
                self.streams += matches!(voice.source, Source::Stream(_)) as u32;
            }
            let flow = self.buses.flow(voice.bus);
            if voice.waits(flow) {
                // Nothing of the voice moves: not its playhead, not its fade, not its gains.
                // A stream is not read, so its feeder fills its buffer and then waits.
                // A voice that was asked to stop has nothing to fade out, because nobody hears it.
                voice.finished = voice.stopping;
                voice.paused = true;
                // The bus has come down to silence, so the voice can go to its new place now.
                if let Some(Jump::Leaving(seconds)) = voice.jump {
                    voice.jump_to(seconds);
                }
                continue;
            }
            if voice.late {
                continue;
            }
            if std::mem::take(&mut voice.paused) && flow != Flow::Starting {
                // The voice was frozen, and now it plays into a bus that does not come back from a pause.
                // This happens when the bus of the voice was removed while the bus was frozen.
                // No bus brings the voice up from silence, so the voice does this itself.
                voice.settled_gains = Some((0.0, 0.0));
                voice.send_settled = Some((0.0, 0.0));
                voice.leaving = None;
            }
            // On a bus that stops, the voice only moves through the first frames of the block.
            // The bus brings these frames down to silence (see `crate::bus`), so the voice does not have to.
            let span = flow.span(frames, declick);
            if !voice.admitted && !voice.heard {
                // The voice is virtual: it is not heard now, and it has nothing left to fade out.
                // The voice moves forward through its sound and is not mixed.
                // But if the voice was asked to stop, or has faded out, there is nothing to wait for.
                // A fade continues on a voice that is not heard as it would on a voice that is heard.
                voice.fade.advance(span, device_sample_rate);
                // A voice that is going to another place does not move forward in this block.
                // So the sound is heard from exactly that place, in a later block.
                let waits = voice.jump.is_some();
                if let Some(Jump::Leaving(seconds)) = voice.jump {
                    voice.jump_to(seconds);
                }
                voice.finished = voice.stopping
                    || voice.fade.over()
                    || !waits
                        && skip(
                            &mut voice.source,
                            &mut voice.playhead,
                            &mut voice.speed,
                            span,
                            &self.kernel,
                            device_sample_rate,
                        );
                // When the voice is heard again, it will start from silence and glide in.
                // A sound that starts in its middle at its full gain makes a click.
                voice.settled_gains = Some((0.0, 0.0));
                voice.send_settled = Some((0.0, 0.0));
                voice.leaving = None;
                continue;
            }

            // The voice is heard.
            // Or the voice was heard until now, and the mixer mixes it one more time to fade it out.
            // A voice that has never been mixed starts directly at its gains.
            // There is nothing to glide from, and the first frames of the voice must not be faded in.
            //
            // The mixer mixes a voice that is fading in pieces of a few milliseconds.
            // Each piece glides to the gains that the fade gives at the end of the piece.
            // The curve of a fade comes from the positions of these ends.
            // Also, a buffer may be much longer than a fade.
            let piece = if voice.fade.fading() && !voice.stopping {
                declick
            } else {
                span
            };
            // A voice that distance dulls is first mixed alone, as it is recorded, and is dulled there.
            // Then the mixer adds the voice to its bus with the gains of the voice.
            // The mixer does the same for a voice that sends to a second bus in addition to its own bus.
            // The mixer adds that voice to both buses, to each bus with the gains for that bus and with the dulling for that bus.
            let dulled = !voice.dulling.idle();
            let pace_step = (voice.dulling.target - voice.dulling.pace) / span as f32;
            let send = voice.send;
            let send_dulled = send.is_some() && !voice.send_dulling.idle();
            let send_pace_step =
                (voice.send_dulling.target - voice.send_dulling.pace) / span as f32;
            let alone = dulled || send.is_some() || voice.leaving.is_some();
            let mut ended = false;
            let mut done = 0;
            while done < span {
                let length = piece.min(span - done);
                let range = done * 2..(done + length) * 2;
                let short = declick.min(length);
                // A voice that is becoming hidden, or is becoming not hidden again, reaches its gains over the number of frames that this change takes.
                // This gives one smooth sweep from block to block.
                // The few frames of any other change of gain would turn the sweep into a series of steps.
                let settle = if voice.hiding > 0 && !voice.stopping {
                    voice.hiding.min(length).max(short)
                } else {
                    short
                };
                let glide = match voice.fade.advance(length, device_sample_rate) {
                    // Silence is silence, whatever else has changed.
                    // A fade out ends exactly on its last frame.
                    Some(fading) if voice.fade.over() => fading,
                    // The other end of the fade is a gain, and this gain may also have changed.
                    // The voice never reaches this gain in less time than any other change of gain takes.
                    Some(fading) if !voice.stopping => fading.max(short),
                    _ => settle,
                };
                // The gains at which the voice is heard at the end of the piece, directly and through what it sends.
                let fade = voice.fade.gain();
                let faded = |gains: (f32, f32)| {
                    if voice.admitted {
                        (gains.0 * fade, gains.1 * fade)
                    } else {
                        (0.0, 0.0)
                    }
                };
                let to = faded(voice.target);
                let from = voice.settled_gains.replace(to).unwrap_or(to);
                let glide_of =
                    |from: (f32, f32), to: (f32, f32)| if from == to { 0 } else { glide };
                if alone {
                    let raw = &mut self.scratch[..length * 2];
                    raw.fill(0.0);
                    let mut as_recorded = Output {
                        out: raw,
                        from: (1.0, 1.0),
                        to: (1.0, 1.0),
                        glide: 0,
                    };
                    ended = mix_source(
                        &mut voice.source,
                        &mut voice.playhead,
                        &mut voice.speed,
                        &self.kernel,
                        device_sample_rate,
                        &mut as_recorded,
                    );
                    // Add the voice directly to its bus, with the dulling for that path.
                    let mut output = Output {
                        out: &mut self.buses.input(voice.bus, frames)[range.clone()],
                        from,
                        to,
                        glide: glide_of(from, to),
                    };
                    if dulled {
                        let direct = &mut self.direct[..length * 2];
                        direct.copy_from_slice(raw);
                        voice.dulling.run(direct, pace_step);
                        for (frame, dull) in direct.chunks_exact(2).enumerate() {
                            output.add(frame, (dull[0], dull[1]));
                        }
                    } else {
                        for (frame, plain) in raw.chunks_exact(2).enumerate() {
                            output.add(frame, (plain[0], plain[1]));
                        }
                    }
                    // Add the voice to the bus that it has just stopped sending to, with a glide down to silence.
                    // That bus may not run as the bus of the voice runs, so the sound goes through a gate (see `crate::bus`).
                    if let Some((left, gains)) = voice.leaving.take() {
                        let gate = self.buses.gate(flow, left, declick);
                        let bus = self.buses.send_input(left, frames);
                        if let Some(bus) = bus.filter(|_| !gate.is_shut()) {
                            let mut output = Output {
                                out: &mut bus[range.clone()],
                                from: gains,
                                to: (0.0, 0.0),
                                glide: short,
                            };
                            add_through(&mut output, raw, gate, done);
                        }
                    }
                    // Add the voice also to the bus that it sends to, with the dulling for that path, and through a gate too.
                    if let Some(send) = send {
                        let to = faded(voice.send_target);
                        let from = voice.send_settled.replace(to).unwrap_or(to);
                        if send_dulled {
                            voice.send_dulling.run(raw, send_pace_step);
                        }
                        let gate = self.buses.gate(flow, send.slot, declick);
                        let bus = self.buses.send_input(send.slot, frames);
                        if let Some(bus) = bus.filter(|_| !gate.is_shut()) {
                            let mut output = Output {
                                out: &mut bus[range],
                                from,
                                to,
                                glide: glide_of(from, to),
                            };
                            add_through(&mut output, raw, gate, done);
                        }
                    }
                } else {
                    let mut output = Output {
                        out: &mut self.buses.input(voice.bus, frames)[range],
                        from,
                        to,
                        glide: glide_of(from, to),
                    };
                    ended = mix_source(
                        &mut voice.source,
                        &mut voice.playhead,
                        &mut voice.speed,
                        &self.kernel,
                        device_sample_rate,
                        &mut output,
                    );
                }
                if ended || voice.fade.over() {
                    break;
                }
                done += length;
            }
            // Set the values to the targets of the block, exact to the bit.
            voice.dulling.pace = voice.dulling.target;
            voice.send_dulling.pace = voice.send_dulling.target;
            // A voice that leaves for another place has not ended, even if its sound ends while it fades out.
            ended &= voice.jump.is_none();
            voice.finished = ended || voice.stopping || voice.fade.over();
            voice.heard = voice.admitted;
            mixed += 1;
            if let Some(slot) = counted {
                self.tally[slot].1 += 1;
            }
        }

        self.buses
            .mix_down(&mut out[..frames * channels], channels, declick);
        mixed
    }
}

/// Both halves of a mixer in one value.
/// This is for a test that plays the role of the audio thread and the role of the other threads in turn.
/// Commands go in through the [`MixerControl`].
/// Buffers come out of the [`Mixer`].
#[cfg(test)]
pub(crate) struct TestMixer {
    pub mixer: Mixer,
    pub control: MixerControl,
}

#[cfg(test)]
impl TestMixer {
    pub fn new() -> Self {
        let (mixer, control) = Mixer::new();
        Self { mixer, control }
    }

    pub fn queue(&mut self, command: AudioCommand) {
        self.control.queue(command);
    }

    pub fn fill_buffer(&mut self, out: &mut [f32], channels: u16, device_sample_rate: u32) {
        self.mixer.fill_buffer(out, channels, device_sample_rate);
        // After any voices were started, replaced or sent back, each voice is still at the place that its id gives.
        for (place, voice) in self.mixer.voices.iter().enumerate() {
            assert_eq!(self.mixer.places.get(voice.id), Some(place as u16));
        }
        assert_eq!(self.mixer.places.len(), self.mixer.voices.len());
        assert!(self.mixer.voices.len() <= MAX_VOICES);
    }

    pub fn active_voice_count(&mut self) -> usize {
        self.control.active_voice_count()
    }

    pub fn has_voice(&mut self, id: VoiceId) -> bool {
        self.control.has_voice(id)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::effect::testing::{Offset, Times, Watch};
    use crate::effect::{Compressor, Delay, Filter, Limiter, MAX_BUS_EFFECTS, Reverb};
    use crate::parameter::Setting;
    use crate::space::Direction;
    use crate::spatial::AT_THE_LEFT_EAR;
    use crate::stream::StreamWriter;

    fn constant_clip(value: f32, frame_count: usize, sample_rate: u32) -> Arc<Clip> {
        Arc::new(Clip {
            samples: vec![value; frame_count],
            sample_rate,
            channels: 1,
        })
    }

    #[test]
    fn silence_with_no_voices() {
        let mut mixer = TestMixer::new();
        let mut out = vec![1.0; 8]; // The buffer starts with nonzero values, to prove that fill_buffer overwrites the buffer.
        mixer.fill_buffer(&mut out, 2, 44_100);
        assert!(out.iter().all(|&s| s == 0.0));
    }

    #[test]
    fn a_one_shot_voice_stops_after_its_own_length() {
        let mut mixer = TestMixer::new();
        let clip = constant_clip(0.5, 4, 44_100);
        let id = VoiceId::new();
        mixer.queue(AudioCommand::Play {
            id,
            clip,
            position: VoicePosition::Fixed,
            looping: false,
            gain: 1.0,
            bus: BusId::MASTER,
            priority: Priority::NORMAL,
            sound: None,
            pitch: 1.0,
            fade_in: 0.0,
            attenuation: None,
            occlusion: 0.0,
            obstruction: 0.0,
            send: None,
        });

        let mut out = vec![0.0; 4 * 2]; // 4 stereo frames. This equals the length of the clip.
        mixer.fill_buffer(&mut out, 2, 44_100);
        assert_eq!(
            mixer.active_voice_count(),
            0,
            "one-shot should be gone once fully played"
        );
        assert!(out.iter().all(|&s| (s - 0.5).abs() < 1e-4));
    }

    #[test]
    fn a_looping_voice_survives_past_its_own_length() {
        let mut mixer = TestMixer::new();
        let clip = constant_clip(0.5, 4, 44_100);
        let id = VoiceId::new();
        mixer.queue(AudioCommand::Play {
            id,
            clip,
            position: VoicePosition::Fixed,
            looping: true,
            gain: 1.0,
            bus: BusId::MASTER,
            priority: Priority::NORMAL,
            sound: None,
            pitch: 1.0,
            fade_in: 0.0,
            attenuation: None,
            occlusion: 0.0,
            obstruction: 0.0,
            send: None,
        });

        let mut out = vec![0.0; 40 * 2]; // 10 times the length of the clip.
        mixer.fill_buffer(&mut out, 2, 44_100);
        assert_eq!(
            mixer.active_voice_count(),
            1,
            "looping voice should still be active"
        );
        assert!(
            out.iter().all(|&s| (s - 0.5).abs() < 1e-4),
            "looped output should keep repeating the clip's value"
        );
    }

    /// A looping mono clip that holds `periods` whole periods of a sine.
    /// So the seam of the loop is a point like any other point on the sine.
    fn sine_loop(periods: usize, frame_count: usize, sample_rate: u32) -> Arc<Clip> {
        let samples = (0..frame_count)
            .map(|n| {
                (std::f64::consts::TAU * periods as f64 * n as f64 / frame_count as f64).sin()
                    as f32
            })
            .collect();
        Arc::new(Clip {
            samples,
            sample_rate,
            channels: 1,
        })
    }

    #[test]
    fn a_clip_at_the_device_rate_is_copied_frame_for_frame() {
        let samples: Vec<f32> = (0..64)
            .map(|n| ((n * 37 % 101) as f32 - 50.0) / 64.0)
            .collect();
        let clip = Arc::new(Clip {
            samples: samples.clone(),
            sample_rate: 48_000,
            channels: 1,
        });
        let mut mixer = TestMixer::new();
        mixer.queue(AudioCommand::Play {
            id: VoiceId::new(),
            clip,
            position: VoicePosition::Fixed,
            looping: false,
            gain: 1.0,
            bus: BusId::MASTER,
            priority: Priority::NORMAL,
            sound: None,
            pitch: 1.0,
            fade_in: 0.0,
            attenuation: None,
            occlusion: 0.0,
            obstruction: 0.0,
            send: None,
        });
        let mut out = vec![0.0; 64 * 2];
        mixer.fill_buffer(&mut out, 2, 48_000);
        for (n, &expected) in samples.iter().enumerate() {
            assert_eq!(out[n * 2], expected, "frame {n}");
            assert_eq!(out[n * 2 + 1], expected, "frame {n}");
        }
    }

    #[test]
    fn a_clip_at_another_rate_is_read_between_its_frames() {
        // A 44.1 kHz clip of 100 periods over 441 frames is a 10 kHz tone.
        // The test plays the clip on a 48 kHz device over several loops.
        // Every output frame should be on that same 10 kHz sine, also across the seam of the loop.
        // A method that picks the nearest frame is wrong by more than half the amplitude here (see `crate::resample`).
        let clip = sine_loop(100, 441, 44_100);
        let mut mixer = TestMixer::new();
        mixer.queue(AudioCommand::Play {
            id: VoiceId::new(),
            clip,
            position: VoicePosition::Fixed,
            looping: true,
            gain: 1.0,
            bus: BusId::MASTER,
            priority: Priority::NORMAL,
            sound: None,
            pitch: 1.0,
            fade_in: 0.0,
            attenuation: None,
            occlusion: 0.0,
            obstruction: 0.0,
            send: None,
        });
        let out_frames = 2_000; // This is more than four times around the loop.
        let mut out = vec![0.0; out_frames * 2];
        mixer.fill_buffer(&mut out, 2, 48_000);
        for n in 0..out_frames {
            let ideal = (std::f64::consts::TAU * 10_000.0 * n as f64 / 48_000.0).sin();
            let error = (out[n * 2] as f64 - ideal).abs();
            assert!(error < 1e-4, "frame {n}: off by {error}");
        }
    }

    #[test]
    fn a_resampled_one_shot_still_ends_after_its_own_length() {
        let clip = constant_clip(0.5, 441, 44_100); // 10 ms.
        let mut mixer = TestMixer::new();
        mixer.queue(AudioCommand::Play {
            id: VoiceId::new(),
            clip,
            position: VoicePosition::Fixed,
            looping: false,
            gain: 1.0,
            bus: BusId::MASTER,
            priority: Priority::NORMAL,
            sound: None,
            pitch: 1.0,
            fade_in: 0.0,
            attenuation: None,
            occlusion: 0.0,
            obstruction: 0.0,
            send: None,
        });
        let mut out = vec![0.0; 600 * 2]; // 12.5 ms at 48 kHz.
        mixer.fill_buffer(&mut out, 2, 48_000);
        assert_eq!(mixer.active_voice_count(), 0);
        // Well inside the clip, the constant value comes out unchanged.
        // After the 480 output frames of the clip, there is only silence.
        assert!((out[240 * 2] - 0.5).abs() < 1e-4);
        assert!(out[481 * 2..].iter().all(|&s| s == 0.0));
    }

    /// Queues a stream voice on `mixer` and returns the writing end of the stream.
    /// So a test decides exactly what has been "decoded" so far.
    fn play_stream(mixer: &mut TestMixer, sample_rate: u32, channels: u16) -> StreamWriter {
        let (writer, reader) = crate::stream::channel(sample_rate, channels);
        mixer.queue(AudioCommand::PlayStream {
            id: VoiceId::new(),
            reader,
            position: VoicePosition::Fixed,
            gain: 1.0,
            bus: BusId::MASTER,
            priority: Priority::NORMAL,
            pitch: 1.0,
            sound: None,
            fade_in: 0.0,
            attenuation: None,
            occlusion: 0.0,
            obstruction: 0.0,
            send: None,
        });
        writer
    }

    /// Returns the left channel of `frames` stereo frames, mixed at the sample rate `rate`.
    fn mix_left(mixer: &mut TestMixer, frames: usize, rate: u32) -> Vec<f32> {
        let mut out = vec![0.0; frames * 2];
        mixer.fill_buffer(&mut out, 2, rate);
        out.chunks(2).map(|frame| frame[0]).collect()
    }

    #[test]
    fn a_stream_at_the_device_rate_is_copied_frame_for_frame() {
        let mut mixer = TestMixer::new();
        let writer = play_stream(&mut mixer, 48_000, 2);
        let samples: Vec<f32> = (0..200)
            .map(|n| ((n * 37 % 101) as f32 - 50.0) / 64.0)
            .collect();
        writer.write(&samples); // 100 stereo frames.

        let mut out = vec![0.0; 100 * 2];
        mixer.fill_buffer(&mut out, 2, 48_000);
        assert_eq!(out, samples);
        assert_eq!(mixer.active_voice_count(), 1, "more may still come");
    }

    #[test]
    fn a_stream_that_runs_dry_waits_and_resumes_without_losing_a_frame() {
        let mut mixer = TestMixer::new();
        let writer = play_stream(&mut mixer, 48_000, 1);
        let ramp: Vec<f32> = (1..=30).map(|n| n as f32 / 100.0).collect();

        // Ten frames exist when the test asks for sixteen frames.
        // Ten frames play, then there is silence.
        writer.write(&ramp[..10]);
        let first = mix_left(&mut mixer, 16, 48_000);
        assert_eq!(first[..10], ramp[..10]);
        assert!(first[10..].iter().all(|&s| s == 0.0));

        // No new frames arrive.
        // The whole buffer is silence, and the voice is still there.
        assert!(mix_left(&mut mixer, 16, 48_000).iter().all(|&s| s == 0.0));
        assert_eq!(mixer.active_voice_count(), 1);

        // The rest of the frames arrive.
        // Playback continues exactly at frame 10.
        writer.write(&ramp[10..]);
        assert_eq!(mix_left(&mut mixer, 16, 48_000), ramp[10..26]);
    }

    #[test]
    fn a_stream_voice_ends_once_its_last_frame_has_played() {
        let mut mixer = TestMixer::new();
        let writer = play_stream(&mut mixer, 48_000, 1);
        writer.write(&[0.5; 20]);
        writer.end();

        let out = mix_left(&mut mixer, 32, 48_000);
        assert!(out[..20].iter().all(|&s| s == 0.5));
        assert!(out[20..].iter().all(|&s| s == 0.0));
        assert_eq!(mixer.active_voice_count(), 0);
    }

    #[test]
    fn a_stream_at_another_rate_is_read_between_its_frames() {
        // This is the same 10 kHz tone as in the clip test above.
        // But the tone arrives 200 frames at a time, and each buffer wants about 275 frames.
        // So every buffer runs out of frames in its middle, and the next buffer continues.
        // The result of resampling must not depend on where the pieces or the buffers begin and end.
        let tone: Vec<f32> = (0..4410)
            .map(|n| (std::f64::consts::TAU * 10_000.0 * n as f64 / 44_100.0).sin() as f32)
            .collect();
        let mut mixer = TestMixer::new();
        let writer = play_stream(&mut mixer, 44_100, 1);

        // A buffer that runs out of frames is exactly zero from that point to its end.
        // So the test removes the zeros at the end of each buffer, and the rest is what played.
        let mut voiced = Vec::new();
        let mut stalls = 0;
        let mut mix_one = |mixer: &mut TestMixer| {
            let buffer = mix_left(mixer, 300, 48_000);
            let played = buffer
                .iter()
                .rposition(|&s| s != 0.0)
                .map_or(0, |last| last + 1);
            stalls += usize::from(played < buffer.len());
            voiced.extend_from_slice(&buffer[..played]);
        };
        for piece in tone.chunks(200) {
            writer.write(piece);
            mix_one(&mut mixer);
        }
        writer.end();
        while mixer.active_voice_count() > 0 {
            mix_one(&mut mixer);
        }

        assert!(
            stalls > 10,
            "the test meant to stall, and stalled {stalls} times"
        );
        // 0.1 s of tone is 4800 frames at 48 kHz.
        // It can also be one frame more, when the 4800 accumulated steps of the playhead end a very small distance before the 4410th frame of the stream.
        assert!(
            (4800..=4801).contains(&voiced.len()),
            "{} frames",
            voiced.len()
        );
        // The test checks only away from the two ends.
        // At the two ends, the kernel reaches into the silence around the stream.
        for (n, &value) in voiced.iter().enumerate().take(4700).skip(100) {
            let ideal = (std::f64::consts::TAU * 10_000.0 * n as f64 / 48_000.0).sin();
            let error = (value as f64 - ideal).abs();
            assert!(error < 1e-4, "frame {n}: off by {error}");
        }
    }

    /// The result of `ffmpeg -ac 2` on the 5.1 fixture, as (left, right) frames.
    /// The frames are scaled in the same way as the fold of this crate.
    /// `ffmpeg` does not scale its float output (see `crate::downmix`).
    fn surround_fixture_folded_by_ffmpeg() -> Vec<(f32, f32)> {
        let scale = 1.0 / (1.0 + 2.0 * std::f32::consts::FRAC_1_SQRT_2);
        include_bytes!("../tests/fixtures/surround_51_libvorbis_q3.stereo.f32")
            .chunks_exact(8)
            .map(|frame| {
                let left = f32::from_le_bytes(frame[..4].try_into().unwrap());
                let right = f32::from_le_bytes(frame[4..].try_into().unwrap());
                (left * scale, right * scale)
            })
            .collect()
    }

    fn assert_matches_the_fold(out: &[f32], reference: &[(f32, f32)]) {
        assert_eq!(out.len(), reference.len() * 2);
        let mut peak = 0.0f32;
        for (n, (frame, &(left, right))) in out.chunks(2).zip(reference).enumerate() {
            assert!(
                (frame[0] - left).abs() < 1e-5,
                "frame {n} left: {} vs {left}",
                frame[0]
            );
            assert!(
                (frame[1] - right).abs() < 1e-5,
                "frame {n} right: {} vs {right}",
                frame[1]
            );
            peak = peak.max(left.abs()).max(right.abs());
        }
        assert!(peak > 0.05, "the reference is all but silent (peak {peak})");
    }

    #[test]
    fn a_surround_clip_is_folded_to_stereo_the_way_ffmpeg_folds_it() {
        // The test decodes a real 5.1 stream here, and the mixer folds it.
        // The test compares the result with the same stream decoded and folded by `ffmpeg`.
        // This test checks both the gains of the fold and the channel order that the fold assumes.
        let ogg = include_bytes!("../tests/fixtures/surround_51_libvorbis_q3.ogg");
        let clip = Arc::new(crate::parse_ogg_vorbis(ogg).unwrap());
        assert_eq!(clip.channels, 6);
        let reference = surround_fixture_folded_by_ffmpeg();
        assert_eq!(clip.frame_count(), reference.len());

        let mut mixer = TestMixer::new();
        mixer.queue(AudioCommand::Play {
            id: VoiceId::new(),
            clip: clip.clone(),
            position: VoicePosition::Fixed,
            looping: false,
            gain: 1.0,
            bus: BusId::MASTER,
            priority: Priority::NORMAL,
            sound: None,
            pitch: 1.0,
            fade_in: 0.0,
            attenuation: None,
            occlusion: 0.0,
            obstruction: 0.0,
            send: None,
        });
        let mut out = vec![0.0; reference.len() * 2];
        mixer.fill_buffer(&mut out, 2, clip.sample_rate);
        assert_matches_the_fold(&out, &reference);
    }

    #[test]
    fn a_surround_stream_is_folded_to_stereo_just_like_a_clip() {
        let ogg = include_bytes!("../tests/fixtures/surround_51_libvorbis_q3.ogg");
        let clip = crate::parse_ogg_vorbis(ogg).unwrap();
        let reference = surround_fixture_folded_by_ffmpeg();

        let mut mixer = TestMixer::new();
        let writer = play_stream(&mut mixer, clip.sample_rate, clip.channels);
        writer.write(&clip.samples);
        writer.end();
        let mut out = vec![0.0; reference.len() * 2];
        mixer.fill_buffer(&mut out, 2, clip.sample_rate);
        assert_matches_the_fold(&out, &reference);
    }

    /// A mixer that plays a looping constant 1.0 at `gain`.
    /// One buffer is already mixed, so that the voice has gains to glide from.
    fn mixer_holding_a_constant(gain: f32) -> (TestMixer, VoiceId) {
        let mut mixer = TestMixer::new();
        let id = VoiceId::new();
        mixer.queue(AudioCommand::Play {
            id,
            clip: constant_clip(1.0, 1000, 48_000),
            position: VoicePosition::Fixed,
            looping: true,
            gain,
            bus: BusId::MASTER,
            priority: Priority::NORMAL,
            sound: None,
            pitch: 1.0,
            fade_in: 0.0,
            attenuation: None,
            occlusion: 0.0,
            obstruction: 0.0,
            send: None,
        });
        mix_left(&mut mixer, 16, 48_000);
        (mixer, id)
    }

    /// The largest jump between two consecutive frames of `signal`.
    /// The jump from `before` to the first frame of `signal` counts too.
    fn largest_step(before: f32, signal: &[f32]) -> f32 {
        std::iter::once(before)
            .chain(signal.iter().copied())
            .zip(signal)
            .map(|(a, &b)| (b - a).abs())
            .fold(0.0, f32::max)
    }

    #[test]
    fn a_voice_starts_at_its_full_gain_not_faded_in() {
        let mut mixer = TestMixer::new();
        mixer.queue(AudioCommand::Play {
            id: VoiceId::new(),
            clip: constant_clip(1.0, 1000, 48_000),
            position: VoicePosition::Fixed,
            looping: true,
            gain: 0.8,
            bus: BusId::MASTER,
            priority: Priority::NORMAL,
            sound: None,
            pitch: 1.0,
            fade_in: 0.0,
            attenuation: None,
            occlusion: 0.0,
            obstruction: 0.0,
            send: None,
        });
        let out = mix_left(&mut mixer, 480, 48_000);
        assert!(out.iter().all(|&s| (s - 0.8).abs() < 1e-6));
    }

    #[test]
    fn a_change_of_gain_glides_over_five_milliseconds_instead_of_jumping() {
        let (mut mixer, id) = mixer_holding_a_constant(0.8);
        mixer.queue(AudioCommand::SetVoiceGain(id, 0.0));
        let out = mix_left(&mut mixer, 480, 48_000);

        // 5 ms at 48 kHz is 240 frames.
        // A change of 0.8 spread over 240 frames is 1/300 per frame.
        // A jump would be 0.8 at once.
        assert!(
            largest_step(0.8, &out) < 0.004,
            "step {}",
            largest_step(0.8, &out)
        );
        assert!(
            out[119] > 0.3 && out[119] < 0.5,
            "half-way down at half-time"
        );
        assert!(
            out[239..].iter().all(|&s| s == 0.0),
            "silent once the glide is over"
        );

        // Then the gain goes back up, from the silence that the voice reached.
        mixer.queue(AudioCommand::SetVoiceGain(id, 0.8));
        let out = mix_left(&mut mixer, 480, 48_000);
        assert!(largest_step(0.0, &out) < 0.004);
        assert!((out[479] - 0.8).abs() < 1e-6);
    }

    #[test]
    fn a_stopped_voice_fades_out_within_the_buffer_and_is_then_gone() {
        let (mut mixer, id) = mixer_holding_a_constant(0.8);
        mixer.queue(AudioCommand::Stop(id));
        assert!(mixer.has_voice(id), "the stop has not been applied yet");
        let out = mix_left(&mut mixer, 480, 48_000);

        assert!(largest_step(0.8, &out) < 0.004);
        assert!(out[239..].iter().all(|&s| s == 0.0));
        assert_eq!(mixer.active_voice_count(), 0);
        assert!(!mixer.has_voice(id));
    }

    #[test]
    fn a_glide_never_outlasts_the_buffer_that_starts_it() {
        // This buffer is shorter than 5 ms.
        // The whole change happens inside the buffer, so a stopped voice is still dropped at once.
        let (mut mixer, id) = mixer_holding_a_constant(0.8);
        mixer.queue(AudioCommand::Stop(id));
        let out = mix_left(&mut mixer, 32, 48_000);
        assert_eq!(out[31], 0.0);
        assert!(largest_step(0.8, &out) < 0.03);
        assert_eq!(mixer.active_voice_count(), 0);
    }

    #[test]
    fn a_voice_stopped_before_it_was_ever_mixed_makes_no_sound() {
        let mut mixer = TestMixer::new();
        let id = VoiceId::new();
        mixer.queue(AudioCommand::Play {
            id,
            clip: constant_clip(1.0, 1000, 48_000),
            position: VoicePosition::Fixed,
            looping: true,
            gain: 1.0,
            bus: BusId::MASTER,
            priority: Priority::NORMAL,
            sound: None,
            pitch: 1.0,
            fade_in: 0.0,
            attenuation: None,
            occlusion: 0.0,
            obstruction: 0.0,
            send: None,
        });
        mixer.queue(AudioCommand::Stop(id));
        assert!(mix_left(&mut mixer, 64, 48_000).iter().all(|&s| s == 0.0));
        assert_eq!(mixer.active_voice_count(), 0);
    }

    #[test]
    fn behind_a_mixer_that_stopped_settings_pile_up_no_further_than_one_each() {
        // Nobody asks for a buffer, because the device went away.
        // The render thread continues to send the pose of the listener and the settings of the voices every frame.
        // The queue to the mixer fills up.
        // After the queue is full, only the last value of each setting is kept.
        let mut mixer = TestMixer::new();
        let (heard, other) = (VoiceId::new(), VoiceId::new());
        mixer.queue(AudioCommand::Play {
            id: heard,
            clip: constant_clip(1.0, 1000, 48_000),
            position: VoicePosition::Fixed,
            looping: true,
            gain: 1.0,
            bus: BusId::MASTER,
            priority: Priority::NORMAL,
            sound: None,
            pitch: 1.0,
            fade_in: 0.0,
            attenuation: None,
            occlusion: 0.0,
            obstruction: 0.0,
            send: None,
        });
        for n in 0..10_000 {
            mixer.queue(AudioCommand::SetListener(Listener::default()));
            mixer.queue(AudioCommand::SetVoiceGain(heard, n as f32 / 10_000.0));
            mixer.queue(AudioCommand::SetVoiceGain(other, -1.0));
            mixer.queue(AudioCommand::SetVoicePosition(other, Position::ZERO));
        }
        assert_eq!(mixer.control.pending_command_count(), COMMAND_QUEUE + 4);

        // The device is back.
        // The mixer takes the commands that were in the queue.
        // The settings that were kept follow with the next command that is sent, in order.
        // The last gain that was set is the gain that is heard.
        mix_left(&mut mixer, 16, 48_000);
        assert_eq!(mixer.control.pending_command_count(), 4);
        mixer.queue(AudioCommand::SetListener(Listener::default()));
        assert_eq!(mixer.control.pending_command_count(), 4);
        let out = mix_left(&mut mixer, 480, 48_000);
        assert_eq!(mixer.control.pending_command_count(), 0);
        assert!((out[479] - 0.9999).abs() < 1e-6, "gain {}", out[479]);
    }

    #[test]
    fn a_voice_started_with_the_mixer_full_is_turned_away_and_reported_over() {
        let mut mixer = TestMixer::new();
        // Every voice is heard, so that the sum tells how many voices play.
        mixer.control.set_bus_voice_limit(BusId::MASTER, None);
        mix_left(&mut mixer, 16, 48_000);
        let play = |mixer: &mut TestMixer| {
            let id = VoiceId::new();
            mixer.queue(AudioCommand::Play {
                id,
                clip: constant_clip(1.0 / 1024.0, 1000, 48_000),
                position: VoicePosition::Fixed,
                looping: true,
                gain: 1.0,
                bus: BusId::MASTER,
                priority: Priority::NORMAL,
                sound: None,
                pitch: 1.0,
                fade_in: 0.0,
                attenuation: None,
                occlusion: 0.0,
                obstruction: 0.0,
                send: None,
            });
            id
        };
        let ids: Vec<VoiceId> = (0..MAX_VOICES).map(|_| play(&mut mixer)).collect();
        let full = MAX_VOICES as f32 / 1024.0;
        assert!(mix_left(&mut mixer, 16, 48_000).iter().all(|&s| s == full));
        assert_eq!(mixer.control.audible_voice_count(), MAX_VOICES);

        // Three more voices, which are not more important than the others.
        // There is no place for these three voices, and nothing changes for the voices that play.
        let late: Vec<VoiceId> = (0..3).map(|_| play(&mut mixer)).collect();
        assert_eq!(
            mixer.active_voice_count(),
            MAX_VOICES + 3,
            "all about to play"
        );
        assert!(mix_left(&mut mixer, 16, 48_000).iter().all(|&s| s == full));
        assert_eq!(mixer.active_voice_count(), MAX_VOICES);
        assert!(mixer.has_voice(ids[MAX_VOICES - 1]));
        assert!(late.iter().all(|&id| !mixer.has_voice(id)));

        // A voice that ends makes room for another voice.
        mixer.queue(AudioCommand::Stop(ids[0]));
        mix_left(&mut mixer, 480, 48_000);
        let late = play(&mut mixer);
        assert!(mix_left(&mut mixer, 16, 48_000).iter().all(|&s| s == full));
        assert!(mixer.has_voice(late));
    }

    /// Starts to play `clip` in the way that `playback` says.
    fn play_with(mixer: &mut TestMixer, clip: Arc<Clip>, playback: Playback) -> VoiceId {
        let id = VoiceId::new();
        let sound = mixer.control.sound_of(&clip);
        mixer.queue(AudioCommand::Play {
            id,
            clip,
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
        });
        id
    }

    /// Plays a looping constant 1 at a gain of `level`, and for the rest in the way that `playback` says.
    /// This gives a voice whose gain is the level at which it is heard.
    fn play_level(mixer: &mut TestMixer, level: f32, playback: Playback) -> VoiceId {
        let looping = Playback {
            looping: true,
            gain: level,
            ..playback
        };
        play_with(mixer, constant_clip(1.0, 1000, 48_000), looping)
    }

    /// A clip in which the value of every frame is the position of the frame, divided by `frames`.
    fn ramp_clip(frames: usize) -> Arc<Clip> {
        Arc::new(Clip {
            samples: (0..frames).map(|n| n as f32 / frames as f32).collect(),
            sample_rate: 48_000,
            channels: 1,
        })
    }

    #[test]
    fn past_the_limit_the_voices_that_matter_most_are_heard() {
        let mut mixer = TestMixer::new();
        mixer.control.set_bus_voice_limit(BusId::MASTER, Some(2));
        let normal = Playback::default();
        play_level(&mut mixer, 0.5, normal);
        let quieter = play_level(&mut mixer, 0.25, normal);
        let quietest = play_level(&mut mixer, 0.125, normal);
        // The two loudest voices are heard, from their first frame.
        assert_eq!(mix_left(&mut mixer, 16, 48_000), [0.75; 16]);
        assert_eq!(mixer.control.audible_voice_count(), 2);
        assert_eq!(mixer.active_voice_count(), 3, "none was stopped");

        // The quietest voice is now more important than the others.
        // The quietest voice is heard, however quiet it is, in place of the quieter of the other two voices.
        // One voice fades in while the other voice fades out, over 5 ms.
        mixer.queue(AudioCommand::SetVoicePriority(quietest, Priority::HIGH));
        let out = mix_left(&mut mixer, 480, 48_000);
        assert!(largest_step(0.75, &out) < 0.002);
        assert!(out[239..].iter().all(|&s| s == 0.625));
        assert_eq!(mixer.control.audible_voice_count(), 3, "one on its way out");
        mix_left(&mut mixer, 16, 48_000);
        assert_eq!(mixer.control.audible_voice_count(), 2);

        // There is room for all voices again, so all voices are heard.
        mixer.control.set_bus_voice_limit(BusId::MASTER, Some(3));
        assert_eq!(mix_left(&mut mixer, 480, 48_000)[479], 0.875);
        // With room for no voice, no voice is heard, but all voices still play.
        mixer.control.set_bus_voice_limit(BusId::MASTER, Some(0));
        assert_eq!(mix_left(&mut mixer, 480, 48_000)[479], 0.0);
        assert_eq!(mix_left(&mut mixer, 16, 48_000), [0.0; 16]);
        assert_eq!(mixer.control.audible_voice_count(), 0);
        assert_eq!(mixer.active_voice_count(), 3);
        assert!(mixer.has_voice(quieter));
    }

    #[test]
    fn a_voice_that_is_not_heard_moves_on_and_is_heard_again_from_where_it_has_got_to() {
        let mut mixer = TestMixer::new();
        let bus = mixer.control.create_bus(BusId::MASTER).unwrap();
        mixer.control.set_bus_voice_limit(bus, Some(0));
        let on_the_bus = Playback {
            bus,
            ..Playback::default()
        };
        // A one-shot voice, and a loop that is a thousand frames long.
        let ramp = ramp_clip(4800);
        play_with(&mut mixer, ramp.clone(), on_the_bus);
        assert_eq!(mix_left(&mut mixer, 1000, 48_000), [0.0; 1000]);
        assert_eq!(mixer.control.audible_voice_count(), 0);

        // The voice is heard from frame 1000.
        // The voice fades in over 5 ms and does not start suddenly.
        mixer.control.set_bus_voice_limit(bus, None);
        let out = mix_left(&mut mixer, 1000, 48_000);
        assert!(largest_step(0.0, &out) < 0.002);
        assert_eq!(out[240..], ramp.samples[1240..2000]);

        // The same test for a loop, across the seam of the loop.
        // The voice goes two and a half times around the loop in silence.
        mixer.control.set_bus_voice_limit(bus, Some(0));
        mix_left(&mut mixer, 2800, 48_000);
        assert_eq!(
            mixer.active_voice_count(),
            0,
            "the one-shot ran out unheard"
        );
        let lap = ramp_clip(1000);
        let looping = Playback {
            looping: true,
            ..on_the_bus
        };
        play_with(&mut mixer, lap.clone(), looping);
        assert_eq!(mix_left(&mut mixer, 2500, 48_000), [0.0; 2500]);
        mixer.control.set_bus_voice_limit(bus, None);
        let out = mix_left(&mut mixer, 1000, 48_000);
        for (frame, &sample) in out.iter().enumerate().skip(240) {
            assert_eq!(sample, lap.samples[(2500 + frame) % 1000], "frame {frame}");
        }
    }

    #[test]
    fn a_clip_at_another_rate_moves_on_just_as_far_unheard_as_heard() {
        // A 44.1 kHz clip on a 48 kHz device, read between its frames.
        // After the same time, a voice that was heard all the time and a voice that was not heard for a while are at the same point of the same sine.
        let clip = sine_loop(40, 4410, 44_100);
        let heard_throughout = {
            let mut mixer = TestMixer::new();
            play_with(&mut mixer, clip.clone(), Playback::default());
            mix_left(&mut mixer, 3000, 48_000);
            mix_left(&mut mixer, 1000, 48_000)
        };
        let mut mixer = TestMixer::new();
        mixer.control.set_bus_voice_limit(BusId::MASTER, Some(0));
        play_with(&mut mixer, clip.clone(), Playback::default());
        for _ in 0..3 {
            assert_eq!(mix_left(&mut mixer, 1000, 48_000), [0.0; 1000]);
        }
        mixer.control.set_bus_voice_limit(BusId::MASTER, None);
        let out = mix_left(&mut mixer, 1000, 48_000);
        for frame in 240..1000 {
            let error = (out[frame] - heard_throughout[frame]).abs();
            assert!(error < 1e-4, "frame {frame}: off by {error}");
        }

        // A one-shot voice of this clip ends at the time when it would end if it were heard.
        // 4410 frames at 44.1 kHz are 4800 frames at 48 kHz.
        mixer.control.set_bus_voice_limit(BusId::MASTER, Some(0));
        let once = play_with(&mut mixer, clip, Playback::default());
        mix_left(&mut mixer, 4790, 48_000);
        assert!(mixer.has_voice(once));
        mix_left(&mut mixer, 20, 48_000);
        assert!(!mixer.has_voice(once));
    }

    #[test]
    fn a_stream_that_is_not_heard_is_read_on_no_further_than_it_has_been_written() {
        let frames = 3000;
        let ramp: Vec<f32> = (0..frames)
            .map(|n| (n + 1) as f32 / frames as f32)
            .collect();
        let mut mixer = TestMixer::new();
        mixer.control.set_bus_voice_limit(BusId::MASTER, Some(0));
        let writer = play_stream(&mut mixer, 48_000, 1);

        // Six hundred frames are written, and a thousand frames are asked for.
        // The voice waits at the six hundredth frame, as it would if it were heard.
        assert!(writer.write(&ramp[..600]));
        assert_eq!(mix_left(&mut mixer, 1000, 48_000), [0.0; 1000]);
        assert!(writer.write(&ramp[600..2000]));
        mixer.control.set_bus_voice_limit(BusId::MASTER, None);
        let out = mix_left(&mut mixer, 400, 48_000);
        assert!(largest_step(0.0, &out) < 0.002);
        assert_eq!(out[240..], ramp[840..1000]);

        // The voice is not heard again.
        // The voice moves forward from the frame that it reached while it was heard.
        mixer.control.set_bus_voice_limit(BusId::MASTER, Some(0));
        mix_left(&mut mixer, 500, 48_000);
        assert_eq!(mix_left(&mut mixer, 400, 48_000), [0.0; 400]);
        assert_eq!(mixer.active_voice_count(), 1);

        // The voice, still not heard, ends when its stream ends, and tells the writer that it ended.
        assert!(writer.write(&ramp[2000..]));
        let writer_after = play_stream(&mut mixer, 48_000, 1);
        writer.end();
        mix_left(&mut mixer, 1200, 48_000);
        assert_eq!(mixer.active_voice_count(), 1, "the first stream is over");
        mix_left(&mut mixer, 16, 48_000);
        assert!(writer_after.write(&[0.5; 8]), "the other one plays on");
    }

    #[test]
    fn a_stream_that_is_not_heard_still_makes_room_for_its_writer() {
        // The data is two and a half times what the stream holds at one time.
        // The writer can reach the end of the data only if the voice, heard or not, releases the frames that it has moved past.
        let mut mixer = TestMixer::new();
        mixer.control.set_bus_voice_limit(BusId::MASTER, Some(0));
        let writer = play_stream(&mut mixer, 48_000, 1);
        let feeder = std::thread::spawn(move || {
            assert!(writer.write(&vec![0.5; 120_000]));
            writer.end();
        });
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
        while mixer.active_voice_count() > 0 {
            assert!(std::time::Instant::now() < deadline, "the writer is stuck");
            assert_eq!(mix_left(&mut mixer, 4096, 48_000), [0.0; 4096]);
            std::thread::yield_now();
        }
        feeder.join().unwrap();
    }

    #[test]
    fn a_stream_at_another_rate_ends_unheard_when_it_would_have_heard() {
        // 4410 frames at 44.1 kHz are 4800 frames at the 48 kHz of the device.
        let mut mixer = TestMixer::new();
        mixer.control.set_bus_voice_limit(BusId::MASTER, Some(0));
        let writer = play_stream(&mut mixer, 44_100, 1);
        assert!(writer.write(&vec![0.5; 4410]));
        mix_left(&mut mixer, 2000, 48_000);
        // The voice is not at the end of the stream, and the end is not known yet, so the voice waits.
        mix_left(&mut mixer, 4000, 48_000);
        assert_eq!(mixer.active_voice_count(), 1);
        writer.end();
        mix_left(&mut mixer, 16, 48_000);
        mix_left(&mut mixer, 16, 48_000);
        assert_eq!(mixer.active_voice_count(), 0);
    }

    #[test]
    fn a_voice_that_cannot_be_heard_anyway_takes_no_place() {
        let mut mixer = TestMixer::new();
        mixer.control.set_bus_voice_limit(BusId::MASTER, Some(2));
        // The first voice starts at a gain of 0.
        // Then a second voice starts too far away to be heard.
        let silent = play_level(&mut mixer, 0.0, Playback::default());
        let far = play_level(
            &mut mixer,
            0.5,
            Playback {
                position: VoicePosition::Spatial(Position::new(1e9, 0.0, 0.0)),
                priority: Priority::HIGHEST,
                ..Playback::default()
            },
        );
        play_level(&mut mixer, 0.25, Playback::default());
        // There is room for two voices, and only one voice to mix.
        // The mixer does not mix the other two voices at a gain of 0: the mixer does not mix them at all.
        assert_eq!(mix_left(&mut mixer, 16, 48_000), [0.25; 16]);
        assert_eq!(mixer.control.audible_voice_count(), 1);
        assert_eq!(mixer.active_voice_count(), 3);
        mixer.control.set_bus_voice_limit(BusId::MASTER, Some(1));
        assert_eq!(mix_left(&mut mixer, 16, 48_000), [0.25; 16]);

        // The most important voice is moved close enough to be heard.
        // Now this voice is heard, from silence and without a jump.
        // The other voice is not heard any more.
        mixer.queue(AudioCommand::SetVoicePosition(far, Position::ZERO));
        let out = mix_left(&mut mixer, 480, 48_000);
        assert!(largest_step(0.25, &out) < 0.004);
        assert!(out[479] > 0.3, "{}", out[479]);
        let level = out[479];
        // A gain that is not a number counts as a gain of 0, so the voice gets no place either.
        mixer.queue(AudioCommand::SetVoiceGain(silent, f32::NAN));
        assert_eq!(mix_left(&mut mixer, 16, 48_000), [level; 16]);
        assert_eq!(mixer.control.audible_voice_count(), 1);
    }

    #[test]
    fn a_voice_being_heard_is_not_displaced_by_one_hardly_louder() {
        let mut mixer = TestMixer::new();
        mixer.control.set_bus_voice_limit(BusId::MASTER, Some(1));
        play_level(&mut mixer, 0.5, Playback::default());
        mix_left(&mut mixer, 16, 48_000);
        // The other voice is quieter at first, so it is left out.
        // Then the other voice becomes a little louder than the voice that is heard, and this is not enough to take the place.
        let other = play_level(&mut mixer, 0.4, Playback::default());
        assert_eq!(mix_left(&mut mixer, 480, 48_000), [0.5; 480]);
        mixer.queue(AudioCommand::SetVoiceGain(other, 0.6));
        assert_eq!(mix_left(&mut mixer, 480, 48_000), [0.5; 480]);
        mixer.queue(AudioCommand::SetVoiceGain(other, 0.7));
        assert_eq!(mix_left(&mut mixer, 480, 48_000), [0.5; 480]);

        // The other voice becomes one and a half times as loud, and it takes the place.
        // The other voice keeps the place: now the first voice is the one that would need to be much louder.
        mixer.queue(AudioCommand::SetVoiceGain(other, 0.8));
        let out = mix_left(&mut mixer, 480, 48_000);
        assert!(largest_step(0.5, &out) < 0.004);
        assert!((out[479] - 0.8).abs() < 1e-6);
        mixer.queue(AudioCommand::SetVoiceGain(other, 0.4));
        let out = mix_left(&mut mixer, 480, 48_000);
        assert!((out[479] - 0.4).abs() < 1e-6, "{}", out[479]);
        mixer.queue(AudioCommand::SetVoiceGain(other, 0.3));
        let out = mix_left(&mut mixer, 480, 48_000);
        assert_eq!(out[479], 0.5);
    }

    #[test]
    fn a_bus_limits_its_own_voices_and_those_of_the_buses_under_it() {
        let mut mixer = TestMixer::new();
        let effects = mixer.control.create_bus(BusId::MASTER).unwrap();
        let footsteps = mixer.control.create_bus(effects).unwrap();
        let music = mixer.control.create_bus(BusId::MASTER).unwrap();
        mixer.control.set_bus_voice_limit(effects, Some(2));
        mixer.control.set_bus_voice_limit(footsteps, Some(1));
        let on = |bus| Playback {
            bus,
            ..Playback::default()
        };
        play_level(&mut mixer, 0.5, on(footsteps));
        play_level(&mut mixer, 0.25, on(footsteps));
        play_level(&mut mixer, 0.125, on(effects));
        play_level(&mut mixer, 0.0625, on(effects));
        play_level(&mut mixer, 0.03125, on(music));
        // One footstep voice, one more voice on `effects`, and the music.
        // Only the limit of the master applies to the music.
        assert_eq!(mix_left(&mut mixer, 16, 48_000), [0.65625; 16]);
        assert_eq!(mixer.control.audible_voice_count(), 3);

        // After `footsteps` is removed, its voices belong to `effects`.
        // The two loudest of the four voices are heard.
        mixer.control.remove_bus(footsteps).unwrap();
        assert_eq!(mix_left(&mut mixer, 480, 48_000)[479], 0.78125);
        // When a limit is removed, all the voices are heard.
        mixer.control.set_bus_voice_limit(effects, None);
        assert_eq!(mix_left(&mut mixer, 480, 48_000)[479], 0.96875);
        // A limit that is set on a removed bus applies to no bus.
        mixer.control.set_bus_voice_limit(footsteps, Some(0));
        assert_eq!(mix_left(&mut mixer, 480, 48_000)[479], 0.96875);
    }

    #[test]
    fn a_voice_stopped_while_it_is_not_heard_is_over_at_once() {
        let mut mixer = TestMixer::new();
        mixer.control.set_bus_voice_limit(BusId::MASTER, Some(1));
        play_level(&mut mixer, 0.5, Playback::default());
        let unheard = play_level(&mut mixer, 0.25, Playback::default());
        assert_eq!(mix_left(&mut mixer, 16, 48_000), [0.5; 16]);
        mixer.queue(AudioCommand::Stop(unheard));
        assert_eq!(mix_left(&mut mixer, 16, 48_000), [0.5; 16]);
        assert!(!mixer.has_voice(unheard));
        assert_eq!(mixer.active_voice_count(), 1);
    }

    #[test]
    fn with_the_mixer_full_a_voice_that_matters_more_takes_the_place_of_the_least() {
        let mut mixer = TestMixer::new();
        let low = Playback {
            priority: Priority::LOW,
            ..Playback::default()
        };
        // The mixer is full of voices of low importance.
        // One voice is heard, and the others have a gain of 0.
        let heard = play_level(&mut mixer, 0.5, low);
        let unheard: Vec<VoiceId> = (1..MAX_VOICES)
            .map(|_| play_level(&mut mixer, 0.0, low))
            .collect();
        assert_eq!(mix_left(&mut mixer, 16, 48_000), [0.5; 16]);
        assert_eq!(mixer.active_voice_count(), MAX_VOICES);

        // A new voice that is not more important is refused...
        let same = play_level(&mut mixer, 0.25, low);
        // ...and a new voice that is more important is not refused.
        // The new voice takes the place of a voice that nobody heard, not the place of the voice that is heard.
        let newcomer = play_level(&mut mixer, 0.25, Playback::default());
        assert_eq!(mix_left(&mut mixer, 16, 48_000), [0.75; 16]);
        assert!(!mixer.has_voice(same));
        assert!(mixer.has_voice(newcomer) && mixer.has_voice(heard));
        assert_eq!(mixer.active_voice_count(), MAX_VOICES);
        let replaced: Vec<&VoiceId> = unheard.iter().filter(|&&id| !mixer.has_voice(id)).collect();
        assert_eq!(replaced.len(), 1);

        // The new voice answers to its id at its place.
        // The voice that it replaced does not answer any more.
        mixer.queue(AudioCommand::SetVoiceGain(*replaced[0], 1.0));
        mixer.queue(AudioCommand::SetVoiceGain(newcomer, 0.375));
        assert_eq!(mix_left(&mut mixer, 480, 48_000)[479], 0.875);

        // When only voices that are heard are left, the least important voice is still removed, and it is cut off.
        for &id in &unheard {
            mixer.queue(AudioCommand::Stop(id));
        }
        mix_left(&mut mixer, 16, 48_000);
        assert_eq!(mixer.active_voice_count(), 2);
        let high = Playback {
            priority: Priority::HIGH,
            ..Playback::default()
        };
        for _ in 2..MAX_VOICES {
            play_level(&mut mixer, 0.0, high);
        }
        mix_left(&mut mixer, 16, 48_000);
        let last = play_level(&mut mixer, 0.0625, high);
        assert_eq!(mix_left(&mut mixer, 16, 48_000), [0.4375; 16]);
        assert!(!mixer.has_voice(heard) && mixer.has_voice(last) && mixer.has_voice(newcomer));
    }

    #[test]
    fn a_limit_or_a_priority_set_again_and_again_behind_a_stopped_mixer_is_kept_once() {
        let mut mixer = TestMixer::new();
        for _ in 0..COMMAND_QUEUE {
            mixer.queue(AudioCommand::Stop(VoiceId::new()));
        }
        let voice = VoiceId::new();
        let (clip, another) = (constant_clip(0.5, 8, 48_000), constant_clip(0.5, 8, 48_000));
        for n in 0..1000usize {
            mixer.control.set_bus_voice_limit(BusId::MASTER, Some(n));
            mixer.queue(AudioCommand::SetVoicePriority(voice, Priority(n as u8)));
            mixer
                .control
                .set_voice_pitch(voice, 1.0 + n as f32 / 1000.0);
            mixer.control.set_clip_voice_limit(&clip, Some(n));
            mixer.control.set_clip_voice_limit(&another, Some(n));
        }
        // Once for each clip, because each clip has its own limit.
        assert_eq!(mixer.control.pending_command_count(), COMMAND_QUEUE + 5);
    }

    #[test]
    fn a_voice_that_has_only_just_started_is_heard_in_place_of_one_no_louder() {
        let mut mixer = TestMixer::new();
        mixer.control.set_bus_voice_limit(BusId::MASTER, Some(1));
        let first = play_with(&mut mixer, ramp_clip(4800), Playback::default());
        mix_left(&mut mixer, 480, 48_000);
        // The new voice has the same gain as the voice that is heard.
        // The new voice is the one that is heard, from its first frame, while the other voice fades out.
        let looping = Playback {
            looping: true,
            ..Playback::default()
        };
        let second = play_with(&mut mixer, constant_clip(0.5, 100, 48_000), looping);
        let out = mix_left(&mut mixer, 480, 48_000);
        assert!(
            (out[0] - (0.5 + 0.1 * 239.0 / 240.0)).abs() < 1e-6,
            "{}",
            out[0]
        );
        assert!(largest_step(out[0], &out) < 0.001);
        assert!(out[239..].iter().all(|&sample| sample == 0.5));
        assert!(mixer.has_voice(first) && mixer.has_voice(second));
        // This does not happen for a new voice that starts quieter than the voice that is heard.
        play_level(&mut mixer, 0.4, Playback::default());
        assert_eq!(mix_left(&mut mixer, 480, 48_000), [0.5; 480]);
    }

    #[test]
    fn a_clip_is_heard_no_more_times_at_once_than_its_limit() {
        let mut mixer = TestMixer::new();
        let shot = constant_clip(1.0, 48_000, 48_000);
        let other = constant_clip(1.0, 48_000, 48_000);
        mixer.control.set_clip_voice_limit(&shot, Some(2));
        mixer.control.set_clip_voice_limit(&other, Some(3));
        let at = |gain: f32, bus: BusId| Playback {
            gain,
            bus,
            looping: true,
            ..Playback::default()
        };
        // Three voices of the first clip, on two buses.
        // Three voices of another clip, whose own limit lets all three be heard.
        let aside = mixer.control.create_bus(BusId::MASTER).unwrap();
        play_with(&mut mixer, shot.clone(), at(0.25, BusId::MASTER));
        play_with(&mut mixer, shot.clone(), at(0.0625, aside));
        play_with(&mut mixer, shot.clone(), at(0.125, aside));
        for _ in 0..3 {
            play_with(&mut mixer, other.clone(), at(0.03125, aside));
        }
        // The two loudest of the first three voices are heard, and the other three voices are heard.
        assert_eq!(mix_left(&mut mixer, 16, 48_000), [0.46875; 16]);
        assert_eq!(mixer.control.audible_voice_count(), 5);
        assert_eq!(mixer.active_voice_count(), 6);

        // A new limit also applies to the voices that already play.
        mixer.control.set_clip_voice_limit(&shot, Some(1));
        assert_eq!(mix_left(&mut mixer, 480, 48_000)[479], 0.34375);
        mixer.control.set_clip_voice_limit(&shot, Some(0));
        assert_eq!(mix_left(&mut mixer, 480, 48_000)[479], 0.09375);
        mixer.control.set_clip_voice_limit(&shot, None);
        assert_eq!(mix_left(&mut mixer, 480, 48_000)[479], 0.53125);
        mix_left(&mut mixer, 16, 48_000);
        assert_eq!(mixer.control.audible_voice_count(), 6);

        // The limit of a bus is still a limit.
        // The clip may have two voices, but the voice on a bus with no room is not heard.
        mixer.control.set_clip_voice_limit(&shot, Some(2));
        mixer.control.set_bus_voice_limit(aside, Some(0));
        assert_eq!(mix_left(&mut mixer, 480, 48_000)[479], 0.25);
    }

    #[test]
    fn a_sound_set_off_again_takes_the_place_of_its_oldest_instance() {
        let mut mixer = TestMixer::new();
        let ramp = ramp_clip(4800);
        mixer.control.set_clip_voice_limit(&ramp, Some(1));
        let first = play_with(&mut mixer, ramp.clone(), Playback::default());
        assert_eq!(mix_left(&mut mixer, 1000, 48_000), ramp.samples[..1000]);

        // The same clip again, at the same level.
        // The new instance is the one that is heard, from its first frame.
        // The old instance fades out, and continues to play.
        let second = play_with(&mut mixer, ramp.clone(), Playback::default());
        let out = mix_left(&mut mixer, 1000, 48_000);
        let fading = ramp.samples[1000] * 239.0 / 240.0;
        assert!((out[0] - fading).abs() < 1e-6, "{}", out[0]);
        assert_eq!(out[240..], ramp.samples[240..1000]);
        assert_eq!(mixer.control.audible_voice_count(), 2, "one on its way out");
        assert!(mixer.has_voice(first) && mixer.has_voice(second));

        // The same clip again, but quieter, as if from further away.
        // This instance does not take the place of the instance that is heard.
        let quiet = Playback {
            gain: 0.5,
            ..Playback::default()
        };
        let third = play_with(&mut mixer, ramp.clone(), quiet);
        assert_eq!(mix_left(&mut mixer, 1000, 48_000), ramp.samples[1000..2000]);
        assert_eq!(mixer.control.audible_voice_count(), 1);
        assert_eq!(mixer.active_voice_count(), 3);

        // Each instance reaches its end in its turn, heard or not.
        // The last instance that is left is heard for the rest of its sound.
        mix_left(&mut mixer, 1800, 48_000);
        assert!(!mixer.has_voice(first) && mixer.has_voice(second));
        mix_left(&mut mixer, 1000, 48_000);
        assert!(!mixer.has_voice(second) && mixer.has_voice(third));
        let out = mix_left(&mut mixer, 500, 48_000);
        for (frame, &sample) in out.iter().enumerate().skip(240) {
            let expected = 0.5 * ramp.samples[3800 + frame];
            assert!((sample - expected).abs() < 1e-6, "frame {frame}");
        }
    }

    fn at_pitch(pitch: f32) -> Playback {
        Playback {
            pitch,
            ..Playback::default()
        }
    }

    #[test]
    fn a_voice_at_another_pitch_goes_through_its_sound_that_much_faster() {
        let ramp = ramp_clip(4800);
        // The voice plays twice as fast.
        // The output is every second frame of the clip, exact to the bit, because the curve that a voice is read along goes through the frames of the voice.
        // The voice is finished in half the time.
        let mut mixer = TestMixer::new();
        let fast = play_with(&mut mixer, ramp.clone(), at_pitch(2.0));
        let out = mix_left(&mut mixer, 2390, 48_000);
        for (frame, &sample) in out.iter().enumerate() {
            assert_eq!(sample, ramp.samples[2 * frame], "frame {frame}");
        }
        assert!(mixer.has_voice(fast));
        mix_left(&mut mixer, 20, 48_000);
        assert!(!mixer.has_voice(fast));

        // The voice plays half as fast.
        // The output between the frames of the clip is on the line through the frames, and the voice lasts twice as long.
        // (This is not true for the first few frames and the last few frames, where the curve meets the silence on each side.)
        let slow = play_with(&mut mixer, ramp.clone(), at_pitch(0.5));
        let out = mix_left(&mut mixer, 9590, 48_000);
        for (frame, &sample) in out.iter().enumerate().skip(2) {
            let expected = frame as f32 / 2.0 / 4800.0;
            assert!((sample - expected).abs() < 1e-6, "frame {frame}");
        }
        assert!(mixer.has_voice(slow));
        mix_left(&mut mixer, 20, 48_000);
        assert!(!mixer.has_voice(slow));

        // A voice that is not heard reaches its end at the same time.
        mixer.control.set_bus_voice_limit(BusId::MASTER, Some(0));
        let unheard = play_with(&mut mixer, ramp, at_pitch(2.0));
        mix_left(&mut mixer, 2390, 48_000);
        assert!(mixer.has_voice(unheard));
        mix_left(&mut mixer, 20, 48_000);
        assert!(!mixer.has_voice(unheard));
    }

    #[test]
    fn a_clip_at_another_rate_has_its_pitch_on_top_of_its_rate() {
        // The clip is at half the sample rate of the device, and plays one octave up.
        // So each output frame is one frame of the clip.
        let ramp: Vec<f32> = (0..2400).map(|n| n as f32 / 2400.0).collect();
        let clip = Arc::new(Clip {
            samples: ramp.clone(),
            sample_rate: 24_000,
            channels: 1,
        });
        let mut mixer = TestMixer::new();
        let voice = play_with(&mut mixer, clip, at_pitch(2.0));
        assert_eq!(mix_left(&mut mixer, 2390, 48_000), ramp[..2390]);
        mix_left(&mut mixer, 20, 48_000);
        assert!(!mixer.has_voice(voice));
    }

    #[test]
    fn a_pitch_out_of_range_or_not_a_number_is_brought_to_one_that_can_be() {
        let ramp = ramp_clip(48_000);
        for (pitch, step) in [
            (f32::NAN, 1),
            (1e9, 8),
            (f32::INFINITY, 8),
            (MAX_PITCH, 8),
            (3.0, 3),
        ] {
            let mut mixer = TestMixer::new();
            play_with(&mut mixer, ramp.clone(), at_pitch(pitch));
            let out = mix_left(&mut mixer, 500, 48_000);
            for (frame, &sample) in out.iter().enumerate() {
                assert_eq!(sample, ramp.samples[step * frame], "a pitch of {pitch}");
            }
        }
        // A pitch that is slower than the slowest pitch, or that is backwards, becomes the slowest pitch.
        for pitch in [0.0, -2.0, f32::NEG_INFINITY, MIN_PITCH] {
            let mut mixer = TestMixer::new();
            play_with(&mut mixer, ramp.clone(), at_pitch(pitch));
            let out = mix_left(&mut mixer, 800, 48_000);
            for (frame, &sample) in out.iter().enumerate().step_by(8) {
                assert_eq!(sample, ramp.samples[frame / 8], "a pitch of {pitch}");
            }
        }
    }

    /// Measures the output of a voice that plays a tone of `frequency` Hz at `pitch`.
    /// The first result is the level of the tone at `frequency * pitch`, in decibels relative to the tone that went in.
    /// The second result is the level of everything else that came out with the tone, in decibels relative to the tone that came out.
    fn tone_at_pitch(frequency: f64, pitch: f32) -> (f64, f64) {
        let samples = (0..40_000)
            .map(|n| (0.5 * (std::f64::consts::TAU * frequency * n as f64 / 48_000.0).sin()) as f32)
            .collect();
        let clip = Arc::new(Clip {
            samples,
            sample_rate: 48_000,
            channels: 1,
        });
        let mut mixer = TestMixer::new();
        play_with(&mut mixer, clip, at_pitch(pitch));
        let out = mix_left(&mut mixer, 4000, 48_000);

        // The tone that fits best, found by least squares, and what is left.
        let turn = std::f64::consts::TAU * frequency * pitch as f64 / 48_000.0;
        let waves: Vec<(f64, f64)> = (100..4000).map(|n| (turn * n as f64).sin_cos()).collect();
        let heard: Vec<f64> = out[100..].iter().map(|&sample| sample as f64).collect();
        let sum = |term: &dyn Fn(usize) -> f64| (0..heard.len()).map(term).sum::<f64>();
        let (ss, cc) = (
            sum(&|n| waves[n].0 * waves[n].0),
            sum(&|n| waves[n].1 * waves[n].1),
        );
        let sc = sum(&|n| waves[n].0 * waves[n].1);
        let (ys, yc) = (
            sum(&|n| heard[n] * waves[n].0),
            sum(&|n| heard[n] * waves[n].1),
        );
        let det = ss * cc - sc * sc;
        let (a, b) = ((ys * cc - yc * sc) / det, (yc * ss - ys * sc) / det);
        let fit = |n: usize| a * waves[n].0 + b * waves[n].1;
        let tone = sum(&|n| fit(n) * fit(n));
        let rest = sum(&|n| (heard[n] - fit(n)).powi(2));
        // The tone went in with an amplitude of one half.
        (
            20.0 * (a.hypot(b) / 0.5).log10(),
            10.0 * (rest / tone).log10(),
        )
    }

    #[test]
    fn a_voice_at_another_pitch_is_clean_where_it_matters_most() {
        // This shows where reading between frames along a curve is good, and where it stops being good.
        // The reading is almost exact up to one kilohertz.
        // The reading is clean up to a few kilohertz.
        // The reading is a little dull and no longer clean at the top.
        for pitch in [0.5, 0.94, 1.06, 1.5] {
            for (frequency, level, rest) in [
                (200.0, 0.01, -120.0),
                (1000.0, 0.01, -85.0),
                (3000.0, 0.01, -58.0),
                (6000.0, 0.06, -40.0),
                (10_000.0, 0.35, -26.0),
            ] {
                let (heard, with_it) = tone_at_pitch(frequency, pitch);
                assert!(
                    heard.abs() < level && with_it < rest,
                    "{frequency} Hz at a pitch of {pitch}: {heard} dB, and {with_it} dB of the rest"
                );
            }
        }
    }

    #[test]
    fn a_change_of_pitch_is_glided_to_over_a_fiftieth_of_a_second() {
        // The clip is a ramp.
        // The speed at which the voice goes through the ramp is the slope of the output.
        let frames = 96_000;
        let mut mixer = TestMixer::new();
        let voice = play_with(&mut mixer, ramp_clip(frames), Playback::default());
        let before = mix_left(&mut mixer, 100, 48_000);
        let speeds = |from: f32, out: &[f32]| -> Vec<f32> {
            std::iter::once(from)
                .chain(out.iter().copied())
                .zip(out)
                .map(|(a, &b)| (b - a) * frames as f32)
                .collect()
        };

        mixer.queue(AudioCommand::SetVoicePitch(voice, 2.0));
        let out = mix_left(&mut mixer, 2000, 48_000);
        let speed = speeds(before[99], &out);
        // The speed goes from 1 to 2 over 960 frames, a little at each frame, and then stays at 2.
        assert!((speed[0] - 1.0).abs() < 0.02, "{}", speed[0]);
        assert!((speed[480] - 1.5).abs() < 0.02, "{}", speed[480]);
        for pair in speed.windows(2) {
            assert!((pair[1] - pair[0]).abs() < 0.02, "a jump in speed");
        }
        assert!(speed[980..].iter().all(|&speed| (speed - 2.0).abs() < 0.02));

        // When a pitch is set again before the voice reaches the previous pitch, the voice glides to the new pitch from the pitch that it has reached.
        mixer.queue(AudioCommand::SetVoicePitch(voice, 4.0));
        let first = mix_left(&mut mixer, 480, 48_000);
        mixer.queue(AudioCommand::SetVoicePitch(voice, 1.0));
        let then = mix_left(&mut mixer, 1500, 48_000);
        let speed = speeds(out[1999], &[first.clone(), then].concat());
        assert!((speed[479] - 3.0).abs() < 0.05, "{}", speed[479]);
        for pair in speed.windows(2) {
            assert!((pair[1] - pair[0]).abs() < 0.02, "a jump in speed");
        }
        // The voice is back at its own pitch, and is still on its ramp.
        // There was no jump of a part of a frame on the way.
        assert!(
            speed[1500..]
                .iter()
                .all(|&speed| (speed - 1.0).abs() < 0.02)
        );
    }

    #[test]
    fn a_loop_at_another_pitch_is_read_across_its_seam() {
        // Forty periods in 4800 frames make a 400 Hz tone.
        // The tone plays at seven tenths of its speed, so it is a 280 Hz tone.
        // The voice goes around the loop many times.
        // The voice comes to the seam at a point between two frames, and continues from the same distance past the seam.
        let mut mixer = TestMixer::new();
        let looping = Playback {
            looping: true,
            ..at_pitch(0.7)
        };
        play_with(&mut mixer, sine_loop(40, 4800, 48_000), looping);
        let out = mix_left(&mut mixer, 20_000, 48_000);
        for (frame, &sample) in out.iter().enumerate() {
            let expected = (std::f64::consts::TAU * 280.0 * frame as f64 / 48_000.0).sin();
            let error = (sample as f64 - expected).abs();
            assert!(error < 1e-4, "frame {frame}: off by {error}");
        }
    }

    /// Starts a stream at `pitch`.
    /// Returns the writer for the frames of the stream, and the voice of the stream.
    fn play_stream_at_pitch(mixer: &mut TestMixer, pitch: f32) -> (StreamWriter, VoiceId) {
        let (writer, reader) = crate::stream::channel(48_000, 1);
        let id = VoiceId::new();
        mixer.queue(AudioCommand::PlayStream {
            id,
            reader,
            position: VoicePosition::Fixed,
            gain: 1.0,
            bus: BusId::MASTER,
            priority: Priority::NORMAL,
            pitch,
            sound: None,
            fade_in: 0.0,
            attenuation: None,
            occlusion: 0.0,
            obstruction: 0.0,
            send: None,
        });
        (writer, id)
    }

    #[test]
    fn a_stream_has_a_pitch_like_any_other_voice() {
        let ramp: Vec<f32> = (0..3000).map(|n| (n + 1) as f32 / 3000.0).collect();
        let mut mixer = TestMixer::new();
        let (writer, voice) = play_stream_at_pitch(&mut mixer, 2.0);
        assert!(writer.write(&ramp));
        writer.end();
        let out = mix_left(&mut mixer, 1490, 48_000);
        for (frame, &sample) in out.iter().enumerate() {
            assert_eq!(sample, ramp[2 * frame], "frame {frame}");
        }
        assert!(mixer.has_voice(voice));
        mix_left(&mut mixer, 20, 48_000);
        assert!(!mixer.has_voice(voice));

        // A voice that is not heard is finished at the same time.
        // But the voice is not finished before its writer allows it.
        mixer.control.set_bus_voice_limit(BusId::MASTER, Some(0));
        let (writer, voice) = play_stream_at_pitch(&mut mixer, 2.0);
        assert!(writer.write(&ramp));
        mix_left(&mut mixer, 1600, 48_000);
        assert!(mixer.has_voice(voice), "its end is not known yet");
        writer.end();
        mix_left(&mut mixer, 16, 48_000);
        mix_left(&mut mixer, 16, 48_000);
        assert!(!mixer.has_voice(voice));
    }

    #[test]
    fn a_stream_at_another_pitch_waits_for_the_frames_it_is_read_between() {
        // The voice plays half as fast, and its writer is at most one step ahead.
        // The output goes up the ramp without a gap or a dip, in whatever way the frames arrive.
        // The curve is never drawn through frames that have not arrived yet.
        let ramp: Vec<f32> = (0..3000).map(|n| (n + 1) as f32 / 3000.0).collect();
        let mut mixer = TestMixer::new();
        let (writer, voice) = play_stream_at_pitch(&mut mixer, 0.5);
        let mut heard = Vec::new();
        for piece in ramp.chunks(37) {
            assert!(writer.write(piece));
            let out = mix_left(&mut mixer, 150, 48_000);
            heard.extend(out.into_iter().filter(|&sample| sample != 0.0));
        }
        writer.end();
        while mixer.has_voice(voice) {
            let out = mix_left(&mut mixer, 150, 48_000);
            heard.extend(out.into_iter().filter(|&sample| sample != 0.0));
        }
        // All of the stream plays, at half speed: two output frames for each input frame.
        assert!(
            (5990..=6000).contains(&heard.len()),
            "{} frames",
            heard.len()
        );
        let mut previous = 0.0;
        for (frame, &sample) in heard.iter().enumerate().take(5990) {
            let step = sample - previous;
            assert!(step > 0.0 && step < 1.001 / 3000.0, "frame {frame}: {step}");
            previous = sample;
        }
    }

    #[test]
    fn a_stream_given_a_pitch_part_way_through_goes_on_without_a_jump() {
        // At first the stream plays as it arrives, frame for frame.
        // The voice keeps nothing of what it has played, except the one frame that the curve will start from if the pitch changes.
        let ramp: Vec<f32> = (0..3000).map(|n| (n + 1) as f32 / 3000.0).collect();
        let mut mixer = TestMixer::new();
        let (writer, voice) = play_stream_at_pitch(&mut mixer, 1.0);
        assert!(writer.write(&ramp));
        writer.end();
        let before = mix_left(&mut mixer, 100, 48_000);
        assert_eq!(before, ramp[..100]);

        mixer.queue(AudioCommand::SetVoicePitch(voice, 0.5));
        let out = mix_left(&mut mixer, 2000, 48_000);
        let mut previous = before[99];
        for (frame, &sample) in out.iter().enumerate() {
            // The output goes up the ramp at every frame, and never faster than before.
            let step = sample - previous;
            assert!(step > 0.0 && step < 1.001 / 3000.0, "frame {frame}: {step}");
            previous = sample;
        }
    }

    #[test]
    fn a_stream_keeps_the_frame_behind_it_for_a_pitch_that_comes_at_once() {
        // At forty frames per second, one fiftieth of a second is less than one frame.
        // So the new pitch is reached at the very next frame, half a frame further.
        // There the curve uses the frame before.
        // A stream that plays as it arrives has no other use for that frame.
        let ramp: Vec<f32> = (0..60).map(|n| (n + 1) as f32 / 60.0).collect();
        let mut mixer = TestMixer::new();
        let (writer, reader) = crate::stream::channel(40, 1);
        let voice = VoiceId::new();
        mixer.queue(AudioCommand::PlayStream {
            id: voice,
            reader,
            position: VoicePosition::Fixed,
            gain: 1.0,
            bus: BusId::MASTER,
            priority: Priority::NORMAL,
            pitch: 1.0,
            sound: None,
            fade_in: 0.0,
            attenuation: None,
            occlusion: 0.0,
            obstruction: 0.0,
            send: None,
        });
        assert!(writer.write(&ramp));
        writer.end();
        assert_eq!(mix_left(&mut mixer, 10, 40), ramp[..10]);

        mixer.queue(AudioCommand::SetVoicePitch(voice, 0.5));
        let out = mix_left(&mut mixer, 20, 40);
        // The output is on the line through the frames.
        // This is the case for a ramp that is read along a curve through its frames.
        for (frame, &sample) in out.iter().enumerate() {
            let expected = (10.0 + frame as f32 / 2.0 + 1.0) / 60.0;
            assert!((sample - expected).abs() < 1e-6, "frame {frame}: {sample}");
        }
    }

    #[test]
    fn an_events_pitch_and_the_parameters_bound_to_it_set_the_pitch_of_its_instances() {
        let mut mixer = TestMixer::new();
        let ramp = ramp_clip(48_000);
        let event = mixer.control.create_event(Event {
            pitch: 2.0,
            ..Event::new([ramp.clone()])
        });
        let revs = mixer.control.create_parameter(0.0);
        let rising = Curve::linear((0.0, 1.0), (1.0, 2.0));
        mixer
            .control
            .bind(revs, Target::EventPitch(event), rising)
            .unwrap();
        // The speed at which `voice` goes up the ramp, when `voice` is the only voice that is heard.
        let speed_of = |mixer: &mut TestMixer, voice: VoiceId| {
            let out = mix_left(mixer, 2000, 48_000);
            mixer.queue(AudioCommand::Stop(voice));
            mix_left(mixer, 480, 48_000);
            (out[1999] - out[1998]) * 48_000.0
        };

        let first = post(&mut mixer, event);
        assert!((speed_of(&mut mixer, first) - 2.0).abs() < 0.01);
        // An instance that starts later starts at the pitch that the parameter makes from the pitch of the event.
        // An instance that already plays is moved to that pitch.
        mixer.control.set_parameter(revs, 1.0);
        let second = post(&mut mixer, event);
        let out = mix_left(&mut mixer, 100, 48_000);
        for (frame, &sample) in out.iter().enumerate() {
            assert_eq!(sample, ramp.samples[4 * frame], "frame {frame}");
        }
        mixer.control.set_parameter(revs, 0.5);
        assert!((speed_of(&mut mixer, second) - 3.0).abs() < 0.01);

        // A pitch that is given to one instance is the share of that instance only.
        let third = post(&mut mixer, event);
        mixer.control.set_voice_pitch(third, 1.0);
        let out = mix_left(&mut mixer, 2000, 48_000);
        assert!(((out[1999] - out[1998]) * 48_000.0 - 1.5).abs() < 0.01);
        // The instance keeps that pitch.
        // When the parameter moves, the parameter moves that pitch.
        mixer.control.set_parameter(revs, 1.0);
        assert!((speed_of(&mut mixer, third) - 2.0).abs() < 0.01);
        // A voice that belongs to no event gets its pitch unchanged.
        let plain = play_with(&mut mixer, ramp, Playback::default());
        mixer.control.set_voice_pitch(plain, 0.5);
        assert!((speed_of(&mut mixer, plain) - 0.5).abs() < 0.01);

        mixer.control.remove_event(event);
        assert_eq!(mixer.control.parameters.binding_count(), 0);
    }

    /// Says that `event` has happened.
    /// The function starts an instance of `event`, as the engine does.
    /// The clip that the event draws is played as it is.
    fn post(mixer: &mut TestMixer, event: EventId) -> VoiceId {
        let voice = VoiceId::new();
        if let Some(shot) = mixer.control.draw_event(event) {
            let clip = Playing::Clip(shot.clip(), None);
            mixer
                .control
                .start_instance(voice, event, shot, clip, VoicePosition::Fixed, None);
        }
        voice
    }

    #[test]
    fn an_event_plays_one_of_its_clips_the_way_it_says() {
        let mut mixer = TestMixer::new();
        let bus = mixer.control.create_bus(BusId::MASTER).unwrap();
        mixer.control.set_bus_gain(bus, 0.5);
        // Two recordings.
        // Each recording is sixteen frames at its own level.
        let recordings = [
            constant_clip(0.5, 16, 48_000),
            constant_clip(0.25, 16, 48_000),
        ];
        let event = mixer.control.create_event(Event {
            bus,
            gain: 0.5,
            ..Event::new(recordings)
        });
        // The event plays one recording, then the other recording.
        // The event never plays the same recording two times in a row.
        let first = mix_after(&mut mixer, event);
        let second = mix_after(&mut mixer, event);
        let third = mix_after(&mut mixer, event);
        let mut levels = [first, second];
        levels.sort_by(f32::total_cmp);
        assert_eq!(
            levels,
            [0.0625, 0.125],
            "each at the event's gain, on its bus"
        );
        assert_eq!(third, first);
        assert_eq!(mixer.active_voice_count(), 0, "each ran its course");
        assert!(mixer.control.instances.is_empty());

        // An event that is removed, or that has nothing to play, gives silence.
        // The voice of such an event does not exist.
        mixer.control.remove_event(event);
        let silent = mixer.control.create_event(Event::default());
        for event in [event, silent] {
            let voice = post(&mut mixer, event);
            assert_eq!(mix_left(&mut mixer, 16, 48_000), [0.0; 16]);
            assert!(!mixer.has_voice(voice));
        }
    }

    /// Posts `event`, and mixes the sixteen frames of what the event plays.
    /// Returns the level of these frames.
    fn mix_after(mixer: &mut TestMixer, event: EventId) -> f32 {
        post(mixer, event);
        let out = mix_left(mixer, 16, 48_000);
        assert!(out.iter().all(|&sample| sample == out[0]));
        out[0]
    }

    #[test]
    fn an_events_limit_is_on_its_instances_whichever_clip_they_play() {
        let mut mixer = TestMixer::new();
        // Four recordings of the same thing.
        // One of the recordings has its own limit, for when that recording is played alone.
        let recordings: Vec<Arc<Clip>> =
            (0..4).map(|_| constant_clip(1.0, 48_000, 48_000)).collect();
        mixer.control.set_clip_voice_limit(&recordings[0], Some(1));
        let event = mixer.control.create_event(Event {
            gain: 0.125,
            limit: Some(3),
            ..Event::new(recordings.clone())
        });
        let instances: Vec<VoiceId> = (0..7).map(|_| post(&mut mixer, event)).collect();
        // Three of the seven voices are heard, and not one voice for each recording.
        assert_eq!(mix_left(&mut mixer, 16, 48_000), [0.375; 16]);
        assert_eq!(mixer.control.audible_voice_count(), 3);
        assert_eq!(mixer.active_voice_count(), 7);

        // Another event with the same recordings is a different sound.
        let other = mixer
            .control
            .create_event(Event::new(recordings).gain(0.0625).limit(1));
        post(&mut mixer, other);
        post(&mut mixer, other);
        assert_eq!(mix_left(&mut mixer, 16, 48_000), [0.4375; 16]);

        // All instances of the event stop together, and only the instances of this event.
        mixer.control.stop_event(event);
        assert_eq!(mix_left(&mut mixer, 480, 48_000)[479], 0.0625);
        assert!(instances.iter().all(|&voice| !mixer.has_voice(voice)));
        assert_eq!(mixer.active_voice_count(), 2);
        assert_eq!(mixer.control.instances.len(), 2);
    }

    /// The output level of a looping constant 1 on `bus`, after the glide to the last change has finished.
    fn settled_level(mixer: &mut TestMixer) -> f32 {
        mix_left(mixer, 2400, 48_000)[2399]
    }

    #[test]
    fn a_parameter_bound_to_a_bus_gain_multiplies_the_gain_the_bus_was_given() {
        let mut mixer = TestMixer::new();
        let bus = mixer.control.create_bus(BusId::MASTER).unwrap();
        play_level(
            &mut mixer,
            1.0,
            Playback {
                bus,
                ..Playback::default()
            },
        );
        let depth = mixer.control.create_parameter(0.0);
        let quieter = Curve::linear((0.0, 1.0), (1.0, 0.5));
        let binding = mixer
            .control
            .bind(depth, Target::BusGain(bus), quieter.clone())
            .unwrap();
        assert_eq!(settled_level(&mut mixer), 1.0);

        // The gain moves smoothly to the new value, like any change of gain.
        // There is no sudden change.
        mixer.control.set_parameter(depth, 1.0);
        let out = mix_left(&mut mixer, 480, 48_000);
        assert!(largest_step(1.0, &out) < 0.003);
        assert_eq!(out[479], 0.5);
        assert_eq!(mixer.control.parameter(depth), Some(1.0));

        // The gain that is set directly still counts.
        // It does not matter which of the two is set first.
        mixer.control.set_bus_gain(bus, 0.5);
        assert_eq!(settled_level(&mut mixer), 0.25);
        mixer.control.set_parameter(depth, 0.5);
        assert_eq!(settled_level(&mut mixer), 0.375);

        // Two parameters that drive the same gain multiply together.
        // The two bindings of one parameter also multiply together.
        // A gain that comes later on the path of the sound is not driven by these parameters.
        let menu = mixer.control.create_parameter(1.0);
        mixer
            .control
            .bind(menu, Target::BusGain(bus), quieter.clone())
            .unwrap();
        mixer
            .control
            .bind(menu, Target::BusGain(BusId::MASTER), quieter)
            .unwrap();
        assert_eq!(settled_level(&mut mixer), 0.09375);

        // When a binding is undone, or when the parameter of the binding is removed, the result is the same as if the binding was never made.
        mixer.control.unbind(binding);
        assert_eq!(settled_level(&mut mixer), 0.125);
        mixer.control.remove_parameter(menu);
        assert_eq!(settled_level(&mut mixer), 0.5);
        assert_eq!(mixer.control.parameter(menu), None);
        mixer.control.set_parameter(menu, 0.0);
        mixer.control.unbind(binding);
        assert_eq!(settled_level(&mut mixer), 0.5);
        assert_eq!(mixer.control.parameters.binding_count(), 0);
    }

    #[test]
    fn a_parameter_bound_to_an_effects_setting_is_that_setting() {
        let mut mixer = TestMixer::new();
        let bus = mixer.control.create_bus(BusId::MASTER).unwrap();
        play_level(
            &mut mixer,
            1.0,
            Playback {
                bus,
                ..Playback::default()
            },
        );
        // A delay that lets the sound pass unchanged, and adds no echo.
        let through = Delay {
            time: 0.001,
            feedback: 0.0,
            dry: 1.0,
            wet: 0.0,
        };
        let delay = mixer
            .control
            .add_effect(bus, through.into(), 48_000)
            .unwrap();
        let fade = mixer.control.create_parameter(0.0);
        let dry = Target::Effect(delay, Setting::DelayDry);
        let binding = mixer
            .control
            .bind(fade, dry, Curve::linear((0.0, 1.0), (1.0, 0.0)))
            .unwrap();
        assert_eq!(settled_level(&mut mixer), 1.0);

        mixer.control.set_parameter(fade, 0.75);
        assert_eq!(settled_level(&mut mixer), 0.25);
        // When the effect is set directly, the effect takes the settings that it is given, except for the setting that the parameter drives.
        // Half of the sound passes as an echo.
        // A quarter of the sound passes unchanged, and not all of the sound.
        let echo = Delay {
            wet: 0.5,
            ..through
        };
        mixer.control.set_effect(delay, echo.into()).unwrap();
        assert_eq!(settled_level(&mut mixer), 0.75);
        mixer.control.set_parameter(fade, 1.0);
        assert_eq!(settled_level(&mut mixer), 0.5);

        // When the binding is undone, the setting returns to the value that the effect was given.
        // All of the sound passes unchanged, and the echo is added to it.
        mixer.control.set_bus_gain(bus, 0.5);
        mixer.control.unbind(binding);
        assert_eq!(settled_level(&mut mixer), 0.75);
    }

    #[test]
    fn a_parameter_bound_to_an_events_gain_drives_every_instance_of_it() {
        let mut mixer = TestMixer::new();
        let event = mixer.control.create_event(Event {
            gain: 0.5,
            looping: true,
            ..Event::new([constant_clip(1.0, 1000, 48_000)])
        });
        let danger = mixer.control.create_parameter(0.0);
        let fade = Curve::linear((0.0, 1.0), (1.0, 0.5));
        mixer
            .control
            .bind(danger, Target::EventGain(event), fade)
            .unwrap();
        let first = post(&mut mixer, event);
        assert_eq!(mix_left(&mut mixer, 16, 48_000), [0.5; 16]);

        // The instance that is playing follows the parameter.
        mixer.control.set_parameter(danger, 1.0);
        let out = mix_left(&mut mixer, 480, 48_000);
        assert!(largest_step(0.5, &out) < 0.002);
        assert_eq!(out[479], 0.25);
        // An instance that starts now starts at the value that the parameter gives, from the first frame of the instance.
        let second = post(&mut mixer, event);
        assert_eq!(mix_left(&mut mixer, 16, 48_000), [0.5; 16]);

        // A gain that is given to one instance is the own part of that instance.
        // The parameter still acts on that instance.
        mixer.control.set_voice_gain(first, 0.25);
        assert_eq!(settled_level(&mut mixer), 0.375);
        mixer.control.set_parameter(danger, 0.0);
        assert_eq!(settled_level(&mut mixer), 0.75);
        // A voice that does not belong to any event receives the gain that it is given, and nothing more.
        let plain = play_level(&mut mixer, 0.125, Playback::default());
        mixer.control.set_voice_gain(plain, 0.0625);
        assert_eq!(settled_level(&mut mixer), 0.8125);

        // After the event is removed, the instances of the event continue to play.
        // Nothing drives these instances any more.
        mixer.control.remove_event(event);
        mixer.control.set_parameter(danger, 1.0);
        assert_eq!(settled_level(&mut mixer), 0.8125);
        assert_eq!(mixer.control.parameters.binding_count(), 0);
        assert!(mixer.has_voice(first) && mixer.has_voice(second));
    }

    #[test]
    fn a_parameter_bound_to_one_events_gain_leaves_the_other_events_alone() {
        let mut mixer = TestMixer::new();
        let looping = |gain: f32| Event {
            gain,
            looping: true,
            ..Event::new([constant_clip(1.0, 1000, 48_000)])
        };
        let driven = mixer.control.create_event(looping(0.5));
        let bystander = mixer.control.create_event(looping(0.25));
        post(&mut mixer, driven);
        post(&mut mixer, bystander);
        let danger = mixer.control.create_parameter(0.0);
        let fade = Curve::linear((0.0, 1.0), (1.0, 0.5));
        mixer
            .control
            .bind(danger, Target::EventGain(driven), fade)
            .unwrap();
        assert_eq!(settled_level(&mut mixer), 0.75);
        mixer.control.set_parameter(danger, 1.0);
        assert_eq!(settled_level(&mut mixer), 0.5);
    }

    /// Posts `event` on `emitter`, in the same way as the engine does.
    fn post_on(mixer: &mut TestMixer, emitter: EmitterId, event: EventId) -> VoiceId {
        let voice = VoiceId::new();
        let Some(position) = mixer.control.emitter_place(emitter) else {
            return voice;
        };
        if let Some(shot) = mixer.control.draw_event(event) {
            let clip = Playing::Clip(shot.clip(), None);
            mixer
                .control
                .start_instance(voice, event, shot, clip, position, Some(emitter));
        }
        voice
    }

    #[test]
    fn each_emitter_has_its_own_value_of_a_parameter() {
        let mut mixer = TestMixer::new();
        let event = mixer.control.create_event(Event {
            gain: 0.25,
            looping: true,
            ..Event::new([constant_clip(1.0, 1000, 48_000)])
        });
        let revs = mixer.control.create_parameter(0.0);
        let fade = Curve::linear((0.0, 1.0), (1.0, 0.5));
        mixer
            .control
            .bind(revs, Target::EventGain(event), fade)
            .unwrap();
        // Two emitters are at the left ear of the listener, so that the listener hears each emitter there at the gain that the emitter is played at.
        // There is also one instance that is on neither of the two emitters.
        let (one, other) = (
            mixer.control.create_emitter(AT_THE_LEFT_EAR),
            mixer.control.create_emitter(AT_THE_LEFT_EAR),
        );
        post_on(&mut mixer, one, event);
        post_on(&mut mixer, other, event);
        post(&mut mixer, event);
        assert_eq!(settled_level(&mut mixer), 0.75);

        // The own value of an emitter concerns only that emitter.
        mixer.control.set_emitter_parameter(one, revs, 1.0);
        assert_eq!(settled_level(&mut mixer), 0.625);
        // The value for everybody is the value of the emitters that have no own value.
        // The emitter that has an own value keeps its own value.
        mixer.control.set_parameter(revs, 1.0);
        assert_eq!(settled_level(&mut mixer), 0.375);
        mixer.control.set_emitter_parameter(other, revs, 0.0);
        assert_eq!(settled_level(&mut mixer), 0.5);
        // An instance that is posted now starts with the value of its emitter, from the first frame of the instance.
        post_on(&mut mixer, other, event);
        assert_eq!(mix_left(&mut mixer, 16, 48_000), [0.75; 16]);
        // A gain that is given to one instance is still the own part of that instance.
        let fifth = post_on(&mut mixer, one, event);
        mixer.control.set_voice_gain(fifth, 0.5);
        assert_eq!(settled_level(&mut mixer), 1.0);
        mixer.control.set_voice_gain(fifth, 0.0);

        // A request that makes no sense changes nothing.
        // This is the case for a value that is not a number, for an emitter that does not exist, and for a parameter that does not exist.
        let before = mixer.control.pending_command_count();
        mixer.control.set_emitter_parameter(one, revs, f32::NAN);
        mixer.control.set_emitter_parameter(one, revs, 1.0);
        let gone = mixer.control.create_parameter(0.0);
        mixer.control.remove_parameter(gone);
        mixer.control.set_emitter_parameter(one, gone, 0.5);
        let nowhere = mixer.control.create_emitter(AT_THE_LEFT_EAR);
        mixer.control.remove_emitter(nowhere);
        mixer.control.set_emitter_parameter(nowhere, revs, 0.0);
        // A value for a parameter that drives none of the sounds of the emitter also changes nothing.
        let unrelated = mixer.control.create_parameter(0.0);
        mixer.control.set_emitter_parameter(one, unrelated, 0.5);
        assert_eq!(mixer.control.pending_command_count(), before);
        assert_eq!(settled_level(&mut mixer), 0.75);

        // When an emitter is removed, the voices of the emitter continue to play.
        // From that moment, these voices use the value for everybody.
        mixer.control.remove_emitter(other);
        assert_eq!(settled_level(&mut mixer), 0.5);
        mixer.control.set_parameter(revs, 0.0);
        assert_eq!(settled_level(&mut mixer), 0.875);
        // When a parameter is removed, no emitter has a value for this parameter any more.
        mixer.control.remove_parameter(revs);
        assert_eq!(settled_level(&mut mixer), 1.0);
        assert!(mixer.control.emitters.own(Some(one)).len() == 1);
    }

    #[test]
    fn an_emitters_own_value_drives_the_pitch_of_its_instances_too() {
        let mut mixer = TestMixer::new();
        let ramp = ramp_clip(48_000);
        let event = mixer.control.create_event(Event::new([ramp.clone()]));
        let revs = mixer.control.create_parameter(0.0);
        let rising = Curve::linear((0.0, 1.0), (1.0, 2.0));
        mixer
            .control
            .bind(revs, Target::EventPitch(event), rising)
            .unwrap();
        let car = mixer.control.create_emitter(AT_THE_LEFT_EAR);
        mixer.control.set_emitter_parameter(car, revs, 1.0);

        // The instance on the emitter plays twice as fast from its first frame.
        // An instance that is on no emitter plays as the sound was recorded.
        let on_it = post_on(&mut mixer, car, event);
        let out = mix_left(&mut mixer, 100, 48_000);
        for (frame, &sample) in out.iter().enumerate() {
            assert_eq!(sample, ramp.samples[2 * frame], "frame {frame}");
        }
        // The own pitch of the voice is the own part of that voice, and it is combined with that speed.
        mixer.control.set_voice_pitch(on_it, 2.0);
        let out = mix_left(&mut mixer, 2000, 48_000);
        assert!(((out[1999] - out[1998]) * 48_000.0 - 4.0).abs() < 0.01);
        mixer.control.stop_emitter(car);
        mix_left(&mut mixer, 480, 48_000);
        assert!(!mixer.has_voice(on_it));

        let off_it = post(&mut mixer, event);
        assert_eq!(mix_left(&mut mixer, 100, 48_000), ramp.samples[..100]);
        assert!(mixer.has_voice(off_it));
    }

    #[test]
    fn the_voices_posted_on_an_emitter_are_where_it_is_and_go_where_it_goes() {
        let mut mixer = TestMixer::new();
        let event = mixer.control.create_event(Event {
            gain: 0.25,
            looping: true,
            ..Event::new([constant_clip(1.0, 1000, 48_000)])
        });
        // An emitter is too far away to be heard, and it has two sounds.
        // A third sound belongs to no emitter, and the listener hears it as it is played.
        let far = Position::new(1e9, 0.0, 0.0);
        let thing = mixer.control.create_emitter(far);
        let first = post_on(&mut mixer, thing, event);
        let second = post_on(&mut mixer, thing, event);
        let apart = post(&mut mixer, event);
        // Another emitter is as far away, and it stays there.
        let elsewhere = mixer.control.create_emitter(far);
        let unmoved = post_on(&mut mixer, elsewhere, event);
        assert_eq!(mixer.control.emitter_position(thing), Some(far));
        assert_eq!(settled_level(&mut mixer), 0.25);
        assert_eq!(mixer.control.audible_voice_count(), 1);

        // The emitter moves one time, and both sounds of the emitter are here.
        mixer.control.set_emitter_position(thing, AT_THE_LEFT_EAR);
        assert_eq!(settled_level(&mut mixer), 0.75);
        assert_eq!(mixer.control.emitter_position(thing), Some(AT_THE_LEFT_EAR));

        // Both sounds of the emitter stop together, and only these sounds stop.
        mixer.control.stop_emitter(thing);
        assert_eq!(settled_level(&mut mixer), 0.25);
        assert!(!mixer.has_voice(first) && !mixer.has_voice(second));
        assert!(mixer.has_voice(apart) && mixer.has_voice(unmoved));

        // An emitter that is removed has no position, and nothing can be posted on it.
        // The voices that the emitter had stay at the place where the emitter left them.
        let third = post_on(&mut mixer, thing, event);
        mixer.control.remove_emitter(thing);
        assert_eq!(mixer.control.emitter_position(thing), None);
        mixer.control.set_emitter_position(thing, far);
        mixer.control.stop_emitter(thing);
        let none = post_on(&mut mixer, thing, event);
        assert_eq!(settled_level(&mut mixer), 0.5);
        assert!(mixer.has_voice(third) && !mixer.has_voice(none));
    }

    #[test]
    fn what_goes_through_the_listener_is_no_louder_where_the_listener_is() {
        let mut mixer = TestMixer::new();
        let event = mixer.control.create_event(Event {
            gain: 0.5,
            looping: true,
            ..Event::new([constant_clip(1.0, 1000, 48_000)])
        });
        // The emitter goes from the right of the listener, through the listener, to the left of the listener, one step at a time.
        // For each step, this gives what comes out on each side after the emitter has arrived.
        let thing = mixer.control.create_emitter(Position::new(0.0, -1.0, 0.0));
        post_on(&mut mixer, thing, event);
        let mut heard_at = |left: f64| {
            mixer
                .control
                .set_emitter_position(thing, Position::new(0.0, left, 0.0));
            let mut out = vec![0.0; 4800];
            mixer.fill_buffer(&mut out, 2, 48_000);
            (out[4798], out[4799])
        };
        let loudness = |(l, r): (f32, f32)| l * l + r * r;
        let near = |heard: f32, expected: f32| (heard - expected).abs() < 1e-3;
        let right = heard_at(-1.0);
        assert!(near(right.0, 0.0) && near(right.1, 0.5), "{right:?}");
        let nearly = heard_at(-1e-3);
        assert!(near(nearly.0, 0.0) && near(nearly.1, 0.5), "{nearly:?}");
        // At the position of the listener, the sound is on both sides.
        // The sound is as loud as it was beside the listener, and it is not one and a half times as loud.
        let there = heard_at(0.0);
        let centred = 0.5 * std::f32::consts::FRAC_1_SQRT_2;
        assert!(
            near(there.0, centred) && near(there.1, centred),
            "{there:?}"
        );
        assert!(near(loudness(there), loudness(nearly)), "{there:?}");
        let past = heard_at(1e-3);
        assert!(near(past.0, 0.5) && near(past.1, 0.0), "{past:?}");
        assert!(near(loudness(past), loudness(there)), "{past:?}");
        // This is the same as for a sound that is straight ahead of the listener, one step away.
        let ahead = {
            let at = Position::new(1e-3, 0.0, 0.0);
            mixer.control.set_emitter_position(thing, at);
            let mut out = vec![0.0; 4800];
            mixer.fill_buffer(&mut out, 2, 48_000);
            (out[4798], out[4799])
        };
        assert!(
            near(ahead.0, there.0) && near(ahead.1, there.1),
            "{ahead:?}"
        );
    }

    #[test]
    fn what_has_a_size_goes_from_one_side_to_the_other_over_its_width() {
        let mut mixer = TestMixer::new();
        // The sound is at its gain within a distance of two from the listener.
        // So the sound is two wide in each direction.
        let event = mixer.control.create_event(Event {
            gain: 0.5,
            looping: true,
            attenuation: Some(Attenuation::inverse(2.0, 60.0)),
            ..Event::new([constant_clip(1.0, 1000, 48_000)])
        });
        let thing = mixer.control.create_emitter(Position::new(0.0, -3.0, 0.0));
        post_on(&mut mixer, thing, event);
        // What comes out on each side when the sound is this far to the right, after the sound has arrived there.
        let mut heard_at = |right: f64| {
            mixer
                .control
                .set_emitter_position(thing, Position::new(0.0, -right, 0.0));
            let mut out = vec![0.0; 4800];
            mixer.fill_buffer(&mut out, 2, 48_000);
            (out[4798], out[4799])
        };
        let near = |heard: f32, expected: f32| (heard - expected).abs() < 1e-3;
        let quarter = std::f32::consts::FRAC_PI_4;
        // When the listener is outside the sound, the sound is on its own side.
        // When the listener is half-way inside, the sound is half-way to that side.
        // When the listener is in the middle, the sound is in the middle.
        // The sound is as loud at all these positions.
        let outside = heard_at(2.0);
        assert!(near(outside.0, 0.0) && near(outside.1, 0.5), "{outside:?}");
        let half = heard_at(1.0);
        let (l, r) = (0.5 * (1.5 * quarter).cos(), 0.5 * (1.5 * quarter).sin());
        assert!(near(half.0, l) && near(half.1, r), "{half:?}");
        let middle = heard_at(0.0);
        assert!(near(middle.0, middle.1) && near(middle.0, 0.5 * quarter.cos()));
        let other = heard_at(-1.0);
        assert!(near(other.0, r) && near(other.1, l), "{other:?}");
        let out = heard_at(-2.0);
        assert!(near(out.0, 0.5) && near(out.1, 0.0), "{out:?}");
        for heard in [outside, half, middle, other, out] {
            assert!(
                near(heard.0 * heard.0 + heard.1 * heard.1, 0.25),
                "{heard:?}"
            );
        }

        // When a sound has a size of its own, this size is the width of the sound, whatever the distance within which the sound is at its gain.
        // Here the size is eight, and the sound is at its gain at one point only.
        let event = mixer.control.create_event(Event {
            looping: true,
            attenuation: Some(Attenuation::linear(1e6).with_size(8.0)),
            ..Event::new([constant_clip(1.0, 1000, 48_000)])
        });
        mixer.control.stop_emitter(thing);
        let wide = mixer.control.create_emitter(Position::new(0.0, -8.0, 0.0));
        post_on(&mut mixer, wide, event);
        let mut heard_at = |right: f64| {
            mixer
                .control
                .set_emitter_position(wide, Position::new(0.0, -right, 0.0));
            let mut out = vec![0.0; 9600];
            mixer.fill_buffer(&mut out, 2, 48_000);
            (out[9598], out[9599])
        };
        let outside = heard_at(8.0);
        assert!(near(outside.0, 0.0) && near(outside.1, 1.0), "{outside:?}");
        let half = heard_at(4.0);
        let (l, r) = ((1.5 * quarter).cos(), (1.5 * quarter).sin());
        assert!(near(half.0, l) && near(half.1, r), "{half:?}");
        let middle = heard_at(0.0);
        assert!(near(middle.0, quarter.cos()) && near(middle.1, quarter.cos()));
        let other = heard_at(-4.0);
        assert!(near(other.0, r) && near(other.1, l), "{other:?}");
    }

    #[test]
    fn an_emitter_kept_up_to_date_behind_a_stopped_mixer_does_not_pile_up() {
        let mut mixer = TestMixer::new();
        let event = mixer.control.create_event(Event {
            looping: true,
            ..Event::new([constant_clip(0.5, 1000, 48_000)])
        });
        let revs = mixer.control.create_parameter(0.0);
        let line = || Curve::linear((0.0, 0.1), (5000.0, 1.0));
        mixer
            .control
            .bind(revs, Target::EventGain(event), line())
            .unwrap();
        mixer
            .control
            .bind(revs, Target::EventPitch(event), line())
            .unwrap();
        let car = mixer.control.create_emitter(Position::ZERO);
        post_on(&mut mixer, car, event);
        post_on(&mut mixer, car, event);
        // This is another car, and nothing is set for this car.
        // So nothing is sent.
        let parked = mixer.control.create_emitter(Position::ZERO);
        post_on(&mut mixer, parked, event);
        mix_left(&mut mixer, 16, 48_000);

        for _ in 0..COMMAND_QUEUE {
            mixer.queue(AudioCommand::Stop(VoiceId::new()));
        }
        for frame in 1..5000 {
            let at = Position::new(frame as f64, 0.0, 0.0);
            mixer.control.set_emitter_position(car, at);
            mixer.control.set_emitter_parameter(car, revs, frame as f32);
        }
        // For each of its two voices: the position of the voice, the gain of the voice, and the pitch of the voice.
        assert_eq!(mixer.control.pending_command_count(), COMMAND_QUEUE + 6);
    }

    #[test]
    fn a_detached_control_keeps_track_of_emitters_and_sends_nothing() {
        let (_, mut control) = Mixer::new();
        control.detach();
        let event = control.create_event(Event::new([constant_clip(0.5, 8, 48_000)]));
        let revs = control.create_parameter(0.0);
        let car = control.create_emitter(Position::new(1.0, 2.0, 3.0));
        control.set_emitter_parameter(car, revs, 0.5);
        control.set_emitter_position(car, Position::ZERO);
        assert_eq!(control.emitter_position(car), Some(Position::ZERO));

        let voice = VoiceId::new();
        let shot = control.draw_event(event).expect("an event with a clip");
        let clip = Playing::Clip(shot.clip(), None);
        let at = VoicePosition::Spatial(Position::ZERO);
        control.start_instance(voice, event, shot, clip, at, Some(car));
        control.stop_emitter(car);
        control.remove_emitter(car);
        assert!(control.instances.is_empty());
        assert_eq!(control.pending_command_count(), 0);
    }

    #[test]
    fn a_binding_is_refused_when_there_is_nothing_for_it_to_drive() {
        let mut mixer = TestMixer::new();
        let bus = mixer.control.create_bus(BusId::MASTER).unwrap();
        let reverb = mixer
            .control
            .add_effect(bus, Reverb::default().into(), 48_000)
            .unwrap();
        let custom = mixer
            .control
            .add_custom_effect(bus, Box::new(Offset(0.0)))
            .unwrap();
        let event = mixer.control.create_event(Event::default());
        let parameter = mixer.control.create_parameter(0.0);
        let line = || Curve::linear((0.0, 0.0), (1.0, 1.0));

        let filter = Filter::low_pass(500.0).into();
        let filter = mixer.control.add_effect(bus, filter, 48_000).unwrap();
        let mut bind = |target| mixer.control.bind(parameter, target, line());
        assert!(bind(Target::Effect(filter, Setting::FilterQ)).is_ok());
        assert!(bind(Target::Effect(reverb, Setting::ReverbWet)).is_ok());
        assert_eq!(
            bind(Target::Effect(reverb, Setting::FilterFrequency)),
            Err(ParameterError::WrongKind)
        );
        assert_eq!(
            bind(Target::Effect(custom, Setting::ReverbWet)),
            Err(ParameterError::WrongKind)
        );
        assert!(bind(Target::EventGain(event)).is_ok());
        assert!(bind(Target::BusGain(bus)).is_ok());

        // When a thing is removed, the bindings to that thing are removed with it.
        // This is true for an effect, for an event, and for a bus.
        // With a bus, the bindings to the effects that are still on the bus are removed too.
        assert_eq!(mixer.control.parameters.binding_count(), 4);
        mixer.control.remove_effect(custom).unwrap();
        assert_eq!(mixer.control.parameters.binding_count(), 4);
        mixer.control.remove_effect(reverb).unwrap();
        assert_eq!(mixer.control.parameters.binding_count(), 3);
        mixer.control.remove_event(event);
        assert_eq!(mixer.control.parameters.binding_count(), 2);
        mixer.control.remove_bus(bus).unwrap();
        assert_eq!(mixer.control.parameters.binding_count(), 0);

        let mut bind = |target| mixer.control.bind(parameter, target, line());
        assert_eq!(
            bind(Target::Effect(reverb, Setting::ReverbWet)),
            Err(ParameterError::UnknownEffect)
        );
        assert_eq!(bind(Target::BusGain(bus)), Err(ParameterError::UnknownBus));
        assert_eq!(
            bind(Target::EventGain(event)),
            Err(ParameterError::UnknownEvent)
        );
        let master = Target::BusGain(BusId::MASTER);
        assert_eq!(
            mixer.control.bind(parameter, master, Curve::new([])),
            Err(ParameterError::EmptyCurve)
        );
        mixer.control.remove_parameter(parameter);
        assert_eq!(
            mixer.control.bind(parameter, master, line()),
            Err(ParameterError::UnknownParameter)
        );
        assert_eq!(mixer.control.parameters.binding_count(), 0);
    }

    #[test]
    fn a_parameter_set_at_every_frame_behind_a_stopped_mixer_does_not_pile_up() {
        let mut mixer = TestMixer::new();
        let bus = mixer.control.create_bus(BusId::MASTER).unwrap();
        let filter = mixer
            .control
            .add_effect(bus, Filter::low_pass(1000.0).into(), 48_000)
            .unwrap();
        let event = mixer.control.create_event(Event {
            looping: true,
            ..Event::new([constant_clip(0.5, 1000, 48_000)])
        });
        let voice = post(&mut mixer, event);
        let speed = mixer.control.create_parameter(0.0);
        let line = || Curve::linear((0.0, 100.0), (5000.0, 5100.0));
        let frequency = Target::Effect(filter, Setting::FilterFrequency);
        mixer.control.bind(speed, frequency, line()).unwrap();
        mixer
            .control
            .bind(speed, Target::BusGain(bus), line())
            .unwrap();
        mixer
            .control
            .bind(speed, Target::EventGain(event), line())
            .unwrap();
        mix_left(&mut mixer, 16, 48_000);

        for _ in 0..COMMAND_QUEUE {
            mixer.queue(AudioCommand::Stop(VoiceId::new()));
        }
        for frame in 1..5000 {
            mixer.control.set_parameter(speed, frame as f32);
        }
        // One command for each thing that the parameter drives: the settings of the filter, the gain of the bus, and the gain of the instance.
        assert_eq!(mixer.control.pending_command_count(), COMMAND_QUEUE + 3);
        assert!(mixer.has_voice(voice));
    }

    #[test]
    fn a_detached_control_keeps_track_of_events_and_parameters_and_sends_nothing() {
        let (_, mut control) = Mixer::new();
        control.detach();
        let bus = control.create_bus(BusId::MASTER).unwrap();
        let event = control.create_event(Event::new([constant_clip(0.5, 8, 48_000)]));
        let parameter = control.create_parameter(2.0);
        let line = Curve::linear((0.0, 0.0), (1.0, 1.0));
        let binding = control.bind(parameter, Target::BusGain(bus), line.clone());
        assert!(binding.is_ok());
        assert!(
            control
                .bind(parameter, Target::EventGain(event), line)
                .is_ok()
        );
        control.set_parameter(parameter, 0.5);
        assert_eq!(control.parameter(parameter), Some(0.5));

        // There is nobody to play the sound to, so the instance is not even tracked.
        let voice = VoiceId::new();
        let shot = control.draw_event(event).expect("an event with a clip");
        let clip = Playing::Clip(shot.clip(), None);
        control.start_instance(voice, event, shot, clip, VoicePosition::Fixed, None);
        control.set_voice_gain(voice, 0.5);
        control.stop_event(event);
        assert!(control.instances.is_empty());
        assert!(!control.has_voice(voice));
        assert_eq!(control.pending_command_count(), 0);
    }

    #[test]
    fn a_detached_control_keeps_track_of_clip_limits_and_sends_nothing() {
        let (_, mut control) = Mixer::new();
        control.detach();
        let clip = constant_clip(0.5, 8, 48_000);
        assert_eq!(control.sound_of(&clip), None);
        control.set_clip_voice_limit(&clip, Some(3));
        let sound = control.sound_of(&clip).expect("a clip with a limit");
        assert_eq!(sound.limit, Some(3));
        control.set_clip_voice_limit(&clip, None);
        assert_eq!(control.sound_of(&clip).map(|sound| sound.limit), Some(None));
        assert_eq!(control.pending_command_count(), 0);
    }

    #[test]
    fn a_voice_that_is_over_is_dropped_by_the_control_not_by_the_mixer() {
        // The clip can be several megabytes in size, and this voice can be the last user of the clip.
        // The audio thread must not free the clip.
        let clip = constant_clip(0.5, 4, 48_000);
        let mut mixer = TestMixer::new();
        mixer.queue(AudioCommand::Play {
            id: VoiceId::new(),
            clip: clip.clone(),
            position: VoicePosition::Fixed,
            looping: false,
            gain: 1.0,
            bus: BusId::MASTER,
            priority: Priority::NORMAL,
            sound: None,
            pitch: 1.0,
            fade_in: 0.0,
            attenuation: None,
            occlusion: 0.0,
            obstruction: 0.0,
            send: None,
        });
        mix_left(&mut mixer, 8, 48_000);
        assert!(mixer.mixer.voices.is_empty(), "played to its end");
        assert_eq!(Arc::strong_count(&clip), 2, "on its way back, whole");
        assert_eq!(mixer.active_voice_count(), 0);
        assert_eq!(Arc::strong_count(&clip), 1);
    }

    #[test]
    fn voices_that_are_over_wait_in_the_mixer_while_the_way_back_is_full() {
        // Nobody is on the other side.
        // The commands go directly into the queue, and they do not pass through the control, which would also collect what comes back.
        // There are ten voices more than the return queue can hold.
        let clip = constant_clip(0.5, 4, 48_000);
        let mut mixer = TestMixer::new();
        let mut left = RETIRED_QUEUE + 10;
        while left > 0 {
            for _ in 0..left.min(MAX_VOICES) {
                let command = AudioCommand::Play {
                    id: VoiceId::new(),
                    clip: clip.clone(),
                    position: VoicePosition::Fixed,
                    looping: false,
                    gain: 1.0,
                    bus: BusId::MASTER,
                    priority: Priority::NORMAL,
                    sound: None,
                    pitch: 1.0,
                    fade_in: 0.0,
                    attenuation: None,
                    occlusion: 0.0,
                    obstruction: 0.0,
                    send: None,
                };
                let queued = Queued {
                    command,
                    cued: None,
                };
                assert!(mixer.control.commands.push(queued).is_ok());
                left -= 1;
            }
            mix_left(&mut mixer, 8, 48_000);
        }

        // All the voices are finished, and no voice was dropped.
        // Ten voices are still in the mixer, where they make no sound.
        assert_eq!(Arc::strong_count(&clip), 1 + RETIRED_QUEUE + 10);
        assert_eq!(mixer.mixer.voices.len(), 10);
        assert!(mix_left(&mut mixer, 8, 48_000).iter().all(|&s| s == 0.0));
        assert_eq!(mixer.mixer.voices.len(), 10);

        // The control collects what came back, and the next buffer sends the rest.
        mixer.active_voice_count();
        assert_eq!(Arc::strong_count(&clip), 1 + 10);
        mix_left(&mut mixer, 8, 48_000);
        assert!(mixer.mixer.voices.is_empty());
        mixer.active_voice_count();
        assert_eq!(Arc::strong_count(&clip), 1);
    }

    #[test]
    fn a_stream_voice_that_is_over_tells_its_writer_at_once() {
        // This is done without waiting for the control to collect the voice.
        // The feeder thread behind the writer must not continue to decode for nobody until the moment when another command is sent.
        let mut mixer = TestMixer::new();
        let (writer, reader) = crate::stream::channel(48_000, 1);
        let id = VoiceId::new();
        mixer.queue(AudioCommand::PlayStream {
            id,
            reader,
            position: VoicePosition::Fixed,
            gain: 1.0,
            bus: BusId::MASTER,
            priority: Priority::NORMAL,
            pitch: 1.0,
            sound: None,
            fade_in: 0.0,
            attenuation: None,
            occlusion: 0.0,
            obstruction: 0.0,
            send: None,
        });
        assert!(writer.write(&[0.5; 8]));
        mix_left(&mut mixer, 4, 48_000);
        assert!(writer.write(&[0.5; 8]));

        mixer.queue(AudioCommand::Stop(id));
        mix_left(&mut mixer, 4, 48_000);
        assert!(!writer.write(&[0.5; 8]));
    }

    #[test]
    fn filling_buffers_never_calls_the_allocator() {
        // Everything that a session does to the mixer is sent in advance.
        // This includes a stream that plays to its end, a clip that is read between its frames, more voices than the mixer can hold, a stop, and settings.
        // Half of these voices are one-shots that end, and each one-shot is the last user of its clip.
        // All of this is measured, and the measurement takes no more memory than the rest.
        let mut mixer = TestMixer::new();
        mixer.control.set_profiling(true);
        let (writer, reader) = crate::stream::channel(48_000, 2);
        assert!(writer.write(&[0.001; 1200]));
        writer.end();
        mixer.queue(AudioCommand::PlayStream {
            id: VoiceId::new(),
            reader,
            position: VoicePosition::Fixed,
            gain: 1.0,
            bus: BusId::MASTER,
            priority: Priority::NORMAL,
            pitch: 1.0,
            sound: None,
            fade_in: 0.0,
            attenuation: None,
            occlusion: 0.0,
            obstruction: 0.0,
            send: None,
        });
        let mut ids = Vec::new();
        for n in 0..MAX_VOICES + 8 {
            let id = VoiceId::new();
            mixer.queue(AudioCommand::Play {
                id,
                clip: constant_clip(0.001, 300 + n, if n == 0 { 44_100 } else { 48_000 }),
                position: if n % 3 == 0 {
                    VoicePosition::Spatial(Position::new(n as f64, 5.0, 0.0))
                } else {
                    VoicePosition::Fixed
                },
                looping: n % 2 == 0,
                gain: 1.0,
                bus: BusId::MASTER,
                priority: Priority::NORMAL,
                sound: None,
                pitch: 1.0,
                fade_in: if n % 5 == 0 { 0.02 } else { 0.0 },
                // Among the voices that have a position, every second voice is dulled by its distance.
                attenuation: (n % 6 == 0)
                    .then_some(Attenuation::linear(500.0).with_far_cutoff(900.0)),
                occlusion: if n % 4 == 0 { 0.7 } else { 0.0 },
                obstruction: 0.0,
                send: None,
            });
            ids.push(id);
        }
        // Buses are created, connected, played into, turned down and removed.
        let effects = mixer.control.create_bus(BusId::MASTER).unwrap();
        let reverb = mixer.control.create_bus(BusId::MASTER).unwrap();
        let doomed = mixer.control.create_bus(effects).unwrap();
        mixer.control.set_bus_send(effects, reverb, 0.5).unwrap();
        // Some voices send to another bus in addition to their own bus.
        // One of these voices sends to a bus that will soon be removed.
        // One of these voices changes its send afterwards.
        for n in [1, 7, 13] {
            let to = Some(VoiceSend::new(reverb, 0.3));
            mixer.queue(AudioCommand::SetVoiceSend(ids[n], to));
        }
        let to = Some(VoiceSend::new(doomed, 0.3));
        mixer.queue(AudioCommand::SetVoiceSend(ids[15], to));
        mixer.queue(AudioCommand::SetVoiceSend(ids[17], to));
        let to = Some(VoiceSend::new(effects, 0.3));
        mixer.queue(AudioCommand::SetVoiceSend(ids[17], to));
        for bus in [effects, doomed] {
            mixer.queue(AudioCommand::Play {
                id: VoiceId::new(),
                clip: constant_clip(0.001, 5000, 48_000),
                position: VoicePosition::Fixed,
                looping: true,
                gain: 1.0,
                bus,
                priority: Priority::NORMAL,
                sound: None,
                pitch: 1.0,
                fade_in: 0.0,
                attenuation: None,
                occlusion: 0.0,
                obstruction: 0.0,
                send: None,
            });
        }
        // Effects of every kind are set, switched off and removed.
        // Some effects are removed one by one, and some effects are removed together with the bus that they are on.
        let kinds: [Effect; 5] = [
            Filter::low_pass(900.0).into(),
            Delay::default().into(),
            Reverb::default().into(),
            Compressor::default().into(),
            Limiter::default().into(),
        ];
        let mut units = Vec::new();
        for bus in [effects, reverb, doomed] {
            for kind in kinds {
                units.push(mixer.control.add_effect(bus, kind, 48_000).unwrap());
            }
            let custom = Box::new(Offset(0.001));
            units.push(mixer.control.add_custom_effect(bus, custom).unwrap());
        }
        let moved = Filter::high_pass(200.0).into();
        mixer.control.set_effect(units[0], moved).unwrap();
        mixer.control.set_effect_enabled(units[1], false).unwrap();
        mixer.control.remove_effect(units[2]).unwrap();
        mixer.control.remove_effect(units[5]).unwrap();
        mixer.control.set_bus_gain(effects, 0.5);
        mixer.control.set_bus_output(reverb, effects).unwrap_err();
        mixer.control.remove_bus_send(effects, reverb).unwrap();
        mixer.control.remove_bus(doomed).unwrap();
        mixer.queue(AudioCommand::Stop(ids[2]));
        mixer.queue(AudioCommand::SetVoiceVelocity(
            ids[3],
            Velocity::new(30.0, 0.0, 0.0),
        ));
        mixer.queue(AudioCommand::SetVoiceVelocity(
            ids[9],
            Velocity::new(0.0, -80.0, 5.0),
        ));
        mixer.queue(AudioCommand::SetSpeedOfSound(200.0));
        mixer.queue(AudioCommand::SetAttenuation(Attenuation::inverse(
            2.0, 500.0,
        )));
        mixer.queue(AudioCommand::SetVoiceOcclusion(ids[5], 1.0));
        mixer.queue(AudioCommand::SetVoiceOcclusion(ids[8], 0.0));
        mixer.queue(AudioCommand::SetVoiceObstruction(ids[1], 1.0));
        mixer.queue(AudioCommand::SetVoiceObstruction(ids[4], 0.6));
        mixer.queue(AudioCommand::SetVoiceSend(ids[7], None));
        mixer.queue(AudioCommand::SetObstruction(Muffling {
            gain: 0.4,
            cutoff: 700.0,
        }));
        mixer.queue(AudioCommand::SetOcclusion(Muffling {
            gain: 0.5,
            cutoff: 300.0,
        }));
        mixer.queue(AudioCommand::FadeOut(ids[14], 0.01));
        mixer.queue(AudioCommand::FadeOut(ids[16], 0.0));
        mixer.queue(AudioCommand::SetVoiceGain(ids[4], 0.5));
        mixer.queue(AudioCommand::SetVoicePosition(ids[6], Position::ZERO));
        mixer.queue(AudioCommand::SetListener(Listener::default()));
        // There are many more voices than can be heard at the same time, so the mixer must choose among them.
        // There are priorities and limits, and the mixer chooses by them.
        mixer.queue(AudioCommand::SetVoicePriority(ids[8], Priority::HIGH));
        mixer.queue(AudioCommand::SetVoicePriority(ids[9], Priority::LOWEST));
        // Voices whose pitch changes.
        // One of them is the voice that is already read between its frames, because it is at another sample rate.
        for (n, pitch) in [(0, 1.5), (10, 0.7), (11, 2.0), (12, 1.0)] {
            mixer.queue(AudioCommand::SetVoicePitch(ids[n], pitch));
        }
        mixer.control.set_bus_voice_limit(BusId::MASTER, Some(40));
        mixer.control.set_bus_voice_limit(effects, Some(1));
        // One clip is also played many times, and this clip has a limit of its own.
        // The voices that play this clip are important enough to take places in a full list.
        let shared = constant_clip(0.001, 5000, 48_000);
        mixer.control.set_clip_voice_limit(&shared, Some(2));
        let urgent = Playback {
            looping: true,
            priority: Priority::HIGH,
            ..Playback::default()
        };
        for _ in 0..6 {
            play_with(&mut mixer, shared.clone(), urgent);
        }
        mixer.control.set_clip_voice_limit(&shared, Some(1));
        let before = mixer.active_voice_count();

        let mut out = vec![0.0f32; 256 * 2];
        let calls = crate::alloc_count::allocator_calls(|| {
            for _ in 0..8 {
                mixer.mixer.fill_buffer(&mut out, 2, 48_000);
            }
        });
        assert_eq!(calls, 0);

        // All of this really happened.
        // The stream, the one-shots and the voices that were refused are finished.
        // The loops continue to play.
        assert!(out.iter().any(|&s| s != 0.0));
        assert!(mixer.mixer.voices.len() < MAX_VOICES);
        let after = mixer.active_voice_count();
        assert!(
            after <= before - MAX_VOICES / 2,
            "{before} voices, then {after}"
        );
    }

    #[test]
    fn filling_buffers_is_never_the_first_use_of_the_memory_it_works_in() {
        let Some(_) = memory::page_faults() else {
            // On this system, there is no place to read the count from.
            return;
        };
        // A full list of voices, a bus, and the effects that use the most memory.
        // This is more than one megabyte in total, which is about three hundred pages.
        // Four seconds of sound go through, so that every delay line is written from its start to its end.
        //
        // This test finds memory that never went through `crate::memory`.
        // The test finds this memory only when the allocator gives memory that nobody has used before, and the allocator does not have to do that.
        // The test of that module is the test that does not depend on this behaviour of the allocator.
        let mut mixer = TestMixer::new();
        let bus = mixer.control.create_bus(BusId::MASTER).unwrap();
        for effect in [
            Effect::from(Delay::default()),
            Reverb::default().into(),
            Limiter::default().into(),
        ] {
            mixer.control.add_effect(bus, effect, 48_000).unwrap();
        }
        // All the voices except one are finished immediately.
        // The goal is to fill to the end the list that holds the voices.
        // The clip of these voices has a limit, so that the voices are also counted.
        let clip = constant_clip(0.001, 16, 48_000);
        mixer.control.set_clip_voice_limit(&clip, Some(3));
        let sound = mixer.control.sound_of(&clip);
        for n in 0..MAX_VOICES {
            mixer.queue(AudioCommand::Play {
                id: VoiceId::new(),
                clip: clip.clone(),
                position: VoicePosition::Fixed,
                looping: n == 0,
                gain: 1.0,
                bus,
                priority: Priority::NORMAL,
                sound,
                pitch: 1.0,
                fade_in: 0.0,
                attenuation: None,
                occlusion: 0.0,
                obstruction: 0.0,
                send: None,
            });
        }
        let mut out = vec![0.0f32; 4096 * 2];
        // The count is read one time before, so that the reading of the count has already touched what the reading needs.
        memory::page_faults();
        let before = memory::page_faults().unwrap();
        for _ in 0..48 {
            mixer.mixer.fill_buffer(&mut out, 2, 48_000);
        }
        let after = memory::page_faults().unwrap();
        // There are a few page faults for the own stack of this thread, because the test has not gone this deep in the stack before.
        // This is far less than one page fault for each page.
        assert!(after - before <= 16, "{} page faults", after - before);
        assert!(out.iter().all(|&sample| sample != 0.0));
    }

    /// Starts a looping sound with the constant level `value`, which plays into `bus`.
    fn play_constant(mixer: &mut TestMixer, value: f32, bus: BusId) -> VoiceId {
        let id = VoiceId::new();
        mixer.queue(AudioCommand::Play {
            id,
            clip: constant_clip(value, 1000, 48_000),
            position: VoicePosition::Fixed,
            looping: true,
            gain: 1.0,
            bus,
            priority: Priority::NORMAL,
            sound: None,
            pitch: 1.0,
            fade_in: 0.0,
            attenuation: None,
            occlusion: 0.0,
            obstruction: 0.0,
            send: None,
        });
        id
    }

    #[test]
    fn a_voice_is_scaled_by_its_bus_and_by_every_bus_down_to_the_master() {
        let mut mixer = TestMixer::new();
        let effects = mixer.control.create_bus(BusId::MASTER).unwrap();
        let impacts = mixer.control.create_bus(effects).unwrap();
        mixer.control.set_bus_gain(BusId::MASTER, 0.5);
        mixer.control.set_bus_gain(effects, 0.5);
        mixer.control.set_bus_gain(impacts, 0.5);

        play_constant(&mut mixer, 1.0, impacts);
        assert_eq!(mix_left(&mut mixer, 16, 48_000), [0.125; 16]);
        play_constant(&mut mixer, 1.0, effects);
        assert_eq!(mix_left(&mut mixer, 16, 48_000), [0.375; 16]);
        play_constant(&mut mixer, 1.0, BusId::MASTER);
        assert_eq!(mix_left(&mut mixer, 16, 48_000), [0.875; 16]);
    }

    #[test]
    fn a_bus_turned_down_takes_what_plays_into_it_with_it_and_nothing_else() {
        let mut mixer = TestMixer::new();
        let music = mixer.control.create_bus(BusId::MASTER).unwrap();
        let effects = mixer.control.create_bus(BusId::MASTER).unwrap();
        play_constant(&mut mixer, 0.5, music);
        play_constant(&mut mixer, 0.25, effects);
        assert_eq!(mix_left(&mut mixer, 16, 48_000), [0.75; 16]);

        // The gain changes over five milliseconds, like the own gain of a voice.
        // Five milliseconds are 240 frames at 48 kHz.
        // A sudden change would be a step of 0.5 at once.
        mixer.control.set_bus_gain(music, 0.0);
        let out = mix_left(&mut mixer, 480, 48_000);
        assert!(largest_step(0.75, &out) < 0.003);
        assert!(out[239..].iter().all(|&s| s == 0.25));

        mixer.control.set_bus_gain(music, 1.0);
        let out = mix_left(&mut mixer, 480, 48_000);
        assert!(largest_step(0.25, &out) < 0.003);
        assert!(out[239..].iter().all(|&s| s == 0.75));
    }

    #[test]
    fn a_send_adds_a_bus_to_another_after_its_own_gain() {
        let mut mixer = TestMixer::new();
        let dry = mixer.control.create_bus(BusId::MASTER).unwrap();
        let wet = mixer.control.create_bus(BusId::MASTER).unwrap();
        mixer.control.set_bus_gain(dry, 0.5);
        mixer.control.set_bus_gain(wet, 0.5);
        mixer.control.set_bus_send(dry, wet, 0.5).unwrap();
        play_constant(&mut mixer, 1.0, dry);
        // 0.5 goes through `dry`.
        // Half of that is sent to `wet`, and it is halved again.
        assert_eq!(mix_left(&mut mixer, 16, 48_000), [0.625; 16]);

        mixer.control.remove_bus_send(dry, wet).unwrap();
        assert_eq!(mix_left(&mut mixer, 16, 48_000), [0.5; 16]);
        // A send that the graph cannot have is refused, and it changes nothing.
        assert_eq!(
            mixer.control.set_bus_send(BusId::MASTER, dry, 1.0),
            Err(BusError::WouldLoop)
        );
        assert_eq!(mix_left(&mut mixer, 16, 48_000), [0.5; 16]);
    }

    #[test]
    fn removing_a_bus_hands_its_voices_and_its_buses_to_its_output() {
        let mut mixer = TestMixer::new();
        let outer = mixer.control.create_bus(BusId::MASTER).unwrap();
        let middle = mixer.control.create_bus(outer).unwrap();
        let inner = mixer.control.create_bus(middle).unwrap();
        mixer.control.set_bus_gain(outer, 0.5);
        mixer.control.set_bus_gain(middle, 0.5);
        play_constant(&mut mixer, 0.25, middle);
        play_constant(&mut mixer, 0.25, inner);
        assert_eq!(mix_left(&mut mixer, 16, 48_000), [0.125; 16]);

        // Both voices now go through `outer` only.
        assert_eq!(mixer.control.remove_bus(middle), Ok(()));
        assert_eq!(mix_left(&mut mixer, 16, 48_000), [0.25; 16]);
        assert_eq!(mixer.active_voice_count(), 2, "nothing was stopped");

        // The id is not valid any more, even when another bus has taken its slot.
        // Nothing that is set with the old id reaches the bus that is now in the slot.
        let newcomer = mixer.control.create_bus(BusId::MASTER).unwrap();
        play_constant(&mut mixer, 0.25, newcomer);
        mixer.control.set_bus_gain(middle, 0.0);
        assert_eq!(mixer.control.remove_bus(middle), Err(BusError::UnknownBus));
        assert_eq!(mix_left(&mut mixer, 480, 48_000), [0.5; 480]);
        mixer.control.set_bus_gain(newcomer, 0.5);
        assert_eq!(mix_left(&mut mixer, 480, 48_000)[479], 0.375);
    }

    #[test]
    fn a_voice_for_a_bus_that_is_gone_plays_into_the_master() {
        let mut mixer = TestMixer::new();
        let gone = mixer.control.create_bus(BusId::MASTER).unwrap();
        mixer.control.remove_bus(gone).unwrap();
        // The slot now holds another bus, and this bus is silent.
        let other = mixer.control.create_bus(BusId::MASTER).unwrap();
        mixer.control.set_bus_gain(other, 0.0);
        play_constant(&mut mixer, 0.5, gone);
        assert_eq!(mix_left(&mut mixer, 16, 48_000), [0.5; 16]);
    }

    #[test]
    fn a_buffer_longer_than_a_block_is_mixed_in_several_goes_without_a_seam() {
        // A little more than three blocks of a clip in which every frame holds its own position.
        // The clip plays through a bus, and a stream plays at the same time.
        let frames = 3 * BLOCK_FRAMES + 100;
        let ramp: Vec<f32> = (0..frames).map(|n| n as f32 / frames as f32).collect();
        let mut mixer = TestMixer::new();
        let bus = mixer.control.create_bus(BusId::MASTER).unwrap();
        mixer.queue(AudioCommand::Play {
            id: VoiceId::new(),
            clip: Arc::new(Clip {
                samples: ramp.clone(),
                sample_rate: 48_000,
                channels: 1,
            }),
            position: VoicePosition::Fixed,
            looping: false,
            gain: 1.0,
            bus,
            priority: Priority::NORMAL,
            sound: None,
            pitch: 1.0,
            fade_in: 0.0,
            attenuation: None,
            occlusion: 0.0,
            obstruction: 0.0,
            send: None,
        });
        assert_eq!(mix_left(&mut mixer, frames, 48_000), ramp);
        assert_eq!(mixer.active_voice_count(), 0);

        let writer = play_stream(&mut mixer, 48_000, 1);
        assert!(writer.write(&ramp));
        writer.end();
        assert_eq!(mix_left(&mut mixer, frames + 50, 48_000)[..frames], ramp);
        assert_eq!(mixer.active_voice_count(), 0);

        // A change of gain moves smoothly one time only, in the first block.
        // The new gain then stays the same across the other blocks.
        play_constant(&mut mixer, 1.0, bus);
        mix_left(&mut mixer, 16, 48_000);
        mixer.control.set_bus_gain(bus, 0.5);
        let out = mix_left(&mut mixer, frames, 48_000);
        assert!(largest_step(1.0, &out) < 0.003);
        assert!(out[239..].iter().all(|&s| s == 0.5));
    }

    #[test]
    fn a_setting_held_back_is_not_mistaken_for_one_of_the_bus_now_in_its_slot() {
        // The mixer has stopped, and the queue to the mixer is full.
        // The commands that follow are held back.
        // Among the commands that are held back, a setting replaces an earlier setting of the same thing.
        // The gain of a bus must not replace the gain of the bus that had the same slot before.
        let mut mixer = TestMixer::new();
        for _ in 0..COMMAND_QUEUE {
            mixer.queue(AudioCommand::Stop(VoiceId::new()));
        }
        let first = mixer.control.create_bus(BusId::MASTER).unwrap();
        mixer.control.set_bus_gain(first, 0.0);
        mixer.control.remove_bus(first).unwrap();
        let second = mixer.control.create_bus(BusId::MASTER).unwrap();
        mixer.control.set_bus_gain(second, 0.25);
        mixer.control.set_bus_gain(second, 0.5);
        play_constant(&mut mixer, 1.0, second);
        // Two commands that add a bus, one command that removes a bus, the gain of the first bus, the last gain of the second bus, and the voice.
        assert_eq!(mixer.control.pending_command_count(), COMMAND_QUEUE + 6);

        mix_left(&mut mixer, 16, 48_000);
        mixer.queue(AudioCommand::SetListener(Listener::default()));
        assert_eq!(mix_left(&mut mixer, 16, 48_000), [0.5; 16]);
    }

    #[test]
    fn a_detached_control_arranges_buses_and_sends_nothing() {
        let (_, mut control) = Mixer::new();
        control.detach();
        let music = control.create_bus(BusId::MASTER).unwrap();
        let reverb = control.create_bus(BusId::MASTER).unwrap();
        assert_eq!(control.set_bus_send(music, reverb, 0.5), Ok(()));
        assert_eq!(
            control.set_bus_output(reverb, music),
            Err(BusError::WouldLoop)
        );
        assert_eq!(control.set_bus_output(music, reverb), Ok(()));
        control.set_bus_gain(music, 0.5);
        assert_eq!(control.remove_bus(reverb), Ok(()));
        let id = VoiceId::new();
        control.queue(AudioCommand::Play {
            id,
            clip: constant_clip(1.0, 4, 48_000),
            position: VoicePosition::Fixed,
            looping: false,
            gain: 1.0,
            bus: music,
            priority: Priority::NORMAL,
            sound: None,
            pitch: 1.0,
            fade_in: 0.0,
            attenuation: None,
            occlusion: 0.0,
            obstruction: 0.0,
            send: None,
        });
        assert_eq!(control.pending_command_count(), 0);
        assert!(!control.has_voice(id));
    }

    #[test]
    fn a_bus_runs_its_effects_in_order_on_its_sum_before_its_gain() {
        let mut mixer = TestMixer::new();
        let bus = mixer.control.create_bus(BusId::MASTER).unwrap();
        let add = |mixer: &mut TestMixer, bus, processor: Box<dyn Processor>| {
            mixer.control.add_custom_effect(bus, processor).unwrap()
        };
        add(&mut mixer, bus, Box::new(Offset(0.25)));
        add(&mut mixer, bus, Box::new(Times(0.5)));
        mixer.control.set_bus_gain(bus, 0.5);
        play_constant(&mut mixer, 0.25, bus);
        play_constant(&mut mixer, 0.5, bus);
        play_constant(&mut mixer, 0.125, BusId::MASTER);
        // The two voices are added together, a quarter is added, and the result is halved.
        // The gain halves the result again.
        // Nothing processes the voice that is on the master.
        assert_eq!(mix_left(&mut mixer, 16, 48_000), [0.375; 16]);

        // A send comes after the gain, so the send carries the processed sound.
        let aside = mixer.control.create_bus(BusId::MASTER).unwrap();
        mixer.control.set_bus_send(bus, aside, 1.0).unwrap();
        assert_eq!(mix_left(&mut mixer, 16, 48_000), [0.625; 16]);

        // The own effects of the master process everything.
        add(&mut mixer, BusId::MASTER, Box::new(Times(0.5)));
        mixer.control.set_bus_gain(BusId::MASTER, 0.5);
        assert_eq!(mix_left(&mut mixer, 480, 48_000)[479], 0.15625);
    }

    #[test]
    fn an_effect_that_goes_wrong_silences_its_own_bus_for_the_block_and_no_other() {
        let mut mixer = TestMixer::new();
        let bus = mixer.control.create_bus(BusId::MASTER).unwrap();
        let watch = Watch::default();
        mixer
            .control
            .add_custom_effect(bus, Box::new(watch.clone()))
            .unwrap();
        play_constant(&mut mixer, 0.5, bus);
        play_constant(&mut mixer, 0.25, BusId::MASTER);
        assert_eq!(mix_left(&mut mixer, 16, 48_000), [0.75; 16]);

        watch.poisoned.store(1, Ordering::Relaxed);
        assert_eq!(mix_left(&mut mixer, 16, 48_000), [0.25; 16]);
        assert_eq!(watch.resets.load(Ordering::Relaxed), 1);
        assert_eq!(mix_left(&mut mixer, 16, 48_000), [0.75; 16]);
    }

    /// A processor that does nothing.
    /// The processor holds a value whose owners can be counted.
    struct Held(#[allow(dead_code)] Arc<()>);

    impl Processor for Held {
        fn process(&mut self, _: &mut [f32]) {}
    }

    #[test]
    fn an_effect_that_was_removed_is_dropped_by_the_control_not_by_the_mixer() {
        // An effect can hold megabytes of delay lines.
        // An effect can also be code of the caller, and the `Drop` of this code can do anything at all.
        let mut mixer = TestMixer::new();
        let bus = mixer.control.create_bus(BusId::MASTER).unwrap();
        let (alone, with_its_bus) = (Arc::new(()), Arc::new(()));
        let first = mixer
            .control
            .add_custom_effect(bus, Box::new(Held(alone.clone())))
            .unwrap();
        let second = mixer
            .control
            .add_custom_effect(bus, Box::new(Held(with_its_bus.clone())))
            .unwrap();
        mix_left(&mut mixer, 8, 48_000);

        assert_eq!(mixer.control.remove_effect(first), Ok(()));
        assert_eq!(
            mixer.control.remove_effect(first),
            Err(EffectError::UnknownEffect)
        );
        mix_left(&mut mixer, 8, 48_000);
        assert_eq!(Arc::strong_count(&alone), 2, "on its way back, whole");
        mixer.active_voice_count();
        assert_eq!(Arc::strong_count(&alone), 1);

        // An effect is removed together with its bus, and the id of the effect is removed with it.
        assert_eq!(mixer.control.remove_bus(bus), Ok(()));
        assert_eq!(
            mixer.control.set_effect_enabled(second, false),
            Err(EffectError::UnknownEffect)
        );
        mix_left(&mut mixer, 8, 48_000);
        assert_eq!(Arc::strong_count(&with_its_bus), 2);
        mixer.active_voice_count();
        assert_eq!(Arc::strong_count(&with_its_bus), 1);
    }

    #[test]
    fn an_effect_waits_to_be_removed_while_the_way_back_is_full() {
        let mut mixer = TestMixer::new();
        let held = Arc::new(());
        let effect = mixer
            .control
            .add_custom_effect(BusId::MASTER, Box::new(Held(held.clone())))
            .unwrap();
        let times = mixer
            .control
            .add_custom_effect(BusId::MASTER, Box::new(Times(0.5)))
            .unwrap();
        play_constant(&mut mixer, 0.5, BusId::MASTER);
        assert_eq!(mix_left(&mut mixer, 8, 48_000), [0.25; 8]);

        // The return queue is full of voices that are finished, and nobody collects them.
        // The commands go directly into the queue.
        let clip = constant_clip(0.0, 1, 48_000);
        let mut left = RETIRED_QUEUE;
        while left > 0 {
            for _ in 0..left.min(MAX_VOICES - 1) {
                let command = AudioCommand::Play {
                    id: VoiceId::new(),
                    clip: clip.clone(),
                    position: VoicePosition::Fixed,
                    looping: false,
                    gain: 1.0,
                    bus: BusId::MASTER,
                    priority: Priority::NORMAL,
                    sound: None,
                    pitch: 1.0,
                    fade_in: 0.0,
                    attenuation: None,
                    occlusion: 0.0,
                    obstruction: 0.0,
                    send: None,
                };
                let queued = Queued {
                    command,
                    cued: None,
                };
                assert!(mixer.control.commands.push(queued).is_ok());
                left -= 1;
            }
            mix_left(&mut mixer, 8, 48_000);
        }
        for id in [effect, times] {
            let bus = mixer.control.effects.remove(id).unwrap();
            let command = AudioCommand::RemoveEffect { bus, id };
            let queued = Queued {
                command,
                cued: None,
            };
            assert!(mixer.control.commands.push(queued).is_ok());
        }

        // There is no place to send the two effects, so both effects stay and continue to run.
        assert_eq!(mix_left(&mut mixer, 8, 48_000), [0.25; 8]);
        assert_eq!(Arc::strong_count(&held), 2);
        // The control collects what came back, and the next buffer removes both effects.
        mixer.active_voice_count();
        assert_eq!(mix_left(&mut mixer, 8, 48_000), [0.5; 8]);
        mixer.active_voice_count();
        assert_eq!(Arc::strong_count(&held), 1);
    }

    #[test]
    fn a_bus_has_only_so_many_effects() {
        let mut mixer = TestMixer::new();
        let bus = mixer.control.create_bus(BusId::MASTER).unwrap();
        let mut ids = Vec::new();
        for _ in 0..MAX_BUS_EFFECTS {
            ids.push(
                mixer
                    .control
                    .add_custom_effect(bus, Box::new(Offset(0.0625)))
                    .unwrap(),
            );
        }
        let reverb = Reverb::default().into();
        assert_eq!(
            mixer.control.add_effect(bus, reverb, 48_000),
            Err(EffectError::TooManyEffects)
        );
        // Each bus has its own count.
        assert!(
            mixer
                .control
                .add_effect(BusId::MASTER, reverb, 48_000)
                .is_ok()
        );
        play_constant(&mut mixer, 0.25, bus);
        assert_eq!(mix_left(&mut mixer, 16, 48_000), [0.75; 16]);

        // One effect is removed and one effect is added, and the new effect goes at the end of the chain.
        mixer.control.remove_effect(ids[0]).unwrap();
        mixer
            .control
            .add_custom_effect(bus, Box::new(Times(0.5)))
            .unwrap();
        assert_eq!(mix_left(&mut mixer, 16, 48_000), [0.34375; 16]);

        let gone = mixer.control.create_bus(BusId::MASTER).unwrap();
        mixer.control.remove_bus(gone).unwrap();
        assert_eq!(
            mixer.control.add_effect(gone, reverb, 48_000),
            Err(EffectError::UnknownBus)
        );
    }

    #[test]
    fn behind_a_mixer_that_stopped_an_effects_settings_pile_up_no_further_than_one() {
        let mut mixer = TestMixer::new();
        let filter = Filter::low_pass(1000.0);
        let id = mixer
            .control
            .add_effect(BusId::MASTER, filter.into(), 48_000)
            .unwrap();
        for _ in 0..COMMAND_QUEUE {
            mixer.queue(AudioCommand::Stop(VoiceId::new()));
        }
        // This is what a game does every frame, during all the time that the device is absent.
        for n in 0..5000 {
            let moving = Filter::low_pass(1000.0 + n as f32);
            mixer.control.set_effect(id, moving.into()).unwrap();
            mixer.control.set_effect_enabled(id, n % 2 == 0).unwrap();
        }
        // One command for the effect itself, and one command for each setting.
        assert_eq!(mixer.control.pending_command_count(), COMMAND_QUEUE + 3);

        // For each setting, the last one is the one that counts.
        // The result is a low-pass filter that is far above the level that it is given to hold, but the filter is switched off.
        // So there are not even the few frames that the filter would need to rise to that level.
        play_constant(&mut mixer, 0.5, BusId::MASTER);
        mix_left(&mut mixer, 16, 48_000);
        mixer.queue(AudioCommand::SetListener(Listener::default()));
        mix_left(&mut mixer, 480, 48_000);
        assert_eq!(mix_left(&mut mixer, 16, 48_000), [0.5; 16]);
    }

    #[test]
    fn a_detached_control_keeps_track_of_effects_and_sends_nothing() {
        let (_, mut control) = Mixer::new();
        control.detach();
        let bus = control.create_bus(BusId::MASTER).unwrap();
        let held = Arc::new(());
        let custom = control
            .add_custom_effect(bus, Box::new(Held(held.clone())))
            .unwrap();
        assert_eq!(Arc::strong_count(&held), 1, "nobody to run it");
        let delay = control
            .add_effect(bus, Delay::default().into(), 48_000)
            .unwrap();
        assert_eq!(control.set_effect(delay, Delay::default().into()), Ok(()));
        assert_eq!(
            control.set_effect(delay, Reverb::default().into()),
            Err(EffectError::WrongKind)
        );
        assert_eq!(
            control.set_effect(custom, Reverb::default().into()),
            Err(EffectError::WrongKind)
        );
        assert_eq!(control.set_effect_enabled(custom, false), Ok(()));
        assert_eq!(control.remove_effect(custom), Ok(()));
        assert_eq!(control.remove_bus(bus), Ok(()));
        assert_eq!(
            control.remove_effect(delay),
            Err(EffectError::UnknownEffect)
        );
        assert_eq!(control.pending_command_count(), 0);
    }

    #[test]
    fn commands_from_another_thread_while_buffers_are_filled() {
        // This is the real arrangement.
        // One thread only fills buffers.
        // Another thread starts, stops and moves voices as fast as it can.
        // At the end, every voice must be back with the control, and complete.
        use std::sync::atomic::AtomicBool;
        use std::time::{Duration, Instant};

        let (mut mixer, mut control) = Mixer::new();
        let clip = constant_clip(0.001, 64, 48_000);
        let done = Arc::new(AtomicBool::new(false));
        let audio = std::thread::spawn({
            let done = done.clone();
            move || {
                let mut out = vec![0.0f32; 64 * 2];
                while !done.load(Ordering::Relaxed) {
                    mixer.fill_buffer(&mut out, 2, 48_000);
                    assert!(out.iter().all(|s| s.is_finite() && s.abs() <= 1.0));
                }
            }
        });

        let play = |control: &mut MixerControl, looping| {
            let id = VoiceId::new();
            control.queue(AudioCommand::Play {
                id,
                clip: clip.clone(),
                position: VoicePosition::Fixed,
                looping,
                gain: 1.0,
                bus: BusId::MASTER,
                priority: Priority::NORMAL,
                sound: None,
                pitch: 1.0,
                fade_in: 0.0,
                attenuation: None,
                occlusion: 0.0,
                obstruction: 0.0,
                send: None,
            });
            id
        };
        let mut loops = Vec::new();
        let mut units = VecDeque::new();
        let held = Arc::new(());
        for n in 0..20_000 {
            play(&mut control, false);
            if n % 3 == 0 {
                loops.push(play(&mut control, true));
            }
            let stopped = if n % 7 == 0 { loops.pop() } else { None };
            if let Some(id) = stopped {
                control.queue(AudioCommand::Stop(id));
            }
            control.queue(AudioCommand::SetListener(Listener::default()));

            // During all this time, effects are added to the master and removed from the master.
            if n % 50 == 0 {
                let effect: Effect = match n % 150 {
                    0 => Filter::low_pass(500.0).into(),
                    50 => Reverb::default().into(),
                    _ => Limiter::default().into(),
                };
                units.push_back(control.add_effect(BusId::MASTER, effect, 48_000).unwrap());
                let custom = Box::new(Held(held.clone()));
                units.push_back(control.add_custom_effect(BusId::MASTER, custom).unwrap());
            }
            if n % 11 == 0 {
                if let Some(&id) = units.front() {
                    let moved = Filter::high_pass(100.0 + n as f32).into();
                    let _ = control.set_effect(id, moved);
                    control.set_effect_enabled(id, n % 22 == 0).unwrap();
                }
            }
            if units.len() == MAX_BUS_EFFECTS {
                control.remove_effect(units.pop_front().unwrap()).unwrap();
                control.remove_effect(units.pop_front().unwrap()).unwrap();
            }
        }
        for id in units {
            control.remove_effect(id).unwrap();
        }
        for id in loops {
            control.queue(AudioCommand::Stop(id));
        }

        // Everything that was started was stopped, or ends by itself.
        // Some commands can still be held back behind a full queue.
        // Sending one more command sends the held commands too.
        let deadline = Instant::now() + Duration::from_secs(20);
        while Arc::strong_count(&clip) > 1 || Arc::strong_count(&held) > 1 {
            assert!(
                Instant::now() < deadline,
                "voices or effects never came back"
            );
            control.queue(AudioCommand::SetListener(Listener::default()));
            std::thread::yield_now();
        }
        assert_eq!(control.active_voice_count(), 0);
        done.store(true, Ordering::Relaxed);
        audio.join().unwrap();
    }

    #[test]
    fn the_last_queued_gain_is_the_one_applied() {
        let mut mixer = TestMixer::new();
        let id = VoiceId::new();
        mixer.queue(AudioCommand::Play {
            id,
            clip: constant_clip(1.0, 1000, 44_100),
            position: VoicePosition::Fixed,
            looping: true,
            gain: 1.0,
            bus: BusId::MASTER,
            priority: Priority::NORMAL,
            sound: None,
            pitch: 1.0,
            fade_in: 0.0,
            attenuation: None,
            occlusion: 0.0,
            obstruction: 0.0,
            send: None,
        });
        mixer.queue(AudioCommand::SetVoiceGain(id, 0.75));
        mixer.queue(AudioCommand::SetVoiceGain(id, 0.25));
        let mut out = vec![0.0; 4];
        mixer.fill_buffer(&mut out, 2, 44_100);
        assert!((out[0] - 0.25).abs() < 1e-6);
    }

    #[test]
    fn a_voice_counts_as_present_from_the_moment_it_is_queued_until_it_ends() {
        let mut mixer = TestMixer::new();
        let id = VoiceId::new();
        assert!(!mixer.has_voice(id));
        mixer.queue(AudioCommand::Play {
            id,
            clip: constant_clip(0.5, 4, 44_100),
            position: VoicePosition::Fixed,
            looping: false,
            gain: 1.0,
            bus: BusId::MASTER,
            priority: Priority::NORMAL,
            sound: None,
            pitch: 1.0,
            fade_in: 0.0,
            attenuation: None,
            occlusion: 0.0,
            obstruction: 0.0,
            send: None,
        });
        assert!(mixer.has_voice(id), "queued, not yet started");

        let mut out = vec![0.0; 2 * 2];
        mixer.fill_buffer(&mut out, 2, 44_100);
        assert!(mixer.has_voice(id), "half-way through");
        mixer.fill_buffer(&mut out, 2, 44_100);
        assert!(!mixer.has_voice(id), "played to its end");
    }

    #[test]
    fn stop_command_removes_the_voice() {
        let mut mixer = TestMixer::new();
        let clip = constant_clip(0.5, 1000, 44_100);
        let id = VoiceId::new();
        mixer.queue(AudioCommand::Play {
            id,
            clip,
            position: VoicePosition::Fixed,
            looping: true,
            gain: 1.0,
            bus: BusId::MASTER,
            priority: Priority::NORMAL,
            sound: None,
            pitch: 1.0,
            fade_in: 0.0,
            attenuation: None,
            occlusion: 0.0,
            obstruction: 0.0,
            send: None,
        });
        let mut out = vec![0.0; 8];
        mixer.fill_buffer(&mut out, 2, 44_100);
        assert_eq!(mixer.active_voice_count(), 1);

        mixer.queue(AudioCommand::Stop(id));
        mixer.fill_buffer(&mut out, 2, 44_100);
        assert_eq!(mixer.active_voice_count(), 0);
    }

    #[test]
    fn gain_scales_the_output_linearly() {
        let mut mixer = TestMixer::new();
        let clip = constant_clip(1.0, 1000, 44_100);
        let id = VoiceId::new();
        mixer.queue(AudioCommand::Play {
            id,
            clip,
            position: VoicePosition::Fixed,
            looping: true,
            gain: 0.25,
            bus: BusId::MASTER,
            priority: Priority::NORMAL,
            sound: None,
            pitch: 1.0,
            fade_in: 0.0,
            attenuation: None,
            occlusion: 0.0,
            obstruction: 0.0,
            send: None,
        });
        let mut out = vec![0.0; 4];
        mixer.fill_buffer(&mut out, 2, 44_100);
        assert!((out[0] - 0.25).abs() < 1e-4);
    }

    #[test]
    fn a_spatial_voice_far_from_the_listener_is_quieter_than_one_close_by() {
        fn peak_amplitude_at(distance: f64) -> f32 {
            let mut mixer = TestMixer::new();
            mixer.queue(AudioCommand::SetListener(Listener {
                position: Position::ZERO,
                forward: Direction::X,
                up: Direction::Z,
                ..Listener::default()
            }));
            let clip = constant_clip(1.0, 1000, 44_100);
            let id = VoiceId::new();
            mixer.queue(AudioCommand::Play {
                id,
                clip,
                position: VoicePosition::Spatial(Position::new(0.0, distance, 0.0)),
                looping: true,
                gain: 1.0,
                bus: BusId::MASTER,
                priority: Priority::NORMAL,
                sound: None,
                pitch: 1.0,
                fade_in: 0.0,
                attenuation: None,
                occlusion: 0.0,
                obstruction: 0.0,
                send: None,
            });
            let mut out = vec![0.0; 4];
            mixer.fill_buffer(&mut out, 2, 44_100);
            out.iter().cloned().fold(0.0f32, |a, b| a.max(b.abs()))
        }

        let near = peak_amplitude_at(10.0);
        let far = peak_amplitude_at((crate::DEFAULT_MAX_DISTANCE * 0.9) as f64);
        assert!(
            far < near,
            "expected farther source to be quieter: near={near} far={far}"
        );
    }

    #[test]
    fn a_clip_with_no_sample_rate_is_dropped_instead_of_playing_for_ever() {
        // At 0 Hz, the playhead never advances.
        // In the past, a one-shot held the level of its first frame on the output until the engine was dropped.
        for looping in [false, true] {
            let mut mixer = TestMixer::new();
            let id = VoiceId::new();
            mixer.queue(AudioCommand::Play {
                id,
                clip: constant_clip(0.5, 4, 0),
                position: VoicePosition::Fixed,
                looping,
                gain: 1.0,
                bus: BusId::MASTER,
                priority: Priority::NORMAL,
                sound: None,
                pitch: 1.0,
                fade_in: 0.0,
                attenuation: None,
                occlusion: 0.0,
                obstruction: 0.0,
                send: None,
            });
            assert!(mix_left(&mut mixer, 64, 48_000).iter().all(|&s| s == 0.0));
            assert_eq!(mixer.active_voice_count(), 0, "looping: {looping}");
            assert!(!mixer.has_voice(id));
        }
    }

    #[test]
    fn a_gain_that_is_not_a_number_mutes_its_voice_and_no_other() {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let (mut mixer, id) = mixer_holding_a_constant(0.5);
            mixer.queue(AudioCommand::Play {
                id: VoiceId::new(),
                clip: constant_clip(0.25, 1000, 48_000),
                position: VoicePosition::Fixed,
                looping: true,
                gain: 1.0,
                bus: BusId::MASTER,
                priority: Priority::NORMAL,
                sound: None,
                pitch: 1.0,
                fade_in: 0.0,
                attenuation: None,
                occlusion: 0.0,
                obstruction: 0.0,
                send: None,
            });
            assert!(mix_left(&mut mixer, 16, 48_000).iter().all(|&s| s == 0.75));

            // The voice moves smoothly to silence, as it does for a gain of 0.
            // In the past, the other voice was lost with it, because the whole mix was NaN, and then silence.
            mixer.queue(AudioCommand::SetVoiceGain(id, bad));
            let out = mix_left(&mut mixer, 480, 48_000);
            assert!(largest_step(0.75, &out) < 0.004, "gain {bad}");
            assert!(out[239..].iter().all(|&s| s == 0.25), "gain {bad}");

            // The voice is not lost because of this.
            // When the voice is given a real gain again, the voice moves smoothly back from that silence.
            mixer.queue(AudioCommand::SetVoiceGain(id, 0.5));
            let out = mix_left(&mut mixer, 480, 48_000);
            assert!(largest_step(0.25, &out) < 0.004, "gain {bad}");
            assert!(out[239..].iter().all(|&s| s == 0.75), "gain {bad}");
        }
    }

    #[test]
    fn a_voice_started_with_a_gain_that_is_not_a_number_is_silent() {
        let mut mixer = TestMixer::new();
        for (value, gain) in [(1.0, f32::NAN), (0.25, 1.0)] {
            mixer.queue(AudioCommand::Play {
                id: VoiceId::new(),
                clip: constant_clip(value, 1000, 48_000),
                position: VoicePosition::Fixed,
                looping: true,
                gain,
                bus: BusId::MASTER,
                priority: Priority::NORMAL,
                sound: None,
                pitch: 1.0,
                fade_in: 0.0,
                attenuation: None,
                occlusion: 0.0,
                obstruction: 0.0,
                send: None,
            });
        }
        assert!(mix_left(&mut mixer, 480, 48_000).iter().all(|&s| s == 0.25));
        assert_eq!(mixer.active_voice_count(), 2);
    }

    /// Eight mono frames of 0.25, and three of these frames are not numbers.
    fn frames_with_three_that_are_not_numbers() -> Vec<f32> {
        let mut samples = vec![0.25f32; 8];
        samples[2] = f32::NAN;
        samples[4] = f32::INFINITY;
        samples[5] = f32::NEG_INFINITY;
        samples
    }

    #[test]
    fn samples_that_are_not_numbers_silence_their_own_voice_only() {
        // This is what a clip that is built by hand can hold.
        // The voice is silent on those frames.
        // Another voice that plays over those frames is not changed, on every channel of the device, whatever the layout of the device.
        for channels in [1, 2, 6] {
            let mut mixer = TestMixer::new();
            for clip in [
                Arc::new(Clip {
                    samples: frames_with_three_that_are_not_numbers(),
                    sample_rate: 48_000,
                    channels: 1,
                }),
                constant_clip(0.25, 8, 48_000),
            ] {
                mixer.queue(AudioCommand::Play {
                    id: VoiceId::new(),
                    clip,
                    position: VoicePosition::Fixed,
                    looping: false,
                    gain: 1.0,
                    bus: BusId::MASTER,
                    priority: Priority::NORMAL,
                    sound: None,
                    pitch: 1.0,
                    fade_in: 0.0,
                    attenuation: None,
                    occlusion: 0.0,
                    obstruction: 0.0,
                    send: None,
                });
            }
            let mut out = vec![0.0; 8 * channels];
            mixer.fill_buffer(&mut out, channels as u16, 48_000);
            for (frame, &expected) in out
                .chunks(channels)
                .zip(&[0.5, 0.5, 0.25, 0.5, 0.25, 0.25, 0.5, 0.5])
            {
                assert!(
                    frame.iter().all(|&s| s == expected),
                    "{channels} channels: {frame:?}, expected {expected}"
                );
            }
        }
    }

    #[test]
    fn a_stream_with_samples_that_are_not_numbers_silences_only_itself() {
        // The same happens with a stream, whose source can be the code of anyone.
        let mut mixer = TestMixer::new();
        let writer = play_stream(&mut mixer, 48_000, 1);
        writer.write(&frames_with_three_that_are_not_numbers());
        mixer.queue(AudioCommand::Play {
            id: VoiceId::new(),
            clip: constant_clip(0.25, 8, 48_000),
            position: VoicePosition::Fixed,
            looping: false,
            gain: 1.0,
            bus: BusId::MASTER,
            priority: Priority::NORMAL,
            sound: None,
            pitch: 1.0,
            fade_in: 0.0,
            attenuation: None,
            occlusion: 0.0,
            obstruction: 0.0,
            send: None,
        });
        assert_eq!(
            mix_left(&mut mixer, 8, 48_000),
            [0.5, 0.5, 0.25, 0.5, 0.25, 0.25, 0.5, 0.5]
        );
    }

    #[test]
    fn a_resampled_voice_with_a_sample_that_is_not_a_number_silences_only_itself() {
        // When a clip is read between its frames, one NaN spreads over every output frame whose kernel reaches the NaN.
        // This is about thirty output frames.
        // This still concerns this voice only.
        let mut samples = vec![0.0f32; 441];
        samples[200] = f32::NAN;
        let mut mixer = TestMixer::new();
        for clip in [
            Arc::new(Clip {
                samples,
                sample_rate: 44_100,
                channels: 1,
            }),
            constant_clip(0.25, 480, 48_000),
        ] {
            mixer.queue(AudioCommand::Play {
                id: VoiceId::new(),
                clip,
                position: VoicePosition::Fixed,
                looping: false,
                gain: 1.0,
                bus: BusId::MASTER,
                priority: Priority::NORMAL,
                sound: None,
                pitch: 1.0,
                fade_in: 0.0,
                attenuation: None,
                occlusion: 0.0,
                obstruction: 0.0,
                send: None,
            });
        }
        assert!(mix_left(&mut mixer, 480, 48_000).iter().all(|&s| s == 0.25));
    }

    #[test]
    fn samples_as_large_as_a_float_holds_do_not_make_nan_of_the_mix() {
        // On a mono device, the two sides of a voice are averaged.
        // When the two sides were summed first, +MAX and +MAX gave +infinity.
        // With a second voice at -infinity, the mix was infinity minus infinity, which is NaN.
        // The third voice was lost with it.
        let mut mixer = TestMixer::new();
        for value in [f32::MAX, -f32::MAX, 0.25] {
            mixer.queue(AudioCommand::Play {
                id: VoiceId::new(),
                clip: constant_clip(value, 8, 48_000),
                position: VoicePosition::Fixed,
                looping: false,
                gain: 1.0,
                bus: BusId::MASTER,
                priority: Priority::NORMAL,
                sound: None,
                pitch: 1.0,
                fade_in: 0.0,
                attenuation: None,
                occlusion: 0.0,
                obstruction: 0.0,
                send: None,
            });
        }
        let mut out = vec![0.0; 8];
        mixer.fill_buffer(&mut out, 1, 48_000);
        assert_eq!(out, [0.25; 8]);

        // Two voices that do overflow together are as loud as the output can be, and not more.
        for _ in 0..2 {
            mixer.queue(AudioCommand::Play {
                id: VoiceId::new(),
                clip: constant_clip(f32::MAX, 8, 48_000),
                position: VoicePosition::Fixed,
                looping: false,
                gain: 1.0,
                bus: BusId::MASTER,
                priority: Priority::NORMAL,
                sound: None,
                pitch: 1.0,
                fade_in: 0.0,
                attenuation: None,
                occlusion: 0.0,
                obstruction: 0.0,
                send: None,
            });
        }
        mixer.fill_buffer(&mut out, 1, 48_000);
        assert_eq!(out, [1.0; 8]);
    }

    #[test]
    fn a_listener_with_no_right_axis_still_gets_real_samples() {
        // When a listener looks exactly along its own up vector, the listener has no left and no right.
        // In the past, the panning came out as NaN, and the NaN went all the way to the device, because the final clamp keeps a NaN.
        let mut mixer = TestMixer::new();
        mixer.queue(AudioCommand::SetListener(Listener {
            position: Position::ZERO,
            forward: Direction::Z,
            up: Direction::Z,
            ..Listener::default()
        }));
        mixer.queue(AudioCommand::Play {
            id: VoiceId::new(),
            clip: constant_clip(0.5, 1000, 48_000),
            position: VoicePosition::Spatial(Position::new(10.0, 0.0, 0.0)),
            looping: true,
            gain: 1.0,
            bus: BusId::MASTER,
            priority: Priority::NORMAL,
            sound: None,
            pitch: 1.0,
            fade_in: 0.0,
            attenuation: None,
            occlusion: 0.0,
            obstruction: 0.0,
            send: None,
        });
        let mut out = vec![0.0; 32 * 2];
        mixer.fill_buffer(&mut out, 2, 48_000);
        for frame in out.chunks(2) {
            assert!(frame[0] > 0.3 && frame[0] < 0.5, "left = {}", frame[0]);
            assert_eq!(frame[0], frame[1], "centered");
        }
    }
    /// The value that a fade multiplies a gain by, when the fade is at `along` on its way from silence (0) to the gain itself (1).
    fn fade_at(along: f64) -> f32 {
        (along.clamp(0.0, 1.0) * std::f64::consts::FRAC_PI_2).sin() as f32
    }

    /// `frames` frames of the left channel, mixed in buffers of `buffer` frames.
    fn mix_by(mixer: &mut TestMixer, buffer: usize, frames: usize) -> Vec<f32> {
        let mut heard = Vec::new();
        while heard.len() < frames {
            let next = buffer.min(frames - heard.len());
            heard.extend(mix_left(mixer, next, 48_000));
        }
        heard
    }

    fn fading_in(seconds: f32) -> Playback {
        Playback {
            fade_in: seconds,
            ..Playback::default()
        }
    }

    #[test]
    fn a_fade_goes_evenly_from_one_end_to_the_other_and_is_then_none() {
        // A fade in over half a second.
        // The fade is half-way after a quarter of a second.
        let mut fade = Fade::in_over(0.5);
        assert!(fade.fading() && fade.gain() == 0.0);
        assert!(!fade.over(), "at silence, but on its way up from it");
        assert_eq!(fade.advance(12_000, 48_000), Some(12_000));
        assert!((fade.level - 0.5).abs() < 1e-9 && !fade.over());
        assert!((fade.gain() - fade_at(0.5)).abs() < 1e-6);
        assert_eq!(fade.after(6000, 48_000).level, 0.75);
        // The fade reaches its end after the same time again, and some frames are left over.
        // From that moment, it is not a fade at all.
        assert_eq!(fade.advance(20_000, 48_000), Some(12_000));
        assert_eq!(fade, Fade::NONE);
        assert_eq!(fade.gain(), 1.0);
        assert_eq!(fade.advance(100, 48_000), None);

        // A fade out over a quarter of a second, from the level where the fade is now.
        assert!(fade.out_over(0.25));
        assert_eq!(fade.advance(6000, 48_000), Some(6000));
        assert!((fade.level - 0.5).abs() < 1e-9 && !fade.over());
        assert!(fade.out_over(0.25));
        assert_eq!(fade.advance(6000, 48_000), Some(6000));
        assert!((fade.level - 0.25).abs() < 1e-9 && !fade.over());
        assert_eq!(fade.advance(6001, 48_000), Some(6000));
        assert!(fade.over() && !fade.fading() && fade.gain() == 0.0);
        assert_eq!(fade.advance(100, 48_000), None);
        // When there is nothing left to bring down, or when there is no time to do it, there is no fade out.
        assert!(!fade.out_over(0.25));
        for seconds in [0.0, -1.0, f32::NAN, f32::INFINITY] {
            assert!(!Fade::NONE.clone().out_over(seconds), "{seconds}");
            assert_eq!(Fade::in_over(seconds), Fade::NONE, "{seconds}");
        }
        // Even when very little is left, the fade takes one frame.
        let mut fade = Fade::in_over(1.0);
        fade.advance(47_999, 48_000);
        fade.advance(1, 48_000);
        assert_eq!(fade.advance(64, 48_000).unwrap_or(1), 1);
        assert_eq!(fade, Fade::NONE);
    }

    #[test]
    fn a_gain_set_as_a_fade_in_ends_is_glided_to_all_the_same() {
        let mut mixer = TestMixer::new();
        let id = play_level(&mut mixer, 0.8, fading_in(0.125));
        // This is one frame less than the 6000 frames that the fade takes.
        // The fade ends on the first frame of the next buffer, and the gain changes in that buffer.
        let before = mix_by(&mut mixer, 512, 5999);
        mixer.queue(AudioCommand::SetVoiceGain(id, 0.2));
        let out = mix_left(&mut mixer, 512, 48_000);
        assert!(largest_step(before[5998], &out) < 0.004);
        assert!(out[250..].iter().all(|&s| s == 0.2));
    }

    #[test]
    fn a_voice_fades_in_over_the_time_it_is_given_whatever_the_buffers() {
        // An eighth of a second is 6000 frames.
        // Some buffers are much shorter than that, and some buffers are longer than that.
        // The same is true when the buffers are compared with one block of the mixer.
        for buffer in [64, 512, 4096, 8192] {
            let mut mixer = TestMixer::new();
            play_level(&mut mixer, 0.8, fading_in(0.125));
            let heard = mix_by(&mut mixer, buffer, 8192);
            // The sound starts from silence, without a sudden change.
            assert!(heard[0] > 0.0 && heard[0] < 0.001, "{buffer}: {}", heard[0]);
            assert!(largest_step(0.0, &heard) < 0.001, "{buffer}");
            // The sound follows the curve of a fade.
            for (frame, &sample) in heard.iter().enumerate() {
                let expected = 0.8 * fade_at((frame + 1) as f64 / 6000.0);
                assert!(
                    (sample - expected).abs() < 1e-3,
                    "{buffer}: {sample} at {frame}"
                );
            }
            // The sound is at its gain when the fade reaches its end, within the few milliseconds that any change of gain is given.
            assert!(heard[5990] < 0.8, "{buffer}");
            assert!(heard[6240..].iter().all(|&s| s == 0.8), "{buffer}");
        }
    }

    #[test]
    fn a_voice_fades_out_over_the_time_it_is_given_and_is_then_over() {
        for buffer in [64, 512, 4096, 8192] {
            let (mut mixer, id) = mixer_holding_a_constant(0.8);
            mixer.queue(AudioCommand::FadeOut(id, 0.125));
            let mut heard = Vec::new();
            while heard.len() < 8192 {
                // Until its last frame, the voice is a voice like any other.
                assert_eq!(mixer.has_voice(id), heard.len() < 6000, "{buffer}");
                heard.extend(mix_left(&mut mixer, buffer, 48_000));
            }
            assert!(largest_step(0.8, &heard) < 0.001, "{buffer}");
            for (frame, &sample) in heard.iter().enumerate() {
                let expected = 0.8 * fade_at(1.0 - (frame + 1) as f64 / 6000.0);
                assert!(
                    (sample - expected).abs() < 1e-3,
                    "{buffer}: {sample} at {frame}"
                );
            }
            assert!(heard[5990] > 0.0, "{buffer}");
            assert!(heard[6001..].iter().all(|&s| s == 0.0), "{buffer}");
            assert_eq!(mixer.active_voice_count(), 0);
        }
    }

    #[test]
    fn of_two_sounds_crossing_the_powers_add_up_to_that_of_one() {
        let mut coming = TestMixer::new();
        play_level(&mut coming, 1.0, fading_in(0.125));
        let (mut going, id) = mixer_holding_a_constant(1.0);
        going.queue(AudioCommand::FadeOut(id, 0.125));
        let up = mix_by(&mut coming, 512, 6000);
        let down = mix_by(&mut going, 512, 6000);
        for (frame, (up, down)) in up.iter().zip(&down).enumerate() {
            let power = up * up + down * down;
            assert!((power - 1.0).abs() < 2e-3, "{power} at {frame}");
        }
        // At the half-way point, each one is at more than half of its gain.
        // Gains that add up to one would leave only half of the power at that point.
        let half = std::f32::consts::FRAC_1_SQRT_2;
        assert!((up[2999] - half).abs() < 1e-3, "{}", up[2999]);
        assert!((down[2999] - half).abs() < 1e-3, "{}", down[2999]);
    }

    #[test]
    fn a_fade_shorter_than_a_buffer_ends_within_it() {
        let (mut mixer, id) = mixer_holding_a_constant(0.8);
        // A hundredth of a second is 480 frames.
        // A stop is finished in 240 frames.
        mixer.queue(AudioCommand::FadeOut(id, 0.01));
        let out = mix_left(&mut mixer, 2400, 48_000);
        assert!((out[239] - 0.8 * fade_at(0.5)).abs() < 1e-3, "{}", out[239]);
        assert!(out[470] > 0.0);
        assert!(out[480..].iter().all(|&s| s == 0.0));
        assert!(!mixer.has_voice(id));
    }

    #[test]
    fn a_fade_in_no_time_is_no_fade() {
        for seconds in [0.0, -1.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            // For a fade out, the result is a stop.
            let (mut mixer, id) = mixer_holding_a_constant(0.8);
            mixer.queue(AudioCommand::FadeOut(id, seconds));
            let out = mix_left(&mut mixer, 480, 48_000);
            assert!(out[100] > 0.0, "{seconds}");
            assert!(out[239..].iter().all(|&s| s == 0.0), "{seconds}");
            assert!(!mixer.has_voice(id), "{seconds}");
            // For a fade in, the sound is at its gain from the first frame.
            let mut mixer = TestMixer::new();
            play_level(&mut mixer, 0.8, fading_in(seconds));
            assert_eq!(mix_left(&mut mixer, 16, 48_000), [0.8; 16], "{seconds}");
        }
    }

    #[test]
    fn a_voice_going_out_can_be_hurried_or_stopped() {
        let (mut mixer, id) = mixer_holding_a_constant(0.8);
        mixer.queue(AudioCommand::FadeOut(id, 1.0));
        // The fade has gone a tenth of its way.
        let slow = mix_by(&mut mixer, 512, 4800);
        assert!((slow[4799] - 0.8 * fade_at(0.9)).abs() < 1e-3);
        // When the fade out is asked again, the fade continues from the level that it has reached, in the time that is now given.
        mixer.queue(AudioCommand::FadeOut(id, 0.125));
        let fast = mix_by(&mut mixer, 512, 6144);
        assert!(largest_step(slow[4799], &fast) < 0.001);
        for (frame, &sample) in fast.iter().enumerate() {
            let expected = 0.8 * fade_at(0.9 * (1.0 - (frame + 1) as f64 / 6000.0));
            assert!((sample - expected).abs() < 1e-3, "{sample} at {frame}");
        }
        assert!(!mixer.has_voice(id));

        // When the voice is stopped, the voice ends like any voice, in a few milliseconds.
        let (mut mixer, id) = mixer_holding_a_constant(0.8);
        mixer.queue(AudioCommand::FadeOut(id, 1.0));
        mix_left(&mut mixer, 480, 48_000);
        mixer.queue(AudioCommand::Stop(id));
        let out = mix_left(&mut mixer, 480, 48_000);
        assert!(out[100] > 0.0 && out[239..].iter().all(|&s| s == 0.0));
        assert!(!mixer.has_voice(id));
    }

    #[test]
    fn a_voice_coming_in_goes_out_from_where_it_has_got_to() {
        let mut mixer = TestMixer::new();
        let id = play_level(&mut mixer, 0.8, fading_in(0.5));
        // The fade in is half-way.
        let rising = mix_by(&mut mixer, 512, 12_000);
        mixer.queue(AudioCommand::FadeOut(id, 0.125));
        let falling = mix_by(&mut mixer, 512, 6144);
        assert!(largest_step(rising[11_999], &falling) < 0.001);
        for (frame, &sample) in falling.iter().enumerate() {
            let expected = 0.8 * fade_at(0.5 * (1.0 - (frame + 1) as f64 / 6000.0));
            assert!((sample - expected).abs() < 1e-3, "{sample} at {frame}");
        }
        assert!(!mixer.has_voice(id));
    }

    #[test]
    fn a_fade_goes_on_while_its_voice_is_not_heard() {
        let mut mixer = TestMixer::new();
        mixer.control.set_bus_voice_limit(BusId::MASTER, Some(1));
        let first = Playback {
            priority: Priority::HIGH,
            ..Playback::default()
        };
        let loud = play_level(&mut mixer, 1.0, first);
        let coming = play_level(&mut mixer, 0.5, fading_in(0.125));
        let going = play_level(&mut mixer, 0.25, Playback::default());
        assert!(mix_by(&mut mixer, 512, 512).iter().all(|&s| s == 1.0));

        // A voice that is not heard fades out.
        // The voice is finished at the moment when it would have been finished if it was heard.
        mixer.queue(AudioCommand::FadeOut(going, 0.125));
        let heard = mix_by(&mut mixer, 512, 5632);
        assert!(heard.iter().all(|&s| s == 1.0));
        assert!(mixer.has_voice(going), "over before its time");
        mix_left(&mut mixer, 512, 48_000);
        assert!(!mixer.has_voice(going));

        // A voice that is not heard fades in.
        // When there is room for the voice, the voice has already finished its fade in.
        assert!(mixer.has_voice(coming));
        mixer.queue(AudioCommand::Stop(loud));
        mix_left(&mut mixer, 512, 48_000);
        assert_eq!(mix_left(&mut mixer, 16, 48_000), [0.5; 16]);
    }

    #[test]
    fn a_stream_fades_in_and_out_like_any_voice() {
        let mut mixer = TestMixer::new();
        let (writer, reader) = crate::stream::channel(48_000, 1);
        let id = VoiceId::new();
        mixer.queue(AudioCommand::PlayStream {
            id,
            reader,
            position: VoicePosition::Fixed,
            gain: 1.0,
            bus: BusId::MASTER,
            priority: Priority::NORMAL,
            pitch: 1.0,
            sound: None,
            fade_in: 0.125,
            attenuation: None,
            occlusion: 0.0,
            obstruction: 0.0,
            send: None,
        });
        writer.write(&vec![1.0; 20_000]);
        let heard = mix_by(&mut mixer, 512, 6144);
        assert!(heard[0] < 0.001);
        assert!((heard[2999] - fade_at(0.5)).abs() < 1e-3, "{}", heard[2999]);
        assert!((heard[6100] - 1.0).abs() < 1e-4, "{}", heard[6100]);

        mixer.queue(AudioCommand::FadeOut(id, 0.125));
        let heard = mix_by(&mut mixer, 512, 5632);
        assert!((heard[2999] - fade_at(0.5)).abs() < 1e-3, "{}", heard[2999]);
        assert!(mixer.has_voice(id));
        mix_left(&mut mixer, 512, 48_000);
        assert!(!mixer.has_voice(id));

        // As the instance of an event, the voice fades the way that the event says.
        let event = mixer.control.create_event(Event {
            fade_in: 0.125,
            ..Event::new([constant_clip(1.0, 16, 48_000)])
        });
        let (writer, reader) = crate::stream::channel(48_000, 1);
        writer.write(&vec![1.0; 20_000]);
        let shot = mixer.control.draw_event(event).unwrap();
        let (voice, playing) = (VoiceId::new(), Playing::Stream(reader));
        mixer
            .control
            .start_instance(voice, event, shot, playing, VoicePosition::Fixed, None);
        let heard = mix_by(&mut mixer, 512, 6144);
        assert!(heard[0] < 0.001);
        assert!((heard[2999] - fade_at(0.5)).abs() < 1e-3, "{}", heard[2999]);
    }

    #[test]
    fn an_event_says_how_its_instances_come_in_and_go_out() {
        let mut mixer = TestMixer::new();
        // The fade in takes an eighth of a second, and the fade out takes a quarter of a second.
        let event = mixer.control.create_event(Event {
            looping: true,
            fade_in: 0.125,
            fade_out: 0.25,
            ..Event::new([constant_clip(1.0, 1000, 48_000)])
        });
        let started = |mixer: &mut TestMixer| {
            let voice = post(mixer, event);
            let heard = mix_by(mixer, 512, 6144);
            assert!((heard[2999] - fade_at(0.5)).abs() < 1e-3, "{}", heard[2999]);
            assert!((heard[6100] - 1.0).abs() < 1e-4, "{}", heard[6100]);
            voice
        };
        // The voice is finished after `frames` frames, one buffer more or one buffer less, and not before.
        let over_after = |mixer: &mut TestMixer, voice: VoiceId, frames: usize| {
            mix_by(mixer, 512, frames / 512 * 512);
            assert!(mixer.has_voice(voice), "over before {frames} frames");
            mix_left(mixer, 512, 48_000);
            assert!(!mixer.has_voice(voice), "not over after {frames} frames");
        };

        // When the voice is stopped as the instance of the event, the voice stops the way that the event says.
        let voice = started(&mut mixer);
        mixer.control.stop_event(event);
        let heard = mix_by(&mut mixer, 512, 6144);
        assert!((heard[5999] - fade_at(0.5)).abs() < 1e-3, "{}", heard[5999]);
        over_after(&mut mixer, voice, 12_000 - 6144);

        // The voice fades out over a time that the caller gives, or over no time.
        let voice = started(&mut mixer);
        mixer.control.fade_out_event(event, 0.125);
        over_after(&mut mixer, voice, 6000);
        let voice = started(&mut mixer);
        mixer.control.fade_out_event(event, 0.0);
        over_after(&mut mixer, voice, 1);

        // When it is stopped as a voice, the voice fades out over the time that is given for that voice, or it stops at once.
        let voice = started(&mut mixer);
        mixer.control.fade_out(voice, 0.125);
        over_after(&mut mixer, voice, 6000);
        let voice = started(&mut mixer);
        mixer.queue(AudioCommand::Stop(voice));
        over_after(&mut mixer, voice, 1);

        // When an emitter is stopped, each voice on the emitter stops the way that its event says.
        let abrupt = mixer.control.create_event(Event {
            looping: true,
            ..Event::new([constant_clip(1.0, 1000, 48_000)])
        });
        let thing = mixer.control.create_emitter(Position::new(0.0, 0.0, 1.0));
        let lingering = post_on(&mut mixer, thing, event);
        let cut = post_on(&mut mixer, thing, abrupt);
        let elsewhere = post(&mut mixer, event);
        mix_by(&mut mixer, 512, 6144);
        mixer.control.stop_emitter(thing);
        mix_left(&mut mixer, 512, 48_000);
        assert!(!mixer.has_voice(cut));
        over_after(&mut mixer, lingering, 12_000 - 512);
        assert!(mixer.has_voice(elsewhere), "on no emitter");

        // An event that is removed cannot say how to stop, so its instances stop directly.
        mixer.control.remove_event(event);
        mixer.control.stop_event(event);
        over_after(&mut mixer, elsewhere, 1);
    }
    /// The length of the ramp that the tests of the Doppler effect play.
    /// The length is two seconds.
    const RAMP: usize = 96_000;
    /// A hundred units ahead of the default listener, on the axis of the listener.
    const AHEAD: Position = Position::new(100.0, 0.0, 0.0);
    /// A tenth of the default speed of sound, from that position towards the listener, and away from the listener.
    const CLOSING: Velocity = Velocity::new(-34.3, 0.0, 0.0);
    const PARTING: Velocity = Velocity::new(34.3, 0.0, 0.0);

    /// The speed at which a voice at `position` goes through the ramp, for each frame of `out`.
    /// `out` comes after `from`.
    /// The speed is in frames of the ramp for each mixed frame.
    fn speeds_at(position: Position, from: f32, out: &[f32]) -> Vec<f32> {
        let gain = spatialize(&Listener::default(), position, &Attenuation::default()).0;
        std::iter::once(from)
            .chain(out.iter().copied())
            .zip(out)
            .map(|(a, &b)| (b - a) * RAMP as f32 / gain)
            .collect()
    }

    /// The speed that a voice at `position` has reached, a thousand frames after the last request that was made to the voice.
    fn speed_at(mixer: &mut TestMixer, position: Position) -> f32 {
        mix_left(mixer, 1000, 48_000);
        let out = mix_left(mixer, 201, 48_000);
        let speeds = speeds_at(position, out[0], &out[1..]);
        speeds.iter().sum::<f32>() / speeds.len() as f32
    }

    /// The speed at which `listener` hears a ramp that starts at `position` with the pitch `pitch`, when sound travels at the speed `sound`.
    /// The speed is measured over the first frames of the ramp, and the speed must already be correct on these frames.
    fn heard_at(position: VoicePosition, pitch: f32, listener: Listener, sound: f32) -> f32 {
        let mut mixer = TestMixer::new();
        mixer.queue(AudioCommand::SetListener(listener));
        mixer.queue(AudioCommand::SetSpeedOfSound(sound));
        let playback = Playback {
            position,
            pitch,
            ..Playback::default()
        };
        play_with(&mut mixer, ramp_clip(RAMP), playback);
        let out = mix_left(&mut mixer, 204, 48_000);
        let place = position.place().map_or(Position::ZERO, |place| place.0);
        let gain = match position {
            VoicePosition::Fixed => 1.0,
            _ => spatialize(&listener, place, &Attenuation::default()).0,
        };
        (out[203] - out[3]) * RAMP as f32 / gain / 200.0
    }

    #[test]
    fn a_voice_that_moves_is_heard_higher_or_lower_from_its_first_frame() {
        let mut mixer = TestMixer::new();
        let moving = Playback {
            position: VoicePosition::Moving(AHEAD, CLOSING),
            ..Playback::default()
        };
        let voice = play_with(&mut mixer, ramp_clip(RAMP), moving);
        // The voice comes closer at a tenth of the speed of sound.
        // The voice is heard one ninth higher, and it does not slide up to this value.
        let out = mix_left(&mut mixer, 1000, 48_000);
        let speeds = speeds_at(AHEAD, 0.0, &out);
        for (frame, speed) in speeds.iter().enumerate().skip(3) {
            assert!((speed - 1.0 / 0.9).abs() < 0.02, "{speed} at {frame}");
        }

        // The voice now goes the other way.
        // The voice is heard one eleventh lower, and it moves smoothly to this value, like any change of pitch.
        mixer.queue(AudioCommand::SetVoiceVelocity(voice, PARTING));
        let turning = mix_left(&mut mixer, 1000, 48_000);
        let speeds = speeds_at(AHEAD, out[999], &turning);
        assert!((speeds[0] - 1.0 / 0.9).abs() < 0.02, "{}", speeds[0]);
        for pair in speeds.windows(2) {
            assert!((pair[1] - pair[0]).abs() < 0.02, "a jump in speed");
        }
        assert!((speed_at(&mut mixer, AHEAD) - 1.0 / 1.1).abs() < 0.005);

        // When the voice is put at another position, the voice moves as it did before.
        // From behind the listener, the same direction is the direction towards the listener.
        let behind = Position::new(-100.0, 0.0, 0.0);
        mixer.queue(AudioCommand::SetVoicePosition(voice, behind));
        assert!((speed_at(&mut mixer, behind) - 1.0 / 0.9).abs() < 0.005);
        // When the voice goes past the listener, the listener hears the voice as it is, with no change.
        // The same is true after the voice has stopped.
        mixer.queue(AudioCommand::SetVoiceVelocity(
            voice,
            Velocity::new(0.0, 60.0, 0.0),
        ));
        assert!((speed_at(&mut mixer, behind) - 1.0).abs() < 0.005);
        mixer.queue(AudioCommand::SetVoiceVelocity(voice, PARTING));
        mixer.queue(AudioCommand::SetVoiceVelocity(voice, Velocity::ZERO));
        assert!((speed_at(&mut mixer, behind) - 1.0).abs() < 0.005);
    }

    #[test]
    fn a_voice_that_was_only_somewhere_can_be_given_a_velocity_and_one_that_is_nowhere_cannot() {
        let mut mixer = TestMixer::new();
        let somewhere = Playback {
            position: VoicePosition::Spatial(AHEAD),
            ..Playback::default()
        };
        let voice = play_with(&mut mixer, ramp_clip(RAMP), somewhere);
        assert!((speed_at(&mut mixer, AHEAD) - 1.0).abs() < 0.005);
        mixer.queue(AudioCommand::SetVoiceVelocity(voice, CLOSING));
        assert!((speed_at(&mut mixer, AHEAD) - 1.0 / 0.9).abs() < 0.005);

        // A voice that has no position plays at full gain, as it was recorded.
        // This is true whatever the voice is told about its movement, and however the listener moves.
        let mut mixer = TestMixer::new();
        let voice = play_with(&mut mixer, ramp_clip(RAMP), Playback::default());
        mixer.queue(AudioCommand::SetVoiceVelocity(voice, CLOSING));
        mixer.queue(AudioCommand::SetListener(Listener {
            velocity: PARTING,
            ..Listener::default()
        }));
        let out = mix_left(&mut mixer, 500, 48_000);
        for (frame, &sample) in out.iter().enumerate() {
            assert_eq!(sample, frame as f32 / RAMP as f32, "frame {frame}");
        }
    }

    #[test]
    fn a_listener_that_moves_hears_everything_that_has_a_place_shifted() {
        let still = Listener::default();
        let towards = Listener {
            velocity: PARTING,
            ..still
        };
        let sound = DEFAULT_SPEED_OF_SOUND;
        let near = |heard: f32, expected: f32| {
            assert!((heard - expected).abs() < 0.002, "{heard}, not {expected}");
        };
        // The listener moves towards the voice that is ahead, at a tenth of the speed of sound.
        // The result is the same as if that voice came towards the listener.
        // This is true whether or not that voice was said to move itself.
        // The two movements together are what counts.
        near(
            heard_at(VoicePosition::Spatial(AHEAD), 1.0, towards, sound),
            1.0 / 0.9,
        );
        near(
            heard_at(
                VoicePosition::Moving(AHEAD, Velocity::ZERO),
                1.0,
                towards,
                sound,
            ),
            1.0 / 0.9,
        );
        near(
            heard_at(VoicePosition::Moving(AHEAD, CLOSING), 1.0, towards, sound),
            1.0 / 0.8,
        );
        near(
            heard_at(VoicePosition::Moving(AHEAD, PARTING), 1.0, towards, sound),
            1.0,
        );
        // A voice that has no position is not in the world in which the listener moves.
        near(heard_at(VoicePosition::Fixed, 1.0, towards, sound), 1.0);

        // The movement is compared with the speed of sound, whatever value the speed of sound is set to.
        // There is no Doppler effect at all when the speed of sound is set to a value that is not a speed.
        let slowly = VoicePosition::Moving(AHEAD, Velocity::new(-3.43, 0.0, 0.0));
        near(heard_at(slowly, 1.0, still, sound), 1.0 / 0.99);
        near(heard_at(slowly, 1.0, still, sound / 10.0), 1.0 / 0.9);
        for off in [0.0, -1.0, f32::NAN, f32::INFINITY] {
            near(
                heard_at(VoicePosition::Moving(AHEAD, CLOSING), 1.0, towards, off),
                1.0,
            );
        }

        // The Doppler effect is applied on top of the own pitch of the voice.
        // The own pitch is limited to the pitch that a voice can have, and the result stays within the range at which a voice can be played.
        let closing = VoicePosition::Moving(AHEAD, CLOSING);
        near(heard_at(closing, 1.5, still, sound), 1.5 / 0.9);
        let headlong = VoicePosition::Moving(AHEAD, Velocity::new(-1e6, 0.0, 0.0));
        near(heard_at(headlong, 3.0, still, sound), 6.0);
        near(heard_at(headlong, 6.0, still, sound), MAX_PITCH);
        let fleeing = VoicePosition::Moving(AHEAD, Velocity::new(1e6, 0.0, 0.0));
        near(heard_at(fleeing, 100.0, still, sound), MAX_PITCH / 1.5);
        near(heard_at(fleeing, f32::NAN, still, sound), 1.0 / 1.5);
    }

    #[test]
    fn a_speed_of_sound_set_while_a_voice_plays_is_glided_to() {
        let mut mixer = TestMixer::new();
        let moving = Playback {
            position: VoicePosition::Moving(AHEAD, CLOSING),
            ..Playback::default()
        };
        play_with(&mut mixer, ramp_clip(RAMP), moving);
        assert!((speed_at(&mut mixer, AHEAD) - 1.0 / 0.9).abs() < 0.005);
        // The speed of sound is now a fifth of what it was.
        // The same movement is now half of the speed of sound.
        mixer.queue(AudioCommand::SetSpeedOfSound(68.6));
        let before = mix_left(&mut mixer, 1, 48_000)[0];
        let out = mix_left(&mut mixer, 1000, 48_000);
        for pair in speeds_at(AHEAD, before, &out).windows(2) {
            assert!((pair[1] - pair[0]).abs() < 0.02, "a jump in speed");
        }
        assert!((speed_at(&mut mixer, AHEAD) - 2.0).abs() < 0.005);
        mixer.queue(AudioCommand::SetSpeedOfSound(f32::INFINITY));
        assert!((speed_at(&mut mixer, AHEAD) - 1.0).abs() < 0.005);
    }

    #[test]
    fn an_emitter_that_moves_is_heard_higher_or_lower_with_all_its_voices() {
        let mut mixer = TestMixer::new();
        let event = mixer.control.create_event(Event::new([ramp_clip(RAMP)]));
        let car = mixer.control.create_emitter(AHEAD);
        let parked = mixer.control.create_emitter(AHEAD);
        let over = |mixer: &mut TestMixer, voice: VoiceId| {
            mixer.queue(AudioCommand::Stop(voice));
            mix_left(mixer, 480, 48_000);
        };

        // The emitter does not move until it is told to move.
        let voice = post_on(&mut mixer, car, event);
        assert!((speed_at(&mut mixer, AHEAD) - 1.0).abs() < 0.005);
        // Then every voice on the emitter moves as the emitter moves.
        mixer.control.set_emitter_velocity(car, CLOSING);
        assert!((speed_at(&mut mixer, AHEAD) - 1.0 / 0.9).abs() < 0.005);
        // When the emitter is put at another position, the emitter continues to move as it did before.
        mixer.control.set_emitter_position(car, AHEAD);
        assert!((speed_at(&mut mixer, AHEAD) - 1.0 / 0.9).abs() < 0.005);
        over(&mut mixer, voice);

        // A voice that is posted on the emitter now starts at the speed at which it is heard.
        let voice = post_on(&mut mixer, car, event);
        let out = mix_left(&mut mixer, 500, 48_000);
        for (frame, speed) in speeds_at(AHEAD, 0.0, &out).iter().enumerate().skip(3) {
            assert!((speed - 1.0 / 0.9).abs() < 0.02, "{speed} at {frame}");
        }
        // After the emitter is removed, the voice continues to play at the position where it was.
        // The voice stays there and does not move any more.
        mixer.control.remove_emitter(car);
        assert!((speed_at(&mut mixer, AHEAD) - 1.0).abs() < 0.005);
        mixer.control.set_emitter_velocity(car, PARTING);
        assert!((speed_at(&mut mixer, AHEAD) - 1.0).abs() < 0.005);
        over(&mut mixer, voice);

        // A voice that is on another emitter, or on no emitter, never moved.
        let voice = post_on(&mut mixer, parked, event);
        let apart = post(&mut mixer, event);
        over(&mut mixer, apart);
        mixer.control.set_emitter_velocity(car, CLOSING);
        assert!((speed_at(&mut mixer, AHEAD) - 1.0).abs() < 0.005);
        over(&mut mixer, voice);
    }

    #[test]
    fn an_emitter_keeps_its_velocity_whether_or_not_anyone_is_listening() {
        let (_, mut control) = Mixer::new();
        control.detach();
        let car = control.create_emitter(AHEAD);
        let place =
            |control: &MixerControl| control.emitter_place(car).and_then(VoicePosition::place);
        assert_eq!(place(&control), Some((AHEAD, Velocity::ZERO)));
        control.set_emitter_velocity(car, CLOSING);
        assert_eq!(place(&control), Some((AHEAD, CLOSING)));
        control.set_emitter_position(car, Position::ZERO);
        assert_eq!(place(&control), Some((Position::ZERO, CLOSING)));
        control.remove_emitter(car);
        assert_eq!(place(&control), None);
        control.set_emitter_velocity(car, PARTING);
        assert_eq!(place(&control), None);
        assert_eq!(control.pending_command_count(), 0);
    }

    #[test]
    fn behind_a_mixer_that_stopped_what_says_how_the_world_sounds_is_kept_once_each() {
        let mut mixer = TestMixer::new();
        let (one, other) = (VoiceId::new(), VoiceId::new());
        for n in 0..10_000 {
            let velocity = Velocity::new(n as f32, 0.0, 0.0);
            mixer.queue(AudioCommand::SetVoiceVelocity(one, velocity));
            mixer.queue(AudioCommand::SetVoiceVelocity(other, velocity));
            mixer.queue(AudioCommand::SetSpeedOfSound(n as f32));
            mixer.queue(AudioCommand::SetAttenuation(Attenuation::linear(n as f32)));
            mixer.queue(AudioCommand::SetVoiceOcclusion(one, 0.5));
            mixer.queue(AudioCommand::SetVoiceOcclusion(other, 0.5));
            mixer.queue(AudioCommand::SetOcclusion(Muffling::default()));
            mixer.queue(AudioCommand::SetVoiceObstruction(one, 0.5));
            mixer.queue(AudioCommand::SetVoiceObstruction(other, 0.5));
            mixer.queue(AudioCommand::SetVoiceSend(one, None));
            mixer.queue(AudioCommand::SetVoiceSend(other, None));
            mixer.queue(AudioCommand::SetObstruction(Muffling::default()));
        }
        assert_eq!(mixer.control.pending_command_count(), COMMAND_QUEUE + 12);
    }
    /// The level at which a steady 1 straight ahead comes out, with a gain of `gain`.
    /// Half of its power goes to each side.
    fn centred(gain: f32) -> f32 {
        gain * std::f32::consts::FRAC_1_SQRT_2
    }

    /// A looping sound with a steady level of 1, a hundred units ahead, with `attenuation`.
    fn ahead_with(attenuation: Option<Attenuation>) -> Playback {
        Playback {
            position: VoicePosition::Spatial(AHEAD),
            attenuation,
            ..Playback::default()
        }
    }

    #[test]
    fn the_mixers_attenuation_is_every_voices_but_for_those_that_have_their_own() {
        let mut mixer = TestMixer::new();
        play_level(&mut mixer, 1.0, ahead_with(None));
        // The attenuation is as it always was, until it is set to something else.
        // The gain falls evenly, down to a distance for which a hundred units are almost nothing.
        let near = |heard: f32, expected: f32| {
            assert!((heard - expected).abs() < 1e-6, "{heard}, not {expected}");
        };
        near(settled_level(&mut mixer), centred(1.0 - 100.0 / 20_000.0));
        // When the attenuation is set to something else, the gain moves smoothly to the new value, like any change of gain.
        mixer.queue(AudioCommand::SetAttenuation(Attenuation::linear(200.0)));
        let before = centred(0.995);
        let out = mix_left(&mut mixer, 480, 48_000);
        assert!(largest_step(before, &out) < 0.004);
        assert!(out[100] < before && out[100] > centred(0.5));
        near(out[479], centred(0.5));
        // This is true for any rolloff.
        mixer.queue(AudioCommand::SetAttenuation(Attenuation::squared(200.0)));
        near(settled_level(&mut mixer), centred(0.25));
        mixer.queue(AudioCommand::SetAttenuation(Attenuation::inverse(
            10.0, 1000.0,
        )));
        near(settled_level(&mut mixer), centred(0.09 / 0.99));

        // A voice that has its own attenuation uses its own attenuation, whatever the attenuation of the mixer is.
        let mut mixer = TestMixer::new();
        let own = Attenuation::inverse(50.0, f32::INFINITY);
        play_level(&mut mixer, 1.0, ahead_with(Some(own)));
        near(settled_level(&mut mixer), centred(0.5));
        mixer.queue(AudioCommand::SetAttenuation(Attenuation::linear(200.0)));
        near(settled_level(&mut mixer), centred(0.5));
        mixer.queue(AudioCommand::SetAttenuation(Attenuation::linear(1.0)));
        near(settled_level(&mut mixer), centred(0.5));

        // A stream behaves like a clip.
        let mut mixer = TestMixer::new();
        let (writer, reader) = crate::stream::channel(48_000, 1);
        writer.write(&vec![1.0; 20_000]);
        mixer.queue(AudioCommand::PlayStream {
            id: VoiceId::new(),
            reader,
            position: VoicePosition::Spatial(AHEAD),
            gain: 1.0,
            bus: BusId::MASTER,
            priority: Priority::NORMAL,
            pitch: 1.0,
            sound: None,
            fade_in: 0.0,
            attenuation: Some(Attenuation::linear(400.0)),
            occlusion: 0.0,
            obstruction: 0.0,
            send: None,
        });
        near(mix_left(&mut mixer, 480, 48_000)[479], centred(0.75));

        // A voice that has no position is at no distance.
        let mut mixer = TestMixer::new();
        let nowhere = Playback {
            attenuation: Some(Attenuation::linear(0.0)),
            ..Playback::default()
        };
        play_level(&mut mixer, 1.0, nowhere);
        mixer.queue(AudioCommand::SetAttenuation(Attenuation::linear(0.0)));
        assert_eq!(settled_level(&mut mixer), 1.0);
    }

    #[test]
    fn a_voice_past_where_its_own_attenuation_ends_takes_no_place() {
        let mut mixer = TestMixer::new();
        mixer.control.set_bus_voice_limit(BusId::MASTER, Some(1));
        // The voice is too far away to be heard with its own attenuation.
        // This is so even though the voice has the highest priority, and even though the voice would be heard from there with the attenuation of the mixer.
        let muffled = Playback {
            priority: Priority::HIGHEST,
            ..ahead_with(Some(Attenuation::linear(50.0)))
        };
        let far = play_level(&mut mixer, 1.0, muffled);
        play_level(&mut mixer, 0.25, Playback::default());
        assert_eq!(settled_level(&mut mixer), 0.25);
        assert_eq!(mixer.control.audible_voice_count(), 1);
        assert!(mixer.has_voice(far), "unheard, not over");
    }

    #[test]
    fn an_event_says_how_far_its_instances_carry() {
        let mut mixer = TestMixer::new();
        let carrying = Attenuation::linear(400.0);
        let recording = || [constant_clip(1.0, 1000, 48_000)];
        let whisper = mixer.control.create_event(Event {
            looping: true,
            attenuation: Some(carrying),
            ..Event::new(recording())
        });
        let anything = mixer.control.create_event(Event {
            looping: true,
            ..Event::new(recording())
        });
        let thing = mixer.control.create_emitter(AHEAD);
        let near = |heard: f32, expected: f32| {
            assert!((heard - expected).abs() < 1e-6, "{heard}, not {expected}");
        };
        let over = |mixer: &mut TestMixer, voice: VoiceId| {
            mixer.queue(AudioCommand::Stop(voice));
            mix_left(mixer, 480, 48_000);
        };

        // An event that has its own attenuation uses its own attenuation.
        // An event that has no own attenuation uses the attenuation of the mixer.
        let voice = post_on(&mut mixer, thing, whisper);
        near(settled_level(&mut mixer), centred(0.75));
        mixer.queue(AudioCommand::SetAttenuation(Attenuation::linear(200.0)));
        near(settled_level(&mut mixer), centred(0.75));
        over(&mut mixer, voice);
        let voice = post_on(&mut mixer, thing, anything);
        near(settled_level(&mut mixer), centred(0.5));
        over(&mut mixer, voice);

        // This is true whatever the instances of the event play.
        let (writer, reader) = crate::stream::channel(48_000, 1);
        writer.write(&vec![1.0; 20_000]);
        let shot = mixer.control.draw_event(whisper).unwrap();
        assert_eq!(shot.attenuation, Some(carrying));
        let (voice, playing) = (VoiceId::new(), Playing::Stream(reader));
        let at = VoicePosition::Spatial(AHEAD);
        mixer
            .control
            .start_instance(voice, whisper, shot, playing, at, None);
        near(mix_left(&mut mixer, 480, 48_000)[479], centred(0.75));
    }
    /// A clip that holds only the highest note.
    /// Each frame is the opposite of the frame before it.
    /// This is the highest note that exists at the sample rate of the clip.
    fn all_top() -> Arc<Clip> {
        Arc::new(Clip {
            samples: (0..1000)
                .map(|n| if n % 2 == 0 { 1.0 } else { -1.0 })
                .collect(),
            sample_rate: 48_000,
            channels: 1,
        })
    }

    /// The part of such a note that remains after a filter with one pole whose cutoff is `cutoff`, at 48 kHz.
    fn top_left_by(cutoff: f32) -> f32 {
        let pace = 1.0 - (-std::f32::consts::TAU * cutoff / 48_000.0).exp();
        pace / (2.0 - pace)
    }

    /// The gain falls evenly to silence at two hundred units, and the sound is dulled on the way, down to `far_cutoff`.
    /// A voice that is a hundred units ahead is at half of its gain.
    /// The cutoff of this voice is half-way down from the top, measured as a ratio.
    fn dulling_to(far_cutoff: f32) -> Option<Attenuation> {
        Some(Attenuation::linear(200.0).with_far_cutoff(far_cutoff))
    }

    /// The loudest value of `out`, positive or negative.
    fn peak(out: &[f32]) -> f32 {
        out.iter().fold(0.0, |most, sample| most.max(sample.abs()))
    }

    #[test]
    fn the_filter_that_dulls_goes_at_its_pace_towards_what_comes_in() {
        // With no cutoff, there is no filter.
        // With a cutoff, the pace is under 1.
        // A lower cutoff gives a slower pace.
        assert_eq!(Dulling::pace_for(None, 48_000), 1.0);
        let halving = 48_000.0 * std::f32::consts::LN_2 / std::f32::consts::TAU;
        assert!((Dulling::pace_for(Some(halving), 48_000) - 0.5).abs() < 1e-6);
        assert!((Dulling::pace_for(Some(halving), 96_000) - 0.292_893).abs() < 1e-5);
        let paces: Vec<f32> = [20.0, 200.0, 2000.0, 20_000.0]
            .iter()
            .map(|&cutoff| Dulling::pace_for(Some(cutoff), 48_000))
            .collect();
        assert!(paces.windows(2).all(|pair| pair[0] < pair[1]), "{paces:?}");
        assert!(paces[0] > 0.0 && paces[3] < 1.0, "{paces:?}");

        // The filter goes half-way at each frame, and each side is handled on its own.
        let mut dulling = Dulling {
            pace: 0.5,
            target: 0.5,
            last: (0.0, 0.0),
        };
        assert!(!dulling.idle());
        let mut frames = [1.0, -2.0, 1.0, -2.0, 1.0, -2.0];
        dulling.run(&mut frames, 0.0);
        assert_eq!(frames, [0.5, -1.0, 0.75, -1.5, 0.875, -1.75]);
        assert_eq!(dulling.last, (0.875, -1.75));
        // At a pace of 1, the output is what comes in, whatever the filter held before.
        dulling.pace = 1.0;
        let mut frames = [0.25, 0.5, -0.125, 4.0];
        dulling.run(&mut frames, 0.0);
        assert_eq!(frames, [0.25, 0.5, -0.125, 4.0]);
        // The pace of the filter also changes while the filter runs.
        // Here the pace goes down from 1 by a quarter at each frame.
        let mut frames = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0];
        dulling.last = (0.0, 0.0);
        dulling.target = 0.25;
        dulling.run(&mut frames, -0.25);
        assert_eq!(frames, [0.75, 0.75, 0.875, 0.875, 0.90625, 0.90625]);
        assert_eq!(dulling.pace, 0.25);
        // The pace moves towards its target and no further, in both directions.
        let mut frames = [1.0; 8];
        dulling.run(&mut frames, -0.25);
        assert_eq!(dulling.pace, 0.25);
        dulling.target = 0.5;
        dulling.run(&mut frames, 0.125);
        assert_eq!(dulling.pace, 0.5);

        // Idle means that the filter is open and stays open.
        assert!(Dulling::OPEN.idle());
        let closing = Dulling {
            target: 0.5,
            ..Dulling::OPEN
        };
        let opening = Dulling {
            pace: 0.5,
            ..Dulling::OPEN
        };
        assert!(!closing.idle() && !opening.idle());
    }

    #[test]
    fn what_the_filter_holds_dies_away_to_nothing_and_is_never_not_a_number() {
        // A sound has stopped coming in.
        // The part of the sound that the filter holds goes down for ever.
        // The filter sets this part to nothing well before it reaches the numbers that are slow to compute with.
        let mut dulling = Dulling {
            pace: 0.001,
            target: 0.001,
            last: (1e-10, -1e-10),
        };
        let mut silence = vec![0.0; 2 * 4096];
        let mut smallest = f32::MAX;
        for _ in 0..8 {
            silence.fill(0.0);
            dulling.run(&mut silence, 0.0);
            for held in [dulling.last.0, dulling.last.1] {
                if held != 0.0 {
                    smallest = smallest.min(held.abs());
                }
            }
        }
        assert_eq!(dulling.last, (0.0, 0.0));
        assert!(smallest > 1e-16, "{smallest}");

        // Samples that are as far apart as floats can be, and even further.
        let mut dulling = Dulling {
            pace: 1.0,
            target: 1.0,
            last: (0.0, 0.0),
        };
        let mut frames = [
            f32::MAX,
            -f32::MAX,
            -f32::MAX,
            f32::MAX,
            0.5,
            0.5,
            0.25,
            0.25,
        ];
        dulling.run(&mut frames, -0.1);
        assert!(frames.iter().all(|sample| sample.is_finite()), "{frames:?}");
        assert!(dulling.last.0.is_finite() && dulling.last.1.is_finite());
    }

    #[test]
    fn a_voice_far_away_has_its_top_taken_off_and_the_rest_left() {
        let near = |heard: f32, expected: f32| {
            assert!((heard - expected).abs() < 1e-5, "{heard}, not {expected}");
        };
        // Half-way to a far cutoff of 1250 Hz, the cutoff is 5000 Hz.
        let mut mixer = TestMixer::new();
        let voice = play_with(
            &mut mixer,
            all_top(),
            Playback {
                looping: true,
                ..ahead_with(dulling_to(1250.0))
            },
        );
        let out = mix_left(&mut mixer, 480, 48_000);
        let left = centred(0.5) * top_left_by(5000.0);
        for (frame, pair) in out.windows(2).enumerate().skip(100) {
            near(pair[0].abs(), left);
            assert!(
                pair[0] * pair[1] < 0.0,
                "frame {frame}: no longer the note it was"
            );
        }
        // When the voice is nearer, less of the sound is removed.
        // At a quarter of the way, the cutoff is 10 kHz.
        mixer.queue(AudioCommand::SetVoicePosition(
            voice,
            Position::new(50.0, 0.0, 0.0),
        ));
        mix_left(&mut mixer, 480, 48_000);
        near(
            peak(&mix_left(&mut mixer, 480, 48_000)),
            centred(0.75) * top_left_by(10_000.0),
        );
        // Within the minimum distance, nothing is removed, and the result is exact to the bit.
        let mut mixer = TestMixer::new();
        let from_further = Attenuation {
            min_distance: 150.0,
            ..Attenuation::linear(200.0).with_far_cutoff(1250.0)
        };
        let close = Playback {
            looping: true,
            ..ahead_with(Some(from_further))
        };
        play_with(&mut mixer, all_top(), close);
        let out = mix_left(&mut mixer, 480, 48_000);
        assert!(out.iter().all(|sample| sample.abs() == centred(1.0)));

        // The part of the sound that is under the cutoff goes through.
        // A steady level goes through completely.
        let mut mixer = TestMixer::new();
        play_level(&mut mixer, 1.0, ahead_with(dulling_to(1250.0)));
        near(settled_level(&mut mixer), centred(0.5));
        // For a note at the cutoff itself, seven tenths of the note go through.
        // Here the cutoff is 1000 Hz, half-way to a far cutoff of 50.
        let note = Arc::new(Clip {
            samples: (0..4800)
                .map(|n| (std::f32::consts::TAU * n as f32 / 48.0).sin())
                .collect(),
            sample_rate: 48_000,
            channels: 1,
        });
        let mut mixer = TestMixer::new();
        let at_the_cutoff = Playback {
            looping: true,
            ..ahead_with(dulling_to(50.0))
        };
        play_with(&mut mixer, note, at_the_cutoff);
        mix_left(&mut mixer, 2400, 48_000);
        let heard = peak(&mix_left(&mut mixer, 480, 48_000));
        let expected = centred(0.5) * std::f32::consts::FRAC_1_SQRT_2;
        assert!(
            (heard / expected - 1.0).abs() < 0.03,
            "{heard}, not {expected}"
        );

        // Each side is handled on its own.
        // When the voice is to the left, the left side has the sound, and the sound is dulled by the same amount.
        let mut mixer = TestMixer::new();
        let to_the_left = Playback {
            looping: true,
            position: VoicePosition::Spatial(Position::new(0.0, 100.0, 0.0)),
            attenuation: dulling_to(1250.0),
            ..Playback::default()
        };
        play_with(&mut mixer, all_top(), to_the_left);
        let mut out = vec![0.0; 960];
        mixer.fill_buffer(&mut out, 2, 48_000);
        let (left, right): (Vec<f32>, Vec<f32>) = out[400..]
            .chunks(2)
            .map(|frame| (frame[0], frame[1]))
            .unzip();
        near(peak(&left), 0.5 * top_left_by(5000.0));
        assert!(peak(&right) < 1e-6, "{}", peak(&right));
    }

    #[test]
    fn a_voice_that_starts_far_away_starts_dulled() {
        let mut mixer = TestMixer::new();
        let far = Playback {
            looping: true,
            ..ahead_with(dulling_to(1250.0))
        };
        play_with(&mut mixer, all_top(), far);
        let out = mix_left(&mut mixer, 64, 48_000);
        let pace = Dulling::pace_for(Some(5000.0), 48_000);
        // The first frame of the voice is what the filter makes of this frame when the filter starts from nothing.
        // The voice reaches the level that remains of it within a few frames, and not at the end of a smooth movement.
        assert!((out[0] - centred(0.5) * pace).abs() < 1e-6, "{}", out[0]);
        let left = centred(0.5) * top_left_by(5000.0);
        assert!(out[16..].iter().all(|s| (s.abs() - left).abs() < 1e-4));
    }

    #[test]
    fn dulling_comes_and_goes_with_no_jump() {
        let mut mixer = TestMixer::new();
        let plain = Playback {
            looping: true,
            ..ahead_with(None)
        };
        play_with(&mut mixer, all_top(), plain);
        let before = mix_left(&mut mixer, 480, 48_000);
        assert!(before.iter().all(|s| s.abs() == centred(0.995)));
        // The envelope of the output, which is how loud each frame is.
        let envelope = |out: &[f32]| out.iter().map(|s| s.abs()).collect::<Vec<f32>>();

        // Every voice is now dulled with distance.
        // Over the block, the highest notes go down to the level that must remain of them, a little at each frame, from the level where they were.
        let dulling = Attenuation::linear(crate::DEFAULT_MAX_DISTANCE).with_far_cutoff(20.0);
        mixer.queue(AudioCommand::SetAttenuation(dulling));
        let going = envelope(&mix_left(&mut mixer, 480, 48_000));
        let cutoff = dulling.cutoff_at(100.0).unwrap();
        let left = centred(0.995) * top_left_by(cutoff);
        assert!((going[0] - centred(0.995)).abs() < 0.002, "{}", going[0]);
        assert!(going.windows(2).all(|pair| pair[1] <= pair[0] + 1e-6));
        assert!(going.windows(2).all(|pair| pair[0] - pair[1] < 0.002));
        assert!(
            (going[479] - left).abs() < 1e-4,
            "{}, not {left}",
            going[479]
        );
        let settled = envelope(&mix_left(&mut mixer, 480, 48_000));
        assert!(settled.iter().all(|s| (s - left).abs() < 1e-4));

        // Then the change goes back.
        // The highest notes go up to their full level by the end of the block.
        // From that moment, the voice is mixed as if it was never dulled.
        mixer.queue(AudioCommand::SetAttenuation(Attenuation::default()));
        let coming = envelope(&mix_left(&mut mixer, 480, 48_000));
        assert!((coming[0] - left).abs() < 0.002, "{}", coming[0]);
        assert!(coming.windows(2).all(|pair| pair[1] >= pair[0] - 1e-6));
        assert!(coming.windows(2).all(|pair| pair[1] - pair[0] < 0.002));
        assert!(
            (coming[479] - centred(0.995)).abs() < 1e-4,
            "{}",
            coming[479]
        );
        assert!(coming[479] <= centred(0.995), "more than all of it");
        assert!(mixer.mixer.voices[0].dulling.idle());
        let after = mix_left(&mut mixer, 480, 48_000);
        assert_eq!(after, before);
    }

    #[test]
    fn a_voice_is_dulled_by_how_far_it_is_from_the_listener_wherever_that_is() {
        // The two are a hundred units apart, and they are far from the origin.
        let mut mixer = TestMixer::new();
        mixer.queue(AudioCommand::SetListener(Listener {
            position: Position::new(5000.0, 0.0, 0.0),
            ..Listener::default()
        }));
        let far_from_the_origin = Playback {
            looping: true,
            position: VoicePosition::Spatial(Position::new(5100.0, 0.0, 0.0)),
            attenuation: dulling_to(1250.0),
            ..Playback::default()
        };
        play_with(&mut mixer, all_top(), far_from_the_origin);
        let out = mix_left(&mut mixer, 480, 48_000);
        let left = centred(0.5) * top_left_by(5000.0);
        assert!(
            (peak(&out[100..]) - left).abs() < 1e-5,
            "{}",
            peak(&out[100..])
        );
    }

    #[test]
    fn a_voice_no_longer_dulled_is_mixed_as_one_that_never_was() {
        // The voice comes back from a cutoff, over a block.
        // Whatever the cutoff is and however long the block is, the filter of the voice is open at the end of the block, exact to the bit.
        // So no filter continues to run without a reason.
        for far_cutoff in [
            20.0, 31.0, 100.0, 317.0, 1000.0, 3170.0, 9000.0, 15_000.0, 19_000.0,
        ] {
            for frames in [33, 64, 480, 500, 1000, 4096] {
                let mut mixer = TestMixer::new();
                let plain = Playback {
                    looping: true,
                    ..ahead_with(None)
                };
                play_with(&mut mixer, all_top(), plain);
                let dulling = Attenuation::linear(200.0).with_far_cutoff(far_cutoff);
                mixer.queue(AudioCommand::SetAttenuation(dulling));
                mix_left(&mut mixer, frames, 48_000);
                let held = mixer.mixer.voices[0].dulling;
                assert!(held.pace < 1.0, "{far_cutoff}, {frames}");
                assert_eq!(held.pace, held.target, "{far_cutoff}, {frames}");
                mixer.queue(AudioCommand::SetAttenuation(Attenuation::linear(200.0)));
                mix_left(&mut mixer, frames, 48_000);
                assert!(
                    mixer.mixer.voices[0].dulling.idle(),
                    "{far_cutoff}, {frames}"
                );
                let out = mix_left(&mut mixer, 16, 48_000);
                assert!(out.iter().all(|s| s.abs() == centred(0.5)), "{far_cutoff}");
            }
        }
    }

    #[test]
    fn a_dulled_voice_brought_to_silence_is_silent() {
        // The voice is nearly at the end of its range, where almost nothing remains except its lowest notes.
        // This is a filter that reacts slowly.
        let far = Position::new(190.0, 0.0, 0.0);
        let dulled = Playback {
            position: VoicePosition::Spatial(far),
            attenuation: dulling_to(20.0),
            ..Playback::default()
        };
        assert!(dulled.attenuation.unwrap().cutoff_at(190.0).unwrap() < 30.0);
        for silenced in [
            AudioCommand::Stop as fn(VoiceId) -> AudioCommand,
            |voice| AudioCommand::SetVoiceGain(voice, 0.0),
            |voice| AudioCommand::FadeOut(voice, 0.004),
        ] {
            let mut mixer = TestMixer::new();
            let voice = play_level(&mut mixer, 1.0, dulled);
            let level = mix_left(&mut mixer, 9600, 48_000)[9599];
            assert!((level - centred(0.05)).abs() < 1e-4, "{level}");
            mixer.queue(silenced(voice));
            let out = mix_left(&mut mixer, 480, 48_000);
            assert!(largest_step(level, &out) < 0.001);
            // There is no tail.
            // What the filter still holds is not heard.
            assert!(out[239..].iter().all(|&s| s == 0.0));
        }
    }

    #[test]
    fn a_dulled_voice_fades_and_streams_like_any_other() {
        // A steady level goes through completely.
        // So what is heard of it is its fade.
        let mut mixer = TestMixer::new();
        let fading = Playback {
            fade_in: 0.125,
            ..ahead_with(dulling_to(1250.0))
        };
        let voice = play_level(&mut mixer, 1.0, fading);
        let heard = mix_by(&mut mixer, 512, 6144);
        for (frame, &sample) in heard.iter().enumerate().skip(50) {
            let expected = centred(0.5) * fade_at((frame + 1) as f64 / 6000.0);
            assert!((sample - expected).abs() < 1e-3, "{sample} at {frame}");
        }
        mixer.queue(AudioCommand::FadeOut(voice, 0.125));
        let heard = mix_by(&mut mixer, 512, 6144);
        for (frame, &sample) in heard.iter().enumerate() {
            let expected = centred(0.5) * fade_at(1.0 - (frame + 1) as f64 / 6000.0);
            assert!((sample - expected).abs() < 1e-3, "{sample} at {frame}");
        }
        assert!(!mixer.has_voice(voice));

        // A stream that holds only the highest note, and what remains of it.
        let mut mixer = TestMixer::new();
        let (writer, reader) = crate::stream::channel(48_000, 1);
        writer.write(&all_top().samples);
        mixer.queue(AudioCommand::PlayStream {
            id: VoiceId::new(),
            reader,
            position: VoicePosition::Spatial(AHEAD),
            gain: 1.0,
            bus: BusId::MASTER,
            priority: Priority::NORMAL,
            pitch: 1.0,
            sound: None,
            fade_in: 0.0,
            attenuation: dulling_to(1250.0),
            occlusion: 0.0,
            obstruction: 0.0,
            send: None,
        });
        let out = mix_left(&mut mixer, 480, 48_000);
        let left = centred(0.5) * top_left_by(5000.0);
        assert!(
            (peak(&out[100..]) - left).abs() < 1e-5,
            "{}",
            peak(&out[100..])
        );
    }

    #[test]
    fn a_dulled_voice_with_samples_that_are_not_numbers_silences_only_itself() {
        let mut mixer = TestMixer::new();
        let broken = Arc::new(Clip {
            samples: vec![
                0.5,
                f32::NAN,
                f32::INFINITY,
                f32::MAX,
                -f32::MAX,
                f32::NEG_INFINITY,
                -0.5,
                1e30,
            ],
            sample_rate: 48_000,
            channels: 1,
        });
        let dulled = Playback {
            looping: true,
            ..ahead_with(dulling_to(1250.0))
        };
        let voice = play_with(&mut mixer, broken, dulled);
        play_level(&mut mixer, 0.25, Playback::default());
        let out = mix_left(&mut mixer, 480, 48_000);
        assert!(out.iter().all(|sample| sample.is_finite()), "{out:?}");
        // After the voice is gone, nothing of it remains in the mix.
        mixer.queue(AudioCommand::Stop(voice));
        mix_left(&mut mixer, 480, 48_000);
        assert_eq!(mix_left(&mut mixer, 16, 48_000), [0.25; 16]);
    }
    /// Played as it is, except that it is hidden by `occlusion`.
    fn hidden_by_amount(occlusion: f32) -> Playback {
        Playback {
            looping: true,
            occlusion,
            ..Playback::default()
        }
    }

    #[test]
    fn how_hidden_a_voice_is_changes_at_its_own_pace() {
        // Not hidden at all, and it stays not hidden.
        let mut hidden = Hidden::by(0.0);
        assert_eq!(hidden.advance(480, 48_000), None);
        // To become fully hidden takes a tenth of a second, which is 4800 frames.
        hidden.target = 1.0;
        assert_eq!(hidden.advance(1200, 48_000), Some(1200));
        assert!((hidden.now - 0.25).abs() < 1e-6, "{}", hidden.now);
        let rest = hidden.advance(4800, 48_000).unwrap();
        assert!((3599..=3601).contains(&rest), "{rest}");
        assert_eq!(hidden, Hidden::by(1.0));
        assert_eq!(hidden.advance(1, 48_000), None);
        // The value goes back in the same way as it came, at the pace that fits the sample rate in use, whatever this sample rate is.
        hidden.target = 0.5;
        assert_eq!(hidden.advance(2400, 96_000), Some(2400));
        assert!((hidden.now - 0.75).abs() < 1e-6, "{}", hidden.now);
        let rest = hidden.advance(96_000, 96_000).unwrap();
        assert!((2399..=2401).contains(&rest), "{rest}");
        assert_eq!(hidden, Hidden::by(0.5));
        // Even when very little is left to go, it takes one frame.
        let mut hidden = Hidden {
            now: 0.99999,
            target: 1.0,
        };
        assert_eq!(hidden.advance(64, 48_000), Some(1));
        assert_eq!(hidden.now, 1.0);
        // A voice starts as hidden as it is said to be, as far as that is possible.
        for (said, is) in [(-1.0, 0.0), (0.25, 0.25), (7.0, 1.0), (f32::NAN, 0.0)] {
            let started = Hidden::by(said);
            assert_eq!((started.now, started.target), (is, is), "{said}");
        }
    }

    #[test]
    fn a_voice_that_is_hidden_is_quieter_and_duller() {
        let near = |heard: f32, expected: f32| {
            assert!(
                (heard / expected - 1.0).abs() < 1e-4,
                "{heard}, not {expected}"
            );
        };
        // The voice is fully hidden, in the default way.
        // A third of the sound remains, and of its highest notes only what a cutoff of 800 Hz leaves.
        // This is true from the first frame, which is what the filter makes of this frame when the filter starts from nothing.
        let mut mixer = TestMixer::new();
        play_with(&mut mixer, all_top(), hidden_by_amount(1.0));
        let out = mix_left(&mut mixer, 480, 48_000);
        near(out[0], 0.3 * Dulling::pace_for(Some(800.0), 48_000));
        near(peak(&out[200..]), 0.3 * top_left_by(800.0));
        // The part of the sound that is under the cutoff is only quieter.
        let mut mixer = TestMixer::new();
        play_level(&mut mixer, 1.0, hidden_by_amount(1.0));
        near(settled_level(&mut mixer), 0.3);

        // The voice is half hidden, so the result is half-way there.
        // The gain is half-way on an even scale, and the cutoff is half-way in octaves.
        let mut mixer = TestMixer::new();
        play_with(&mut mixer, all_top(), hidden_by_amount(0.5));
        let out = mix_left(&mut mixer, 480, 48_000);
        near(peak(&out[200..]), 0.65 * top_left_by(4000.0));
        // The voice is hidden with the settings of the mixer, when the mixer is given other settings.
        mixer.queue(AudioCommand::SetOcclusion(Muffling {
            gain: 0.5,
            cutoff: 5000.0,
        }));
        mix_left(&mut mixer, 480, 48_000);
        let out = mix_left(&mut mixer, 480, 48_000);
        near(peak(&out), 0.75 * top_left_by(10_000.0));
        // The settings can go down to no change at all.
        // Then the voice is mixed like a voice that is not hidden.
        mixer.queue(AudioCommand::SetOcclusion(Muffling {
            gain: 1.0,
            cutoff: f32::INFINITY,
        }));
        mix_left(&mut mixer, 480, 48_000);
        let out = mix_left(&mut mixer, 480, 48_000);
        assert!(out.iter().all(|sample| sample.abs() == 1.0));
        assert!(mixer.mixer.voices[0].dulling.idle());

        // A stream behaves like a clip.
        let mut mixer = TestMixer::new();
        let (writer, reader) = crate::stream::channel(48_000, 1);
        writer.write(&vec![1.0; 20_000]);
        mixer.queue(AudioCommand::PlayStream {
            id: VoiceId::new(),
            reader,
            position: VoicePosition::Fixed,
            gain: 1.0,
            bus: BusId::MASTER,
            priority: Priority::NORMAL,
            pitch: 1.0,
            sound: None,
            fade_in: 0.0,
            attenuation: None,
            occlusion: 1.0,
            obstruction: 0.0,
            send: None,
        });
        near(mix_left(&mut mixer, 2400, 48_000)[2399], 0.3);
    }

    #[test]
    fn a_voice_gets_to_being_hidden_in_a_tenth_of_a_second_whatever_the_buffers() {
        for buffer in [64, 512, 4096, 8192] {
            let mut mixer = TestMixer::new();
            let voice = play_level(&mut mixer, 1.0, Playback::default());
            mix_left(&mut mixer, 16, 48_000);
            // The voice goes behind a wall in one step.
            // The listener hears the voice go behind the wall a little at each frame, for 4800 frames, or for the few more frames that any change of gain is given.
            mixer.queue(AudioCommand::SetVoiceOcclusion(voice, 1.0));
            let heard = mix_by(&mut mixer, buffer, 8192);
            assert!(largest_step(1.0, &heard) < 0.002, "{buffer}");
            for (frame, &sample) in heard.iter().enumerate() {
                let along = ((frame + 1) as f32 / 4800.0).min(1.0);
                let expected = 1.0 - 0.7 * along;
                assert!(
                    (sample - expected).abs() < 6e-3,
                    "{buffer}: {sample} at {frame}, not {expected}"
                );
            }
            assert!(
                heard[4900..].iter().all(|s| (s - 0.3).abs() < 1e-5),
                "{buffer}"
            );

            // The voice comes out from behind the wall in the same way as it went.
            // The voice returns to its full sound, and from that moment it is mixed as if it was never hidden.
            mixer.queue(AudioCommand::SetVoiceOcclusion(voice, 0.0));
            let heard = mix_by(&mut mixer, buffer, 8192);
            assert!(largest_step(0.3, &heard) < 0.002, "{buffer}");
            for (frame, &sample) in heard.iter().enumerate() {
                let along = ((frame + 1) as f32 / 4800.0).min(1.0);
                let expected = 0.3 + 0.7 * along;
                assert!(
                    (sample - expected).abs() < 6e-3,
                    "{buffer}: {sample} at {frame}, not {expected}"
                );
            }
            assert!(mixer.mixer.voices[0].dulling.idle(), "{buffer}");
            assert_eq!(mix_left(&mut mixer, 16, 48_000), [1.0; 16], "{buffer}");
        }

        // When the voice is stopped on its way, the voice ends like any voice, at once.
        let mut mixer = TestMixer::new();
        let voice = play_level(&mut mixer, 1.0, Playback::default());
        mix_left(&mut mixer, 16, 48_000);
        mixer.queue(AudioCommand::SetVoiceOcclusion(voice, 1.0));
        mix_left(&mut mixer, 480, 48_000);
        mixer.queue(AudioCommand::Stop(voice));
        let out = mix_left(&mut mixer, 480, 48_000);
        assert!(out[100] > 0.0 && out[239..].iter().all(|&s| s == 0.0));
    }

    #[test]
    fn a_voice_told_it_is_hidden_by_what_makes_no_sense_is_none_the_worse() {
        let mut mixer = TestMixer::new();
        let voice = play_level(&mut mixer, 1.0, Playback::default());
        // The level that the voice has reached after a tenth of a second and a little more.
        let settled = |mixer: &mut TestMixer| mix_left(mixer, 5000, 48_000)[4999];
        let near = |heard: f32, expected: f32| {
            assert!((heard - expected).abs() < 1e-5, "{heard}, not {expected}");
        };
        // A value of more than fully hidden means fully hidden.
        // The voice does not become more hidden than that, however long the value stays there.
        mixer.queue(AudioCommand::SetVoiceOcclusion(voice, 7.0));
        near(settled(&mut mixer), 0.3);
        mix_left(&mut mixer, 48_000, 48_000);
        mixer.queue(AudioCommand::SetVoiceOcclusion(voice, 0.0));
        near(settled(&mut mixer), 1.0);
        // A value of less than not hidden means not hidden.
        mixer.queue(AudioCommand::SetVoiceOcclusion(voice, -7.0));
        mix_left(&mut mixer, 48_000, 48_000);
        mixer.queue(AudioCommand::SetVoiceOcclusion(voice, 1.0));
        near(settled(&mut mixer), 0.3);
        // A value that is not a number also means not hidden, and it leaves nothing behind.
        mixer.queue(AudioCommand::SetVoiceOcclusion(voice, f32::NAN));
        near(settled(&mut mixer), 1.0);
        mixer.queue(AudioCommand::SetVoiceOcclusion(voice, 1.0));
        near(settled(&mut mixer), 0.3);
        assert_eq!(mixer.mixer.voices[0].hidden, Hidden::by(1.0));
    }

    #[test]
    fn a_voice_both_far_and_hidden_is_dulled_by_both() {
        // Half-way to a far cutoff of 1250 Hz is 5000.
        // Fully hidden in addition to that, with a cutoff of 800, is 200.
        let mut mixer = TestMixer::new();
        let both = Playback {
            looping: true,
            occlusion: 1.0,
            ..ahead_with(dulling_to(1250.0))
        };
        play_with(&mut mixer, all_top(), both);
        mix_left(&mut mixer, 2400, 48_000);
        let heard = peak(&mix_left(&mut mixer, 480, 48_000));
        let expected = centred(0.5 * 0.3) * top_left_by(200.0);
        assert!(
            (heard / expected - 1.0).abs() < 1e-3,
            "{heard}, not {expected}"
        );
    }

    #[test]
    fn a_hidden_voice_counts_for_what_is_heard_of_it() {
        let mut mixer = TestMixer::new();
        mixer.control.set_bus_voice_limit(BusId::MASTER, Some(1));
        // This voice would be the louder of the two if it was not behind a wall.
        play_level(&mut mixer, 1.0, hidden_by_amount(1.0));
        play_level(&mut mixer, 0.5, Playback::default());
        assert_eq!(settled_level(&mut mixer), 0.5);
        assert_eq!(mixer.control.audible_voice_count(), 1);
    }

    #[test]
    fn an_emitter_that_is_hidden_hides_all_its_voices() {
        let mut mixer = TestMixer::new();
        // Each one is at a quarter.
        // Four of them together stay well within what the mix can hold.
        let event = mixer.control.create_event(Event {
            looping: true,
            gain: 0.25,
            ..Event::new([constant_clip(1.0, 1000, 48_000)])
        });
        // The emitters are at the left ear of the listener, so they are heard there at their gain.
        let thing = mixer.control.create_emitter(AT_THE_LEFT_EAR);
        let other = mixer.control.create_emitter(AT_THE_LEFT_EAR);
        let near = |heard: f32, expected: f32| {
            assert!((heard - expected).abs() < 1e-4, "{heard}, not {expected}");
        };
        // The emitter is not hidden until it is told otherwise.
        // Then the voices of the emitter go behind the thing that hides the emitter, and they take their normal time to do it.
        post_on(&mut mixer, thing, event);
        near(settled_level(&mut mixer), 0.25);
        mixer.control.set_emitter_occlusion(thing, 1.0);
        let going = mix_left(&mut mixer, 2400, 48_000);
        near(going[2399], 0.25 * 0.65);
        mix_left(&mut mixer, 4800, 48_000);
        near(settled_level(&mut mixer), 0.25 * 0.3);

        // A voice that is posted on the emitter now starts in the hidden state directly, and not on its way to it.
        post_on(&mut mixer, thing, event);
        let out = mix_left(&mut mixer, 480, 48_000);
        assert!(out[0] < 0.1, "{}", out[0]);
        near(out[479], 0.25 * 0.6);
        // A voice that is on another emitter, or on no emitter, stays as it was.
        post_on(&mut mixer, other, event);
        post(&mut mixer, event);
        near(settled_level(&mut mixer), 0.25 * 2.6);

        // An emitter that is removed leaves its voices as hidden as they were.
        // The removed emitter cannot change them any more.
        mixer.control.remove_emitter(thing);
        mixer.control.set_emitter_occlusion(thing, 0.0);
        mix_left(&mut mixer, 9600, 48_000);
        near(settled_level(&mut mixer), 0.25 * 2.6);
        // An emitter that nobody listens to keeps the value that it is told.
        let (_, mut control) = Mixer::new();
        control.detach();
        let quiet = control.create_emitter(AT_THE_LEFT_EAR);
        control.set_emitter_occlusion(quiet, 0.75);
        assert_eq!(control.emitters.get(quiet).unwrap().occlusion, 0.75);
        assert_eq!(control.pending_command_count(), 0);
    }
    /// The bus of `profile` whose id is `id`.
    fn bus_in(profile: &Profile, id: BusId) -> &crate::profile::BusProfile {
        profile
            .buses
            .iter()
            .find(|bus| bus.id == id)
            .expect("the bus is there")
    }

    #[test]
    fn a_mixer_measures_nothing_until_it_is_asked_to() {
        let mut mixer = TestMixer::new();
        play_level(&mut mixer, 0.25, Playback::default());
        mix_left(&mut mixer, 480, 48_000);
        let profile = mixer.control.profile();
        assert!(!profile.profiling);
        assert_eq!((profile.buffers, profile.sample_rate), (0, None));
        assert_eq!((profile.voices, profile.heard), (0, 0));
        // The control still reports what it knows by itself.
        assert_eq!(profile.buses.len(), 1);
        let master = bus_in(&profile, BusId::MASTER);
        assert_eq!(
            (master.output, master.gain, master.peak),
            (None, 1.0, (0.0, 0.0))
        );

        // When measuring is asked for, the mixer measures from that moment on.
        // The mixer knows nothing about what was heard before, which here is a voice that has become silent since.
        let loud = play_level(&mut mixer, 0.5, Playback::default());
        mix_left(&mut mixer, 480, 48_000);
        mixer.queue(AudioCommand::Stop(loud));
        mix_left(&mut mixer, 480, 48_000);
        mixer.control.set_profiling(true);
        mix_left(&mut mixer, 480, 48_000);
        mix_left(&mut mixer, 480, 48_000);
        let profile = mixer.control.profile();
        assert!(profile.profiling);
        assert_eq!((profile.buffers, profile.voices), (2, 1));
        assert_eq!(bus_in(&profile, BusId::MASTER).peak, (0.25, 0.25));
        // When the mixer is told to stop measuring, the measurement stops and stays where it was.
        mixer.control.set_profiling(false);
        mix_left(&mut mixer, 480, 48_000);
        let profile = mixer.control.profile();
        assert!(!profile.profiling);
        assert_eq!(profile.buffers, 2);
        assert_eq!(bus_in(&profile, BusId::MASTER).peak, (0.0, 0.0));
    }

    #[test]
    fn a_mixer_counts_its_voices_and_measures_its_buses() {
        let mut mixer = TestMixer::new();
        mixer.control.set_profiling(true);
        // A world bus at half of its gain, with an effect on it.
        // Under the world bus, there is a footsteps bus, of which two footsteps are heard at the same time.
        let world = mixer.control.create_bus(BusId::MASTER).unwrap();
        let footsteps = mixer.control.create_bus(world).unwrap();
        mixer.control.set_bus_gain(world, 0.5);
        mixer.control.set_bus_voice_limit(footsteps, Some(2));
        let through = Delay {
            time: 0.001,
            feedback: 0.0,
            dry: 1.0,
            wet: 0.0,
        };
        mixer
            .control
            .add_effect(world, through.into(), 48_000)
            .unwrap();
        mix_left(&mut mixer, 480, 48_000);
        mixer.control.profile();

        // One voice on the master, one stream on the world bus, and three footsteps.
        // Each one is a steady level.
        let on = |bus| Playback {
            bus,
            ..Playback::default()
        };
        play_level(&mut mixer, 0.25, on(BusId::MASTER));
        let (writer, reader) = crate::stream::channel(48_000, 1);
        writer.write(&vec![0.2; 20_000]);
        mixer.queue(AudioCommand::PlayStream {
            id: VoiceId::new(),
            reader,
            position: VoicePosition::Fixed,
            gain: 1.0,
            bus: world,
            priority: Priority::NORMAL,
            pitch: 1.0,
            sound: None,
            fade_in: 0.0,
            attenuation: None,
            occlusion: 0.0,
            obstruction: 0.0,
            send: None,
        });
        let step = mixer.control.create_event(Event {
            bus: footsteps,
            looping: true,
            gain: 0.1,
            ..Event::new([constant_clip(1.0, 1000, 48_000)])
        });
        let steps: Vec<VoiceId> = (0..3).map(|_| post(&mut mixer, step)).collect();
        mix_left(&mut mixer, 480, 48_000);
        mix_left(&mut mixer, 480, 48_000);

        let profile = mixer.control.profile();
        assert_eq!(profile.sample_rate, Some(48_000));
        assert_eq!((profile.buffer_frames, profile.buffers), (480, 3));
        assert_eq!((profile.voices, profile.heard, profile.streams), (5, 4, 1));
        assert_eq!(profile.pending_commands, 0);
        // Mixing took some time.
        // (This test cannot say how the worst buffer compares with the mean, because the mean goes further back in time.)
        for load in [profile.load, profile.peak_load] {
            assert!(load > 0.0 && load.is_finite(), "{load}");
        }
        // For each bus: the voices that play directly into the bus, and what the bus sends on, after the gain of the bus.
        let near = |heard: (f32, f32), expected: f32| {
            assert!(
                (heard.0 - expected).abs() < 1e-6,
                "{heard:?}, not {expected}"
            );
            assert!(
                (heard.1 - expected).abs() < 1e-6,
                "{heard:?}, not {expected}"
            );
        };
        assert_eq!(profile.buses.len(), 3);
        let bus = bus_in(&profile, footsteps);
        assert_eq!((bus.voices, bus.heard, bus.effects.len()), (3, 2, 0));
        assert_eq!((bus.output, bus.gain), (Some(world), 1.0));
        near(bus.peak, 0.2);
        let bus = bus_in(&profile, world);
        assert_eq!((bus.voices, bus.heard, bus.effects.len()), (1, 1, 1));
        assert_eq!(bus.effects[0].kind, crate::effect::EffectKind::Delay);
        assert_eq!((bus.output, bus.gain), (Some(BusId::MASTER), 0.5));
        near(bus.peak, 0.2);
        let bus = bus_in(&profile, BusId::MASTER);
        assert_eq!((bus.voices, bus.heard, bus.effects.len()), (1, 1, 0));
        near(bus.peak, 0.45);
        // And the events that are playing.
        assert_eq!(profile.events.len(), 1);
        assert_eq!(
            (profile.events[0].id, profile.events[0].instances),
            (step, 3)
        );

        // The profile is asked again with no buffer in between.
        // The counts are the same as before.
        // The loudest value and the worst value start again.
        let again = mixer.control.profile();
        assert_eq!((again.voices, again.heard, again.buffers), (5, 4, 3));
        assert_eq!(again.peak_load, 0.0);
        assert!(again.buses.iter().all(|bus| bus.peak == (0.0, 0.0)));
        // A command that the mixer has not taken yet is counted as waiting.
        mixer.queue(AudioCommand::Stop(steps[0]));
        assert_eq!(mixer.control.profile().pending_commands, 1);

        // A bus that is removed is no longer there.
        // The voices that played into the removed bus now play into the bus that the removed bus played into, and they are counted there.
        mix_left(&mut mixer, 480, 48_000);
        mixer.control.remove_bus(footsteps).unwrap();
        mix_left(&mut mixer, 480, 48_000);
        mixer.control.profile();
        mix_left(&mut mixer, 480, 48_000);
        let profile = mixer.control.profile();
        assert_eq!(profile.buses.len(), 2);
        assert_eq!((profile.voices, profile.heard), (4, 4));
        let bus = bus_in(&profile, world);
        assert_eq!((bus.voices, bus.heard), (3, 3));
        near(bus.peak, 0.2);
        assert_eq!(profile.events[0].instances, 2);

        // When everything is stopped, there is nothing, after the last of it has been read.
        mixer.control.stop_event(step);
        mix_left(&mut mixer, 480, 48_000);
        mix_left(&mut mixer, 480, 48_000);
        let profile = mixer.control.profile();
        assert_eq!(profile.voices, 2);
        assert!(profile.events.is_empty());
        assert!(
            bus_in(&profile, world).peak.0 > 0.0,
            "the last of the footsteps"
        );
        mix_left(&mut mixer, 480, 48_000);
        near(bus_in(&mixer.control.profile(), world).peak, 0.1);
    }

    #[test]
    fn a_mixer_says_what_each_effect_costs() {
        use crate::effect::EffectKind;
        let mut mixer = TestMixer::new();
        let world = mixer.control.create_bus(BusId::MASTER).unwrap();
        let filter = mixer
            .control
            .add_effect(world, Filter::low_pass(900.0).into(), 48_000)
            .unwrap();
        let reverb = mixer
            .control
            .add_effect(world, Reverb::default().into(), 48_000)
            .unwrap();
        let custom = mixer
            .control
            .add_custom_effect(world, Box::new(Offset(0.001)))
            .unwrap();
        let limiter = mixer
            .control
            .add_effect(BusId::MASTER, Limiter::default().into(), 48_000)
            .unwrap();
        let on_it = Playback {
            bus: world,
            ..Playback::default()
        };
        play_level(&mut mixer, 0.25, on_it);
        mix_left(&mut mixer, 480, 48_000);
        // What is on a bus: the effects, in the order in which they run, each as `(id, kind, enabled)`.
        let listed = |profile: &Profile, bus: BusId| -> Vec<(EffectId, EffectKind, bool)> {
            bus_in(profile, bus)
                .effects
                .iter()
                .map(|effect| (effect.id, effect.kind, effect.enabled))
                .collect()
        };
        let loads = |profile: &Profile, bus: BusId| -> Vec<f32> {
            bus_in(profile, bus)
                .effects
                .iter()
                .map(|effect| effect.load)
                .collect()
        };

        // When the mixer does not measure, the effects are there, in the order in which they run, and the time that they take is not known.
        let profile = mixer.control.profile();
        assert_eq!(
            listed(&profile, world),
            [
                (filter, EffectKind::Filter, true),
                (reverb, EffectKind::Reverb, true),
                (custom, EffectKind::Custom, true),
            ]
        );
        assert_eq!(
            listed(&profile, BusId::MASTER),
            [(limiter, EffectKind::Limiter, true)]
        );
        assert_eq!(loads(&profile, world), [0.0; 3]);

        // When the mixer measures, each effect takes some time.
        // All the effects together take no more than the time that there is.
        mixer.control.set_profiling(true);
        for _ in 0..4 {
            mix_left(&mut mixer, 480, 48_000);
        }
        let profile = mixer.control.profile();
        let taken: Vec<f32> = [world, BusId::MASTER]
            .iter()
            .flat_map(|&bus| loads(&profile, bus))
            .collect();
        assert_eq!(taken.len(), 4);
        assert!(
            taken.iter().all(|&load| load > 0.0 && load.is_finite()),
            "{taken:?}"
        );
        assert!(taken.iter().sum::<f32>() < 1.0, "{taken:?}");

        // The time that was taken during a buffer is reported with that buffer.
        // This time is not kept and counted again with the next buffer.
        let nothing = [crate::effect::EffectCost::default(); MAX_BUS_EFFECTS];
        assert_eq!(mixer.mixer.buses.take_costs(world.slot() as usize), nothing);
        assert_eq!(mixer.mixer.buses.take_costs(0), nothing);
        assert_eq!(mixer.mixer.buses.take_costs(MAX_BUSES), nothing);

        // An effect that is switched off is reported as switched off at once, whatever time it took.
        mixer.control.set_effect_enabled(reverb, false).unwrap();
        let profile = mixer.control.profile();
        assert_eq!(
            listed(&profile, world)[1],
            (reverb, EffectKind::Reverb, false)
        );
        mixer.control.set_effect_enabled(reverb, true).unwrap();
        assert!(listed(&mixer.control.profile(), world)[1].2);

        // An effect that is removed is gone, and the effects after it move up to fill the gap.
        // Each of them is measured again from the start in its new place.
        mixer.control.remove_effect(filter).unwrap();
        let profile = mixer.control.profile();
        assert_eq!(
            listed(&profile, world),
            [
                (reverb, EffectKind::Reverb, true),
                (custom, EffectKind::Custom, true),
            ]
        );
        assert_eq!(loads(&profile, world), [0.0; 2], "not measured there yet");
        for _ in 0..2 {
            mix_left(&mut mixer, 480, 48_000);
        }
        let profile = mixer.control.profile();
        assert!(loads(&profile, world).iter().all(|&load| load > 0.0));
        assert_eq!(
            listed(&profile, BusId::MASTER),
            [(limiter, EffectKind::Limiter, true)]
        );
        assert!(loads(&profile, BusId::MASTER)[0] > 0.0);

        // A buffer that is made of several blocks is one buffer.
        // The effects are timed over the whole buffer.
        let mut out = vec![0.0; 2 * 2 * BLOCK_FRAMES];
        mixer.fill_buffer(&mut out, 2, 48_000);
        assert!(
            loads(&mixer.control.profile(), world)
                .iter()
                .all(|&load| load > 0.0)
        );
        // A bus that is removed takes its effects with it.
        mixer.control.remove_bus(world).unwrap();
        mix_left(&mut mixer, 480, 48_000);
        let profile = mixer.control.profile();
        assert_eq!(profile.buses.len(), 1);
        assert_eq!(listed(&profile, BusId::MASTER).len(), 1);
    }

    #[test]
    fn what_an_effect_costs_is_its_share_of_the_time_a_buffer_lasts() {
        // An effect that takes at least two milliseconds, whatever it is given.
        // This is a fifth of the ten milliseconds that 480 frames last.
        struct Slow;
        impl Processor for Slow {
            fn process(&mut self, _: &mut [f32]) {
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
        }
        let mut mixer = TestMixer::new();
        mixer.control.set_profiling(true);
        mixer
            .control
            .add_custom_effect(BusId::MASTER, Box::new(Slow))
            .unwrap();
        play_level(&mut mixer, 0.25, Playback::default());
        for _ in 0..3 {
            mix_left(&mut mixer, 480, 48_000);
        }
        let profile = mixer.control.profile();
        let slow = bus_in(&profile, BusId::MASTER).effects[0].load;
        assert!(slow >= 0.2, "{slow}");
        // This is only a share of the total.
        // The total time that mixing takes is not less than this share.
        assert!(
            profile.load >= slow,
            "{} in all, {slow} of it",
            profile.load
        );
        assert!(profile.peak_load >= 0.2, "{}", profile.peak_load);

        // A buffer with the same number of frames, at twice the sample rate, lasts half as long.
        // So the same two milliseconds are twice the share.
        let mut mixer = TestMixer::new();
        mixer.control.set_profiling(true);
        mixer
            .control
            .add_custom_effect(BusId::MASTER, Box::new(Slow))
            .unwrap();
        play_level(&mut mixer, 0.25, Playback::default());
        for _ in 0..3 {
            mix_left(&mut mixer, 480, 96_000);
        }
        let profile = mixer.control.profile();
        let slow = bus_in(&profile, BusId::MASTER).effects[0].load;
        assert!(slow >= 0.4 && profile.load >= slow, "{slow}");
    }

    #[test]
    fn a_bus_is_measured_by_the_loudest_it_gets_either_way() {
        let mut mixer = TestMixer::new();
        mixer.control.set_profiling(true);
        // The loudest frame of the clip is not its last frame, and it is not above zero.
        let uneven = Arc::new(Clip {
            samples: vec![0.1, -0.7, 0.3, 0.2],
            sample_rate: 48_000,
            channels: 1,
        });
        let looping = Playback {
            looping: true,
            ..Playback::default()
        };
        play_with(&mut mixer, uneven, looping);
        assert_eq!(mix_left(&mut mixer, 480, 48_000)[479], 0.2);
        let profile = mixer.control.profile();
        assert_eq!(bus_in(&profile, BusId::MASTER).peak, (0.7, 0.7));
    }

    #[test]
    fn a_bus_is_shown_at_the_gain_its_parameters_make_of_it() {
        let mut mixer = TestMixer::new();
        mixer.control.set_profiling(true);
        let world = mixer.control.create_bus(BusId::MASTER).unwrap();
        mixer.control.set_bus_gain(world, 0.5);
        let depth = mixer.control.create_parameter(1.0);
        let halving = Curve::linear((0.0, 1.0), (1.0, 0.5));
        mixer
            .control
            .bind(depth, Target::BusGain(world), halving)
            .unwrap();
        let on_it = Playback {
            bus: world,
            ..Playback::default()
        };
        play_level(&mut mixer, 1.0, on_it);
        mix_left(&mut mixer, 480, 48_000);
        mixer.control.profile();
        mix_left(&mut mixer, 480, 48_000);
        // The gain is half, as it was given, and the parameter that drives it halves it again.
        // This is the level at which it is heard.
        let later = mixer.control.create_parameter(-3.0);
        let profile = mixer.control.profile();
        // (The parameters are also there, in the order in which they were made, each with its value.)
        let parameters: Vec<(ParameterId, f32)> = profile
            .parameters
            .iter()
            .map(|parameter| (parameter.id, parameter.value))
            .collect();
        assert_eq!(parameters, [(depth, 1.0), (later, -3.0)]);
        assert!(
            profile
                .parameters
                .iter()
                .all(|parameter| parameter.name.is_none())
        );
        let bus = bus_in(&profile, world);
        assert_eq!(bus.gain, 0.25);
        assert_eq!(bus.peak, (0.25, 0.25));
        assert_eq!(bus_in(&profile, BusId::MASTER).gain, 1.0);
    }

    #[test]
    fn the_master_is_measured_before_it_is_brought_within_what_the_device_takes() {
        let mut mixer = TestMixer::new();
        mixer.control.set_profiling(true);
        play_level(&mut mixer, 0.8, Playback::default());
        play_level(&mut mixer, 0.8, Playback::default());
        // The output is clipped.
        // The measured value says by how much.
        assert_eq!(mix_left(&mut mixer, 480, 48_000)[479], 1.0);
        let profile = mixer.control.profile();
        let master = bus_in(&profile, BusId::MASTER);
        assert!((master.peak.0 - 1.6).abs() < 1e-6, "{:?}", master.peak);

        // A buffer that is longer than what the mixer does at one time is one buffer, with its whole length.
        // The voices of this buffer are counted one time.
        let mut out = vec![0.0; 2 * 3 * BLOCK_FRAMES];
        mixer.fill_buffer(&mut out, 2, 48_000);
        let profile = mixer.control.profile();
        assert_eq!(
            (profile.buffer_frames, profile.buffers),
            (3 * BLOCK_FRAMES, 2)
        );
        assert_eq!((profile.voices, profile.heard), (2, 2));
        // A buffer with no frames at all must not be used to divide by.
        mixer.fill_buffer(&mut [], 2, 48_000);
        let profile = mixer.control.profile();
        assert_eq!((profile.buffer_frames, profile.buffers), (0, 3));
        assert!(profile.load.is_finite() && profile.peak_load.is_finite());
    }
    /// A mixer that measures itself.
    /// The mixer has one bus for the sound that comes directly from a voice, and two room buses to send to.
    /// Each of these buses goes into the master at its own gain.
    fn with_rooms() -> (TestMixer, BusId, BusId, BusId) {
        let mut mixer = TestMixer::new();
        mixer.control.set_profiling(true);
        let straight = mixer.control.create_bus(BusId::MASTER).unwrap();
        let room = mixer.control.create_bus(BusId::MASTER).unwrap();
        let hall = mixer.control.create_bus(BusId::MASTER).unwrap();
        (mixer, straight, room, hall)
    }

    /// The loudest level at which each of `buses` comes out, on the left, over a buffer that is mixed now.
    fn heard_on(mixer: &mut TestMixer, buses: &[BusId]) -> Vec<f32> {
        mixer.control.profile();
        mix_left(mixer, 480, 48_000);
        let profile = mixer.control.profile();
        buses
            .iter()
            .map(|&bus| bus_in(&profile, bus).peak.0)
            .collect()
    }

    fn close(heard: &[f32], expected: &[f32]) {
        assert_eq!(heard.len(), expected.len(), "{heard:?}");
        for (heard, expected) in heard.iter().zip(expected) {
            assert!((heard - expected).abs() < 1e-5, "{heard}, not {expected}");
        }
    }

    /// Played into `bus`, and sends half of itself to `to`.
    fn sending(bus: BusId, to: BusId) -> Playback {
        Playback {
            bus,
            send: Some(VoiceSend::new(to, 0.5)),
            ..Playback::default()
        }
    }

    #[test]
    fn a_voice_sends_to_a_bus_besides_the_one_it_plays_into() {
        let (mut mixer, straight, room, hall) = with_rooms();
        let all = [straight, room, hall, BusId::MASTER];
        // The voice goes into its bus at its gain, and into the room at half of that gain.
        // This is true from the first frame of the voice, because the voice starts at its gains.
        let voice = play_level(&mut mixer, 0.4, sending(straight, room));
        let out = mix_left(&mut mixer, 480, 48_000);
        assert!(
            out.iter().all(|sample| (sample - 0.6).abs() < 1e-6),
            "{}",
            out[0]
        );
        close(&heard_on(&mut mixer, &all), &[0.4, 0.2, 0.0, 0.6]);
        // This is true whatever the voice plays: a stream behaves like a clip.
        mixer.queue(AudioCommand::Stop(voice));
        mix_left(&mut mixer, 480, 48_000);
        let (writer, reader) = crate::stream::channel(48_000, 1);
        writer.write(&vec![0.4; 20_000]);
        let stream = VoiceId::new();
        mixer.queue(AudioCommand::PlayStream {
            id: stream,
            reader,
            position: VoicePosition::Fixed,
            gain: 1.0,
            bus: straight,
            priority: Priority::NORMAL,
            pitch: 1.0,
            sound: None,
            fade_in: 0.0,
            attenuation: None,
            occlusion: 0.0,
            obstruction: 0.0,
            send: Some(VoiceSend::new(hall, 0.25)),
        });
        close(&heard_on(&mut mixer, &all), &[0.4, 0.0, 0.1, 0.5]);
        mixer.queue(AudioCommand::Stop(stream));
        mix_left(&mut mixer, 480, 48_000);

        // The position of the voice in the world is the position from which both buses hear the voice.
        // The voice is straight ahead, so half of its power goes to each side of each bus.
        let ahead = Playback {
            position: VoicePosition::Spatial(AHEAD),
            attenuation: Some(Attenuation::linear(200.0)),
            ..sending(straight, room)
        };
        let voice = play_level(&mut mixer, 0.8, ahead);
        close(
            &heard_on(&mut mixer, &[straight, room]),
            &[centred(0.4), centred(0.2)],
        );
        mixer.queue(AudioCommand::Stop(voice));
        mix_left(&mut mixer, 480, 48_000);

        // When a voice sends to the bus that it plays into, the voice is in that bus twice.
        // When the gain of the send is not a number, nothing of the voice is sent.
        let voice = play_level(&mut mixer, 0.4, sending(straight, straight));
        close(&heard_on(&mut mixer, &all), &[0.6, 0.0, 0.0, 0.6]);
        mixer.queue(AudioCommand::Stop(voice));
        mix_left(&mut mixer, 480, 48_000);
        let unsaid = Playback {
            send: Some(VoiceSend::new(room, f32::NAN)),
            ..sending(straight, room)
        };
        let voice = play_level(&mut mixer, 0.4, unsaid);
        close(&heard_on(&mut mixer, &all), &[0.4, 0.0, 0.0, 0.4]);
        // When the voice is given a send to a bus that exists, the voice comes into the room from nothing, a little more at each frame.
        let said = Some(VoiceSend::new(room, 0.5));
        mixer.queue(AudioCommand::SetVoiceSend(voice, said));
        let out = mix_left(&mut mixer, 480, 48_000);
        assert!(largest_step(0.4, &out) < 0.002);
        assert!(out[100] > 0.4 && out[100] < 0.6, "{}", out[100]);
        assert!(out[239..].iter().all(|sample| (sample - 0.6).abs() < 1e-6));
    }

    #[test]
    fn being_obstructed_takes_off_what_comes_straight_and_nothing_off_what_is_sent() {
        let near = |heard: f32, expected: f32| {
            assert!(
                (heard / expected - 1.0).abs() < 1e-4,
                "{heard}, not {expected}"
            );
        };
        // A voice that has only high frequencies plays at level 0.4.
        // The voice is obstructed by `obstruction` and occluded by `occlusion`.
        // The result is what is left of the direct sound of the voice, and what is left of the voice in the room.
        // The voice sends half of itself to the room.
        let left_of = |obstruction: f32, occlusion: f32| {
            let (mut mixer, straight, room, _) = with_rooms();
            let playback = Playback {
                looping: true,
                gain: 0.4,
                obstruction,
                occlusion,
                ..sending(straight, room)
            };
            play_with(&mut mixer, all_top(), playback);
            mix_left(&mut mixer, 2400, 48_000);
            let heard = heard_on(&mut mixer, &[straight, room]);
            (heard[0], heard[1])
        };

        // The voice is in plain view: it is not obstructed and not occluded.
        // The voice goes to both buses without any change.
        let (straight, room) = left_of(0.0, 0.0);
        assert_eq!((straight, room), (0.4, 0.2));
        // The voice is obstructed.
        // The direct sound keeps half of itself, and only what a cutoff of 1500 Hz leaves of its high frequencies.
        // The room gets all of the sound.
        let (straight, room) = left_of(1.0, 0.0);
        near(straight, 0.4 * 0.5 * top_left_by(1500.0));
        assert_eq!(room, 0.2);
        // The voice is half obstructed.
        // The values are half-way to the values of a fully obstructed voice.
        // The cutoff is half-way in octaves.
        let (straight, room) = left_of(0.5, 0.0);
        let half_way = (20_000.0f32 * 1500.0).sqrt();
        near(straight, 0.4 * 0.75 * top_left_by(half_way));
        assert_eq!(room, 0.2);
        // The voice is occluded.
        // Both buses get a third of the voice, and only what is under 800 Hz.
        let (straight, room) = left_of(0.0, 1.0);
        near(straight, 0.4 * 0.3 * top_left_by(800.0));
        near(room, 0.2 * 0.3 * top_left_by(800.0));
        // The voice is obstructed and occluded.
        // The obstruction and the occlusion both dull the direct sound.
        // The octaves that the occlusion removes are counted below the cutoff of the obstruction.
        // Only the occlusion dulls the sent sound.
        let (straight, room) = left_of(1.0, 1.0);
        near(
            straight,
            0.4 * 0.3 * 0.5 * top_left_by(800.0 * 1500.0 / 20_000.0),
        );
        near(room, 0.2 * 0.3 * top_left_by(800.0));

        // Obstruction does what the mixer is told that obstruction does.
        let (mut mixer, straight, room, _) = with_rooms();
        let obstructed = Playback {
            obstruction: 1.0,
            ..sending(straight, room)
        };
        play_level(&mut mixer, 0.4, obstructed);
        close(&heard_on(&mut mixer, &[straight, room]), &[0.2, 0.2]);
        mixer.queue(AudioCommand::SetObstruction(Muffling {
            gain: 0.25,
            cutoff: f32::INFINITY,
        }));
        mix_left(&mut mixer, 480, 48_000);
        close(&heard_on(&mut mixer, &[straight, room]), &[0.1, 0.2]);
        // A voice that has no send is obstructed in the same way.
        let (mut mixer, straight, room, _) = with_rooms();
        let alone = Playback {
            bus: straight,
            obstruction: 1.0,
            ..Playback::default()
        };
        play_level(&mut mixer, 0.4, alone);
        close(&heard_on(&mut mixer, &[straight, room]), &[0.2, 0.0]);
    }

    #[test]
    fn a_voice_gets_to_being_obstructed_in_its_own_time_and_what_it_sends_does_not_move() {
        let (mut mixer, straight, room, _) = with_rooms();
        // The room is not heard here.
        // The output is only the direct sound.
        mixer.control.set_bus_gain(room, 0.0);
        let voice = play_level(&mut mixer, 0.4, sending(straight, room));
        mix_left(&mut mixer, 480, 48_000);
        mixer.queue(AudioCommand::SetVoiceObstruction(voice, 1.0));
        // The change takes a tenth of a second, from all of the sound to half of the sound.
        let heard = mix_by(&mut mixer, 512, 8192);
        assert!(largest_step(0.4, &heard) < 0.001);
        for (frame, &sample) in heard.iter().enumerate() {
            let along = ((frame + 1) as f32 / 4800.0).min(1.0);
            let expected = 0.4 * (1.0 - 0.5 * along);
            assert!((sample - expected).abs() < 3e-3, "{sample} at {frame}");
        }
        assert!(heard[4900..].iter().all(|s| (s - 0.2).abs() < 1e-5));
        // A value above full obstruction counts as full obstruction.
        // The voice does not go further from plain view than full obstruction, however long the value stays there.
        // A value that is not a number counts as no obstruction at all, and leaves nothing behind.
        let settled = |mixer: &mut TestMixer| mix_left(mixer, 5000, 48_000)[4999];
        mixer.queue(AudioCommand::SetVoiceObstruction(voice, 7.0));
        assert!((settled(&mut mixer) - 0.2).abs() < 1e-5);
        mix_left(&mut mixer, 48_000, 48_000);
        mixer.queue(AudioCommand::SetVoiceObstruction(voice, 0.0));
        assert!((settled(&mut mixer) - 0.4).abs() < 1e-5);
        mixer.queue(AudioCommand::SetVoiceObstruction(voice, 1.0));
        settled(&mut mixer);
        mixer.queue(AudioCommand::SetVoiceObstruction(voice, f32::NAN));
        assert!((settled(&mut mixer) - 0.4).abs() < 1e-5);
        mixer.queue(AudioCommand::SetVoiceObstruction(voice, 1.0));
        assert!((settled(&mut mixer) - 0.2).abs() < 1e-5);
        mixer.queue(AudioCommand::SetVoiceObstruction(voice, 0.0));
        settled(&mut mixer);

        // Only the room is heard here.
        // Nothing in the room changes while the voice goes behind the thing that obstructs the voice, and comes out again.
        let (mut mixer, straight, room, _) = with_rooms();
        mixer.control.set_bus_gain(straight, 0.0);
        let voice = play_level(&mut mixer, 0.4, sending(straight, room));
        mix_left(&mut mixer, 480, 48_000);
        for amount in [1.0, 0.0] {
            mixer.queue(AudioCommand::SetVoiceObstruction(voice, amount));
            let heard = mix_by(&mut mixer, 512, 6144);
            assert!(heard.iter().all(|s| (s - 0.2).abs() < 1e-6), "{amount}");
        }
        // The voice is in plain view again, and has no send.
        // The mixer mixes the voice like a voice that was always in plain view and never had a send.
        mixer.queue(AudioCommand::SetVoiceSend(voice, None));
        mix_left(&mut mixer, 480, 48_000);
        mix_left(&mut mixer, 480, 48_000);
        let held = &mixer.mixer.voices[0];
        assert!(held.dulling.idle() && held.send.is_none() && held.leaving.is_none());
    }

    #[test]
    fn a_voice_changes_where_it_sends_without_a_jump() {
        let (mut mixer, straight, room, hall) = with_rooms();
        let all = [straight, room, hall];
        let voice = play_level(&mut mixer, 0.4, sending(straight, room));
        mix_left(&mut mixer, 480, 48_000);

        // The voice changes from one room to another room.
        // The voice goes out of the first room while the voice comes into the second room.
        // The sum of the two rooms is equal to one room alone.
        mixer.queue(AudioCommand::SetVoiceSend(
            voice,
            Some(VoiceSend::new(hall, 0.5)),
        ));
        mixer.control.profile();
        let out = mix_left(&mut mixer, 480, 48_000);
        assert!(out.iter().all(|sample| (sample - 0.6).abs() < 1e-5));
        let profile = mixer.control.profile();
        assert!(
            (bus_in(&profile, room).peak.0 - 0.2).abs() < 0.002,
            "it was there"
        );
        close(&heard_on(&mut mixer, &all), &[0.4, 0.0, 0.2]);

        // The voice sends to the same room at another gain.
        // The gain moves smoothly to the new value, like any gain.
        mixer.queue(AudioCommand::SetVoiceSend(
            voice,
            Some(VoiceSend::new(hall, 1.0)),
        ));
        let out = mix_left(&mut mixer, 480, 48_000);
        assert!(largest_step(0.6, &out) < 0.002);
        assert!(out[100] > 0.6 && out[100] < 0.8);
        assert!(out[239..].iter().all(|sample| (sample - 0.8).abs() < 1e-6));
        close(&heard_on(&mut mixer, &all), &[0.4, 0.0, 0.4]);

        // The voice now sends to no room.
        // The voice goes out of the room over a few frames, not all at once.
        mixer.queue(AudioCommand::SetVoiceSend(voice, None));
        let out = mix_left(&mut mixer, 480, 48_000);
        assert!(largest_step(0.8, &out) < 0.002);
        assert!(out[239..].iter().all(|sample| (sample - 0.4).abs() < 1e-6));
        close(&heard_on(&mut mixer, &all), &[0.4, 0.0, 0.0]);
        // The voice sent to no room, and now sends to a room.
        // The voice comes into the room from nothing.
        mixer.queue(AudioCommand::SetVoiceSend(
            voice,
            Some(VoiceSend::new(room, 0.5)),
        ));
        let out = mix_left(&mut mixer, 480, 48_000);
        assert!(largest_step(0.4, &out) < 0.002);
        assert!(out[239..].iter().all(|sample| (sample - 0.6).abs() < 1e-6));
        close(&heard_on(&mut mixer, &all), &[0.4, 0.2, 0.0]);

        // When the voice is stopped, the voice becomes silent everywhere within the few frames that a stop takes.
        mixer.queue(AudioCommand::Stop(voice));
        let out = mix_left(&mut mixer, 480, 48_000);
        assert!(largest_step(0.6, &out) < 0.004);
        assert!(out[239..].iter().all(|&sample| sample == 0.0));
        close(&heard_on(&mut mixer, &all), &[0.0, 0.0, 0.0]);
    }

    #[test]
    fn what_is_sent_to_a_bus_that_goes_is_sent_nowhere() {
        let (mut mixer, straight, room, hall) = with_rooms();
        let voice = play_level(&mut mixer, 0.4, sending(straight, room));
        close(&heard_on(&mut mixer, &[straight, room]), &[0.4, 0.2]);
        // The room is removed.
        // The sound that was sent to the room is not heard through the master in place of the room.
        mixer.control.remove_bus(room).unwrap();
        mix_left(&mut mixer, 480, 48_000);
        close(
            &heard_on(&mut mixer, &[straight, BusId::MASTER]),
            &[0.4, 0.4],
        );
        // The sound is also not heard through any new bus that takes the place of the room.
        let after = mixer.control.create_bus(BusId::MASTER).unwrap();
        assert_eq!(after.slot(), room.slot());
        close(&heard_on(&mut mixer, &[after, BusId::MASTER]), &[0.0, 0.4]);
        assert!(mixer.mixer.voices[0].send.is_none());

        // A voice that is told to send to a removed bus sends to no bus.
        // A voice that starts with a send to a removed bus also sends to no bus.
        mixer.queue(AudioCommand::SetVoiceSend(
            voice,
            Some(VoiceSend::new(room, 0.5)),
        ));
        close(&heard_on(&mut mixer, &[after, BusId::MASTER]), &[0.0, 0.4]);
        mixer.queue(AudioCommand::Stop(voice));
        mix_left(&mut mixer, 480, 48_000);
        play_level(&mut mixer, 0.4, sending(straight, room));
        close(&heard_on(&mut mixer, &[after, BusId::MASTER]), &[0.0, 0.4]);

        // If a bus is removed while the voice is leaving that bus, the voice leaves that bus at once.
        let (mut mixer, straight, room, _) = with_rooms();
        let voice = play_level(&mut mixer, 0.4, sending(straight, room));
        mix_left(&mut mixer, 480, 48_000);
        mixer.queue(AudioCommand::SetVoiceSend(
            voice,
            Some(VoiceSend::new(hall, 0.5)),
        ));
        mixer.control.remove_bus(room).unwrap();
        // (This is true even if another bus takes the place of the old bus before the next buffer.
        // The sound that was leaving the old bus does not go into the new bus.)
        let after = mixer.control.create_bus(BusId::MASTER).unwrap();
        assert_eq!(after.slot(), room.slot());
        mixer.control.profile();
        let out = mix_left(&mut mixer, 480, 48_000);
        assert!(out[239..].iter().all(|sample| (sample - 0.6).abs() < 1e-6));
        assert_eq!(bus_in(&mixer.control.profile(), after).peak, (0.0, 0.0));
        assert!(mixer.mixer.voices[0].leaving.is_none());
    }

    #[test]
    fn a_voice_counts_for_what_is_heard_of_it_straight_or_sent() {
        let (mut mixer, straight, room, _) = with_rooms();
        mixer.control.set_bus_voice_limit(BusId::MASTER, Some(1));
        // No direct sound of the voice is heard.
        // The voice is heard only through its room, and the voice takes its place for this reason.
        mixer.queue(AudioCommand::SetObstruction(Muffling {
            gain: 0.0,
            cutoff: f32::INFINITY,
        }));
        let obstructed = Playback {
            obstruction: 1.0,
            priority: Priority::HIGH,
            ..sending(straight, room)
        };
        let by_its_room = play_level(&mut mixer, 0.4, obstructed);
        let quiet = play_level(&mut mixer, 0.1, Playback::default());
        close(
            &heard_on(&mut mixer, &[straight, room, BusId::MASTER]),
            &[0.0, 0.2, 0.2],
        );
        assert_eq!(mixer.control.audible_voice_count(), 1);

        // A voice that is not heard sends nothing.
        // When the voice is heard again, the voice comes back into both of its buses from silence.
        mixer.queue(AudioCommand::SetVoicePriority(quiet, Priority::HIGHEST));
        mix_left(&mut mixer, 480, 48_000);
        close(
            &heard_on(&mut mixer, &[straight, room, BusId::MASTER]),
            &[0.0, 0.0, 0.1],
        );
        mixer.queue(AudioCommand::Stop(quiet));
        mixer.queue(AudioCommand::SetVoiceObstruction(by_its_room, 0.0));
        mixer.queue(AudioCommand::SetObstruction(Muffling::OBSTRUCTION));
        let out = mix_left(&mut mixer, 480, 48_000);
        assert!(largest_step(0.1, &out) < 0.004);
        mix_left(&mut mixer, 9600, 48_000);
        close(
            &heard_on(&mut mixer, &[straight, room, BusId::MASTER]),
            &[0.4, 0.2, 0.6],
        );

        // A voice that has no direct sound and no send takes no place.
        let (mut mixer, straight, room, _) = with_rooms();
        mixer.control.set_bus_voice_limit(BusId::MASTER, Some(1));
        mixer.queue(AudioCommand::SetObstruction(Muffling {
            gain: 0.0,
            cutoff: f32::INFINITY,
        }));
        let silent = Playback {
            bus: straight,
            obstruction: 1.0,
            priority: Priority::HIGH,
            ..Playback::default()
        };
        play_level(&mut mixer, 0.4, silent);
        play_level(&mut mixer, 0.1, Playback::default());
        close(
            &heard_on(&mut mixer, &[straight, room, BusId::MASTER]),
            &[0.0, 0.0, 0.1],
        );
    }

    #[test]
    fn a_voice_that_was_never_heard_comes_into_the_bus_it_sends_to_from_silence() {
        let (mut mixer, straight, room, _) = with_rooms();
        mixer.control.set_bus_voice_limit(BusId::MASTER, Some(1));
        let first = Playback {
            priority: Priority::HIGH,
            ..Playback::default()
        };
        let loud = play_level(&mut mixer, 0.5, first);
        // The voice started when there was no place for it.
        // The voice has sent nothing yet.
        play_level(&mut mixer, 0.4, sending(straight, room));
        assert_eq!(mix_left(&mut mixer, 480, 48_000), [0.5; 480]);
        // Now there is a place for the voice.
        // The voice comes into both of its buses a little more at each frame.
        // The voice does not come in all at once, in the middle of its sound, at the gains that it would have had.
        mixer.queue(AudioCommand::Stop(loud));
        let out = mix_left(&mut mixer, 480, 48_000);
        assert!(
            largest_step(0.5, &out) < 0.004,
            "{}",
            largest_step(0.5, &out)
        );
        assert!(out[239..].iter().all(|sample| (sample - 0.6).abs() < 1e-6));
    }

    #[test]
    fn what_a_voice_sends_is_no_longer_dulled_once_the_voice_is_in_plain_view() {
        // The length of the block over which the voice comes back does not matter.
        // At the end of the block, the filter of the sent sound is open, exact to the bit.
        // The filter of the direct sound is open in the same way.
        for frames in [33, 64, 480, 500, 1000, 4096] {
            let (mut mixer, straight, room, _) = with_rooms();
            let hidden = Playback {
                looping: true,
                gain: 0.4,
                occlusion: 1.0,
                ..sending(straight, room)
            };
            let voice = play_with(&mut mixer, all_top(), hidden);
            mix_left(&mut mixer, frames, 48_000);
            let held = &mixer.mixer.voices[0];
            assert!(held.send_dulling.pace < 1.0, "{frames}");
            assert_eq!(held.send_dulling.pace, held.send_dulling.target, "{frames}");
            mixer.queue(AudioCommand::SetVoiceOcclusion(voice, 0.0));
            // The voice takes a tenth of a second to come out, and then one block to settle.
            mix_left(&mut mixer, 4800, 48_000);
            mix_left(&mut mixer, frames, 48_000);
            let held = &mixer.mixer.voices[0];
            assert!(held.send_dulling.idle() && held.dulling.idle(), "{frames}");
            close(&heard_on(&mut mixer, &[straight, room]), &[0.4, 0.2]);
        }
    }

    #[test]
    fn what_a_voice_sends_fades_with_it() {
        let (mut mixer, straight, room, _) = with_rooms();
        mixer.control.set_bus_gain(straight, 0.0);
        let fading = Playback {
            fade_in: 0.125,
            ..sending(straight, room)
        };
        let voice = play_level(&mut mixer, 0.4, fading);
        let heard = mix_by(&mut mixer, 512, 6144);
        assert!(heard[0] < 0.001);
        for (frame, &sample) in heard.iter().enumerate() {
            let expected = 0.2 * fade_at((frame + 1) as f64 / 6000.0);
            assert!((sample - expected).abs() < 1e-3, "{sample} at {frame}");
        }
        mixer.queue(AudioCommand::FadeOut(voice, 0.125));
        let heard = mix_by(&mut mixer, 512, 6144);
        for (frame, &sample) in heard.iter().enumerate() {
            let expected = 0.2 * fade_at(1.0 - (frame + 1) as f64 / 6000.0);
            assert!((sample - expected).abs() < 1e-3, "{sample} at {frame}");
        }
        assert!(!mixer.has_voice(voice));
    }

    #[test]
    fn an_emitter_says_how_obstructed_its_voices_are_and_where_they_send() {
        let (mut mixer, straight, room, hall) = with_rooms();
        let all = [straight, room, hall];
        let event = |mixer: &mut TestMixer, send: Option<VoiceSend>| {
            mixer.control.create_event(Event {
                bus: straight,
                looping: true,
                gain: 0.25,
                send,
                ..Event::new([constant_clip(1.0, 1000, 48_000)])
            })
        };
        let anywhere = event(&mut mixer, None);
        let in_the_hall = event(&mut mixer, Some(VoiceSend::new(hall, 0.5)));
        let thing = mixer.control.create_emitter(AT_THE_LEFT_EAR);
        let other = mixer.control.create_emitter(AT_THE_LEFT_EAR);

        // Until the emitter says where to send, a voice on the emitter sends where its event says, or sends nowhere.
        post_on(&mut mixer, thing, anywhere);
        post_on(&mut mixer, thing, in_the_hall);
        post_on(&mut mixer, other, anywhere);
        close(&heard_on(&mut mixer, &all), &[0.75, 0.0, 0.125]);
        // The emitter says where to send.
        // The voices that had nowhere to send now send where the emitter says.
        // The voice whose event says where to send keeps the send of its event.
        let into_the_room = Some(VoiceSend::new(room, 1.0));
        mixer.control.set_emitter_send(thing, into_the_room);
        mix_left(&mut mixer, 480, 48_000);
        close(&heard_on(&mut mixer, &all), &[0.75, 0.25, 0.125]);
        // A voice that is posted on the emitter from now on also sends where the emitter says.
        // No other voice does.
        post_on(&mut mixer, thing, anywhere);
        post(&mut mixer, anywhere);
        close(&heard_on(&mut mixer, &all), &[1.25, 0.5, 0.125]);
        // A voice whose event says where to send, and that is posted on the emitter now, still sends where its event says.
        let said = post_on(&mut mixer, thing, in_the_hall);
        close(&heard_on(&mut mixer, &all), &[1.5, 0.5, 0.25]);
        mixer.queue(AudioCommand::Stop(said));
        mix_left(&mut mixer, 480, 48_000);
        mixer.control.set_emitter_send(thing, None);
        mix_left(&mut mixer, 480, 48_000);
        close(&heard_on(&mut mixer, &all), &[1.25, 0.0, 0.125]);

        // When the emitter is obstructed, all the voices of the emitter become obstructed, each one in its own time.
        // The voices that are posted on the emitter after that are obstructed from their first frame.
        mixer.control.set_emitter_obstruction(thing, 1.0);
        mix_left(&mut mixer, 9600, 48_000);
        // (Three of the five voices are on the emitter. Half of each of these three voices is heard as direct sound.)
        close(&heard_on(&mut mixer, &all), &[0.875, 0.0, 0.125]);
        post_on(&mut mixer, thing, anywhere);
        mixer.control.profile();
        let out = mix_left(&mut mixer, 480, 48_000);
        assert!(out[0] < 1.1, "{}", out[0]);
        mix_left(&mut mixer, 480, 48_000);
        close(&heard_on(&mut mixer, &all), &[1.0, 0.0, 0.125]);

        // An emitter that is removed has no more effect.
        // An emitter that nobody listens to keeps what it is told.
        mixer.control.remove_emitter(thing);
        mixer.control.set_emitter_obstruction(thing, 0.0);
        mixer.control.set_emitter_send(thing, into_the_room);
        mix_left(&mut mixer, 9600, 48_000);
        close(&heard_on(&mut mixer, &all), &[1.0, 0.0, 0.125]);
        let (_, mut control) = Mixer::new();
        control.detach();
        let quiet = control.create_emitter(AT_THE_LEFT_EAR);
        control.set_emitter_obstruction(quiet, 0.75);
        control.set_emitter_send(quiet, into_the_room);
        let kept = control.emitters.get(quiet).unwrap();
        assert_eq!((kept.obstruction, kept.send), (0.75, into_the_room));
        assert_eq!(control.pending_command_count(), 0);
    }

    /// How much of a bus that stops passes at `frame`, a frame of the block in which the bus stops, at 48 kHz.
    /// The bus takes 240 frames to stop.
    fn stopping(frame: usize) -> f32 {
        1.0 - ((frame + 1) as f32 / 240.0).min(1.0)
    }

    /// How much of a bus that comes back passes at `frame`, a frame of the block in which the bus comes back.
    fn starting(frame: usize) -> f32 {
        ((frame + 1) as f32 / 240.0).min(1.0)
    }

    #[test]
    fn a_voice_on_a_paused_bus_waits_at_its_frame_and_continues_from_it() {
        let mut mixer = TestMixer::new();
        let world = mixer.control.create_bus(BusId::MASTER).unwrap();
        let on_world = Playback {
            bus: world,
            ..Playback::default()
        };
        let voice = play_with(&mut mixer, ramp_clip(4800), on_world);
        let frame = |n: usize| n as f32 / 4800.0;
        let out = mix_left(&mut mixer, 480, 48_000);
        assert!(out.iter().enumerate().all(|(n, &s)| s == frame(n)));

        // The bus takes five milliseconds to stop, which are 240 frames.
        // The voice plays these 240 frames, and they go down to silence.
        mixer.control.set_bus_paused(world, true);
        assert!(mixer.control.is_bus_paused(world));
        let out = mix_left(&mut mixer, 480, 48_000);
        for (n, &heard) in out.iter().enumerate() {
            let expected = if n < 240 {
                frame(480 + n) * stopping(n)
            } else {
                0.0
            };
            assert_eq!(heard, expected, "frame {n}");
        }

        // Then nothing is heard, for as long as the pause lasts, and the voice is still there.
        for _ in 0..20 {
            assert!(mix_left(&mut mixer, 480, 48_000).iter().all(|&s| s == 0.0));
        }
        assert!(mixer.has_voice(voice));
        assert_eq!(mixer.control.audible_voice_count(), 0);

        // The voice continues from the frame after the last frame that it played, and no frame is lost.
        mixer.control.set_bus_paused(world, false);
        assert!(!mixer.control.is_bus_paused(world));
        let out = mix_left(&mut mixer, 480, 48_000);
        for (n, &heard) in out.iter().enumerate() {
            assert_eq!(heard, frame(720 + n) * starting(n), "frame {n}");
        }
        assert_eq!(mixer.control.audible_voice_count(), 1);
        let out = mix_left(&mut mixer, 480, 48_000);
        assert!(out.iter().enumerate().all(|(n, &s)| s == frame(1200 + n)));
    }

    #[test]
    fn a_paused_bus_does_not_hold_the_other_buses() {
        let mut mixer = TestMixer::new();
        let world = mixer.control.create_bus(BusId::MASTER).unwrap();
        let menu = mixer.control.create_bus(BusId::MASTER).unwrap();
        play_constant(&mut mixer, 0.5, world);
        play_constant(&mut mixer, 0.25, menu);
        assert_eq!(mix_left(&mut mixer, 480, 48_000), [0.75; 480]);

        // The sound goes down to what the other bus plays, with no jump.
        mixer.control.set_bus_paused(world, true);
        let out = mix_left(&mut mixer, 480, 48_000);
        assert!(largest_step(0.75, &out) < 0.003);
        assert!(out[239..].iter().all(|&s| s == 0.25));
        assert_eq!(mix_left(&mut mixer, 9600, 48_000), [0.25; 9600]);
        assert!(!mixer.control.is_bus_paused(menu));
        assert!(!mixer.control.is_bus_paused(BusId::MASTER));

        // And the sound comes back with no jump.
        mixer.control.set_bus_paused(world, false);
        let out = mix_left(&mut mixer, 480, 48_000);
        assert!(largest_step(0.25, &out) < 0.003);
        assert!(out[239..].iter().all(|&s| s == 0.75));
    }

    #[test]
    fn a_pause_holds_the_buses_that_play_into_the_paused_bus() {
        let mut mixer = TestMixer::new();
        let world = mixer.control.create_bus(BusId::MASTER).unwrap();
        let steps = mixer.control.create_bus(world).unwrap();
        let on_steps = Playback {
            bus: steps,
            ..Playback::default()
        };
        play_with(&mut mixer, ramp_clip(48_000), on_steps);
        play_constant(&mut mixer, 0.25, BusId::MASTER);
        let frame = |n: usize| n as f32 / 48_000.0;
        mix_left(&mut mixer, 480, 48_000);

        mixer.control.set_bus_paused(world, true);
        let out = mix_left(&mut mixer, 480, 48_000);
        assert!(largest_step(0.25 + frame(479), &out) < 0.003);
        assert!(out[239..].iter().all(|&s| s == 0.25));
        // Half way through the stop, half of the inner bus passes into the outer bus, which also stops, and half of the outer bus passes into the master.
        assert_eq!(out[119], 0.25 + frame(480 + 119) * 0.125);
        // The program did not put the inner bus on pause itself.
        assert!(!mixer.control.is_bus_paused(steps));

        // The inner bus is put on pause too, and then the pause of the outer bus ends: the inner bus is still held.
        mixer.control.set_bus_paused(steps, true);
        mixer.control.set_bus_paused(world, false);
        assert_eq!(mix_left(&mut mixer, 960, 48_000), [0.25; 960]);

        // The voice played 480 frames, and then 240 frames more while its bus stopped.
        mixer.control.set_bus_paused(steps, false);
        let out = mix_left(&mut mixer, 480, 48_000);
        assert!(largest_step(0.25, &out) < 0.003);
        assert_eq!(out[240], 0.25 + frame(720 + 240));
    }

    #[test]
    fn the_master_can_be_paused() {
        let mut mixer = TestMixer::new();
        let world = mixer.control.create_bus(BusId::MASTER).unwrap();
        play_constant(&mut mixer, 0.5, world);
        play_constant(&mut mixer, 0.25, BusId::MASTER);
        // A device with one channel, and then a device with six channels.
        for channels in [1, 6] {
            let mut out = vec![0.0; 480 * channels];
            mixer.fill_buffer(&mut out, channels as u16, 48_000);
            assert!(out.iter().all(|&s| s == 0.75));

            mixer.control.set_bus_paused(BusId::MASTER, true);
            // The buffer is not empty when the mixer gets it.
            out.fill(9.0);
            mixer.fill_buffer(&mut out, channels as u16, 48_000);
            let left: Vec<f32> = out.chunks(channels).map(|frame| frame[0]).collect();
            // The bus under the master stops with the master, so its sound goes down faster at first, but still with no jump.
            assert!(largest_step(0.75, &left) < 0.008);
            assert!(out[239 * channels..].iter().all(|&s| s == 0.0));
            out.fill(9.0);
            mixer.fill_buffer(&mut out, channels as u16, 48_000);
            assert!(out.iter().all(|&s| s == 0.0));
            assert_eq!(mixer.active_voice_count(), 2);

            mixer.control.set_bus_paused(BusId::MASTER, false);
            mixer.fill_buffer(&mut out, channels as u16, 48_000);
            let left: Vec<f32> = out.chunks(channels).map(|frame| frame[0]).collect();
            assert!(largest_step(0.0, &left) < 0.008);
            assert!(out[239 * channels..].iter().all(|&s| s == 0.75));
        }
    }

    #[test]
    fn a_pause_that_changes_nothing_is_not_heard() {
        let mut mixer = TestMixer::new();
        let world = mixer.control.create_bus(BusId::MASTER).unwrap();
        play_constant(&mut mixer, 0.5, world);
        assert_eq!(mix_left(&mut mixer, 480, 48_000), [0.5; 480]);

        // The end of a pause, for a bus that was not on pause.
        mixer.control.set_bus_paused(world, false);
        assert_eq!(mix_left(&mut mixer, 480, 48_000), [0.5; 480]);
        // A pause that ends before the audio thread has seen it.
        mixer.control.set_bus_paused(world, true);
        mixer.control.set_bus_paused(world, false);
        assert_eq!(mix_left(&mut mixer, 480, 48_000), [0.5; 480]);

        // Two pauses are one pause, and one call ends it.
        mixer.control.set_bus_paused(world, true);
        mixer.control.set_bus_paused(world, true);
        mix_left(&mut mixer, 480, 48_000);
        mixer.control.set_bus_paused(world, true);
        assert_eq!(mix_left(&mut mixer, 480, 48_000), [0.0; 480]);
        mixer.control.set_bus_paused(world, false);
        assert_eq!(mix_left(&mut mixer, 480, 48_000)[239..], [0.5; 241]);

        // A bus that does not exist cannot be on pause.
        let gone = mixer.control.create_bus(BusId::MASTER).unwrap();
        mixer.control.set_bus_paused(gone, true);
        assert!(mixer.control.is_bus_paused(gone));
        mixer.control.remove_bus(gone).unwrap();
        assert!(!mixer.control.is_bus_paused(gone));
        let pending = mixer.control.pending_command_count();
        mixer.control.set_bus_paused(gone, true);
        assert!(!mixer.control.is_bus_paused(gone));
        assert_eq!(mixer.control.pending_command_count(), pending);
    }

    #[test]
    fn a_pause_that_ends_before_the_bus_has_stopped_loses_no_frame() {
        let mut mixer = TestMixer::new();
        let world = mixer.control.create_bus(BusId::MASTER).unwrap();
        let on_world = Playback {
            bus: world,
            ..Playback::default()
        };
        play_with(&mut mixer, ramp_clip(4800), on_world);
        let frame = |n: usize| n as f32 / 4800.0;
        mix_left(&mut mixer, 240, 48_000);

        mixer.control.set_bus_paused(world, true);
        let out = mix_left(&mut mixer, 240, 48_000);
        assert!(
            out.iter()
                .enumerate()
                .all(|(n, &s)| s == frame(240 + n) * stopping(n))
        );
        mixer.control.set_bus_paused(world, false);
        let out = mix_left(&mut mixer, 240, 48_000);
        assert!(
            out.iter()
                .enumerate()
                .all(|(n, &s)| s == frame(480 + n) * starting(n))
        );
    }

    /// Mixes the same thing two times, in buffers of 240 frames, which is the time that a bus takes to stop.
    /// `set_up` starts the same sounds each time, and returns the bus to put on pause.
    /// The first time, there is no pause.
    /// The second time, the bus is put on pause after eight buffers, for the time of twenty buffers.
    /// Returns what the listener hears the first time, and what the listener hears the second time without the silence of the pause.
    /// In the returned buffers, the pause starts at frame 1920 and ends at frame 2160.
    fn with_and_without_a_pause(set_up: impl Fn(&mut TestMixer) -> BusId) -> (Vec<f32>, Vec<f32>) {
        let mut plain = TestMixer::new();
        set_up(&mut plain);
        let straight: Vec<f32> = (0..40)
            .flat_map(|_| mix_left(&mut plain, 240, 48_000))
            .collect();

        let mut mixer = TestMixer::new();
        let bus = set_up(&mut mixer);
        let mut paused = Vec::new();
        for _ in 0..8 {
            paused.extend(mix_left(&mut mixer, 240, 48_000));
        }
        mixer.control.set_bus_paused(bus, true);
        paused.extend(mix_left(&mut mixer, 240, 48_000));
        for _ in 0..20 {
            assert!(mix_left(&mut mixer, 240, 48_000).iter().all(|&s| s == 0.0));
        }
        mixer.control.set_bus_paused(bus, false);
        for _ in 0..31 {
            paused.extend(mix_left(&mut mixer, 240, 48_000));
        }
        (straight, paused)
    }

    /// Checks that a sound that went through a pause is the sound that it is without the pause, with no frame lost.
    /// The only difference is that the sound goes down to silence before the pause, and comes up from silence after the pause.
    fn same_but_for_the_pause(straight: &[f32], paused: &[f32]) {
        assert_eq!(straight.len(), paused.len());
        assert!(straight[2400..].iter().any(|&s| s.abs() > 0.01));
        for (n, (&plain, &heard)) in straight.iter().zip(paused).enumerate() {
            let level = match n {
                1920..2160 => stopping(n - 1920),
                2160..2400 => starting(n - 2160),
                _ => 1.0,
            };
            let expected = plain * level;
            assert!(
                (heard - expected).abs() < 1e-5,
                "frame {n}: {heard}, not {expected}"
            );
        }
    }

    #[test]
    fn a_voice_keeps_its_fade_its_pitch_and_its_place_through_a_pause() {
        let (straight, paused) = with_and_without_a_pause(|mixer| {
            let world = mixer.control.create_bus(BusId::MASTER).unwrap();
            // A sound at another sample rate, that loops, that is played higher, and that takes a long time to come in.
            // The two sounds together stay under full scale: over full scale, the mixer cuts what the device gets.
            let rising = Playback {
                bus: world,
                gain: 0.4,
                looping: true,
                pitch: 1.3,
                fade_in: 0.15,
                ..Playback::default()
            };
            play_with(mixer, sine_loop(7, 3000, 44_100), rising);
            // A sound that has a place, and that goes out over a long time.
            let leaving = Playback {
                bus: world,
                gain: 0.4,
                looping: true,
                position: VoicePosition::Spatial(Position::new(2.0, 1.0, 0.0)),
                ..Playback::default()
            };
            let voice = play_with(mixer, sine_loop(5, 1000, 48_000), leaving);
            mixer.control.fade_out(voice, 0.18);
            world
        });
        same_but_for_the_pause(&straight, &paused);
    }

    #[test]
    fn the_effects_of_a_paused_bus_keep_what_they_hold() {
        // A short sound, and then only what the effects make of it.
        let burst = || {
            Arc::new(Clip {
                samples: (0..600).map(|n| (n as f32 * 0.3).sin() * 0.5).collect(),
                sample_rate: 48_000,
                channels: 1,
            })
        };
        let (straight, paused) = with_and_without_a_pause(|mixer| {
            let world = mixer.control.create_bus(BusId::MASTER).unwrap();
            let echo = Delay {
                time: 0.05,
                feedback: 0.6,
                ..Delay::default()
            };
            mixer
                .control
                .add_effect(world, echo.into(), 48_000)
                .unwrap();
            mixer
                .control
                .add_effect(world, Reverb::default().into(), 48_000)
                .unwrap();
            let on_world = Playback {
                bus: world,
                ..Playback::default()
            };
            play_with(mixer, burst(), on_world);
            world
        });
        // The sound itself is over long before the pause: what comes back after the pause is echoes and reverberation.
        same_but_for_the_pause(&straight, &paused);

        // The effects did not run during the pause.
        let mut mixer = TestMixer::new();
        let world = mixer.control.create_bus(BusId::MASTER).unwrap();
        let watch = Watch::default();
        mixer
            .control
            .add_custom_effect(world, Box::new(watch.clone()))
            .unwrap();
        mix_left(&mut mixer, 480, 48_000);
        mixer.control.set_bus_paused(world, true);
        mix_left(&mut mixer, 480, 48_000);
        let blocks = watch.blocks.load(Ordering::Relaxed);
        assert_eq!(blocks, 2);
        mix_left(&mut mixer, 48_000, 48_000);
        assert_eq!(watch.blocks.load(Ordering::Relaxed), blocks);
        assert_eq!(watch.resets.load(Ordering::Relaxed), 0);
        mixer.control.set_bus_paused(world, false);
        mix_left(&mut mixer, 480, 48_000);
        assert_eq!(watch.blocks.load(Ordering::Relaxed), blocks + 1);
    }

    #[test]
    fn a_stream_on_a_paused_bus_is_not_read() {
        let mut mixer = TestMixer::new();
        let music = mixer.control.create_bus(BusId::MASTER).unwrap();
        let (writer, reader) = crate::stream::channel(48_000, 1);
        let voice = VoiceId::new();
        mixer.queue(AudioCommand::PlayStream {
            id: voice,
            reader,
            position: VoicePosition::Fixed,
            gain: 1.0,
            bus: music,
            priority: Priority::NORMAL,
            pitch: 1.0,
            sound: None,
            fade_in: 0.0,
            attenuation: None,
            occlusion: 0.0,
            obstruction: 0.0,
            send: None,
        });
        let frame = |n: usize| (n % 1000) as f32 / 1000.0;
        let ramp: Vec<f32> = (0..2000).map(frame).collect();
        writer.write(&ramp);
        writer.end();
        let out = mix_left(&mut mixer, 480, 48_000);
        assert!(out.iter().enumerate().all(|(n, &s)| s == frame(n)));

        mixer.control.set_bus_paused(music, true);
        let out = mix_left(&mut mixer, 480, 48_000);
        assert!(
            out[..240]
                .iter()
                .enumerate()
                .all(|(n, &s)| s == frame(480 + n) * stopping(n))
        );
        // The stream is long over by the clock, but the voice has not moved, so the voice is not finished.
        for _ in 0..10 {
            assert!(mix_left(&mut mixer, 480, 48_000).iter().all(|&s| s == 0.0));
        }
        assert!(mixer.has_voice(voice));

        mixer.control.set_bus_paused(music, false);
        let out = mix_left(&mut mixer, 480, 48_000);
        assert!(
            out.iter()
                .enumerate()
                .all(|(n, &s)| s == frame(720 + n) * starting(n))
        );
        let out = mix_left(&mut mixer, 1000, 48_000);
        assert!(
            out[..800]
                .iter()
                .enumerate()
                .all(|(n, &s)| s == frame(1200 + n))
        );
        assert!(out[800..].iter().all(|&s| s == 0.0));
        assert!(!mixer.has_voice(voice));
    }

    #[test]
    fn a_voice_started_on_a_paused_bus_starts_when_the_pause_ends() {
        let mut mixer = TestMixer::new();
        let world = mixer.control.create_bus(BusId::MASTER).unwrap();
        mixer.control.set_bus_paused(world, true);
        mix_left(&mut mixer, 480, 48_000);
        mix_left(&mut mixer, 480, 48_000);

        let on_world = Playback {
            bus: world,
            ..Playback::default()
        };
        let voice = play_with(&mut mixer, ramp_clip(4800), on_world);
        for _ in 0..20 {
            assert!(mix_left(&mut mixer, 480, 48_000).iter().all(|&s| s == 0.0));
        }
        assert!(mixer.has_voice(voice));

        // The voice starts at its first frame.
        mixer.control.set_bus_paused(world, false);
        let out = mix_left(&mut mixer, 480, 48_000);
        for (n, &heard) in out.iter().enumerate() {
            assert_eq!(heard, n as f32 / 4800.0 * starting(n), "frame {n}");
        }

        // The same is true on a bus that is made during the pause, under the paused bus.
        mixer.control.set_bus_paused(world, true);
        mix_left(&mut mixer, 480, 48_000);
        let steps = mixer.control.create_bus(world).unwrap();
        let on_steps = Playback {
            bus: steps,
            ..Playback::default()
        };
        play_with(&mut mixer, ramp_clip(4800), on_steps);
        assert_eq!(mix_left(&mut mixer, 480, 48_000), [0.0; 480]);
        mixer.control.set_bus_paused(world, false);
        let out = mix_left(&mut mixer, 480, 48_000);
        // The first voice is at frame 720, and the new voice is at its first frame.
        for (n, &heard) in out.iter().enumerate().skip(240) {
            assert_eq!(
                heard,
                (720 + n) as f32 / 4800.0 + n as f32 / 4800.0,
                "frame {n}"
            );
        }
    }

    #[test]
    fn a_voice_started_at_the_moment_of_a_pause_waits_from_its_first_frame() {
        // The pause and the new sound reach the audio thread in the same buffer: the pause first, or the sound first.
        for pause_first in [true, false] {
            let mut mixer = TestMixer::new();
            let world = mixer.control.create_bus(BusId::MASTER).unwrap();
            let on_world = Playback {
                bus: world,
                ..Playback::default()
            };
            play_constant(&mut mixer, 0.5, world);
            assert_eq!(mix_left(&mut mixer, 480, 48_000), [0.5; 480]);

            if pause_first {
                mixer.control.set_bus_paused(world, true);
            }
            let late = play_with(&mut mixer, ramp_clip(4800), on_world);
            if !pause_first {
                mixer.control.set_bus_paused(world, true);
            }
            // Only the sound that was already there is heard while the bus stops.
            let out = mix_left(&mut mixer, 480, 48_000);
            for (n, &heard) in out.iter().enumerate() {
                assert_eq!(heard, 0.5 * stopping(n), "frame {n}");
            }
            assert_eq!(mix_left(&mut mixer, 4800, 48_000), [0.0; 4800]);
            assert!(mixer.has_voice(late));

            // The new sound starts at its first frame when the pause ends.
            mixer.control.set_bus_paused(world, false);
            let out = mix_left(&mut mixer, 480, 48_000);
            for (n, &heard) in out.iter().enumerate() {
                let expected = (0.5 + n as f32 / 4800.0) * starting(n);
                assert_eq!(heard, expected, "frame {n}");
            }
        }

        // Such a sound that is stopped before the pause ends is never heard.
        let mut mixer = TestMixer::new();
        let world = mixer.control.create_bus(BusId::MASTER).unwrap();
        mix_left(&mut mixer, 480, 48_000);
        mixer.control.set_bus_paused(world, true);
        let late = play_constant(&mut mixer, 0.5, world);
        mixer.queue(AudioCommand::Stop(late));
        assert_eq!(mix_left(&mut mixer, 480, 48_000), [0.0; 480]);
        assert!(!mixer.has_voice(late));
    }

    #[test]
    fn a_voice_that_is_stopped_on_a_paused_bus_ends_at_once() {
        let mut mixer = TestMixer::new();
        let world = mixer.control.create_bus(BusId::MASTER).unwrap();
        let stopped = play_constant(&mut mixer, 0.5, world);
        let faded = play_constant(&mut mixer, 0.5, world);
        let already_fading = play_constant(&mut mixer, 0.5, world);
        let kept = play_constant(&mut mixer, 0.5, world);
        mixer.control.fade_out(already_fading, 0.1);
        mix_left(&mut mixer, 480, 48_000);
        mixer.control.set_bus_paused(world, true);
        mix_left(&mut mixer, 480, 48_000);
        mix_left(&mut mixer, 480, 48_000);
        assert_eq!(mixer.active_voice_count(), 4);

        // Nobody hears these voices, so there is nothing to fade.
        mixer.queue(AudioCommand::Stop(stopped));
        mixer.control.fade_out(faded, 10.0);
        assert!(mix_left(&mut mixer, 480, 48_000).iter().all(|&s| s == 0.0));
        assert!(!mixer.has_voice(stopped));
        assert!(!mixer.has_voice(faded));
        // A fade that started before the pause waits like everything else.
        mix_left(&mut mixer, 48_000, 48_000);
        assert!(mixer.has_voice(already_fading));
        assert!(mixer.has_voice(kept));

        // The fade continues after the pause: the voice has played 720 frames of the 4800 frames of its fade.
        mixer.control.set_bus_paused(world, false);
        let out = mix_left(&mut mixer, 3600, 48_000);
        assert!(largest_step(0.0, &out) < 0.006);
        assert!(out[3599] > 0.5, "{}", out[3599]);
        assert!(mixer.has_voice(already_fading));
        let out = mix_left(&mut mixer, 960, 48_000);
        assert_eq!(out[959], 0.5);
        assert!(!mixer.has_voice(already_fading));
        assert!(mixer.has_voice(kept));

        // The same is true when the pause and the fade out reach the audio thread together.
        let late = play_constant(&mut mixer, 0.25, world);
        mix_left(&mut mixer, 480, 48_000);
        mixer.control.set_bus_paused(world, true);
        mixer.control.fade_out(late, 10.0);
        let out = mix_left(&mut mixer, 480, 48_000);
        assert!(largest_step(0.75, &out) < 0.005);
        assert!(out[239..].iter().all(|&s| s == 0.0));
        assert!(!mixer.has_voice(late));
    }

    #[test]
    fn a_paused_voice_takes_no_room_among_the_voices_that_are_heard() {
        let mut mixer = TestMixer::new();
        mixer.control.set_bus_voice_limit(BusId::MASTER, Some(1));
        let world = mixer.control.create_bus(BusId::MASTER).unwrap();
        let menu = mixer.control.create_bus(BusId::MASTER).unwrap();
        let on = |bus| Playback {
            bus,
            ..Playback::default()
        };
        play_level(&mut mixer, 0.5, on(world));
        play_level(&mut mixer, 0.25, on(menu));
        // Only the louder voice is heard.
        assert_eq!(mix_left(&mut mixer, 480, 48_000), [0.5; 480]);

        // On pause, the louder voice leaves its room to the other voice.
        mixer.control.set_bus_paused(world, true);
        mix_left(&mut mixer, 480, 48_000);
        let out = mix_left(&mut mixer, 480, 48_000);
        assert_eq!(out[479], 0.25);
        assert_eq!(mixer.control.audible_voice_count(), 1);
        assert_eq!(mixer.active_voice_count(), 2);

        // After the pause, the louder voice takes the room back.
        mixer.control.set_bus_paused(world, false);
        mix_left(&mut mixer, 480, 48_000);
        assert_eq!(mix_left(&mut mixer, 480, 48_000)[479], 0.5);
        assert_eq!(mixer.control.audible_voice_count(), 1);
    }

    #[test]
    fn what_a_paused_bus_sends_and_what_is_sent_to_it_stops_with_it() {
        let mut mixer = TestMixer::new();
        let world = mixer.control.create_bus(BusId::MASTER).unwrap();
        let room = mixer.control.create_bus(BusId::MASTER).unwrap();
        // The bus sends half of itself to the room, and the voice also sends half of itself to the room.
        mixer.control.set_bus_send(world, room, 0.5).unwrap();
        let through_the_room = Playback {
            looping: true,
            ..sending(world, room)
        };
        play_with(
            &mut mixer,
            constant_clip(0.5, 1000, 48_000),
            through_the_room,
        );
        assert_eq!(mix_left(&mut mixer, 480, 48_000), [1.0; 480]);

        // The bus of the voice is on pause: nothing of the voice is heard, not even through the room.
        mixer.control.set_bus_paused(world, true);
        let out = mix_left(&mut mixer, 480, 48_000);
        assert!(largest_step(1.0, &out) < 0.005);
        assert!(out[239..].iter().all(|&s| s == 0.0));
        mixer.control.set_bus_paused(world, false);
        let out = mix_left(&mut mixer, 480, 48_000);
        assert!(largest_step(0.0, &out) < 0.005);
        assert!(out[239..].iter().all(|&s| s == 1.0));

        // The room is on pause: the voice is heard directly, and what goes to the room is lost.
        mixer.control.set_bus_paused(room, true);
        let out = mix_left(&mut mixer, 480, 48_000);
        assert!(largest_step(1.0, &out) < 0.005);
        assert!(out[239..].iter().all(|&s| s == 0.5));
        // Half way through the stop, half of what is sent passes into the room, and half of the room passes into the master.
        assert_eq!(out[119], 0.625);
        assert_eq!(mix_left(&mut mixer, 4800, 48_000), [0.5; 4800]);
        mixer.control.set_bus_paused(room, false);
        let out = mix_left(&mut mixer, 480, 48_000);
        assert!(largest_step(0.5, &out) < 0.005);
        assert!(out[239..].iter().all(|&s| s == 1.0));

        // The two buses stop together, and the room comes back first: it comes back empty, and the rest comes back later.
        mixer.control.set_bus_paused(world, true);
        mixer.control.set_bus_paused(room, true);
        let out = mix_left(&mut mixer, 480, 48_000);
        assert!(largest_step(1.0, &out) < 0.009);
        assert!(out[239..].iter().all(|&s| s == 0.0));
        mixer.control.set_bus_paused(room, false);
        assert_eq!(mix_left(&mut mixer, 480, 48_000), [0.0; 480]);
        mixer.control.set_bus_paused(world, false);
        let out = mix_left(&mut mixer, 480, 48_000);
        assert!(largest_step(0.0, &out) < 0.005);
        assert!(out[239..].iter().all(|&s| s == 1.0));
    }

    #[test]
    fn a_voice_that_stops_sending_during_a_pause_does_not_jump_back_into_that_bus() {
        let mut mixer = TestMixer::new();
        let world = mixer.control.create_bus(BusId::MASTER).unwrap();
        let room = mixer.control.create_bus(BusId::MASTER).unwrap();
        let through_the_room = Playback {
            looping: true,
            ..sending(world, room)
        };
        let voice = play_with(
            &mut mixer,
            constant_clip(0.5, 1000, 48_000),
            through_the_room,
        );
        assert_eq!(mix_left(&mut mixer, 480, 48_000), [0.75; 480]);
        mixer.control.set_bus_paused(world, true);
        mix_left(&mut mixer, 480, 48_000);
        mix_left(&mut mixer, 480, 48_000);
        mixer.queue(AudioCommand::SetVoiceSend(voice, None));
        assert_eq!(mix_left(&mut mixer, 480, 48_000), [0.0; 480]);

        // The voice leaves the room when its bus goes on, and the room does not get the voice at its old level first.
        mixer.control.set_bus_paused(world, false);
        let out = mix_left(&mut mixer, 480, 48_000);
        assert!(largest_step(0.0, &out) < 0.004);
        assert!(out[239..].iter().all(|&s| s == 0.5));
    }

    #[test]
    fn what_changes_a_voice_over_time_waits_with_the_voice() {
        // A voice that comes in over a tenth of a second, which is 4800 frames, and that sends half of itself to a room.
        let mut mixer = TestMixer::new();
        let world = mixer.control.create_bus(BusId::MASTER).unwrap();
        let room = mixer.control.create_bus(BusId::MASTER).unwrap();
        let rising = Playback {
            fade_in: 0.1,
            ..sending(world, room)
        };
        play_level(&mut mixer, 0.5, rising);
        mix_left(&mut mixer, 480, 48_000);
        mixer.control.set_bus_paused(world, true);
        mix_left(&mut mixer, 480, 48_000);
        mix_left(&mut mixer, 4800, 48_000);
        // After the pause, the voice continues to come in, directly and through the room, with no step back.
        mixer.control.set_bus_paused(world, false);
        let out = mix_left(&mut mixer, 480, 48_000);
        assert!(largest_step(0.0, &out) < 0.003);
        assert!(out.windows(2).all(|pair| pair[1] >= pair[0]));
        // The voice has now played 1200 frames of its fade, which is a quarter of the fade.
        let quarter = (0.25 * std::f32::consts::FRAC_PI_2).sin();
        assert!((out[479] - 0.75 * quarter).abs() < 1e-4, "{}", out[479]);

        // A voice that nobody hears comes in over the same time, and its fade also waits.
        let mut mixer = TestMixer::new();
        let world = mixer.control.create_bus(BusId::MASTER).unwrap();
        let silent = Playback {
            bus: world,
            fade_in: 0.1,
            ..Playback::default()
        };
        let voice = play_level(&mut mixer, 0.0, silent);
        mix_left(&mut mixer, 480, 48_000);
        mixer.control.set_bus_paused(world, true);
        mix_left(&mut mixer, 480, 48_000);
        mix_left(&mut mixer, 4800, 48_000);
        mixer.control.set_bus_paused(world, false);
        mixer.queue(AudioCommand::SetVoiceGain(voice, 1.0));
        let out = mix_left(&mut mixer, 480, 48_000);
        assert!((out[479] - quarter).abs() < 1e-4, "{}", out[479]);

        // A voice that becomes hidden takes a tenth of a second to become fully hidden.
        // The voice has 240 frames of that time before its bus is frozen, and the 4560 other frames after the pause.
        let mut mixer = TestMixer::new();
        let world = mixer.control.create_bus(BusId::MASTER).unwrap();
        let voice = play_constant(&mut mixer, 0.5, world);
        mix_left(&mut mixer, 480, 48_000);
        mixer.queue(AudioCommand::SetVoiceOcclusion(voice, 1.0));
        mixer.control.set_bus_paused(world, true);
        mix_left(&mut mixer, 480, 48_000);
        mix_left(&mut mixer, 4800, 48_000);
        mixer.control.set_bus_paused(world, false);
        let out = mix_left(&mut mixer, 4400, 48_000);
        assert!(out[4399] < out[4350], "still on its way down");
        let out = mix_left(&mut mixer, 960, 48_000);
        assert_eq!(out[400], out[959], "fully hidden");
        assert!(out[959] > 0.0 && out[959] < 0.5);
    }

    #[test]
    fn a_voice_that_is_not_heard_does_not_move_on_a_paused_bus() {
        let mut mixer = TestMixer::new();
        let world = mixer.control.create_bus(BusId::MASTER).unwrap();
        // A voice at a gain of zero is not mixed: it only moves forward through its sound.
        let silent = Playback {
            bus: world,
            gain: 0.0,
            ..Playback::default()
        };
        let voice = play_with(&mut mixer, ramp_clip(4800), silent);
        mix_left(&mut mixer, 480, 48_000);
        mixer.control.set_bus_paused(world, true);
        for _ in 0..10 {
            assert_eq!(mix_left(&mut mixer, 480, 48_000), [0.0; 480]);
        }

        // The voice moved 480 frames, and then the 240 frames that its bus took to stop.
        mixer.control.set_bus_paused(world, false);
        mixer.queue(AudioCommand::SetVoiceGain(voice, 1.0));
        let out = mix_left(&mut mixer, 480, 48_000);
        assert!(largest_step(0.0, &out) < 0.003);
        for (n, &heard) in out.iter().enumerate().skip(240) {
            assert_eq!(heard, (720 + n) as f32 / 4800.0, "frame {n}");
        }
    }

    #[test]
    fn the_voices_of_a_paused_bus_that_is_removed_come_back_from_silence() {
        let mut mixer = TestMixer::new();
        let world = mixer.control.create_bus(BusId::MASTER).unwrap();
        let steps = mixer.control.create_bus(world).unwrap();
        play_constant(&mut mixer, 0.5, world);
        play_constant(&mut mixer, 0.25, steps);
        mix_left(&mut mixer, 480, 48_000);
        mixer.control.set_bus_paused(world, true);
        mix_left(&mut mixer, 480, 48_000);
        assert_eq!(mix_left(&mut mixer, 480, 48_000), [0.0; 480]);

        // The voice of the removed bus now plays into the master, and the inner bus too.
        // Nothing holds them any more, and they are heard again with no jump.
        mixer.control.remove_bus(world).unwrap();
        assert!(!mixer.control.is_bus_paused(world));
        let out = mix_left(&mut mixer, 480, 48_000);
        assert!(largest_step(0.0, &out) < 0.004);
        assert!(out[239..].iter().all(|&s| s == 0.75));

        // A bus that takes the place of the removed bus is not on pause.
        let newcomer = mixer.control.create_bus(BusId::MASTER).unwrap();
        assert!(!mixer.control.is_bus_paused(newcomer));
        play_constant(&mut mixer, 0.125, newcomer);
        assert_eq!(mix_left(&mut mixer, 480, 48_000), [0.875; 480]);
    }

    #[test]
    fn a_pause_costs_the_audio_thread_no_call_to_the_allocator() {
        let mut mixer = TestMixer::new();
        let world = mixer.control.create_bus(BusId::MASTER).unwrap();
        let steps = mixer.control.create_bus(world).unwrap();
        let room = mixer.control.create_bus(BusId::MASTER).unwrap();
        mixer.control.set_bus_send(world, room, 0.5).unwrap();
        mixer
            .control
            .add_effect(room, Reverb::default().into(), 48_000)
            .unwrap();
        mixer
            .control
            .add_effect(world, Delay::default().into(), 48_000)
            .unwrap();
        let moving = Playback {
            looping: true,
            position: VoicePosition::Spatial(Position::new(3.0, 0.0, 1.0)),
            ..sending(steps, room)
        };
        let voices: Vec<VoiceId> = (0..8)
            .map(|_| play_with(&mut mixer, sine_loop(3, 1000, 44_100), moving))
            .collect();
        let writer = play_stream(&mut mixer, 48_000, 2);
        writer.write(&[0.25; 4000]);
        let mut out = vec![0.0f32; 256 * 2];
        mixer.mixer.fill_buffer(&mut out, 2, 48_000);

        // Each step is a pause that starts or ends, with commands for the voices that wait.
        for step in 0..12 {
            mixer.control.set_bus_paused(world, step % 2 == 0);
            mixer.control.set_bus_paused(BusId::MASTER, step % 3 == 0);
            mixer.queue(AudioCommand::SetVoiceGain(voices[0], 0.5));
            mixer.queue(AudioCommand::SetVoiceSend(voices[1], None));
            mixer.queue(AudioCommand::FadeOut(voices[2 + step % 6], 0.5));
            let calls = crate::alloc_count::allocator_calls(|| {
                for _ in 0..3 {
                    mixer.mixer.fill_buffer(&mut out, 2, 48_000);
                }
            });
            assert_eq!(calls, 0, "step {step}");
        }
        mixer.control.set_bus_paused(world, false);
        mixer.control.set_bus_paused(BusId::MASTER, false);
        mixer.mixer.fill_buffer(&mut out, 2, 48_000);
        mixer.mixer.fill_buffer(&mut out, 2, 48_000);
        assert!(out.iter().any(|&s| s != 0.0));
    }

    #[test]
    fn a_detached_control_remembers_the_pauses_and_sends_nothing() {
        let (_, mut control) = Mixer::new();
        control.detach();
        let world = control.create_bus(BusId::MASTER).unwrap();
        control.set_bus_paused(world, true);
        assert!(control.is_bus_paused(world));
        control.set_bus_paused(world, false);
        assert!(!control.is_bus_paused(world));
        assert_eq!(control.pending_command_count(), 0);
    }

    #[test]
    fn behind_a_mixer_that_stopped_the_pauses_of_a_bus_pile_up_no_further_than_one() {
        let (_mixer, mut control) = Mixer::new();
        let world = control.create_bus(BusId::MASTER).unwrap();
        // Fill the queue, so that what follows is kept back.
        for _ in 0..COMMAND_QUEUE {
            control.queue(AudioCommand::Stop(VoiceId::new()));
        }
        let before = control.pending_command_count();
        for n in 0..100 {
            control.set_bus_paused(world, n % 2 == 0);
        }
        assert_eq!(control.pending_command_count(), before + 1);
    }

    #[test]
    fn a_lap_reads_past_its_ends_as_it_is_heard() {
        let mut lap = Lap {
            start: 10,
            end: 14,
            repeated: false,
        };
        let around = |lap: &Lap, from: isize| -> Vec<Option<usize>> {
            (from..from + 4).map(|index| lap.frame(index)).collect()
        };
        // The first time, the introduction comes before the lap, and nothing comes before the introduction.
        assert_eq!(around(&lap, 8), [8, 9, 10, 11].map(Some));
        assert_eq!(around(&lap, 12), [12, 13, 10, 11].map(Some));
        assert_eq!(around(&lap, -2), [None, None, Some(0), Some(1)]);
        assert_eq!(lap.frame(14 + 4 * 5 + 1), Some(11));
        // Later, the end of the lap comes before its start.
        assert_eq!(lap.wrap(14.25), 10.25);
        assert_eq!(lap.wrap(14.25 + 12.0), 10.25);
        assert_eq!(around(&lap, 8), [12, 13, 10, 11].map(Some));
        // A loop of the whole clip has no introduction, so its end comes before its start from the first lap.
        let whole = Lap {
            start: 0,
            end: 4,
            repeated: false,
        };
        assert_eq!(around(&whole, -2), [2, 3, 0, 1].map(Some));
    }

    /// Frames that all have the same level, from a source that gives them slowly and that can only go to a place by decoding all that is before it.
    struct SlowLevel {
        left: usize,
    }

    impl crate::FrameSource for SlowLevel {
        fn sample_rate(&self) -> u32 {
            48_000
        }
        fn channels(&self) -> u16 {
            1
        }
        fn next_frames(&mut self) -> Result<Option<Vec<f32>>, crate::AudioError> {
            std::thread::sleep(std::time::Duration::from_micros(300));
            let count = self.left.min(1000);
            self.left -= count;
            Ok((count > 0).then(|| vec![0.8; count]))
        }
        fn rewind(&mut self) {
            self.left = 200_000;
        }
    }

    /// Mixes buffers of 480 frames until the last one plays at the full level, and returns the largest step between two frames.
    fn steps_until_full(engine: &crate::AudioEngine, mut before: f32) -> f32 {
        let mut largest = 0.0f32;
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
        loop {
            let mut out = [0.0; 960];
            engine.render(&mut out);
            for frame in out.chunks_exact(2) {
                largest = largest.max((frame[0] - before).abs());
                before = frame[0];
            }
            // The first buffers after a request still play the old place.
            if before > 0.79 && largest > 0.0 {
                return largest;
            }
            assert!(std::time::Instant::now() < deadline, "never heard");
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
    }

    #[test]
    fn a_stream_comes_up_from_silence_when_its_frames_are_there_and_not_before() {
        // The gain moves by the full level in 240 frames, or more slowly.
        let smooth = 0.8 / 240.0 * 1.7;
        for (start, fade_in) in [(0.0, 0.005), (3.0, 0.005), (3.0, 0.02)] {
            let engine = crate::AudioEngine::offline(48_000);
            let playback = Playback {
                start,
                fade_in,
                ..Playback::default()
            };
            engine.play_stream_with(SlowLevel { left: 200_000 }, playback);
            let step = steps_until_full(&engine, 0.0);
            assert!(step < smooth, "{start}, {fade_in}: {step}");
        }
        for place in [3.0, 0.0] {
            let engine = crate::AudioEngine::offline(48_000);
            let voice = engine.play_stream_with(SlowLevel { left: 200_000 }, Playback::default());
            steps_until_full(&engine, 0.0);
            engine.seek(voice, place);
            let step = steps_until_full(&engine, 0.8);
            assert!(step < smooth, "{place}: {step}");
        }
    }

    #[test]
    fn a_voice_that_waits_for_its_frames_can_still_be_moved_and_stopped() {
        let engine = crate::AudioEngine::offline(48_000);
        let start = || {
            engine.play_stream_with(
                SlowLevel { left: 200_000 },
                Playback {
                    start: 4.0,
                    fade_in: 0.01,
                    ..Playback::default()
                },
            )
        };
        let moved = start();
        engine.render(&mut [0.0; 960]);
        engine.seek(moved, 1.0);
        assert!(steps_until_full(&engine, 0.0) < 0.8 / 240.0 * 1.7);
        engine.stop(moved);
        engine.render(&mut [0.0; 960]);
        for seconds in [None, Some(0.01)] {
            let voice = start();
            engine.render(&mut [0.0; 960]);
            match seconds {
                Some(seconds) => engine.fade_out(voice, seconds),
                None => engine.stop(voice),
            }
            for _ in 0..3 {
                engine.render(&mut [0.0; 960]);
            }
            assert_eq!(engine.voice_progress(voice), None, "{seconds:?}");
        }
    }

    #[test]
    fn a_voice_goes_to_another_place_with_no_click_as_its_bus_is_put_on_pause() {
        let engine = crate::AudioEngine::offline(48_000);
        let bus = engine.create_bus(BusId::MASTER).unwrap();
        let clip = Arc::new(Clip {
            samples: vec![0.8; 480_000],
            sample_rate: 48_000,
            channels: 1,
        });
        let playback = Playback {
            bus,
            ..Playback::default()
        };
        let voice = engine.play_clip_with(clip, playback);
        engine.render(&mut [0.0; 960]);
        engine.set_bus_paused(bus, true);
        engine.seek(voice, 5.0);
        let mut heard = vec![0.8];
        for block in 0..6 {
            if block == 3 {
                // The voice is at its new place, and it waits there.
                assert_eq!(engine.voice_progress(voice).unwrap().position, 5.0);
                engine.set_bus_paused(bus, false);
            }
            let mut out = [0.0; 960];
            engine.render(&mut out);
            heard.extend(out.chunks_exact(2).map(|frame| frame[0]));
        }
        let largest = heard
            .windows(2)
            .fold(0.0f32, |most, pair| most.max((pair[1] - pair[0]).abs()));
        // Two glides can be on the way at the same time: the glide of the bus and the glide of the voice.
        assert!(largest < 2.1 * 0.8 / 240.0, "{largest}");
        assert_eq!(heard[960], 0.0);
        assert!((heard[heard.len() - 1] - 0.8).abs() < 1e-6);
    }

    #[test]
    fn a_voice_that_goes_to_another_place_keeps_its_place_among_the_heard() {
        let engine = crate::AudioEngine::offline(48_000);
        let bus = engine.create_bus(BusId::MASTER).unwrap();
        engine.set_bus_voice_limit(bus, Some(1));
        let play = |level: f32| {
            let clip = Arc::new(Clip {
                samples: vec![level; 48_000],
                sample_rate: 48_000,
                channels: 1,
            });
            let playback = Playback {
                bus,
                looping: true,
                ..Playback::default()
            };
            engine.play_clip_with(clip, playback)
        };
        let other = play(0.225);
        let music = play(0.25);
        engine.render(&mut [0.0; 960]);
        // The other voice is now a little louder, but not enough to take the place of a voice that is heard.
        engine.set_voice_gain(other, 1.3);
        let last = || {
            let mut out = [0.0; 960];
            engine.render(&mut out);
            out[958]
        };
        let level = last();
        assert!((level - 0.25).abs() < 1e-6, "{level}");
        engine.seek(music, 0.5);
        let heard: Vec<f32> = (0..6).map(|_| last()).collect();
        assert!(heard.iter().all(|&level| level < 0.251), "{heard:?}");
        assert!((heard[5] - 0.25).abs() < 1e-6, "{heard:?}");
    }
}
