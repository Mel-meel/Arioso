// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
// If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Events: sounds as the game names them, separate from how the sounds are made.
//!
//! The game says *what happened*, for example a footstep at some place.
//! An [`Event`] says what that sounds like: which recordings it can be, on which bus, how loud and how much the loudness varies, how much the sound matters, and how many instances of it can be heard at the same time.
//! Each time the event is posted, one of the clips of the event is chosen at random, and a gain is chosen at random too.
//! So the hundredth footstep is not the first footstep played for the hundredth time.
//!
//! Like the other things that describe the sound (see `crate::parameter`), events are the work of the control.
//! What reaches the audio thread is a voice like any other voice.

use std::collections::HashMap;
use std::collections::hash_map::RandomState;
use std::hash::{BuildHasher, Hasher};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::bus::BusId;
use crate::clip::Clip;
use crate::cue::LoopRegion;
use crate::error::AudioError;
use crate::mixer::VoiceSend;
use crate::spatial::Attenuation;
use crate::stream::FrameSource;
use crate::voices::{Priority, Sound};
use crate::vorbis::Decoder as VorbisDecoder;

static NEXT_EVENT_ID: AtomicU64 = AtomicU64::new(1);

/// Identifies an event, from the moment when the event is created until the event is removed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct EventId(u64);

impl EventId {
    /// Returns the number of this id.
    pub(crate) fn raw(self) -> u64 {
        self.0
    }

    /// Returns the id that has this number.
    /// This function is for an id that does not come from [`Events`] (see `crate::remote`).
    /// Such an id names an event of another engine, not of this engine.
    pub(crate) fn from_raw(raw: u64) -> Self {
        Self(raw)
    }
}

/// A sound that is decoded while it plays, for an event to play.
/// This is for music, or for any other sound that is too long to keep decoded.
/// This value holds the means to open the sound again, from its start, each time the event is posted.
///
/// ```no_run
/// use arioso::{Event, StreamSound};
///
/// let theme = arioso::open_ogg_vorbis(&std::fs::read("theme.ogg")?)?;
/// let music = Event {
///     looping: true,
///     ..Event::new([StreamSound::from(theme)])
/// };
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[derive(Clone)]
pub struct StreamSound {
    open: Arc<dyn Fn() -> Result<Box<dyn FrameSource>, AudioError> + Send + Sync>,
}

impl StreamSound {
    /// Creates a sound that `open` opens.
    /// At each post, `open` is called on the thread that posts, and `open` returns the sound at its start.
    pub fn new(
        open: impl Fn() -> Result<Box<dyn FrameSource>, AudioError> + Send + Sync + 'static,
    ) -> Self {
        Self {
            open: Arc::new(open),
        }
    }

    /// Returns the sound, at its start.
    pub fn open(&self) -> Result<Box<dyn FrameSource>, AudioError> {
        (self.open)()
    }
}

impl From<VorbisDecoder> for StreamSound {
    /// The stream that `decoder` decodes, from its start.
    /// Every opening shares the packets of `decoder` (see [`VorbisDecoder::from_start`]).
    fn from(decoder: VorbisDecoder) -> Self {
        Self::new(move || Ok(Box::new(decoder.from_start())))
    }
}

impl std::fmt::Debug for StreamSound {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "StreamSound")
    }
}

/// One of the sounds that an event can play.
/// It is either a clip, which is kept decoded, or a sound that is decoded while it plays.
/// Each of the two converts into this type.
#[derive(Debug, Clone)]
pub enum EventSound {
    Clip(Arc<Clip>),
    Stream(StreamSound),
}

impl From<Arc<Clip>> for EventSound {
    fn from(clip: Arc<Clip>) -> Self {
        EventSound::Clip(clip)
    }
}

impl From<StreamSound> for EventSound {
    fn from(stream: StreamSound) -> Self {
        EventSound::Stream(stream)
    }
}

/// Describes the sound of something that happens in the game, for [`AudioEngine::create_event`](crate::AudioEngine::create_event).
///
/// ```
/// use std::sync::Arc;
/// use arioso::{Event, Priority};
///
/// # let recordings: Vec<Arc<arioso::Clip>> = Vec::new();
/// // Footsteps: each time one of several recordings plays, and it is never exactly as loud twice.
/// // No more than four footsteps are heard at the same time.
/// let footstep = Event {
///     gain_variation: 0.3,
///     limit: Some(4),
///     priority: Priority::LOW,
///     ..Event::new(recordings)
/// };
/// # assert!(!footstep.looping);
/// ```
#[derive(Debug, Clone)]
pub struct Event {
    /// What the event can sound like.
    /// Each time, one of these sounds is played, chosen at random.
    /// When there are several sounds, the same sound is never played two times in a row.
    /// Most of the sounds are clips.
    /// Sounds that are decoded while they play are for music and similar sounds (see [`StreamSound`]).
    /// With no sounds, the event makes no sound.
    pub sounds: Vec<EventSound>,
    /// The bus that the event plays into.
    /// The default is the master.
    /// If the bus is gone, the event plays into the master.
    pub bus: BusId,
    /// The default is 1.
    pub gain: f32,
    /// How much quieter than `gain` an instance can be, from 0 (never quieter, the default) to 1 (down to silence).
    /// Each time, the gain is chosen at random between `gain * (1 - gain_variation)` and `gain`.
    pub gain_variation: f32,
    /// How many times faster than the recording an instance is played, and so how much higher the instance sounds (see [`Playback::pitch`](crate::Playback::pitch)).
    /// The default is 1.
    pub pitch: f32,
    /// How far from `pitch` an instance can be, in semitones up or down, from 0 (the default) to 24.
    /// Each time, the pitch is chosen at random, at most that far up or down.
    /// One or two semitones are enough so that a sound that is heard again and again is not heard as the same sound.
    pub pitch_variation: f32,
    /// Whether an instance starts again each time it ends, until it is stopped.
    /// By default, an instance does not start again.
    pub looping: bool,
    /// For an event that loops, the part of its sounds that repeats, if it is not the whole sound: `None` by default.
    /// This is for music that has an introduction (see [`LoopRegion`]).
    /// The same region is used for each sound of the event.
    pub loop_region: Option<LoopRegion>,
    /// How much the instances of the event matter when not every voice can be heard.
    /// The default is [`Priority::NORMAL`].
    pub priority: Priority,
    /// How many instances of the event are heard at the same time, whichever clips of the event they play.
    /// `None`, the default, means as many as there are.
    /// This is the only limit that applies to the instances as a sound.
    /// The limits of the clips themselves apply only to the clips when they are played alone.
    pub limit: Option<usize>,
    /// How long an instance takes to rise from silence, in seconds.
    /// The default is 0, and the instance is then fully present from its first frame.
    pub fade_in: f32,
    /// How long the instances of the event take to fade out when they are stopped as instances of the event, in seconds.
    /// They are stopped in this way by [`AudioEngine::stop_event`](crate::AudioEngine::stop_event) or [`AudioEngine::stop_emitter`](crate::AudioEngine::stop_emitter).
    /// The default is 0, and the instances then stop at once.
    pub fade_out: f32,
    /// How the instances of the event become quieter with their distance from the listener.
    /// `None`, the default, means the same way as every sound (see [`AudioEngine::set_attenuation`](crate::AudioEngine::set_attenuation)).
    pub attenuation: Option<Attenuation>,
    /// A bus that the instances of the event send to, in addition to the bus that they play into (see [`VoiceSend`]).
    /// The default is `None`.
    /// With `None`, an instance posted on an emitter sends where the emitter sends, if the emitter sends (see [`AudioEngine::set_emitter_send`](crate::AudioEngine::set_emitter_send)).
    pub send: Option<VoiceSend>,
}

impl Event {
    /// Creates an event that sounds like one of `sounds`, with every default.
    /// `sounds` holds clips, or sounds that are decoded while they play.
    pub fn new<S: Into<EventSound>>(sounds: impl IntoIterator<Item = S>) -> Self {
        Self {
            sounds: sounds.into_iter().map(Into::into).collect(),
            bus: BusId::MASTER,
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

#[cfg(test)]
impl Event {
    /// The same event with another gain.
    pub(crate) fn gain(self, gain: f32) -> Self {
        Self { gain, ..self }
    }

    /// The same event with a limit.
    pub(crate) fn limit(self, limit: usize) -> Self {
        Self {
            limit: Some(limit),
            ..self
        }
    }
}

impl Default for Event {
    /// An event with no sounds, which is an event that makes no sound.
    fn default() -> Self {
        Self::new(Vec::<EventSound>::new())
    }
}

/// Everything that is needed to play one instance of an event.
#[derive(Clone)]
pub(crate) struct Shot {
    /// The sound that was chosen.
    pub plays: EventSound,
    pub bus: BusId,
    /// The gain as it was chosen, before any parameter changes it.
    pub gain: f32,
    /// The pitch as it was chosen, before any parameter changes it.
    pub pitch: f32,
    pub looping: bool,
    pub loop_region: Option<LoopRegion>,
    pub priority: Priority,
    /// The sound that the instances of the event count as, for the limit of the event.
    pub sound: Sound,
    pub fade_in: f32,
    pub attenuation: Option<Attenuation>,
    pub send: Option<VoiceSend>,
}

#[cfg(test)]
impl Shot {
    /// The clip that was chosen, for an event that plays clips.
    pub fn clip(&self) -> Arc<Clip> {
        match &self.plays {
            EventSound::Clip(clip) => clip.clone(),
            EventSound::Stream(_) => panic!("a stream where a clip was expected"),
        }
    }
}

/// Numbers that come in an order that nobody can predict, used to choose clips and gains at random.
/// The method is xorshift, which is good enough for this use.
struct Dice(u64);

impl Dice {
    fn new(seed: u64) -> Self {
        // Any seed is good except 0, because xorshift never leaves 0.
        Self(seed | 1)
    }

    fn roll(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// Returns a whole number that is less than `count`.
    /// `count` is not 0.
    fn below(&mut self, count: usize) -> usize {
        (((self.roll() >> 32) * count as u64) >> 32) as usize
    }

    /// Returns a number from 0 up to 1, where 1 is not included.
    fn fraction(&mut self) -> f32 {
        (self.roll() >> 40) as f32 / (1u64 << 24) as f32
    }
}

struct Entry {
    event: Event,
    /// The value that distinguishes the instances of the event from every other voice.
    key: u64,
    /// The clip that was chosen the last time.
    last: Option<usize>,
}

/// The events that exist, in the form that the control keeps.
pub(crate) struct Events {
    entries: HashMap<EventId, Entry>,
    dice: Dice,
}

impl Events {
    /// The random choices differ from one run of the program to the next run.
    pub fn new() -> Self {
        // This is the source of the standard library for a number that nobody chose.
        Self::seeded(RandomState::new().build_hasher().finish())
    }

    /// The random choices are the choices that `seed` gives, and they are the same every time.
    pub fn seeded(seed: u64) -> Self {
        Self {
            entries: HashMap::new(),
            dice: Dice::new(seed),
        }
    }

    /// Records `event`.
    /// `key` distinguishes the instances of `event` from every other voice.
    pub fn create(&mut self, event: Event, key: u64) -> EventId {
        let id = EventId(NEXT_EVENT_ID.fetch_add(1, Ordering::Relaxed));
        let last = None;
        self.entries.insert(id, Entry { event, key, last });
        id
    }

    pub fn contains(&self, id: EventId) -> bool {
        self.entries.contains_key(&id)
    }

    /// Forgets the event `id`.
    /// Returns whether this event existed.
    pub fn remove(&mut self, id: EventId) -> bool {
        self.entries.remove(&id).is_some()
    }

    /// Chooses at random what one more instance of the event `id` is played with.
    /// Returns `None` if this event does not exist, or if the event has no clips.
    /// The bus that the instances of the event `id` send to because of the event itself, if the event names one.
    pub fn send_of(&self, id: EventId) -> Option<VoiceSend> {
        self.entries.get(&id)?.event.send
    }

    /// How long the instances of the event `id` take to fade out when the event is stopped.
    /// For an event that is gone, the time is zero.
    pub fn fade_out(&self, id: EventId) -> f32 {
        self.entries
            .get(&id)
            .map_or(0.0, |entry| entry.event.fade_out)
    }

    pub fn draw(&mut self, id: EventId) -> Option<Shot> {
        let entry = self.entries.get_mut(&id)?;
        let event = &entry.event;
        let choice = match (event.sounds.len(), entry.last) {
            (0, _) => return None,
            (1, _) => 0,
            // The first time, any of the sounds can be chosen.
            // After that, any sound except the last chosen sound can be chosen, and the code counts forward from the last chosen sound.
            (count, None) => self.dice.below(count),
            (count, Some(last)) => (last + 1 + self.dice.below(count - 1)) % count,
        };
        entry.last = Some(choice);

        let variation = if event.gain_variation.is_finite() {
            event.gain_variation.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let limit = event.limit.map(|limit| limit.min(u16::MAX as usize) as u16);
        let gain = event.gain * (1.0 - variation * self.dice.fraction());
        let semitones = if event.pitch_variation.is_finite() {
            event.pitch_variation.clamp(0.0, 24.0)
        } else {
            0.0
        };
        // The change is anywhere between that number of semitones down and that number of semitones up.
        // Each semitone is one twelfth of an octave.
        let bend = semitones * (2.0 * self.dice.fraction() - 1.0);
        Some(Shot {
            plays: event.sounds[choice].clone(),
            bus: event.bus,
            gain,
            pitch: event.pitch * 2f32.powf(bend / 12.0),
            looping: event.looping,
            loop_region: event.loop_region,
            priority: event.priority,
            sound: Sound {
                key: entry.key,
                limit,
            },
            fade_in: event.fade_in,
            attenuation: event.attenuation,
            send: event.send,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn clips(count: usize) -> Vec<Arc<Clip>> {
        (0..count)
            .map(|n| {
                Arc::new(Clip {
                    samples: vec![n as f32; 4],
                    sample_rate: 48_000,
                    channels: 1,
                })
            })
            .collect()
    }

    /// Returns which clip of `clips` is played by `shot`.
    fn drawn(clips: &[Arc<Clip>], shot: &Shot) -> usize {
        clips
            .iter()
            .position(|clip| Arc::ptr_eq(clip, &shot.clip()))
            .expect("one of the event's own clips")
    }

    #[test]
    fn the_dice_fall_everywhere_and_nowhere_else() {
        let mut dice = Dice::new(0);
        let mut seen = [0usize; 7];
        for _ in 0..7000 {
            seen[dice.below(7)] += 1;
            let fraction = dice.fraction();
            assert!((0.0..1.0).contains(&fraction));
        }
        assert!(seen.iter().all(|&count| count > 800), "{seen:?}");
        assert_eq!(dice.below(1), 0);
    }

    #[test]
    fn each_post_draws_a_clip_and_never_the_same_twice_running() {
        for seed in 0..20 {
            let mut events = Events::seeded(seed);
            let variations = clips(4);
            let id = events.create(Event::new(variations.clone()), 9);
            let mut counts = [0usize; 4];
            let mut last = None;
            for _ in 0..4000 {
                let choice = drawn(&variations, &events.draw(id).unwrap());
                assert_ne!(Some(choice), last);
                last = Some(choice);
                counts[choice] += 1;
            }
            // Each one is chosen about as often as the others.
            assert!(counts.iter().all(|&count| count > 850), "{counts:?}");
        }
    }

    #[test]
    fn two_clips_alternate_and_one_is_all_there_is() {
        let mut events = Events::seeded(3);
        let pair = clips(2);
        let id = events.create(Event::new(pair.clone()), 1);
        let first = drawn(&pair, &events.draw(id).unwrap());
        for turn in 1..10 {
            let choice = drawn(&pair, &events.draw(id).unwrap());
            assert_eq!(choice, (first + turn) % 2);
        }
        let single = clips(1);
        let id = events.create(Event::new(single.clone()), 2);
        for _ in 0..5 {
            assert_eq!(drawn(&single, &events.draw(id).unwrap()), 0);
        }
    }

    #[test]
    fn the_gain_is_drawn_within_the_variation_asked_for() {
        let mut events = Events::seeded(11);
        let event = Event {
            gain: 0.8,
            gain_variation: 0.25,
            ..Event::new(clips(1))
        };
        let id = events.create(event, 1);
        let gains: Vec<f32> = (0..2000).map(|_| events.draw(id).unwrap().gain).collect();
        assert!(gains.iter().all(|&gain| gain > 0.6 && gain <= 0.8));
        // The gains are spread over all the range, and are not only at one end of the range.
        assert!(gains.iter().any(|&gain| gain < 0.61));
        assert!(gains.iter().any(|&gain| gain > 0.79));
        let mean = gains.iter().sum::<f32>() / gains.len() as f32;
        assert!((mean - 0.7).abs() < 0.01, "mean {mean}");

        // With no variation, the gain does not change.
        // A variation that makes no sense is changed to a variation that makes sense.
        for (variation, lowest) in [(0.0, 0.8), (f32::NAN, 0.8), (-3.0, 0.8), (7.0, 0.0)] {
            let event = Event {
                gain: 0.8,
                gain_variation: variation,
                ..Event::new(clips(1))
            };
            let id = events.create(event, 1);
            let gains: Vec<f32> = (0..500).map(|_| events.draw(id).unwrap().gain).collect();
            assert!(gains.iter().all(|&gain| gain >= lowest && gain <= 0.8));
            if lowest == 0.8 {
                assert!(gains.iter().all(|&gain| gain == 0.8));
            } else {
                assert!(gains.iter().any(|&gain| gain < 0.05));
            }
        }
    }

    #[test]
    fn the_pitch_is_drawn_within_so_many_semitones_either_way() {
        let mut events = Events::seeded(21);
        let event = Event {
            pitch: 1.5,
            pitch_variation: 2.0,
            ..Event::new(clips(1))
        };
        let id = events.create(event, 1);
        let pitches: Vec<f32> = (0..2000).map(|_| events.draw(id).unwrap().pitch).collect();
        // Two semitones are a factor of 2^(2/12), which is about 1.1225.
        let (lowest, highest) = (1.5 / 1.12247, 1.5 * 1.12247);
        assert!(
            pitches
                .iter()
                .all(|&pitch| pitch > lowest && pitch < highest)
        );
        assert!(pitches.iter().any(|&pitch| pitch < lowest * 1.01));
        assert!(pitches.iter().any(|&pitch| pitch > highest / 1.01));
        // The pitch goes up as often as it goes down.
        let up = pitches.iter().filter(|&&pitch| pitch > 1.5).count();
        assert!((900..1100).contains(&up), "{up} of 2000 above");

        // With no variation, the pitch does not change.
        // A variation that makes no sense is changed to a variation that makes sense.
        for (variation, widest) in [(0.0, 1.0), (f32::NAN, 1.0), (-5.0, 1.0), (1e9, 4.0)] {
            let event = Event {
                pitch_variation: variation,
                ..Event::new(clips(1))
            };
            let id = events.create(event, 1);
            let pitches: Vec<f32> = (0..500).map(|_| events.draw(id).unwrap().pitch).collect();
            assert!(pitches.iter().all(|&p| p >= 1.0 / widest && p <= widest));
            if widest == 1.0 {
                assert!(pitches.iter().all(|&pitch| pitch == 1.0));
            } else {
                assert!(pitches.iter().any(|&pitch| pitch > 3.0));
            }
        }
    }

    #[test]
    fn an_instance_is_played_the_way_its_event_says() {
        let mut events = Events::seeded(5);
        let event = Event {
            looping: true,
            priority: Priority::HIGH,
            limit: Some(3),
            ..Event::new(clips(2))
        };
        let id = events.create(event, 42);
        let shot = events.draw(id).unwrap();
        assert!(shot.looping);
        assert_eq!((shot.bus, shot.priority), (BusId::MASTER, Priority::HIGH));
        assert_eq!(
            shot.sound,
            Sound {
                key: 42,
                limit: Some(3)
            }
        );
        // An event with no limit is still a sound of its own, and the instances of the event belong to this sound.
        let unlimited = events.create(Event::new(clips(1)), 43);
        let sound = events.draw(unlimited).unwrap().sound;
        assert_eq!((sound.key, sound.limit), (43, None));
    }

    #[test]
    fn an_event_without_clips_or_one_that_is_gone_makes_no_sound() {
        let mut events = Events::seeded(5);
        let silent = events.create(Event::default(), 1);
        assert!(events.contains(silent));
        assert!(events.draw(silent).is_none());

        let gone = events.create(Event::new(clips(3)), 2);
        assert!(events.remove(gone));
        assert!(!events.remove(gone));
        assert!(!events.contains(gone));
        assert!(events.draw(gone).is_none());
    }

    #[test]
    fn two_runs_of_a_program_do_not_draw_alike() {
        // Sixty-four random choices among four clips, done two times.
        // The two series are the same about one time in 3^63.
        let variations = clips(4);
        let run = || {
            let mut events = Events::new();
            let id = events.create(Event::new(variations.clone()), 1);
            let draws: Vec<usize> = (0..64)
                .map(|_| drawn(&variations, &events.draw(id).unwrap()))
                .collect();
            draws
        };
        assert_ne!(run(), run());
    }
    #[test]
    fn a_sound_decoded_as_it_plays_is_drawn_like_a_clip_and_opened_each_time() {
        struct Silence(u32);
        impl FrameSource for Silence {
            fn sample_rate(&self) -> u32 {
                self.0
            }
            fn channels(&self) -> u16 {
                1
            }
            fn next_frames(&mut self) -> Result<Option<Vec<f32>>, AudioError> {
                Ok(None)
            }
            fn rewind(&mut self) {}
        }

        let opened = Arc::new(std::sync::atomic::AtomicU32::new(0));
        let count = opened.clone();
        let stream = StreamSound::new(move || {
            let nth = count.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Ok(Box::new(Silence(1000 + nth)))
        });
        assert_eq!(format!("{stream:?}"), "StreamSound");

        let mut events = Events::new();
        let music = events.create(Event::new([stream.clone()]), 1);
        let drawn = |events: &mut Events| match events.draw(music).unwrap().plays {
            EventSound::Stream(stream) => stream.open().unwrap().sample_rate(),
            EventSound::Clip(_) => panic!("a clip where a stream was given"),
        };
        // A random choice opens nothing.
        // Each opening is a new opening.
        events.draw(music).unwrap();
        assert_eq!(opened.load(std::sync::atomic::Ordering::Relaxed), 0);
        assert_eq!(drawn(&mut events), 1000);
        assert_eq!(drawn(&mut events), 1001);

        // Among clips, the stream is chosen in the same way as one of the clips.
        let mixed = events.create(
            Event {
                sounds: vec![clips(1).remove(0).into(), stream.into()],
                ..Event::default()
            },
            2,
        );
        let kinds: Vec<bool> = (0..8)
            .map(|_| matches!(events.draw(mixed).unwrap().plays, EventSound::Stream(_)))
            .collect();
        assert!(kinds.windows(2).all(|pair| pair[0] != pair[1]), "{kinds:?}");
    }
}
