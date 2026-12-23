// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
// If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Which voices are heard.
//!
//! A game starts more sounds than a listener can tell apart, and more than a processor should have to mix: every bullet, and every footstep of every creature for a mile around.
//! So there are limits on the number of voices that are heard at the same time.
//! A bus can limit the voices that play into it, and the limit of the master is the limit on everything.
//! A clip can limit the voices that play it, so that a sound that is started ten times in one second is not heard ten times.
//! When there are more voices than a limit allows, the mixer chooses:
//! - The most important voices come first (their [`Priority`]).
//! - Among voices that are equally important, the loudest voice at the position of the listener comes first.
//!   A voice that is being heard has an advantage, so that it is not dropped for a voice that is only a little louder.
//!   A voice that has only just started also has an advantage, so that voices that are no louder than it do not keep it out.
//! - When everything else is equal, the voice that started last comes first.
//!   A new sound takes the place of the oldest sound of the same kind, and not the opposite.
//!
//! A voice that is not chosen is not stopped.
//! The voice becomes *virtual*: it continues to play in silence.
//! Its position in its sound moves on as if the voice were heard, at almost no cost.
//! The voice is heard again as soon as there is room for it, from the position that it has reached by then.
//! A loop that the listener walked away from is still looping when the listener comes back.
//! A one-shot that nobody could hear ends without being heard.
//! A voice that simply cannot be heard, at a gain of zero or too far away to hear, is handled in the same way: nothing is mixed for that voice either.
//!
//! This module makes the choice (see [`Ranking`]) and remembers which clip has which limit (see [`ClipLimits`]).
//! What happens to a voice that is chosen or not chosen is the job of the mixer (see `crate::mixer`).

use std::collections::HashMap;
use std::sync::{Arc, Weak};

use crate::bus::MAX_BUSES;
use crate::clip::Clip;
use crate::memory;
use crate::mixer::{MAX_VOICES, VoiceId};

/// The number of voices that are heard at the same time, unless the master bus is given another limit (see [`AudioEngine::set_bus_voice_limit`](crate::AudioEngine::set_bus_voice_limit)).
/// More sounds than that at one time become a blur in which nobody notices the quietest sounds.
/// Each voice that is mixed also costs processor time.
pub const DEFAULT_VOICE_LIMIT: usize = 64;

/// How important a voice is, when not every voice can be heard.
/// A voice of a higher priority is heard before any voice of a lower priority, however quiet the first voice is and however loud the other voice is.
/// The value goes from 0 to 255.
///
/// ```
/// use arioso::Priority;
///
/// assert!(Priority::HIGH > Priority::NORMAL);
/// // Any value in between is also a priority.
/// let dialogue = Priority(220);
/// assert!(dialogue > Priority::HIGH && dialogue < Priority::HIGHEST);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Priority(pub u8);

impl Priority {
    /// For sounds that can go missing first: debris, distant ambience.
    pub const LOWEST: Priority = Priority(0);
    pub const LOW: Priority = Priority(64);
    /// The priority that a voice has unless it is given another priority.
    pub const NORMAL: Priority = Priority(128);
    pub const HIGH: Priority = Priority(192);
    /// For sounds that must never go missing: music, dialogue.
    pub const HIGHEST: Priority = Priority(255);
}

impl Default for Priority {
    fn default() -> Self {
        Priority::NORMAL
    }
}

/// How much louder a voice that was left out must be to take the place of a voice that is being heard, when their priorities are equal.
/// Without this, two voices that are about as loud as each other would change places at the smallest movement of the listener.
/// Each change of places is a fade out and a fade in.
const HELD_ADVANTAGE: f32 = 1.5;

/// The sound that a voice plays.
/// The mixer uses it for the limit on the number of voices playing that sound that are heard at the same time: the limit of a clip (see [`ClipLimits`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Sound {
    /// Which sound this is.
    /// The key is the same for every voice that plays the sound, and it is never 0.
    pub key: u64,
    /// The number of these voices that can be heard at the same time.
    /// `None` means that all of them can be heard.
    pub limit: Option<u16>,
}

/// The thing that limits the voices: the buses (see `crate::bus`).
/// This trait shows only the part of the buses that the choice needs to know.
pub(crate) trait Limits {
    /// The number of voices that can be heard at the same time, among the voices that play into the bus in `slot`, directly or through other buses.
    /// `None` means that all of them can be heard.
    fn voice_limit(&self, slot: u16) -> Option<u16>;

    /// The slot of the bus that the bus in `slot` plays into.
    /// The value is `None` for the master.
    fn output(&self, slot: u16) -> Option<u16>;

    /// The lowest limit that a bus has, if at least one bus has a limit.
    fn lowest_limit(&self) -> Option<u16>;
}

/// A voice that could be heard.
/// This means a voice that is audible at all.
#[derive(Clone, Copy)]
pub(crate) struct Candidate {
    /// Which voice this is, given as the place of the voice in the list of the mixer.
    pub voice: u16,
    pub priority: Priority,
    /// How loud the voice would be.
    /// This is the larger of the two gains of the voice, left and right.
    pub audibility: f32,
    /// Whether the voice was heard in the block before, or has only just started.
    /// In both cases, the voice is not a voice that was left out.
    pub heard: bool,
    /// When the voice was started.
    /// This is a number that goes up from one voice to the next voice.
    pub started: u32,
    /// The slot of the bus that the voice plays into.
    pub bus: u16,
    /// The sound that the voice plays, if that sound may have a limit.
    pub sound: Option<Sound>,
}

impl Candidate {
    /// The weight of this candidate when it is compared with a candidate of the same priority.
    fn weight(&self) -> f32 {
        if self.heard {
            self.audibility * HELD_ADVANTAGE
        } else {
            self.audibility
        }
    }

    /// A number that is lower when the candidate must be chosen sooner.
    /// The order is by priority first, then by weight, and then, when all the rest is equal, the voice that started last comes first.
    /// The rank is one whole number, and not three things to compare.
    /// This is what makes it quick to put a thousand candidates in order.
    fn rank(&self) -> u64 {
        // A weight is positive, because otherwise the candidate would not be a candidate.
        // The bits of positive floats are in the same order as the floats.
        // The code leaves out the last eight bits.
        // Two weights that are this close, one part in sixty thousand, are as good as equal.
        let lightness = !self.weight().max(0.0).to_bits() >> 8;
        let unimportance = u8::MAX - self.priority.0;
        let age = !self.started;
        (unimportance as u64) << 56 | (lightness as u64) << 32 | age as u64
    }
}

/// A candidate in the form that the ranking keeps.
#[derive(Clone, Copy)]
struct Ranked {
    rank: u64,
    voice: u16,
    bus: u16,
    /// The key of the sound that the candidate plays, if that sound has a limit, and the limit.
    /// The key is 0 if the sound has no limit.
    sound: u64,
    sound_limit: u16,
}

/// The place where the search for `key` starts in a table of `slots` slots.
/// The number of slots is a power of two.
/// Keys are given one after the other.
/// After the multiplication, the keys land in places all over the table.
fn home(key: u64, slots: usize) -> usize {
    (key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32) as usize & (slots - 1)
}

/// Chooses the voices that are heard, for one block.
/// The ranking belongs to the audio thread.
/// All the memory of the ranking is there from the start, and choosing allocates nothing.
pub(crate) struct Ranking {
    /// There is room for [`MAX_VOICES`] candidates.
    candidates: Vec<Ranked>,
    /// Whether at least one candidate plays a sound that has a limit.
    limited: bool,
    /// The number of voices that have been admitted for each sound that has a limit.
    /// Each slot holds `(key, count)`.
    /// The key is 0 where there is nothing.
    /// The table has twice as many slots as there can be candidates.
    /// So the search for a key always ends.
    /// The search looks at the place that is computed from the key, or at the next free place.
    tally: Box<[(u64, u16)]>,
}

impl Ranking {
    const TALLY: usize = (MAX_VOICES * 2).next_power_of_two();

    pub fn new() -> Self {
        // The code writes to the tally here, so that the audio thread is not the first to write to the tally (see `crate::memory`).
        // The code first writes a count that is not zero, which takes real memory.
        // Then the code writes zeros.
        let mut tally = vec![(0u64, u16::MAX); Self::TALLY].into_boxed_slice();
        std::hint::black_box(&mut tally[..]).fill((0, 0));
        Self {
            candidates: memory::list(MAX_VOICES),
            limited: false,
            tally,
        }
    }

    /// Forgets the candidates of the block before.
    pub fn clear(&mut self) {
        self.candidates.clear();
        self.limited = false;
    }

    pub fn push(&mut self, candidate: Candidate) {
        // The list of candidates stays within the room that it was made with, because growing the list would allocate.
        if self.candidates.len() == self.candidates.capacity() {
            return;
        }
        let (sound, sound_limit) = match candidate.sound {
            Some(Sound {
                key,
                limit: Some(limit),
            }) => (key, limit),
            _ => (0, 0),
        };
        self.limited |= sound != 0;
        self.candidates.push(Ranked {
            rank: candidate.rank(),
            voice: candidate.voice,
            bus: candidate.bus,
            sound,
            sound_limit,
        });
    }

    /// Calls `admit` with each candidate that is to be heard.
    ///
    /// The ranking takes the candidates in order, and the candidates that matter most come first.
    /// A candidate is admitted if its sound and every bus on its way to the master still have room for the candidate.
    /// The candidate then takes up room in each of them.
    pub fn admit(&mut self, limits: &impl Limits, mut admit: impl FnMut(u16)) {
        // There is room for every candidate, which is the most common case.
        // In that case there is nothing to decide.
        let room_for_all = match limits.lowest_limit() {
            Some(lowest) => self.candidates.len() <= lowest as usize,
            None => true,
        };
        if room_for_all && !self.limited {
            self.candidates.iter().for_each(|c| admit(c.voice));
            return;
        }

        self.candidates
            .sort_unstable_by_key(|candidate| candidate.rank);
        if self.limited {
            self.tally.fill((0, 0));
        }
        let tally = &mut self.tally;
        // The number of voices that have been admitted into each bus, by slot.
        let mut admitted = [0u16; MAX_BUSES];
        // A bus and the buses that the bus plays through, down to the master.
        // The walk never goes further than the number of buses, in case the graph ever holds a loop.
        // A slot that cannot hold a bus stands for the master, where a voice without a bus plays.
        let way = |bus: u16| {
            let exists = |bus: &u16| (*bus as usize) < MAX_BUSES;
            let first = Some(bus).filter(exists).unwrap_or(0);
            std::iter::successors(Some(first), move |&bus| limits.output(bus).filter(exists))
                .take(MAX_BUSES)
        };
        for candidate in &self.candidates {
            // The place where the sound of the candidate is counted, if the sound is counted.
            // This place is the slot that holds the key of the sound, or the free slot where the search ends.
            let counted = (candidate.sound != 0).then(|| {
                let mut slot = home(candidate.sound, Self::TALLY);
                while tally[slot].0 != 0 && tally[slot].0 != candidate.sound {
                    slot = (slot + 1) & (Self::TALLY - 1);
                }
                slot
            });
            if counted.is_some_and(|slot| tally[slot].1 >= candidate.sound_limit) {
                continue;
            }
            let room = way(candidate.bus).all(|bus| match limits.voice_limit(bus) {
                Some(limit) => admitted[bus as usize] < limit,
                None => true,
            });
            if !room {
                continue;
            }
            for bus in way(candidate.bus) {
                admitted[bus as usize] += 1;
            }
            if let Some(slot) = counted {
                tally[slot] = (candidate.sound, tally[slot].1 + 1);
            }
            admit(candidate.voice);
        }
    }
}

/// Which clip has which limit, as the control knows it.
/// A voice receives this information when the voice is started.
/// With this information, the audio thread can tell the voices that play one clip from all the other voices.
///
/// A clip is recognised by its `Arc`.
/// The code that brings clips to the rate of the device recognises a clip in the same way (see `crate::prepared`).
/// Here, the clip that counts is the clip as the caller holds it.
/// A loop and a one-shot of that clip may be played from two different copies.
pub(crate) struct ClipLimits {
    /// The entries, by the address of the clip.
    entries: HashMap<usize, ClipLimit>,
    /// The key that the next clip that receives a limit will have.
    next_key: u64,
    /// How many entries there may be before the code looks for the entries of clips that are gone and removes these entries.
    sweep_at: usize,
}

struct ClipLimit {
    /// This reference is weak, because this entry must not be what keeps the clip alive.
    /// But while the weak reference is held here, the allocation that it points to cannot be given to another clip.
    /// This is what makes the address of the clip a safe way to recognise the clip.
    clip: Weak<Clip>,
    sound: Sound,
}

impl ClipLimits {
    pub fn new() -> Self {
        Self {
            entries: HashMap::new(),
            next_key: 1,
            sweep_at: 64,
        }
    }

    /// Gives `clip` a limit, or takes the limit away with `None`.
    /// Returns the sound that tells the voices that play `clip` apart from the other voices, with its new limit.
    pub fn set(&mut self, clip: &Arc<Clip>, limit: Option<u16>) -> Sound {
        if self.entries.len() >= self.sweep_at {
            // Remove the clips that the caller has released since then.
            // The code does not do this at every call.
            // The code does this often enough that these clips are never more than the other clips.
            self.entries
                .retain(|_, entry| entry.clip.strong_count() > 0);
            self.sweep_at = self.entries.len() * 2 + 64;
        }
        let next_key = &mut self.next_key;
        let entry = self
            .entries
            .entry(Arc::as_ptr(clip) as usize)
            .or_insert_with(|| {
                let key = *next_key;
                *next_key += 1;
                ClipLimit {
                    clip: Arc::downgrade(clip),
                    sound: Sound { key, limit: None },
                }
            });
        entry.sound.limit = limit;
        entry.sound
    }

    /// A key that no clip has and that no clip will ever have.
    /// This key is for a sound that is not a clip: the sound of an event (see `crate::event`).
    pub fn new_key(&mut self) -> u64 {
        let key = self.next_key;
        self.next_key += 1;
        key
    }

    /// The sound that `clip` is, if `clip` has ever received a limit.
    pub fn of(&self, clip: &Arc<Clip>) -> Option<Sound> {
        let entry = self.entries.get(&(Arc::as_ptr(clip) as usize))?;
        // This is always true, for the reason given above.
        // The code checks it anyway.
        std::ptr::eq(entry.clip.as_ptr(), Arc::as_ptr(clip)).then_some(entry.sound)
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.entries.len()
    }
}

/// The place of each voice in the list of the mixer, by the id of the voice.
/// With this table, a command for one voice goes straight to that voice.
/// Without this table, the mixer would look through a thousand voices for each of a thousand commands, which is a million comparisons in one buffer.
///
/// The table is four times the size of the list.
/// The table keeps an id at the place that is computed from the id, or at the next free place after that.
/// The table belongs to the audio thread, and all its memory is there from the start.
pub(crate) struct Places {
    /// Each slot holds `(id, place)`.
    /// The id is 0 where there is nothing, and no voice has the id 0.
    slots: Box<[(u64, u16)]>,
}

impl Places {
    const SLOTS: usize = (MAX_VOICES * 4).next_power_of_two();

    pub fn new() -> Self {
        // The code writes to the table here, so that the audio thread is not the first to write to the table (see `crate::memory`).
        // The code first writes a place that is not zero, which takes real memory.
        // Then the code writes the intended place.
        let mut slots = vec![(0u64, u16::MAX); Self::SLOTS].into_boxed_slice();
        std::hint::black_box(&mut slots[..]).fill((0, 0));
        Self { slots }
    }

    /// The slot that `id` is in, or the free slot where the search for `id` ends.
    fn find(&self, id: u64) -> usize {
        let mut slot = home(id, Self::SLOTS);
        // The table is never full, so the search ends.
        // The table has room for four times the number of voices that there can be.
        while self.slots[slot].0 != 0 && self.slots[slot].0 != id {
            slot = (slot + 1) & (Self::SLOTS - 1);
        }
        slot
    }

    /// The place of voice `id`, if the voice has a place.
    pub fn get(&self, id: VoiceId) -> Option<u16> {
        let (found, place) = self.slots[self.find(id.number())];
        (found != 0).then_some(place)
    }

    /// Records that voice `id` is at `place`.
    /// It does not matter whether the voice was at another place before.
    pub fn set(&mut self, id: VoiceId, place: u16) {
        // The size of the table is the largest number of ids that the table would ever have to hold before the list of the mixer is full.
        // Also, 0 is not the id of any voice.
        if id.number() != 0 {
            self.slots[self.find(id.number())] = (id.number(), place);
        }
    }

    /// Forgets voice `id`, but only if the voice is recorded at `place`.
    /// This makes sure that the table does not forget another voice when an id is used twice.
    pub fn remove(&mut self, id: VoiceId, place: u16) {
        let mut hole = self.find(id.number());
        if self.slots[hole] != (id.number(), place) {
            return;
        }
        // The ids after the removed id that were pushed along by it, or pushed past it, move back up.
        // A hole must not cut off any id from its home.
        let mut next = hole;
        loop {
            next = (next + 1) & (Self::SLOTS - 1);
            let (other, _) = self.slots[next];
            if other == 0 {
                break;
            }
            // Whether the home of `other` is at the hole or before the hole, when going round from the hole to `next`.
            let from_home = next.wrapping_sub(home(other, Self::SLOTS)) & (Self::SLOTS - 1);
            let from_hole = next.wrapping_sub(hole) & (Self::SLOTS - 1);
            if from_home >= from_hole {
                self.slots[hole] = self.slots[next];
                hole = next;
            }
        }
        self.slots[hole] = (0, 0);
    }

    /// The number of voices that have a place.
    #[cfg(test)]
    pub fn len(&self) -> usize {
        self.slots.iter().filter(|slot| slot.0 != 0).count()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The buses as a list of (limit, output), by slot.
    /// The first bus is the master.
    struct Table(Vec<(Option<u16>, Option<u16>)>);

    impl Limits for Table {
        fn voice_limit(&self, slot: u16) -> Option<u16> {
            self.0[slot as usize].0
        }

        fn output(&self, slot: u16) -> Option<u16> {
            self.0[slot as usize].1
        }

        fn lowest_limit(&self) -> Option<u16> {
            self.0.iter().filter_map(|bus| bus.0).min()
        }
    }

    /// A candidate that has been left out so far, that plays on the master, and that started after the voices before it in the list.
    fn candidate(voice: u16, priority: u8, audibility: f32) -> Candidate {
        Candidate {
            voice,
            priority: Priority(priority),
            audibility,
            heard: false,
            started: voice as u32,
            bus: 0,
            sound: None,
        }
    }

    /// The voices that are admitted among `candidates`, in the order in which they were admitted.
    fn admitted(candidates: &[Candidate], limits: &Table) -> Vec<u16> {
        let mut ranking = Ranking::new();
        // This runs two times, because nothing must remain from one block to the next block.
        for _ in 0..2 {
            ranking.clear();
            for &candidate in candidates {
                ranking.push(candidate);
            }
        }
        let mut voices = Vec::new();
        ranking.admit(limits, |voice| voices.push(voice));
        voices
    }

    #[test]
    fn with_room_for_all_every_candidate_is_heard() {
        let candidates = [
            candidate(0, 0, 0.001),
            candidate(1, 255, 1.0),
            candidate(2, 128, 0.5),
        ];
        let no_limit = Table(vec![(None, None)]);
        assert_eq!(admitted(&candidates, &no_limit), [0, 1, 2]);
        let just_enough = Table(vec![(Some(3), None)]);
        assert_eq!(admitted(&candidates, &just_enough), [0, 1, 2]);
        assert!(admitted(&[], &just_enough).is_empty());
    }

    #[test]
    fn priority_comes_first_then_loudness_then_age() {
        let candidates = [
            candidate(0, 128, 0.2),
            candidate(1, 128, 0.9),
            candidate(2, 64, 1.0),
            candidate(3, 200, 0.01),
            candidate(4, 128, 0.9),
            candidate(5, 128, 0.5),
        ];
        let limit = |n| Table(vec![(Some(n), None)]);
        // The faint voice that matters most comes before any loud voice.
        assert_eq!(admitted(&candidates, &limit(1)), [3]);
        // Then comes the loudest voice of the next priority.
        // Of two voices that are equally loud, the voice that started last comes first.
        assert_eq!(admitted(&candidates, &limit(2)), [3, 4]);
        assert_eq!(admitted(&candidates, &limit(4)), [3, 4, 1, 5]);
        // The loudest voice of all comes last, because it matters least.
        assert_eq!(admitted(&candidates, &limit(5)), [3, 4, 1, 5, 0]);
        assert!(admitted(&candidates, &limit(0)).is_empty());
    }

    #[test]
    fn a_voice_being_heard_keeps_its_place_against_one_hardly_louder() {
        let held = Candidate {
            heard: true,
            ..candidate(0, 128, 0.5)
        };
        let one = Table(vec![(Some(1), None)]);
        // A voice that is only a little louder does not take the place.
        assert_eq!(admitted(&[held, candidate(1, 128, 0.6)], &one), [0]);
        // A voice that is louder by one half takes the place.
        assert_eq!(admitted(&[held, candidate(1, 128, 0.8)], &one), [1]);
        // A voice that matters more also takes the place, even if it is very faint.
        assert_eq!(admitted(&[held, candidate(1, 129, 0.01)], &one), [1]);

        // A voice that has only just started is treated the same as a voice that is being heard.
        // If the new voice is louder, the new voice is the one that is heard.
        let just_started = |audibility| Candidate {
            heard: true,
            ..candidate(1, 128, audibility)
        };
        assert_eq!(admitted(&[held, just_started(0.6)], &one), [1]);
        assert_eq!(admitted(&[held, just_started(0.4)], &one), [0]);
        // If the two voices are equally loud, the newer voice is also the one that is heard.
        assert_eq!(admitted(&[held, just_started(0.5)], &one), [1]);
        let older = Candidate {
            started: 0,
            ..just_started(0.5)
        };
        let newer = Candidate { started: 7, ..held };
        assert_eq!(admitted(&[newer, older], &one), [0]);
    }

    #[test]
    fn levels_within_a_hair_of_each_other_count_as_equal() {
        // The newer voice wins, although the older voice is louder by the last bit of a float.
        let one = Table(vec![(Some(1), None)]);
        let older = candidate(0, 128, f32::from_bits(0.5f32.to_bits() + 1));
        let newer = candidate(1, 128, 0.5);
        assert_eq!(admitted(&[older, newer], &one), [1]);
        // When one voice is louder by one part in a thousand, the louder voice wins.
        let louder = candidate(0, 128, 0.5005);
        assert_eq!(admitted(&[louder, newer], &one), [0]);
    }

    #[test]
    fn a_sound_limits_the_voices_playing_it_whatever_bus_they_are_on() {
        // master (4) <- effects (2)
        let buses = Table(vec![(Some(4), None), (Some(2), Some(0))]);
        let shot = Sound {
            key: 77,
            limit: Some(2),
        };
        let unlimited = Sound {
            key: 78,
            limit: None,
        };
        let playing = |voice: u16, bus: u16, audibility: f32, sound| Candidate {
            bus,
            sound,
            ..candidate(voice, 128, audibility)
        };
        let candidates = [
            playing(0, 0, 0.9, Some(shot)),
            playing(1, 1, 0.8, Some(shot)),
            playing(2, 0, 0.7, Some(shot)),
            playing(3, 1, 0.6, None),
            playing(4, 1, 0.5, Some(unlimited)),
            playing(5, 1, 0.4, Some(unlimited)),
            playing(6, 0, 0.3, None),
        ];
        // The two loudest shots are admitted, on any bus.
        // The third shot takes no place on its bus, and this leaves room on the master for the last voice.
        // A sound without a limit is treated the same as no sound.
        assert_eq!(admitted(&candidates, &buses), [0, 1, 3, 6]);

        // A voice that its bus has no room for does not count against its sound either.
        // The shot after that voice is heard in its place.
        let crowded = [
            playing(0, 1, 0.9, None),
            playing(1, 1, 0.8, None),
            playing(2, 1, 0.7, Some(shot)),
            playing(3, 0, 0.6, Some(shot)),
            playing(4, 0, 0.5, Some(shot)),
            playing(5, 0, 0.4, Some(shot)),
        ];
        assert_eq!(admitted(&crowded, &buses), [0, 1, 3, 4]);

        // When every bus has room for every voice, the limit of a sound still applies.
        // A limit of zero voices lets no voice of that sound through.
        let wide = Table(vec![(None, None), (None, Some(0))]);
        assert_eq!(admitted(&candidates, &wide), [0, 1, 3, 4, 5, 6]);
        let never = Sound {
            key: 5,
            limit: Some(0),
        };
        let silenced = [playing(0, 0, 0.9, Some(never)), playing(1, 0, 0.1, None)];
        assert_eq!(admitted(&silenced, &wide), [1]);
    }

    #[test]
    fn many_sounds_each_keep_their_own_count() {
        // The voices are in groups of four, and each group plays its own sound.
        // This is done block after block, and the third block uses the sounds of the first block.
        // Each sound gets its two voices every time, whatever was counted before.
        let wide = Table(vec![(None, None)]);
        let mut ranking = Ranking::new();
        for block in 0..3u64 {
            ranking.clear();
            for voice in 0..MAX_VOICES as u16 {
                let sound = Sound {
                    key: 1 + (block % 2) * 1000 + (voice / 4) as u64 * 4096,
                    limit: Some(2),
                };
                ranking.push(Candidate {
                    sound: Some(sound),
                    ..candidate(voice, 128, 0.5)
                });
            }
            let mut voices = Vec::new();
            ranking.admit(&wide, |voice| voices.push(voice));
            voices.sort_unstable();
            // The two voices that started last, in every group of four.
            let expected: Vec<u16> = (0..MAX_VOICES as u16).filter(|v| v % 4 >= 2).collect();
            assert_eq!(voices, expected, "block {block}");
        }
    }

    #[test]
    fn a_clip_is_known_by_its_arc_for_as_long_as_it_lives() {
        let clip = |value: f32| {
            Arc::new(Clip {
                samples: vec![value; 4],
                sample_rate: 48_000,
                channels: 1,
            })
        };
        let mut limits = ClipLimits::new();
        let (shot, thud) = (clip(0.1), clip(0.1));
        assert_eq!(limits.of(&shot), None);

        let sound = limits.set(&shot, Some(3));
        assert_eq!(sound.limit, Some(3));
        assert_ne!(sound.key, 0);
        assert_eq!(limits.of(&shot), Some(sound));
        assert_eq!(limits.of(&shot.clone()), Some(sound), "the same clip");
        // Another clip is another sound, even if it is the same sample for sample.
        assert_eq!(limits.of(&thud), None);
        let other = limits.set(&thud, Some(1));
        assert_ne!(other.key, sound.key);

        // With a new limit, or with no limit, the sound is still the same sound.
        // The limit is about the voices that already play this sound.
        assert_eq!(limits.set(&shot, Some(5)).key, sound.key);
        let unlimited = limits.set(&shot, None);
        assert_eq!((unlimited.key, unlimited.limit), (sound.key, None));
        assert_eq!(limits.of(&shot), Some(unlimited));
    }

    #[test]
    fn the_limits_of_clips_that_are_gone_do_not_pile_up() {
        let mut limits = ClipLimits::new();
        let kept = Arc::new(Clip {
            samples: vec![0.0; 4],
            sample_rate: 48_000,
            channels: 1,
        });
        let sound = limits.set(&kept, Some(2));
        for _ in 0..10_000 {
            let passing = Arc::new(Clip {
                samples: vec![0.0; 4],
                sample_rate: 48_000,
                channels: 1,
            });
            let its_own = limits.set(&passing, Some(1));
            // The clip is never mistaken for a clip that was at the same address before it.
            assert_ne!(its_own.key, sound.key);
            assert_eq!(limits.of(&passing), Some(its_own));
        }
        assert!(limits.len() < 300, "{} entries", limits.len());
        assert_eq!(limits.of(&kept), Some(sound));
    }

    #[test]
    fn a_bus_limits_the_voices_playing_into_it_and_into_the_buses_under_it() {
        // master (4) <- effects (3) <- footsteps (1)
        //                           <- impacts
        //            <- music
        let buses = Table(vec![
            (Some(4), None),
            (Some(3), Some(0)),
            (Some(1), Some(1)),
            (None, Some(1)),
            (None, Some(0)),
        ]);
        let on = |voice: u16, bus: u16, audibility: f32| Candidate {
            bus,
            ..candidate(voice, 128, audibility)
        };
        let candidates = [
            on(0, 2, 0.9),
            on(1, 2, 0.8),
            on(2, 3, 0.7),
            on(3, 3, 0.6),
            on(4, 3, 0.5),
            on(5, 4, 0.1),
            on(6, 4, 0.05),
            on(7, 1, 0.65),
        ];
        // First, one footstep is admitted: the louder footstep.
        // Then the impacts and the voices that play straight into `effects` are admitted, by loudness, until `effects` is full.
        // Then music is admitted, until the master is full.
        assert_eq!(admitted(&candidates, &buses), [0, 2, 7, 5]);

        // The quiet music matters more, so it is admitted first.
        // The master then has only two places left for all the other voices.
        let mut music_first = candidates;
        music_first[5].priority = Priority::HIGH;
        music_first[6].priority = Priority::HIGH;
        assert_eq!(admitted(&music_first, &buses), [5, 6, 0, 2]);
    }

    #[test]
    fn a_graph_that_should_not_be_is_no_trap() {
        // Two buses play into each other, and a voice is on a slot that the table does not have.
        // The choosing still ends.
        let looped = Table(vec![(Some(1), Some(1)), (None, Some(0))]);
        let stray = Candidate {
            bus: 60_000,
            ..candidate(1, 128, 0.5)
        };
        assert_eq!(admitted(&[candidate(0, 128, 0.9), stray], &looped), [0]);
    }

    #[test]
    fn a_place_is_found_by_its_id_until_it_is_removed() {
        let mut places = Places::new();
        let ids: Vec<VoiceId> = (0..MAX_VOICES).map(|_| VoiceId::new()).collect();
        assert_eq!(places.get(ids[0]), None);
        for (place, &id) in ids.iter().enumerate() {
            places.set(id, place as u16);
        }
        assert_eq!(places.len(), MAX_VOICES);
        for (place, &id) in ids.iter().enumerate() {
            assert_eq!(places.get(id), Some(place as u16));
        }
        assert_eq!(places.get(VoiceId::new()), None);

        // After a voice is moved, the voice is found at its new place.
        places.set(ids[7], 900);
        assert_eq!(places.get(ids[7]), Some(900));
        assert_eq!(places.len(), MAX_VOICES);

        // After a voice is removed, the voice is no longer found.
        // But the voice is still found when the entry under its id is not at the given place.
        places.remove(ids[7], 7);
        assert_eq!(places.get(ids[7]), Some(900));
        places.remove(ids[7], 900);
        assert_eq!(places.get(ids[7]), None);
        places.remove(ids[7], 900);
        assert_eq!(places.len(), MAX_VOICES - 1);
    }

    #[test]
    fn places_come_and_go_by_the_thousand_without_one_being_lost() {
        // The test compares the table with a plain map, through many more additions and removals than the table has slots.
        // Every id that should be found is found at its place, and no other id is found.
        use std::collections::HashMap;
        let mut places = Places::new();
        let mut expected: HashMap<VoiceId, u16> = HashMap::new();
        let mut live: Vec<VoiceId> = Vec::new();
        let mut seed = 7u32;
        let mut random = move |below: usize| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) as usize % below
        };
        for round in 0..60_000 {
            // At first the table fills up, and then about as many ids go out as come in.
            // The ids come in runs, as they normally come, and also from far apart, as they may come.
            let adding = live.len() < MAX_VOICES && (round < 900 || random(2) == 0);
            if adding {
                let id = VoiceId::new();
                if random(50) == 0 {
                    for _ in 0..random(5000) {
                        VoiceId::new();
                    }
                }
                let place = random(MAX_VOICES) as u16;
                places.set(id, place);
                expected.insert(id, place);
                live.push(id);
            } else if !live.is_empty() {
                let id = live.swap_remove(random(live.len()));
                let place = expected.remove(&id).unwrap();
                places.remove(id, place);
                assert_eq!(places.get(id), None);
            }
            if round % 97 == 0 {
                for (&id, &place) in &expected {
                    assert_eq!(places.get(id), Some(place), "round {round}");
                }
                assert_eq!(places.len(), expected.len());
            }
        }
        assert!(expected.len() > 100);
    }

    #[test]
    fn there_is_room_for_as_many_candidates_as_voices_and_no_more() {
        let mut ranking = Ranking::new();
        for voice in 0..MAX_VOICES as u16 + 10 {
            ranking.push(candidate(voice, 128, 1.0 / (voice + 1) as f32));
        }
        let mut voices = Vec::new();
        ranking.admit(&Table(vec![(Some(3), None)]), |voice| voices.push(voice));
        assert_eq!(voices, [0, 1, 2]);
        let mut count = 0;
        ranking.admit(&Table(vec![(None, None)]), |_| count += 1);
        assert_eq!(count, MAX_VOICES);
    }
}
