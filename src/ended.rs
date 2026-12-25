// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
// If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! The voices that have ended, for a game that wants to know (see [`AudioEngine::ended_voices`](crate::AudioEngine::ended_voices)).
//!
//! The audio thread does nothing more for this.
//! It already sends each finished voice back, so that the voice is dropped on another thread (see `crate::mixer`).
//! The control writes down what it takes back, and the game reads this when it wants.

use std::collections::VecDeque;

use crate::emitter::EmitterId;
use crate::event::EventId;
use crate::mixer::VoiceId;

/// The number of ended voices that the engine keeps for a program that does not ask for them.
/// When one more voice ends, the engine forgets the oldest.
pub const MAX_ENDED_VOICES: usize = 4096;

/// A voice that has ended (see [`AudioEngine::ended_voices`](crate::AudioEngine::ended_voices)).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EndedVoice {
    pub voice: VoiceId,
    /// The event that the voice was an instance of.
    /// The value is `None` for a voice that the program played with no event.
    pub event: Option<EventId>,
    /// The emitter that the event was posted on.
    /// The value is `None` if there was no emitter, or if the emitter was removed while the voice played.
    pub emitter: Option<EmitterId>,
    pub why: EndReason,
}

/// Why a voice has ended (see [`EndedVoice`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum EndReason {
    /// The sound played to its end.
    /// This is also the reason for a sound that nobody heard because of a limit or of its distance: such a sound goes on in silence until its end.
    Finished,
    /// The program stopped the voice, or faded it out.
    /// The voice, its event or its emitter was told to stop.
    /// This is the reason even if the sound came to its end during the fade.
    Stopped,
    /// The voice was cut off to make room for a voice that matters more (see [`MAX_VOICES`](crate::MAX_VOICES)).
    Replaced,
    /// The voice never played.
    /// The event is gone or has no sounds, the emitter is gone, the sound could not be opened, there was no room for one more voice, or the engine has no output at all.
    NotPlayed,
}

/// The voices that have ended and that the program has not asked for yet, oldest first.
#[derive(Default)]
pub(crate) struct Ended {
    voices: VecDeque<EndedVoice>,
}

impl Ended {
    pub fn add(&mut self, voice: EndedVoice) {
        if self.voices.len() == MAX_ENDED_VOICES {
            self.voices.pop_front();
        }
        self.voices.push_back(voice);
    }

    pub fn take(&mut self) -> Vec<EndedVoice> {
        self.voices.drain(..).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_oldest_voices_are_forgotten_when_nobody_asks() {
        let mut ended = Ended::default();
        let voices: Vec<EndedVoice> = (0..MAX_ENDED_VOICES + 3)
            .map(|_| EndedVoice {
                voice: VoiceId::new(),
                event: None,
                emitter: None,
                why: EndReason::Finished,
            })
            .collect();
        for &voice in &voices {
            ended.add(voice);
        }
        assert_eq!(ended.take(), voices[3..]);
        assert_eq!(ended.take(), []);
    }
}
