// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
// If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! How far a voice has come through its sound (see [`AudioEngine::voice_progress`](crate::AudioEngine::voice_progress)).
//!
//! Only the audio thread knows this.
//! Each voice shares one number with the control, and the audio thread writes its playhead there at the end of each buffer.
//! The audio thread never waits for this number, and never allocates it: the control makes it when the voice is started.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::Clip;
use crate::stream::{StreamReader, StreamTiming};

/// How far a voice has come through its sound (see [`AudioEngine::voice_progress`](crate::AudioEngine::voice_progress)).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VoiceProgress {
    /// The place in the sound that the voice has reached, in seconds from the start of the sound.
    /// This is a place in the recording, and not the time since the voice was started.
    /// At a pitch of 2 it goes twice as fast as the clock, and it stays where it is while the bus of the voice is on pause.
    /// In a sound that loops, it goes back to 0 each time the sound starts again.
    pub position: f64,
    /// The length of the sound in seconds, as it was recorded.
    /// The value is `None` for a stream whose length is not known, or not known yet (see [`FrameSource::frame_count`](crate::FrameSource::frame_count)).
    pub length: Option<f64>,
}

/// The playhead of a voice, in frames of its source, as the audio thread last wrote it.
#[derive(Debug, Clone, Default)]
pub(crate) struct SharedPlayhead(Arc<AtomicU64>);

impl SharedPlayhead {
    pub fn write(&self, playhead: f64) {
        // `Release` here and `Acquire` below: who sees this playhead also sees everything that the audio thread saw before.
        // A playhead in the second lap of a stream then never comes without the length of the lap.
        self.0.store(playhead.to_bits(), Ordering::Release);
    }

    fn read(&self) -> f64 {
        f64::from_bits(self.0.load(Ordering::Acquire))
    }
}

/// What the control keeps about a voice, to say how far the voice has come.
pub(crate) struct Following {
    playhead: SharedPlayhead,
    sample_rate: u32,
    length: Length,
}

enum Length {
    /// The length of a clip, in seconds.
    Known(f64),
    /// The length of a stream is learned while the stream is decoded.
    Stream(StreamTiming),
}

impl Following {
    pub fn clip(clip: &Clip) -> Self {
        let sample_rate = clip.sample_rate.max(1);
        Self {
            playhead: SharedPlayhead::default(),
            sample_rate,
            length: Length::Known(clip.frame_count() as f64 / f64::from(sample_rate)),
        }
    }

    pub fn stream(reader: &StreamReader) -> Self {
        Self {
            playhead: SharedPlayhead::default(),
            sample_rate: reader.sample_rate().max(1),
            length: Length::Stream(reader.timing()),
        }
    }

    /// The end that the audio thread writes to.
    pub fn playhead(&self) -> SharedPlayhead {
        self.playhead.clone()
    }

    pub fn progress(&self) -> VoiceProgress {
        // The playhead is read before the length of a lap, for the reason that `SharedPlayhead::write` gives.
        let played = self.playhead.read() / f64::from(self.sample_rate);
        let (position, length) = match &self.length {
            Length::Known(length) => (played, Some(*length)),
            // The playhead of a stream does not go back when the stream loops, so the laps are taken off here.
            Length::Stream(timing) => match timing.lap() {
                Some(lap) => (played % lap, Some(lap)),
                None => (played, timing.length()),
            },
        };
        VoiceProgress {
            // The last step of a voice can take the playhead a little past the end.
            position: length.map_or(position, |length| position.min(length)),
            length,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_playhead_past_the_end_is_told_as_the_end() {
        let clip = Clip {
            samples: vec![0.0; 2 * 4000],
            sample_rate: 8000,
            channels: 2,
        };
        let following = Following::clip(&clip);
        let at = |playhead| {
            following.playhead().write(playhead);
            let progress = following.progress();
            assert_eq!(progress.length, Some(0.5));
            progress.position
        };
        assert_eq!(at(1000.0), 0.125);
        assert_eq!(at(4000.0), 0.5);
        assert_eq!(at(4001.5), 0.5);
        // A clip whose sample rate is not a rate gives numbers all the same.
        let odd = Clip {
            samples: Vec::new(),
            sample_rate: 0,
            channels: 0,
        };
        let progress = Following::clip(&odd).progress();
        assert_eq!((progress.position, progress.length), (0.0, Some(0.0)));
    }
}
