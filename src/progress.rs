// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
// If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! How far a voice has come through its sound (see [`AudioEngine::voice_progress`](crate::AudioEngine::voice_progress)).
//!
//! Only the audio thread knows this.
//! Each voice shares one number with the control, and the audio thread writes there the place that it has reached, at the end of each buffer.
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
    /// In a sound that loops, it goes back to 0 each time the sound starts again, or to the start of its [`LoopRegion`](crate::LoopRegion).
    pub position: f64,
    /// The length of the sound in seconds, as it was recorded.
    /// For a sound that repeats a part that stops before its end, this is the end of this part, because the rest is never heard.
    /// The value is `None` for a stream whose length is not known, or not known yet (see [`FrameSource::frame_count`](crate::FrameSource::frame_count)).
    pub length: Option<f64>,
}

/// The place that a voice has reached in its sound, in seconds, as the audio thread last wrote it.
#[derive(Debug, Clone, Default)]
pub(crate) struct SharedPlace(Arc<AtomicU64>);

impl SharedPlace {
    pub fn write(&self, seconds: f64) {
        // `Release` here and `Acquire` below: who sees this place also sees everything that the audio thread saw before.
        // A place in the second lap of a stream then never comes without the ends of the lap.
        self.0.store(seconds.to_bits(), Ordering::Release);
    }

    fn read(&self) -> f64 {
        f64::from_bits(self.0.load(Ordering::Acquire))
    }
}

/// The place in the lap from `start` to `end` that `place` stands for, if it is in a later lap.
fn in_lap(place: f64, start: f64, end: f64) -> f64 {
    if place >= end && end > start {
        start + (place - start) % (end - start)
    } else {
        place
    }
}

/// What the control keeps about a voice, to say how far the voice has come.
pub(crate) struct Following {
    place: SharedPlace,
    length: Length,
}

enum Length {
    /// The length of a clip, in seconds.
    Known(f64),
    /// The length of a stream is learned while the stream is decoded.
    Stream(StreamTiming),
}

impl Following {
    /// A voice that plays `clip` from `start`, in seconds.
    /// `region` is the part of the clip that repeats, in frames, if it is not the whole clip.
    pub fn clip(clip: &Clip, region: Option<(usize, usize)>, start: f64) -> Self {
        let seconds = |frames| frames as f64 / f64::from(clip.sample_rate.max(1));
        let (from, end) = region.unwrap_or((0, clip.frame_count()));
        let (from, end) = (seconds(from), seconds(end));
        let start = match region {
            Some(_) => in_lap(start, from, end),
            None => start,
        };
        Self::new(Length::Known(end), start)
    }

    pub fn stream(reader: &StreamReader, start: f64) -> Self {
        Self::new(Length::Stream(reader.timing()), start)
    }

    fn new(length: Length, start: f64) -> Self {
        let place = SharedPlace::default();
        place.write(start);
        Self { place, length }
    }

    /// The end that the audio thread writes to.
    pub fn place(&self) -> SharedPlace {
        self.place.clone()
    }

    pub fn progress(&self) -> VoiceProgress {
        // The place is read before the ends of a lap, for the reason that `SharedPlace::write` gives.
        let place = self.place.read();
        let (position, length) = match &self.length {
            Length::Known(length) => (place, Some(*length)),
            Length::Stream(timing) => match timing.lap() {
                // The place in a stream does not go back when the stream loops, so the laps are taken off here.
                Some((start, end)) => (in_lap(place, start, end), Some(end)),
                None => (place, timing.length()),
            },
        };
        VoiceProgress {
            // The last step of a voice can take it a little past the end.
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
        let following = Following::clip(&clip, None, 0.0);
        let at = |place| {
            following.place().write(place);
            let progress = following.progress();
            assert_eq!(progress.length, Some(0.5));
            progress.position
        };
        assert_eq!(at(0.125), 0.125);
        assert_eq!(at(0.5), 0.5);
        assert_eq!(at(0.5001), 0.5);
        // A clip whose sample rate is not a rate gives numbers all the same.
        let odd = Clip {
            samples: Vec::new(),
            sample_rate: 0,
            channels: 0,
        };
        let progress = Following::clip(&odd, None, 0.0).progress();
        assert_eq!((progress.position, progress.length), (0.0, Some(0.0)));
    }
}
