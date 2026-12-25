// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
// If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! The places in a sound that a voice starts from and goes back to.

/// The part of a sound that is repeated when the sound loops, for a sound that has an introduction (see [`Playback::loop_region`](crate::Playback::loop_region)).
///
/// The sound plays from its start to `end`, and then again and again from `start` to `end`.
/// What is before `start` is heard one time, and what is after `end` is never heard.
/// There is no gap between two laps: the frame at `start` follows the last frame before `end`.
///
/// The two times are in seconds from the start of the sound, as it was recorded.
/// They are brought to the nearest frame of the recording.
/// So a place that is known as a number of frames is given exactly by this number divided by the sample rate.
///
/// If the region holds no frame of the sound, the whole sound loops.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct LoopRegion {
    pub start: f64,
    /// `None`, the default, means the end of the sound.
    pub end: Option<f64>,
}

/// A time in seconds as a number of frames.
/// A time before the start of the sound, or that is not a number, is the start.
pub(crate) fn frame_at(seconds: f64, sample_rate: u32) -> u64 {
    // (`as` brings a number that is out of range to the nearest number in range, and makes a NaN 0.)
    (seconds * f64::from(sample_rate)).round() as u64
}

impl LoopRegion {
    /// The first frame of the region, and the frame after its last frame, in a sound of `frames` frames.
    pub(crate) fn within(region: Option<Self>, sample_rate: u32, frames: usize) -> (usize, usize) {
        let region = region.unwrap_or_default();
        let place = |seconds| usize::try_from(frame_at(seconds, sample_rate)).unwrap_or(frames);
        let start = place(region.start);
        let end = region.end.map_or(frames, place).min(frames);
        if start < end {
            (start, end)
        } else {
            (0, frames)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_region_is_told_in_frames_of_the_sound_that_it_is_in() {
        let within = |start, end| LoopRegion::within(Some(LoopRegion { start, end }), 44_100, 1000);
        assert_eq!(LoopRegion::within(None, 44_100, 1000), (0, 1000));
        // Every frame of a recording can be named exactly.
        for frame in 1..1000 {
            let seconds = f64::from(frame) / 44_100.0;
            assert_eq!(within(seconds, None), (frame as usize, 1000));
            assert_eq!(within(0.0, Some(seconds)), (0, frame as usize));
        }
        assert_eq!(within(0.01, Some(9.0)), (441, 1000));
        // A region that holds nothing of the sound is the whole sound.
        for (start, end) in [
            (0.01, Some(0.01)),
            (0.01, Some(0.005)),
            (9.0, None),
            (f64::INFINITY, None),
            (0.0, Some(0.0)),
            (0.0, Some(f64::NAN)),
        ] {
            assert_eq!(within(start, end), (0, 1000), "{start} {end:?}");
        }
        assert_eq!(within(-3.0, None), (0, 1000));
        assert_eq!(within(f64::NAN, Some(0.01)), (0, 441));
    }
}
