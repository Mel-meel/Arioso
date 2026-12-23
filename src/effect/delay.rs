// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
// If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! The delay effect plays the sound again, some time later.
//! The sound comes back once, or again and again when each echo is fed back into the delay a little quieter.
//!
//! The delay keeps the sound that came in, in a line that is as long as the longest delay that is possible.
//! The delay writes to the line at one point, and reads from the line `time` behind that point.

use super::{Ramp, finite_or_zero, glide_frames, kept, settle};
use crate::memory;
use crate::parameter::Setting;

/// The settings of a delay.
///
/// ```
/// use arioso::Delay;
///
/// // A canyon: the echoes are a third of a second apart, and each echo is at 60 % of the echo before it.
/// let canyon = Delay { time: 0.33, feedback: 0.6, ..Delay::default() };
/// // This delay is on a bus of its own, and sends feed the bus, so the delay gives only the echoes.
/// let echoes_only = Delay { dry: 0.0, wet: 1.0, ..canyon };
/// # assert_eq!(echoes_only.time, 0.33);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Delay {
    /// The time between the sound and each echo, in seconds: from one frame to [`Delay::MAX_TIME`].
    /// The default value is 0.25.
    pub time: f32,
    /// The part of each echo that goes back in to make the next echo, from 0 (a single echo) to 0.95.
    /// The default value is 0.4.
    pub feedback: f32,
    /// The gain of the sound as it came in.
    /// The default value is 1.
    pub dry: f32,
    /// The gain of the echoes.
    /// The default value is 0.5.
    pub wet: f32,
}

impl Delay {
    /// The longest `time` that is possible, in seconds.
    /// Every delay has the memory for this time from the start: two seconds of stereo sound at the sample rate of the device, which is 768 kB at 48 kHz.
    /// So the time of a delay can change, and the audio thread never allocates memory.
    pub const MAX_TIME: f32 = 2.0;
}

impl Default for Delay {
    fn default() -> Self {
        Self {
            time: 0.25,
            feedback: 0.4,
            dry: 1.0,
            wet: 0.5,
        }
    }
}

/// A delay that is running.
pub(crate) struct State {
    sample_rate: f32,
    /// The last `frames` stereo frames that came in, with the echoes that were fed back.
    /// The frames are interleaved.
    /// The frames are written in a circle: after the last place, the next frame goes to the first place.
    line: Box<[f32]>,
    frames: usize,
    /// The frame that is written next.
    write: usize,
    /// The number of frames back from which the echo is read.
    delay: usize,
    /// The number of frames back that is wanted, when this number has changed...
    target: usize,
    /// ...and the number of frames back that the delay is moving to.
    /// The delay does not slide the reading point, because that would bend the pitch of everything in the line.
    /// The delay fades from the old point to the new point.
    next: Option<usize>,
    fade: Ramp,
    feedback: Ramp,
    dry: Ramp,
    wet: Ramp,
}

impl State {
    pub fn new(delay: &Delay, sample_rate: f32) -> Self {
        // One frame more than the longest delay, so that the point that is read is never the point that is written.
        let frames = (Delay::MAX_TIME * sample_rate).ceil() as usize + 1;
        let mut state = Self {
            sample_rate,
            line: memory::silence(frames * 2),
            frames,
            write: 0,
            delay: 1,
            target: 1,
            next: None,
            fade: Ramp::at(1.0),
            feedback: Ramp::at(0.0),
            dry: Ramp::at(0.0),
            wet: Ramp::at(0.0),
        };
        state.set(delay);
        // There is nothing to glide from, so the delay starts with the settings that were asked for.
        state.arrive();
        state
    }

    pub fn set(&mut self, delay: &Delay) {
        let time = kept(Setting::DelayTime, delay.time, Delay::default().time);
        self.target = ((time * self.sample_rate).round() as usize).clamp(1, self.frames - 1);
        let glide = glide_frames(self.sample_rate);
        let feedback = kept(
            Setting::DelayFeedback,
            delay.feedback,
            Delay::default().feedback,
        );
        self.feedback.set(feedback, glide);
        self.dry.set(finite_or_zero(delay.dry), glide);
        self.wet.set(finite_or_zero(delay.wet), glide);
    }

    /// Returns the frame that came in `delay` frames ago.
    fn read(&self, delay: usize) -> (f32, f32) {
        let at = (self.write + self.frames - delay) % self.frames * 2;
        (self.line[at], self.line[at + 1])
    }

    pub fn process(&mut self, samples: &mut [f32]) {
        for pair in samples.chunks_exact_mut(2) {
            if self.next.is_none() && self.delay != self.target {
                self.next = Some(self.target);
                self.fade = Ramp::at(0.0);
                self.fade.set(1.0, glide_frames(self.sample_rate));
            }
            let mut echo = self.read(self.delay);
            if let Some(next) = self.next {
                let along = self.fade.advance();
                let other = self.read(next);
                echo = (
                    echo.0 * (1.0 - along) + other.0 * along,
                    echo.1 * (1.0 - along) + other.1 * along,
                );
                if !self.fade.is_gliding() {
                    self.delay = next;
                    self.next = None;
                }
            }

            let feedback = self.feedback.advance();
            let (dry, wet) = (self.dry.advance(), self.wet.advance());
            // The echoes of echoes become quieter for ever and never reach zero.
            // So the delay sets them to zero when they are too small to matter.
            let at = self.write * 2;
            self.line[at] = settle(pair[0] + echo.0 * feedback);
            self.line[at + 1] = settle(pair[1] + echo.1 * feedback);
            self.write += 1;
            if self.write == self.frames {
                self.write = 0;
            }
            pair[0] = pair[0] * dry + echo.0 * wet;
            pair[1] = pair[1] * dry + echo.1 * wet;
        }
    }

    /// Sets every setting to the value that it was moving to.
    pub fn arrive(&mut self) {
        self.delay = self.target;
        self.next = None;
        for ramp in [&mut self.feedback, &mut self.dry, &mut self.wet] {
            ramp.snap();
        }
    }

    pub fn reset(&mut self) {
        self.line.fill(0.0);
        self.arrive();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const RATE: f32 = 48_000.0;

    /// Runs `state` on `frames` frames, in blocks of different lengths.
    /// The input is a single frame with `first` on the left side and half of `first` on the right side, then silence.
    /// Returns the left side, then the right side.
    fn response(state: &mut State, first: f32, frames: usize) -> (Vec<f32>, Vec<f32>) {
        let mut samples = vec![0.0; frames * 2];
        samples[0] = first;
        samples[1] = first / 2.0;
        let mut rest = &mut samples[..];
        let mut length = 2;
        while !rest.is_empty() {
            let (block, after) = rest.split_at_mut(length.min(rest.len()));
            state.process(block);
            rest = after;
            length = (length * 7 + 2) % 1024 + 2;
        }
        (
            samples.chunks(2).map(|frame| frame[0]).collect(),
            samples.chunks(2).map(|frame| frame[1]).collect(),
        )
    }

    #[test]
    fn each_echo_comes_a_delay_after_the_last_and_fainter_by_the_feedback() {
        let delay = Delay {
            time: 0.01,
            feedback: 0.5,
            dry: 1.0,
            wet: 0.25,
        };
        let mut state = State::new(&delay, RATE);
        let (left, right) = response(&mut state, 1.0, 2400);
        for (frame, &sample) in left.iter().enumerate() {
            let expected = match (frame / 480, frame % 480) {
                (0, 0) => 1.0,
                (echo, 0) => 0.25 * 0.5f32.powi(echo as i32 - 1),
                _ => 0.0,
            };
            assert_eq!(sample, expected, "frame {frame}");
            assert_eq!(right[frame], expected / 2.0, "frame {frame}, right");
        }
    }

    #[test]
    fn without_feedback_there_is_one_echo() {
        let delay = Delay {
            time: 0.5,
            feedback: 0.0,
            dry: 0.0,
            wet: 1.0,
        };
        let mut state = State::new(&delay, RATE);
        let (left, _) = response(&mut state, 0.75, 60_000);
        let heard: Vec<(usize, f32)> = left
            .iter()
            .copied()
            .enumerate()
            .filter(|&(_, sample)| sample != 0.0)
            .collect();
        assert_eq!(heard, [(24_000, 0.75)]);
    }

    #[test]
    fn the_time_goes_from_a_single_frame_to_the_longest_there_is() {
        for (time, frames) in [
            (0.0, 1),
            (-1.0, 1),
            (1.0 / RATE, 1),
            (Delay::MAX_TIME, 96_000),
            (50.0, 96_000),
            (f32::INFINITY, 96_000),
            (f32::NAN, 12_000),
        ] {
            let delay = Delay {
                time,
                feedback: 0.0,
                dry: 0.0,
                wet: 1.0,
            };
            let mut state = State::new(&delay, RATE);
            let (left, _) = response(&mut state, 1.0, 96_010);
            assert_eq!(
                left.iter().position(|&sample| sample != 0.0),
                Some(frames),
                "a time of {time}"
            );
        }
    }

    #[test]
    fn a_change_of_time_fades_from_one_echo_to_the_other() {
        // A steady level comes in, and the delay reads it 10 ms back and then 300 ms back.
        // The line holds the same level at both points, so the output must not change at all while one point fades into the other point...
        let delay = Delay {
            time: 0.01,
            feedback: 0.0,
            dry: 0.0,
            wet: 1.0,
        };
        let mut state = State::new(&delay, RATE);
        let mut samples = vec![0.5; 2 * 24_000];
        state.process(&mut samples);
        state.set(&Delay { time: 0.3, ..delay });
        let mut samples = vec![0.5; 2 * 4800];
        state.process(&mut samples);
        assert!(samples.iter().all(|&sample| (sample - 0.5).abs() < 1e-6));
        assert_eq!(state.delay, 14_400);
        assert!(state.next.is_none());

        // ...and when a ramp comes in, the output goes from the value of one point to the value of the other point without a jump.
        let mut state = State::new(&delay, RATE);
        let mut ramp: Vec<f32> = (0..2 * 24_000).map(|n| (n / 2) as f32 / 24_000.0).collect();
        state.process(&mut ramp);
        state.set(&Delay { time: 0.3, ..delay });
        let mut more: Vec<f32> = (0..2 * 4800)
            .map(|n| (24_000 + n / 2) as f32 / 24_000.0)
            .collect();
        state.process(&mut more);
        let mut previous = ramp[2 * 24_000 - 2];
        for pair in more.chunks(2) {
            assert!((pair[0] - previous).abs() < 0.001, "a jump");
            previous = pair[0];
        }
        // At the end, the output is 300 ms behind the ramp.
        let expected = (24_000 + 4799 - 14_400) as f32 / 24_000.0;
        assert!((previous - expected).abs() < 1e-6);
    }

    #[test]
    fn a_time_changed_again_before_the_fade_is_over_is_reached_in_turn() {
        let delay = Delay {
            time: 0.01,
            feedback: 0.0,
            dry: 0.0,
            wet: 1.0,
        };
        let mut state = State::new(&delay, RATE);
        state.set(&Delay {
            time: 0.02,
            ..delay
        });
        state.process(&mut [0.0; 200]);
        assert_eq!(state.next, Some(960));
        state.set(&Delay {
            time: 0.03,
            ..delay
        });
        state.process(&mut [0.0; 2000]);
        assert_eq!(state.delay, 960, "the first move was finished first");
        assert_eq!(state.next, Some(1440));
        state.process(&mut [0.0; 4000]);
        assert_eq!((state.delay, state.next), (1440, None));
    }

    #[test]
    fn the_gains_are_glided_to() {
        let delay = Delay {
            time: 0.001,
            feedback: 0.0,
            dry: 1.0,
            wet: 0.0,
        };
        let mut state = State::new(&delay, RATE);
        let mut samples = vec![1.0; 2 * 100];
        state.process(&mut samples);
        assert_eq!(samples, vec![1.0; 2 * 100], "as asked from the first frame");

        state.set(&Delay { dry: 0.0, ..delay });
        let mut samples = vec![1.0; 2 * 2000];
        state.process(&mut samples);
        let mut previous = 1.0;
        for pair in samples.chunks(2) {
            assert!(previous - pair[0] < 0.0011 && pair[0] <= previous);
            previous = pair[0];
        }
        assert_eq!(previous, 0.0);
    }

    #[test]
    fn at_the_most_feedback_there_is_the_echoes_still_die_away() {
        let delay = Delay {
            time: 0.001,
            feedback: 5.0,
            dry: 0.0,
            wet: 1.0,
        };
        let mut state = State::new(&delay, RATE);
        // Full scale comes in for one second.
        // The content of the line stays within 1 / (1 - 0.95) of full scale.
        let mut peak = 0.0f32;
        for _ in 0..100 {
            let mut samples = [1.0; 960];
            state.process(&mut samples);
            peak = samples.iter().fold(peak, |peak, s| peak.max(s.abs()));
        }
        assert!(peak <= 20.0, "peaked at {peak}");

        // Then silence comes in.
        // In the end, true silence comes out, and no value that is too small to matter appears on the way.
        let mut blocks = 0;
        loop {
            let mut samples = [0.0; 960];
            state.process(&mut samples);
            assert!(samples.iter().all(|s| s.abs() == 0.0 || s.abs() >= 1e-16));
            if samples == [0.0; 960] && state.line.iter().all(|&s| s == 0.0) {
                break;
            }
            blocks += 1;
            assert!(blocks < 10_000, "still echoing");
        }
    }

    #[test]
    fn a_reset_empties_the_line() {
        let mut state = State::new(&Delay::default(), RATE);
        state.process(&mut [1.0; 512]);
        state.set(&Delay {
            time: 1.0,
            ..Delay::default()
        });
        state.process(&mut [1.0; 64]);
        state.reset();
        let mut samples = vec![0.0; 2 * 48_000 + 100];
        state.process(&mut samples[..2 * 48_000]);
        assert!(samples.iter().all(|&sample| sample == 0.0));
        assert_eq!(state.delay, 48_000);
    }
}
