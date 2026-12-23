// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
// If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! The effects that work on the level of the sound, and not on its tone.
//! A compressor turns the loud parts down.
//! A limiter lets nothing go above a ceiling.
//!
//! Both effects compute a gain from the loudness of the sound, and apply the same gain to the two sides.
//! A separate gain for each side would move a sound towards the side that was quieter.
//! The difference between the two effects is what the gain is allowed to do.
//! The gain of a compressor follows the level with a delay that the compressor chooses, and overshoots are part of the sound of a compressor.
//! The gain of a limiter must be down *before* the peak comes out, so the limiter must know the peak ahead of time.
//! The limiter holds the sound back for a few milliseconds, and uses this time to turn the gain down smoothly.

use super::{Ramp, db_to_gain, glide_frames, kept};
use crate::memory;
use crate::parameter::Setting;

/// The settings of a compressor.
/// Above the threshold, the level rises by only one decibel for every `ratio` decibels that it would rise without the compressor.
///
/// ```
/// use arioso::Compressor;
///
/// // A gentle compressor, to hold together a mix that has many sounds.
/// let glue = Compressor { threshold_db: -12.0, ratio: 2.0, ..Compressor::default() };
/// # assert_eq!(glue.makeup_db, 0.0);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Compressor {
    /// The level above which the sound is turned down, in decibels below full scale: from -80 to 0.
    /// The default value is -18.
    pub threshold_db: f32,
    /// The number of decibels over the threshold that go in for each decibel that comes out, from 1 (no compression) to 100.
    /// The default value is 4.
    pub ratio: f32,
    /// The width, in decibels, of the range around the threshold where compression comes in gradually: from 0, which is a hard corner, to 24.
    /// The default value is 6.
    pub knee_db: f32,
    /// The approximate time that the gain takes to come down when the sound gets louder, in seconds: from 0.0001 to 1.
    /// The default value is 0.01.
    pub attack: f32,
    /// The approximate time that the gain takes to come back up when the sound gets quieter, in seconds: from 0.005 to 5.
    /// The default value is 0.15.
    pub release: f32,
    /// A gain that is applied to everything after the compression, in decibels: from -40 to 40.
    /// This gain makes up for the level that the compressor took off.
    /// The default value is 0.
    pub makeup_db: f32,
}

impl Default for Compressor {
    fn default() -> Self {
        Self {
            threshold_db: -18.0,
            ratio: 4.0,
            knee_db: 6.0,
            attack: 0.01,
            release: 0.15,
            makeup_db: 0.0,
        }
    }
}

/// The amount that a gain moves in each frame, so that the gain covers 63 % of the way to its target value in `seconds`.
fn coefficient(seconds: f32, sample_rate: f32) -> f32 {
    1.0 - (-1.0 / (seconds * sample_rate)).exp()
}

/// A reduction below this number of decibels counts as no reduction.
/// When a reduction that is going back to zero goes below this number, the compressor sets the reduction to zero.
const NO_REDUCTION_DB: f32 = 1e-6;

/// A compressor that is running.
pub(crate) struct CompressorState {
    sample_rate: f32,
    threshold_db: f32,
    knee_db: f32,
    /// The part of each decibel over the threshold that is taken off.
    slope: f32,
    /// The level below which nothing is taken off at all.
    untouched_below: f32,
    attack: f32,
    release: f32,
    makeup_db: Ramp,
    /// The number of decibels by which the sound is turned down at this moment.
    reduction_db: f32,
    /// The last gain that was computed, and the decibels from which this gain was computed.
    /// While these decibels do not change, the gain does not change.
    gain: f32,
    gain_db: f32,
}

impl CompressorState {
    pub fn new(compressor: &Compressor, sample_rate: f32) -> Self {
        let mut state = Self {
            sample_rate,
            threshold_db: 0.0,
            knee_db: 0.0,
            slope: 0.0,
            untouched_below: 1.0,
            attack: 1.0,
            release: 1.0,
            makeup_db: Ramp::at(0.0),
            reduction_db: 0.0,
            gain: 1.0,
            gain_db: 0.0,
        };
        state.set(compressor);
        state.arrive();
        state
    }

    pub fn set(&mut self, compressor: &Compressor) {
        let defaults = Compressor::default();
        self.threshold_db = kept(
            Setting::CompressorThresholdDb,
            compressor.threshold_db,
            defaults.threshold_db,
        );
        self.knee_db = kept(
            Setting::CompressorKneeDb,
            compressor.knee_db,
            defaults.knee_db,
        );
        let ratio = kept(Setting::CompressorRatio, compressor.ratio, defaults.ratio);
        self.slope = 1.0 - 1.0 / ratio;
        self.untouched_below = db_to_gain(self.threshold_db - self.knee_db / 2.0);
        let attack = kept(
            Setting::CompressorAttack,
            compressor.attack,
            defaults.attack,
        );
        let release = kept(
            Setting::CompressorRelease,
            compressor.release,
            defaults.release,
        );
        self.attack = coefficient(attack, self.sample_rate);
        self.release = coefficient(release, self.sample_rate);
        // The threshold and the ratio do not need a glide of their own.
        // The threshold and the ratio change only the target of the reduction.
        // The reduction always moves to its target at the speed of the attack and the release.
        let makeup = kept(
            Setting::CompressorMakeupDb,
            compressor.makeup_db,
            defaults.makeup_db,
        );
        self.makeup_db.set(makeup, glide_frames(self.sample_rate));
    }

    /// Returns the number of decibels to take off a level of `level_db`.
    fn reduction_at(&self, level_db: f32) -> f32 {
        let over = level_db - self.threshold_db;
        if self.knee_db > 0.0 && 2.0 * over.abs() <= self.knee_db {
            // Inside the knee, the reduction goes from nothing at the start of the knee to the full slope at the end of the knee, along a parabola.
            let into = over + self.knee_db / 2.0;
            self.slope * into * into / (2.0 * self.knee_db)
        } else if over > 0.0 {
            self.slope * over
        } else {
            0.0
        }
    }

    pub fn process(&mut self, samples: &mut [f32]) {
        for pair in samples.chunks_exact_mut(2) {
            // The louder side decides for both sides.
            let peak = pair[0].abs().max(pair[1].abs());
            let wanted = if peak > self.untouched_below {
                self.reduction_at(20.0 * peak.log10())
            } else {
                0.0
            };
            if wanted > self.reduction_db {
                self.reduction_db += (wanted - self.reduction_db) * self.attack;
            } else {
                self.reduction_db += (wanted - self.reduction_db) * self.release;
                // On its way back to zero, the reduction would reach zero only through numbers that are too small to matter.
                if self.reduction_db < NO_REDUCTION_DB {
                    self.reduction_db = 0.0;
                }
            }

            let gain_db = self.makeup_db.advance() - self.reduction_db;
            if gain_db != self.gain_db {
                self.gain_db = gain_db;
                self.gain = db_to_gain(gain_db);
            }
            pair[0] *= self.gain;
            pair[1] *= self.gain;
        }
    }

    /// Sets every setting to the value that it was moving to.
    pub fn arrive(&mut self) {
        self.makeup_db.snap();
    }

    pub fn reset(&mut self) {
        self.reduction_db = 0.0;
        self.arrive();
    }
}

/// The settings of a limiter.
/// Nothing comes out above the ceiling, and the sound that was under the ceiling comes out unchanged.
/// On the master bus, the limiter keeps a loud moment from being clipped.
///
/// A limiter holds the sound back by [`Limiter::LOOKAHEAD`] seconds.
/// This is the time that the limiter has to turn the gain down before a peak comes out.
///
/// ```
/// use arioso::Limiter;
///
/// // No sound goes above half a decibel under full scale.
/// let safety = Limiter { ceiling_db: -0.5, ..Limiter::default() };
/// # assert_eq!(safety.release, Limiter::default().release);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Limiter {
    /// The highest level that can come out, in decibels below full scale: from -60 to 0.
    /// The default value is -1.
    pub ceiling_db: f32,
    /// The approximate time that the gain takes to come back up after a peak, in seconds: from 0.005 to 5.
    /// The default value is 0.1.
    pub release: f32,
}

impl Limiter {
    /// The time that a limiter holds the sound back, in seconds.
    pub const LOOKAHEAD: f32 = 0.005;
}

impl Default for Limiter {
    fn default() -> Self {
        Self {
            ceiling_db: -1.0,
            release: 0.1,
        }
    }
}

/// A gain of 1 in the unit that the limiter uses to count gains: whole 16 777 216ths.
/// Whole numbers add and subtract exactly.
/// A running average of floats does not add and subtract exactly: it drifts.
/// When the gain of a limiter drifts upwards, the limiter lets a peak through.
const UNITY: u32 = 1 << 24;

/// A limiter that is running.
pub(crate) struct LimiterState {
    sample_rate: f32,
    ceiling: f32,
    release: f32,
    /// The sound that is held back: the last `ahead` stereo frames that came in.
    /// The frames are interleaved.
    /// The frames are written in a circle: after the last place, the next frame goes to the first place.
    held: Box<[f32]>,
    ahead: usize,
    at: usize,
    /// The gain that each frame asks for.
    /// This gain is allowed to come back up at the speed of the release.
    wanted: f32,
    /// The number of frames that have come in until now.
    clock: u64,
    /// The gains wanted over the last `ahead + 1` frames that can still become the lowest of these gains.
    /// Each gain is kept with the frame that it is for.
    /// The lowest gain is first, and the oldest gain is first.
    /// The gains are kept in `lowest[first..first + count]`, in a circle: after the last place comes the first place.
    lowest: Box<[(u64, u32)]>,
    first: usize,
    count: usize,
    /// The lowest gain wanted at each of the last `ahead + 1` frames, kept in a circle, and the sum of these gains.
    recent: Box<[u32]>,
    recent_at: usize,
    sum: u64,
}

impl LimiterState {
    pub fn new(limiter: &Limiter, sample_rate: f32) -> Self {
        let ahead = ((Limiter::LOOKAHEAD * sample_rate).round() as usize).max(1);
        let mut state = Self {
            sample_rate,
            ceiling: 1.0,
            release: 1.0,
            held: memory::silence(ahead * 2),
            ahead,
            at: 0,
            wanted: 1.0,
            clock: 0,
            // The content does not matter, because none of it counts yet, but the content must not be zeros.
            // When a program asks for zeroed memory, the system really provides the memory only when the program first writes to it.
            // That first write would be on the audio thread (see `crate::memory`).
            lowest: vec![(0, UNITY); ahead + 1].into_boxed_slice(),
            first: 0,
            count: 0,
            recent: vec![UNITY; ahead + 1].into_boxed_slice(),
            recent_at: 0,
            sum: (ahead as u64 + 1) * UNITY as u64,
        };
        state.set(limiter);
        state
    }

    pub fn set(&mut self, limiter: &Limiter) {
        let defaults = Limiter::default();
        self.ceiling = db_to_gain(kept(
            Setting::LimiterCeilingDb,
            limiter.ceiling_db,
            defaults.ceiling_db,
        ));
        let release = kept(Setting::LimiterRelease, limiter.release, defaults.release);
        self.release = coefficient(release, self.sample_rate);
    }

    /// Returns the lowest of the gains wanted over the last `ahead + 1` frames, with `gain` included.
    /// `gain` is the gain wanted by the frame that comes in now.
    fn lowest_lately(&mut self, gain: u32) -> u32 {
        let size = self.lowest.len();
        // A gain from more than `ahead` frames ago is out of the window.
        // If there is such a gain, it is the oldest gain.
        if self.count > 0 && self.lowest[self.first].0 + (self.ahead as u64) < self.clock {
            self.first = (self.first + 1) % size;
            self.count -= 1;
        }
        // A gain that is not lower than this gain will never be the lowest again, because this gain stays in the window longer.
        while self.count > 0 && self.lowest[(self.first + self.count - 1) % size].1 >= gain {
            self.count -= 1;
        }
        self.lowest[(self.first + self.count) % size] = (self.clock, gain);
        self.count += 1;
        self.lowest[self.first].1
    }

    pub fn process(&mut self, samples: &mut [f32]) {
        let full = (self.recent.len() as u64 * UNITY as u64) as f64;
        for pair in samples.chunks_exact_mut(2) {
            // The gain that this frame needs to come out at the ceiling.
            // The gain goes back up towards 1, but not faster than the release allows.
            let peak = pair[0].abs().max(pair[1].abs());
            let needed = if peak > self.ceiling {
                self.ceiling / peak
            } else {
                1.0
            };
            let released = self.wanted + (1.0 - self.wanted) * self.release;
            // This gain is close enough to 1 to count as 1.
            // From this point, the sound that was under the ceiling comes out with exactly the same bits.
            let released = if released > 0.9999 { 1.0 } else { released };
            self.wanted = needed.min(released);
            // The gain is rounded down, so the gain is never higher than the gain that was wanted.
            let wanted = (self.wanted * UNITY as f32) as u32;

            // This frame comes out `ahead` frames from now.
            // The gain at that moment is an average over the `ahead + 1` frames up to that moment.
            // Each term of the average is the lowest gain wanted over the `ahead + 1` frames before one of these frames.
            // Every one of these windows holds this frame, so every term of the average is at most the gain that this frame wants, and the average is also at most that gain.
            // An average moves a little at a time.
            // So the gain glides down to a peak during the time that the peak was held back, and the gain does not jump.
            let lowest = self.lowest_lately(wanted);
            self.sum = self.sum + lowest as u64 - self.recent[self.recent_at] as u64;
            self.recent[self.recent_at] = lowest;
            self.recent_at = (self.recent_at + 1) % self.recent.len();
            let gain = (self.sum as f64 / full) as f32;

            let at = self.at * 2;
            let out = (self.held[at], self.held[at + 1]);
            self.held[at] = pair[0];
            self.held[at + 1] = pair[1];
            self.at = (self.at + 1) % self.ahead;
            self.clock += 1;
            // The gain is correct to about the last bit.
            // The ceiling is kept exactly, to the last bit.
            pair[0] = (out.0 * gain).clamp(-self.ceiling, self.ceiling);
            pair[1] = (out.1 * gain).clamp(-self.ceiling, self.ceiling);
        }
    }

    pub fn reset(&mut self) {
        self.held.fill(0.0);
        self.wanted = 1.0;
        self.count = 0;
        self.recent.fill(UNITY);
        self.sum = self.recent.len() as u64 * UNITY as u64;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const RATE: f32 = 48_000.0;

    fn to_db(gain: f32) -> f32 {
        20.0 * gain.log10()
    }

    /// Returns a compressor with a hard corner and no make-up gain.
    fn hard(threshold_db: f32, ratio: f32, attack: f32, release: f32) -> Compressor {
        Compressor {
            threshold_db,
            ratio,
            knee_db: 0.0,
            attack,
            release,
            makeup_db: 0.0,
        }
    }

    /// Runs `frames` frames of a steady `level` on both sides through `state`.
    /// Returns the gain that each frame came out with, in decibels.
    fn gains_db(state: &mut CompressorState, level: f32, frames: usize) -> Vec<f32> {
        let mut samples = vec![level; frames * 2];
        for block in samples.chunks_mut(2 * 300) {
            state.process(block);
        }
        samples
            .chunks(2)
            .map(|frame| to_db(frame[0] / level))
            .collect()
    }

    #[test]
    fn under_the_threshold_the_sound_comes_out_bit_for_bit() {
        let mut state = CompressorState::new(&Compressor::default(), RATE);
        let quiet = db_to_gain(-21.5);
        let mut samples: Vec<f32> = (0..2000).map(|n| quiet * (n as f32 * 0.37).sin()).collect();
        let input = samples.clone();
        state.process(&mut samples);
        assert_eq!(samples, input);
    }

    #[test]
    fn over_the_threshold_the_level_rises_by_one_decibel_for_every_ratio() {
        for (threshold, ratio, level_db) in [
            (-18.0, 4.0, -6.0),
            (-30.0, 2.0, -10.0),
            (-12.0, 100.0, 0.0),
            (-12.0, 1.0, 0.0),
        ] {
            let mut state = CompressorState::new(&hard(threshold, ratio, 0.001, 0.1), RATE);
            let gains = gains_db(&mut state, db_to_gain(level_db), 9600);
            let over = level_db - threshold;
            let expected = over / ratio - over;
            assert!(
                (gains[9599] - expected).abs() < 0.01,
                "{} dB for {level_db} dB in, threshold {threshold}, ratio {ratio}",
                gains[9599]
            );
        }
    }

    #[test]
    fn the_gain_comes_down_at_the_pace_of_the_attack_and_back_at_that_of_the_release() {
        // The level is 12 dB over a threshold of -18 dB, at 4:1, so there are 9 dB to take off.
        let mut state = CompressorState::new(&hard(-18.0, 4.0, 0.02, 0.2), RATE);
        let gains = gains_db(&mut state, db_to_gain(-6.0), 48_000);
        assert!((gains[0] + 9.0 * coefficient(0.02, RATE)).abs() < 1e-4);
        // The gain covers 63 % of the way after one attack time, and all of the way after many attack times.
        let after_one = -9.0 * (1.0 - (-1.0f32).exp());
        assert!((gains[959] - after_one).abs() < 0.01, "{} dB", gains[959]);
        assert!((gains[47_999] + 9.0).abs() < 0.001);

        // Then the level goes under the threshold: the gain covers 63 % of the way back after one release time...
        let quiet = db_to_gain(-40.0);
        let gains = gains_db(&mut state, quiet, 48_000 * 8);
        let after_one = -9.0 * (-1.0f32).exp();
        assert!((gains[9599] - after_one).abs() < 0.01, "{} dB", gains[9599]);
        // ...and in the end the gain goes all the way back, exactly: no reduction stays that still moves slowly towards zero.
        assert_eq!(state.reduction_db, 0.0);
        let mut samples = [quiet, -quiet, 0.001, 0.002];
        state.process(&mut samples);
        assert_eq!(samples, [quiet, -quiet, 0.001, 0.002]);
    }

    #[test]
    fn a_tone_is_held_at_the_level_its_peaks_call_for() {
        // A sound of 1 kHz at -6 dB is 12 dB over the threshold.
        // The peaks of this sound must come out 3 dB over the threshold, at -15 dB.
        let mut state = CompressorState::new(&hard(-18.0, 4.0, 0.001, 0.5), RATE);
        let mut samples: Vec<f32> = (0..48_000)
            .flat_map(|n| {
                let value = 0.5012 * (std::f32::consts::TAU * 1000.0 * n as f32 / RATE).sin();
                [value, value]
            })
            .collect();
        for block in samples.chunks_mut(512) {
            state.process(block);
        }
        let peak = samples[48_000..]
            .iter()
            .fold(0.0f32, |peak, s| peak.max(s.abs()));
        assert!((to_db(peak) + 15.0).abs() < 0.5, "{} dB", to_db(peak));
    }

    #[test]
    fn the_knee_brings_compression_in_gradually() {
        // The knee is 6 dB wide around -18 dB, at 4:1.
        // The reduction is nothing at the start of the knee.
        // At the threshold itself, the reduction is an eighth of the knee times the slope.
        // From the end of the knee, the reduction follows the plain slope.
        let compressor = Compressor {
            knee_db: 6.0,
            ..hard(-18.0, 4.0, 0.001, 0.1)
        };
        for (level_db, expected) in [
            (-25.0, 0.0),
            (-21.0, 0.0),
            (-18.0, -0.5625),
            (-16.5, -0.75 * 4.5 * 4.5 / 12.0),
            (-15.0, -2.25),
            (-6.0, -9.0),
        ] {
            let mut state = CompressorState::new(&compressor, RATE);
            let gains = gains_db(&mut state, db_to_gain(level_db), 9600);
            assert!(
                (gains[9599] - expected).abs() < 0.01,
                "{} dB at {level_db} dB",
                gains[9599]
            );
        }
    }

    #[test]
    fn the_louder_side_turns_both_down_alike() {
        let mut state = CompressorState::new(&hard(-18.0, 4.0, 0.001, 0.1), RATE);
        let mut samples: Vec<f32> = (0..9600).flat_map(|_| [0.5012, 0.01]).collect();
        state.process(&mut samples);
        let (left, right) = (samples[19_198], samples[19_199]);
        assert!((to_db(left / 0.5012) + 9.0).abs() < 0.01);
        assert!((to_db(right / 0.01) + 9.0).abs() < 0.01);
    }

    #[test]
    fn the_make_up_gain_is_applied_to_everything_and_glided_to() {
        let compressor = Compressor {
            makeup_db: 6.0,
            ..Compressor::default()
        };
        let mut state = CompressorState::new(&compressor, RATE);
        let gains = gains_db(&mut state, 0.01, 100);
        assert!(gains.iter().all(|gain| (gain - 6.0).abs() < 1e-4));

        state.set(&Compressor {
            makeup_db: -6.0,
            ..compressor
        });
        let gains = gains_db(&mut state, 0.01, 2000);
        for pair in gains.windows(2) {
            assert!(pair[1] <= pair[0] + 1e-4 && pair[0] - pair[1] < 0.02);
        }
        assert!((gains[1999] + 6.0).abs() < 1e-4);
    }

    #[test]
    fn any_setting_makes_a_compressor() {
        let odd = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.0, -5.0, 1e30];
        for &a in &odd {
            for &b in &odd {
                for rate in [1.0, 48_000.0] {
                    let compressor = Compressor {
                        threshold_db: a,
                        ratio: b,
                        knee_db: a,
                        attack: b,
                        release: a,
                        makeup_db: b,
                    };
                    let mut state = CompressorState::new(&compressor, rate);
                    let mut samples = [0.9, -0.9, 0.0, 0.0, 1e-20, 100.0];
                    for _ in 0..50 {
                        state.process(&mut samples);
                        assert!(samples.iter().all(|s| s.is_finite()));
                        samples = [0.9, -0.9, 0.0, 0.0, 1e-20, 100.0];
                    }
                }
            }
        }
    }

    fn limiter(ceiling_db: f32, release: f32) -> LimiterState {
        LimiterState::new(
            &Limiter {
                ceiling_db,
                release,
            },
            RATE,
        )
    }

    /// Runs `samples` through `state` in blocks of different lengths.
    fn limit(state: &mut LimiterState, samples: &mut [f32]) {
        let mut rest = samples;
        let mut length = 2;
        while !rest.is_empty() {
            let (block, after) = rest.split_at_mut(length.min(rest.len()));
            state.process(block);
            rest = after;
            length = (length * 5 + 2) % 700 + 2;
        }
    }

    #[test]
    fn what_is_under_the_ceiling_comes_out_bit_for_bit_a_little_later() {
        let mut state = limiter(-1.0, 0.1);
        assert_eq!(state.ahead, 240);
        let input: Vec<f32> = (0..4000).map(|n| 0.89 * (n as f32 * 0.123).sin()).collect();
        let mut samples = input.clone();
        limit(&mut state, &mut samples);
        assert_eq!(samples[..480], [0.0; 480]);
        assert_eq!(samples[480..], input[..4000 - 480]);
    }

    #[test]
    fn nothing_comes_out_above_the_ceiling_whatever_goes_in() {
        let mut seed = 99u32;
        let mut random = move || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) as f32 / (1 << 24) as f32
        };
        for (ceiling_db, release) in [(0.0, 0.005), (-1.0, 0.1), (-20.0, 5.0)] {
            let mut state = limiter(ceiling_db, release);
            let ceiling = db_to_gain(ceiling_db);
            // Quiet parts, loud parts, and single peaks of any size up to the largest float that exists.
            let mut samples: Vec<f32> = (0..200_000)
                .map(|n| {
                    let scale = match (n / 3000) % 5 {
                        0 => 0.1,
                        1 => 3.0,
                        2 => 0.9,
                        3 => 1000.0,
                        _ => 1.05,
                    };
                    let spike = match n % 7919 {
                        0 => 1e6,
                        1 => f32::MAX,
                        _ => 1.0,
                    };
                    // The value is finite, like everything that an effect receives.
                    ((2.0 * random() - 1.0) * scale * spike).clamp(-f32::MAX, f32::MAX)
                })
                .collect();
            limit(&mut state, &mut samples);
            let peak = samples.iter().fold(0.0f32, |peak, s| peak.max(s.abs()));
            assert!(samples.iter().all(|s| s.is_finite()));
            assert!(peak <= ceiling, "{peak} over a ceiling of {ceiling}");
            assert!(peak > ceiling * 0.5, "and not by silencing everything");
        }
    }

    #[test]
    fn the_gain_is_already_down_when_a_peak_comes_out_and_got_there_smoothly() {
        // Half scale, then suddenly four times the ceiling.
        let mut state = limiter(0.0, 0.1);
        let mut samples: Vec<f32> = (0..2000)
            .flat_map(|n| if n < 1000 { [0.5; 2] } else { [4.0; 2] })
            .collect();
        limit(&mut state, &mut samples);
        let out: Vec<f32> = samples.chunks(2).map(|frame| frame[0]).collect();

        // The step comes out 240 frames late.
        // The gain starts to go down 240 frames before that, and until then the sound is unchanged.
        assert_eq!(out[240..1000], [0.5; 760]);
        // Then the gain goes down in a straight line, a 241st of the way in each frame.
        // The gain reaches a quarter exactly when the step comes out.
        for (frame, &sample) in out.iter().enumerate().take(1240).skip(1000) {
            let gain = sample / 0.5;
            let expected = 1.0 - 0.75 * (frame - 999) as f32 / 241.0;
            assert!((gain - expected).abs() < 1e-6, "frame {frame}: {gain}");
        }
        assert_eq!(out[1240..], [1.0; 760], "at the ceiling, not clipped to it");
        // If the gain had not been down in time, the clamp would have cut the sound.
        // The clamp never did more than round the value.
        assert!((out[1239] / 0.5 - (0.25 + 0.75 / 241.0)).abs() < 1e-6);
    }

    #[test]
    fn the_gain_is_the_one_worked_out_the_long_way() {
        // At 4 kHz, the sound is held back by 20 frames.
        // This is few enough for the test to compute every gain by going over the whole window of the gain, two times.
        // The limiter does not do this: the limiter keeps a running lowest value and a running sum.
        let rate = 4000.0;
        let settings = Limiter {
            ceiling_db: -3.0,
            release: 0.01,
        };
        let mut state = LimiterState::new(&settings, rate);
        let ahead = state.ahead as i64;
        assert_eq!(ahead, 20);
        let ceiling = db_to_gain(-3.0);
        let release = coefficient(0.01, rate);

        // Quiet parts, loud parts, and single peaks.
        let mut seed = 4242u32;
        let mut random = move || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) as f32 / (1 << 24) as f32
        };
        let frames = 6000;
        let input: Vec<f32> = (0..frames * 2)
            .map(|n| {
                let scale = match (n / 2 / 400) % 4 {
                    0 => 0.3,
                    1 => 2.5,
                    2 => 0.69,
                    _ => 0.05,
                };
                let spike = if n % 2939 == 0 { 30.0 } else { 1.0 };
                (2.0 * random() - 1.0) * scale * spike
            })
            .collect();
        let mut output = input.clone();
        limit(&mut state, &mut output);

        // The value that each frame asks for.
        // This value goes back up at the speed of the release.
        let mut wanted = 1.0f32;
        let asked: Vec<u32> = input
            .chunks(2)
            .map(|pair| {
                let peak = pair[0].abs().max(pair[1].abs());
                let needed = if peak > ceiling { ceiling / peak } else { 1.0 };
                let released = wanted + (1.0 - wanted) * release;
                wanted = needed.min(if released > 0.9999 { 1.0 } else { released });
                (wanted * UNITY as f32) as u32
            })
            .collect();
        // Before the first frame, no frame asked for anything.
        let asked_at = |frame: i64| asked.get(frame as usize).copied().unwrap_or(UNITY);
        let mut turned_down = 0;
        for frame in 0..frames as i64 {
            let lowest_as_of = |at: i64| (at - ahead..=at).map(asked_at).min().unwrap();
            let sum: u64 = (frame - ahead..=frame)
                .map(|at| lowest_as_of(at) as u64)
                .sum();
            let gain = (sum as f64 / ((ahead + 1) as f64 * UNITY as f64)) as f32;
            turned_down += (gain < 1.0) as usize;
            for side in 0..2 {
                let held = match frame - ahead {
                    from if from < 0 => 0.0,
                    from => input[from as usize * 2 + side],
                };
                let expected = held * gain;
                // The gain alone keeps the output under the ceiling.
                // The last clamp only cuts a rounding error.
                assert!(expected.abs() <= ceiling * (1.0 + 1e-6), "frame {frame}");
                let out = output[frame as usize * 2 + side];
                assert!((out - expected).abs() <= ceiling * 1e-6, "frame {frame}");
            }
        }
        // The test checked both cases: frames that were turned down, and frames that were not changed.
        assert!(turned_down > 1000 && turned_down < 5000, "{turned_down}");
    }

    #[test]
    fn after_a_peak_the_gain_comes_back_at_the_pace_of_the_release() {
        let mut state = limiter(0.0, 0.05);
        let mut samples: Vec<f32> = (0..40_000)
            .flat_map(|n| if n < 1000 { [4.0; 2] } else { [0.5; 2] })
            .collect();
        limit(&mut state, &mut samples);
        let gain = |frame: usize| samples[frame * 2] / 0.5;
        // The last loud frame comes out at 1239, at a gain of one quarter.
        assert!((gain(1240) - 0.25).abs() < 0.01);
        // One release time later, the gain is 63 % of the way back up.
        // The time that was held back must be subtracted from this release time, and the smoothing makes a small difference.
        let after_one = 1.0 - 0.75 * (-1.0f32).exp();
        assert!(
            (gain(1240 + 2400) - after_one).abs() < 0.03,
            "{}",
            gain(3640)
        );
        for frame in 1240..39_999 {
            assert!(gain(frame + 1) >= gain(frame), "only ever up");
            assert!(gain(frame + 1) - gain(frame) < 0.001, "and never by a jump");
        }
        // At the end, the gain is all the way back up: exactly 1.
        assert_eq!(gain(39_999), 1.0);
    }

    #[test]
    fn the_two_sides_are_turned_down_alike() {
        let mut state = limiter(0.0, 0.1);
        let mut samples: Vec<f32> = (0..2000).flat_map(|_| [2.0, 0.25]).collect();
        limit(&mut state, &mut samples);
        assert_eq!(samples[3998..], [1.0, 0.125]);
    }

    #[test]
    fn a_ceiling_brought_down_is_kept_to_at_once() {
        let mut state = limiter(0.0, 0.1);
        let mut samples = vec![0.9; 2000];
        limit(&mut state, &mut samples);
        assert_eq!(samples[1998], 0.9);

        state.set(&Limiter {
            ceiling_db: -20.0,
            release: 0.1,
        });
        let mut samples = vec![0.9; 2000];
        limit(&mut state, &mut samples);
        assert!(samples.iter().all(|s| s.abs() <= 0.1));
        assert!((samples[1998] - 0.1).abs() < 1e-6);
    }

    #[test]
    fn a_reset_forgets_the_sound_held_back_and_the_gain() {
        let mut state = limiter(0.0, 5.0);
        let mut samples = vec![8.0; 1000];
        limit(&mut state, &mut samples);
        state.reset();
        let mut samples = vec![0.5; 1000];
        limit(&mut state, &mut samples);
        assert_eq!(samples[..480], [0.0; 480]);
        assert_eq!(samples[480..], [0.5; 520]);
    }

    #[test]
    fn any_setting_makes_a_limiter() {
        let odd = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.0, -5.0, 1e30];
        for &ceiling_db in &odd {
            for &release in &odd {
                for rate in [1.0, 100.0, 48_000.0] {
                    let mut state = LimiterState::new(
                        &Limiter {
                            ceiling_db,
                            release,
                        },
                        rate,
                    );
                    for _ in 0..50 {
                        let mut samples = [0.9, -0.9, 0.0, 0.0, 1e-20, 100.0];
                        state.process(&mut samples);
                        assert!(samples.iter().all(|s| s.is_finite() && s.abs() <= 1.0));
                    }
                }
            }
        }
    }
}
