// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
// If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! The filter is one second-order section.
//! The filter can be a low-pass, a high-pass, a band-pass, a notch, a peak or a shelf.
//! The filter can be a band of an equalizer, or it can muffle the sound of the world behind a wall or under water.
//!
//! The usual way to make all of these filters is a "biquad": five coefficients that are applied to the last two input samples and to the last two output samples.
//! This module does not use a biquad.
//! A biquad can ring or become unstable when its coefficients change while it runs, and a filter in a game changes all the time.
//! This module uses a state-variable filter instead, in the trapezoidal form that Andrew Simper (Cytomic) worked out.
//! The state-variable filter has the same responses as a biquad, and it stays stable even when its frequency changes very fast.
//! Two integrators hold the memory of the filter.
//! Every response is a mix of the input and of the outputs of the two integrators.

use std::f32::consts::FRAC_1_SQRT_2;

use super::{SILENCE, glide_frames, kept, within};
use crate::parameter::Setting;

/// What a [`Filter`] does around its frequency.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FilterKind {
    /// Lets through the sound below the frequency, and reduces the sound above the frequency by 12 dB per octave.
    LowPass,
    /// Lets through the sound above the frequency, and reduces the sound below the frequency by 12 dB per octave.
    HighPass,
    /// Lets through the sound around the frequency.
    /// A higher `q` makes the band narrower.
    BandPass,
    /// Removes the sound around the frequency.
    Notch,
    /// Turns the sound around the frequency up or down by `gain_db`.
    Peak,
    /// Turns the sound below the frequency up or down by `gain_db`.
    LowShelf,
    /// Turns the sound above the frequency up or down by `gain_db`.
    HighShelf,
}

/// The settings of a filter.
///
/// ```
/// use arioso::{Filter, FilterKind};
///
/// // Under water: almost nothing above 600 Hz.
/// let muffled = Filter::low_pass(600.0);
/// // A band of an equalizer: 4 dB more around 3 kHz, in a narrow band.
/// let presence = Filter::peak(3000.0, 4.0).with_q(2.0);
/// assert_eq!(presence.kind, FilterKind::Peak);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Filter {
    pub kind: FilterKind,
    /// The frequency in hertz, from 10 to just under half the sample rate of the device.
    /// The default is 1000.
    pub frequency: f32,
    /// How sharp the filter is around its frequency, from 0.1 to 40.
    /// The default is about 0.707.
    /// At the default, a low-pass or a high-pass is as sharp as possible without making its frequency louder.
    /// Above the default, the filter rings at its frequency.
    /// For a band-pass, a notch or a peak, a higher value makes the band narrower.
    pub q: f32,
    /// For a peak or a shelf: the change in decibels, from -30 to 30.
    /// The default is 0.
    /// The other kinds do not use this value.
    pub gain_db: f32,
}

impl Filter {
    /// Makes a filter of `kind` at `frequency`, with the default `q` and no gain.
    pub fn new(kind: FilterKind, frequency: f32) -> Self {
        Self {
            kind,
            frequency,
            q: FRAC_1_SQRT_2,
            gain_db: 0.0,
        }
    }

    pub fn low_pass(frequency: f32) -> Self {
        Self::new(FilterKind::LowPass, frequency)
    }

    pub fn high_pass(frequency: f32) -> Self {
        Self::new(FilterKind::HighPass, frequency)
    }

    pub fn band_pass(frequency: f32) -> Self {
        Self::new(FilterKind::BandPass, frequency)
    }

    pub fn notch(frequency: f32) -> Self {
        Self::new(FilterKind::Notch, frequency)
    }

    pub fn peak(frequency: f32, gain_db: f32) -> Self {
        Self {
            gain_db,
            ..Self::new(FilterKind::Peak, frequency)
        }
    }

    pub fn low_shelf(frequency: f32, gain_db: f32) -> Self {
        Self {
            gain_db,
            ..Self::new(FilterKind::LowShelf, frequency)
        }
    }

    pub fn high_shelf(frequency: f32, gain_db: f32) -> Self {
        Self {
            gain_db,
            ..Self::new(FilterKind::HighShelf, frequency)
        }
    }

    /// Returns the same filter with another `q`.
    pub fn with_q(self, q: f32) -> Self {
        Self { q, ..self }
    }
}

/// A filter as five numbers.
/// `g` and `k` set the frequency where the two integrators turn, and how damped the integrators are.
/// The `m` numbers set how the filter mixes the input (`m0`) and the outputs of the integrators into the response that was asked for.
/// The outputs of the integrators are a band-pass (`m1`) and a low-pass (`m2`) of the input.
///
/// Any mix of two valid sets of numbers is also a valid set.
/// This is why a change of settings can glide to the new values, number by number.
#[derive(Clone, Copy, PartialEq)]
struct Shape {
    g: f32,
    k: f32,
    m0: f32,
    m1: f32,
    m2: f32,
}

impl Shape {
    fn of(filter: &Filter, sample_rate: f32) -> Self {
        let highest = sample_rate * 0.49;
        // The highest frequency is as high as the sample rate lets the filter turn, whatever value is worth setting.
        let lowest = Setting::FilterFrequency.range().0;
        let frequency = within(filter.frequency, highest.min(lowest), highest, 1000.0);
        let q = kept(Setting::FilterQ, filter.q, FRAC_1_SQRT_2);
        let gain_db = kept(Setting::FilterGainDb, filter.gain_db, 0.0);

        // The tangent makes the filter turn at exactly `frequency`, even when `frequency` is very close to half the sample rate.
        let g = (std::f64::consts::PI * frequency as f64 / sample_rate as f64).tan() as f32;
        let k = 1.0 / q;
        // Half the gain, as an amplitude.
        // A peak or a shelf applies this amount on each side of the frequency.
        let a = 10f32.powf(gain_db / 40.0);
        let (g, k, m0, m1, m2) = match filter.kind {
            FilterKind::LowPass => (g, k, 0.0, 0.0, 1.0),
            FilterKind::HighPass => (g, k, 1.0, -k, -1.0),
            // The value is scaled by `k`, so that the frequency itself passes at full level for any width.
            FilterKind::BandPass => (g, k, 0.0, k, 0.0),
            FilterKind::Notch => (g, k, 1.0, -k, 0.0),
            FilterKind::Peak => {
                let k = 1.0 / (q * a);
                (g, k, 1.0, k * (a * a - 1.0), 0.0)
            }
            FilterKind::LowShelf => (g / a.sqrt(), k, 1.0, k * (a - 1.0), a * a - 1.0),
            FilterKind::HighShelf => (g * a.sqrt(), k, a * a, k * (1.0 - a) * a, 1.0 - a * a),
        };
        Self { g, k, m0, m1, m2 }
    }

    /// One part of the way from `self` to `to`, when the way is divided into `frames` equal parts.
    fn step_towards(&self, to: &Shape, frames: u32) -> Shape {
        let part = |from: f32, to: f32| (to - from) / frames as f32;
        Shape {
            g: part(self.g, to.g),
            k: part(self.k, to.k),
            m0: part(self.m0, to.m0),
            m1: part(self.m1, to.m1),
            m2: part(self.m2, to.m2),
        }
    }

    fn plus(&self, step: &Shape) -> Shape {
        Shape {
            g: self.g + step.g,
            k: self.k + step.k,
            m0: self.m0 + step.m0,
            m1: self.m1 + step.m1,
            m2: self.m2 + step.m2,
        }
    }

    /// The three factors that are used to compute each sample.
    fn factors(&self) -> [f32; 3] {
        let a1 = 1.0 / (1.0 + self.g * (self.g + self.k));
        let a2 = self.g * a1;
        [a1, a2, self.g * a2]
    }
}

/// Passes one sample through the two integrators of one side.
#[inline]
fn tick(memory: &mut [f32; 2], input: f32, shape: &Shape, a: &[f32; 3]) -> f32 {
    let v3 = input - memory[1];
    let v1 = a[0] * memory[0] + a[1] * v3;
    let v2 = memory[1] + a[1] * memory[0] + a[2] * v3;
    memory[0] = 2.0 * v1 - memory[0];
    memory[1] = 2.0 * v2 - memory[1];
    shape.m0 * input + shape.m1 * v1 + shape.m2 * v2
}

/// The number of frames that run between two checks of the integrators.
const CHUNK: usize = 32;

/// A filter that is running.
pub(crate) struct State {
    sample_rate: f32,
    /// What the filter is now, and what the filter is moving towards.
    now: Shape,
    target: Shape,
    /// The amount that `now` moves at each frame, for `left` more frames.
    step: Shape,
    left: u32,
    /// The two integrators, for the left side and for the right side.
    memory: [[f32; 2]; 2],
}

impl State {
    pub fn new(filter: &Filter, sample_rate: f32) -> Self {
        let shape = Shape::of(filter, sample_rate);
        Self {
            sample_rate,
            now: shape,
            target: shape,
            step: shape,
            left: 0,
            memory: [[0.0; 2]; 2],
        }
    }

    pub fn set(&mut self, filter: &Filter) {
        let target = Shape::of(filter, self.sample_rate);
        if target == self.target {
            return;
        }
        self.target = target;
        self.left = glide_frames(self.sample_rate);
        self.step = self.now.step_towards(&target, self.left);
    }

    pub fn process(&mut self, samples: &mut [f32]) {
        let [mut left, mut right] = self.memory;
        for chunk in samples.chunks_mut(CHUNK * 2) {
            if self.left > 0 {
                for pair in chunk.chunks_exact_mut(2) {
                    if self.left > 0 {
                        self.left -= 1;
                        self.now = if self.left == 0 {
                            self.target
                        } else {
                            self.now.plus(&self.step)
                        };
                    }
                    let factors = self.now.factors();
                    pair[0] = tick(&mut left, pair[0], &self.now, &factors);
                    pair[1] = tick(&mut right, pair[1], &self.now, &factors);
                }
            } else {
                let shape = self.now;
                let factors = shape.factors();
                for pair in chunk.chunks_exact_mut(2) {
                    pair[0] = tick(&mut left, pair[0], &shape, &factors);
                    pair[1] = tick(&mut right, pair[1], &shape, &factors);
                }
            }

            // An integrator that is left to ring down gets smaller for ever, and does not reach zero by itself.
            // This happens when the sound has stopped, or when the sound has become a steady level, which only the second integrator holds.
            // The integrator then goes down to the very small numbers that are slow to compute with.
            // The filter sets the integrator to zero when the value that the integrator holds no longer matters.
            // The filter checks this so often that even the fastest ring-down does not have time to go down that far.
            for value in left.iter_mut().chain(&mut right) {
                if value.abs() < SILENCE {
                    *value = 0.0;
                }
            }
        }
        self.memory = [left, right];
    }

    /// Sets every setting to the value that it was moving towards.
    pub fn arrive(&mut self) {
        self.now = self.target;
        self.left = 0;
    }

    pub fn reset(&mut self) {
        self.memory = [[0.0; 2]; 2];
        self.arrive();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const RATE: f32 = 48_000.0;

    /// The number of decibels by which `filter` changes the level of a tone at `frequency`, measured after the filter has settled.
    fn gain_db(filter: Filter, frequency: f32) -> f32 {
        let mut state = State::new(&filter, RATE);
        let frames = 48_000;
        let mut samples: Vec<f32> = (0..frames)
            .flat_map(|n| {
                let value = (std::f64::consts::TAU * frequency as f64 * n as f64 / RATE as f64)
                    .sin() as f32;
                [value, value]
            })
            .collect();
        let input = samples.clone();
        for block in samples.chunks_mut(512) {
            state.process(block);
        }
        let power = |signal: &[f32]| -> f64 {
            signal[frames..]
                .iter()
                .map(|&s| s as f64 * s as f64)
                .sum::<f64>()
        };
        (10.0 * (power(&samples) / power(&input)).log10()) as f32
    }

    /// The place of `frequency` on the scale of the analogue filter, for a digital filter at `corner`.
    /// The two scales meet at the corner.
    /// Half the sample rate stands for infinity.
    fn warped(frequency: f32, corner: f32) -> f64 {
        let tan = |f: f32| (std::f64::consts::PI * f as f64 / RATE as f64).tan();
        tan(frequency) / tan(corner)
    }

    /// The level, in decibels, of the textbook second-order responses at `w` times their corner frequency.
    fn textbook_db(kind: FilterKind, w: f64, q: f64) -> f32 {
        let below = (1.0 - w * w).powi(2) + (w / q).powi(2);
        let above = match kind {
            FilterKind::LowPass => 1.0,
            FilterKind::HighPass => w.powi(4),
            FilterKind::BandPass => (w / q).powi(2),
            FilterKind::Notch => (1.0 - w * w).powi(2),
            _ => unreachable!("no gain in these"),
        };
        (10.0 * (above / below).log10()) as f32
    }

    #[test]
    fn each_response_is_the_textbook_one() {
        let kinds = [
            FilterKind::LowPass,
            FilterKind::HighPass,
            FilterKind::BandPass,
            FilterKind::Notch,
        ];
        for kind in kinds {
            for (corner, q) in [(1000.0, FRAC_1_SQRT_2), (200.0, 2.0), (9000.0, 0.5)] {
                let filter = Filter::new(kind, corner).with_q(q);
                for frequency in [50.0, 150.0, 400.0, 1000.0, 2500.0, 7000.0, 15_000.0] {
                    let expected = textbook_db(kind, warped(frequency, corner), q as f64);
                    if expected < -60.0 {
                        // This point is deep in the hole of a notch, where the depth depends on rounding.
                        continue;
                    }
                    let measured = gain_db(filter, frequency);
                    assert!(
                        (measured - expected).abs() < 0.05,
                        "{kind:?} at {corner} Hz, q {q}: {measured} dB at {frequency} Hz, \
                         not {expected}"
                    );
                }
            }
        }
    }

    #[test]
    fn a_low_pass_is_three_decibels_down_at_its_frequency_and_falls_away_above() {
        let filter = Filter::low_pass(1000.0);
        assert!((gain_db(filter, 1000.0) + 3.01).abs() < 0.02);
        assert!(gain_db(filter, 100.0).abs() < 0.01);
        assert!(gain_db(filter, 8000.0) < -36.0);
        // A notch removes its own frequency completely.
        assert!(gain_db(Filter::notch(1000.0), 1000.0) < -80.0);
        assert!(gain_db(Filter::band_pass(1000.0).with_q(8.0), 1000.0).abs() < 0.01);
    }

    #[test]
    fn a_peak_and_the_shelves_reach_their_gain_and_leave_the_rest_alone() {
        for gain in [-12.0, 6.0, 18.0] {
            let peak = Filter::peak(1000.0, gain).with_q(2.0);
            assert!(
                (gain_db(peak, 1000.0) - gain).abs() < 0.02,
                "peak, {gain} dB"
            );
            assert!(gain_db(peak, 40.0).abs() < 0.05);
            assert!(gain_db(peak, 18_000.0).abs() < 0.05);

            let low = Filter::low_shelf(1000.0, gain);
            assert!(
                (gain_db(low, 30.0) - gain).abs() < 0.05,
                "low shelf, {gain} dB"
            );
            assert!((gain_db(low, 1000.0) - gain / 2.0).abs() < 0.05);
            assert!(gain_db(low, 20_000.0).abs() < 0.05);

            let high = Filter::high_shelf(1000.0, gain);
            assert!(gain_db(high, 30.0).abs() < 0.05);
            assert!((gain_db(high, 1000.0) - gain / 2.0).abs() < 0.05);
            assert!(
                (gain_db(high, 20_000.0) - gain).abs() < 0.05,
                "high shelf, {gain} dB"
            );
        }
        // A filter with no gain changes nothing.
        assert!(gain_db(Filter::peak(1000.0, 0.0), 1000.0).abs() < 0.001);
    }

    #[test]
    fn a_very_low_frequency_is_still_filtered_accurately() {
        // The case where the usual single-precision filters go wrong: 20 Hz at 48 kHz.
        let filter = Filter::high_pass(20.0);
        assert!((gain_db(filter, 20.0) + 3.01).abs() < 0.05);
        assert!((gain_db(filter, 10.0) + 12.3).abs() < 0.1);
        assert!(gain_db(filter, 1000.0).abs() < 0.01);
    }

    #[test]
    fn new_settings_are_glided_to_not_jumped_to() {
        // A steady level: a low-pass lets all of the level through, and a high-pass lets none of the level through.
        // A change from one to the other at once would be a jump of the whole level.
        let mut state = State::new(&Filter::low_pass(500.0), RATE);
        let mut samples = vec![1.0; 2000];
        state.process(&mut samples);
        assert!((samples[1999] - 1.0).abs() < 1e-3);

        state.set(&Filter::high_pass(500.0));
        let mut samples = vec![1.0; 4000];
        state.process(&mut samples);
        let mut previous = 1.0f32;
        for pair in samples.chunks(2) {
            assert!(
                (pair[0] - previous).abs() < 0.01,
                "a jump of {}",
                pair[0] - previous
            );
            previous = pair[0];
        }
        assert!(
            samples[3999].abs() < 0.02,
            "there by the end: {}",
            samples[3999]
        );
        // After the glide is over, the filter is exactly what it was asked to be.
        assert!(state.now == Shape::of(&Filter::high_pass(500.0), RATE));
        assert_eq!(state.left, 0);
    }

    #[test]
    fn swept_as_fast_and_as_far_as_it_goes_it_stays_bounded() {
        // The test gives new settings at every block, from one end of every range to the other end, on a full-scale input.
        // The output must not grow without limit, and must not hold a NaN.
        let mut state = State::new(&Filter::low_pass(1000.0), RATE);
        let mut seed = 12345u32;
        let mut random = move || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 8) as f32 / (1 << 24) as f32
        };
        let kinds = [
            FilterKind::LowPass,
            FilterKind::HighPass,
            FilterKind::BandPass,
            FilterKind::Notch,
            FilterKind::Peak,
            FilterKind::LowShelf,
            FilterKind::HighShelf,
        ];
        let mut peak = 0.0f32;
        for round in 0..4000 {
            let filter = Filter {
                kind: kinds[round % kinds.len()],
                frequency: 10.0 * 2400f32.powf(random()),
                q: 0.1 * 400f32.powf(random()),
                gain_db: 60.0 * random() - 30.0,
            };
            state.set(&filter);
            let mut samples: Vec<f32> = (0..2 * (1 + round % 97))
                .map(|_| 2.0 * random() - 1.0)
                .collect();
            state.process(&mut samples);
            for sample in samples {
                assert!(sample.is_finite());
                peak = peak.max(sample.abs());
            }
        }
        // 30 dB of gain at a q of 40 gives a very high level, but the level does not grow without limit.
        assert!(peak < 10_000.0, "peaked at {peak}");
    }

    #[test]
    fn settings_out_of_range_or_not_numbers_still_make_a_filter() {
        let odd = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.0, -5.0, 1e30];
        for &frequency in &odd {
            for &q in &odd {
                for &gain_db in &odd {
                    for rate in [1.0, 8000.0, 48_000.0] {
                        let filter = Filter {
                            kind: FilterKind::Peak,
                            frequency,
                            q,
                            gain_db,
                        };
                        let mut state = State::new(&filter, rate);
                        let mut samples = [0.5; 64];
                        state.process(&mut samples);
                        assert!(samples.iter().all(|s| s.is_finite() && s.abs() < 100.0));
                    }
                }
            }
        }
    }

    #[test]
    fn left_to_ring_down_it_ends_in_true_silence() {
        // A long ring: 20 Hz, at the highest q that is possible.
        let mut state = State::new(&Filter::band_pass(20.0).with_q(40.0), RATE);
        let mut samples = vec![1.0; 512];
        state.process(&mut samples);
        let mut blocks = 0;
        loop {
            let mut samples = [0.0; 512];
            state.process(&mut samples);
            assert!(samples.iter().all(|s| s.abs() == 0.0 || s.abs() > 1e-30));
            if state.memory == [[0.0; 2]; 2] {
                break;
            }
            blocks += 1;
            assert!(blocks < 10_000, "still ringing");
        }
        let mut samples = [0.0; 512];
        state.process(&mut samples);
        assert_eq!(samples, [0.0; 512]);
    }

    #[test]
    fn nothing_too_small_to_matter_is_left_in_it_whatever_stops_or_settles() {
        // The test looks at the integrators at the end of every block.
        // The test uses sounds that stop and sounds that become a steady level, with filters that ring down fast and filters that ring down slowly.
        // Each integrator holds a value that matters, or a true zero.
        // An integrator never holds a number that is going down to the range where arithmetic is slow.
        let filters = [
            Filter::low_pass(20.0),
            Filter::low_pass(900.0).with_q(0.1),
            Filter::low_pass(23_000.0).with_q(0.1),
            Filter::high_pass(5000.0),
            Filter::low_pass(12_000.0),
            Filter::band_pass(300.0).with_q(40.0),
            Filter::peak(12_000.0, -30.0).with_q(0.1),
            Filter::high_shelf(100.0, 30.0),
        ];
        for filter in filters {
            for level in [0.0, 0.5] {
                for block in [2 * 64, 2 * 4096] {
                    let mut state = State::new(&filter, RATE);
                    state.process(&mut vec![1.0; block]);
                    let mut frames = 0;
                    while frames < 3 * 48_000 {
                        let mut samples = vec![level; block];
                        state.process(&mut samples);
                        frames += block / 2;
                        for value in state.memory.iter().flatten() {
                            assert!(
                                *value == 0.0 || value.abs() >= SILENCE,
                                "{filter:?}, a level of {level}: {value} after {frames} frames"
                            );
                        }
                        // The integrator also did not go down to that range during the block, however long the block is and however fast the ring-down is.
                        // The output shows this.
                        for value in samples {
                            assert!(
                                value == 0.0 || value.abs() >= f32::MIN_POSITIVE,
                                "{filter:?}: {value} came out"
                            );
                        }
                    }
                    // And the integrator did reach zero, at least in the cases where it must hold nothing at all.
                    if level == 0.0 {
                        assert_eq!(state.memory, [[0.0; 2]; 2], "{filter:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn the_two_sides_are_filtered_apart() {
        let mut state = State::new(&Filter::low_pass(300.0), RATE);
        let mut samples: Vec<f32> = (0..2000).map(|n| (n % 2) as f32).collect();
        state.process(&mut samples);
        assert_eq!(samples[1998], 0.0, "nothing went in on the left");
        assert!((samples[1999] - 1.0).abs() < 1e-3);
    }
}
