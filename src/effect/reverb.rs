// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
// If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! The reverb: the sound of a room.
//! A room makes thousands of reflections that are too close together to be heard one by one, and that die away.
//!
//! The design is the classic design of Schroeder and Moorer, with the delay lengths of Freeverb by Jezar.
//! Freeverb is a public-domain reverb that is heard in a great many programs.
//! Each side of the stereo field has a *tank*.
//! A tank is eight comb filters side by side.
//! Each comb filter is a delay line that is fed back on itself, and that rings at a regular spacing.
//! The sum of the comb filters goes through four all-pass filters, one after the other.
//! The all-pass filters spread each reflection into many reflections and do not colour the sound.
//! The lengths of the combs share no common factor, so their reflections fall between each other and do not pile up.
//! All the lines of the right side are a little longer than the lines of the left side.
//! This makes the result wide, and not a mono reverb played on two speakers.
//!
//! Two things are different from Freeverb.
//! First, the feedback of each comb is computed from the decay time that was asked for, comb by comb (after Jot).
//! So every comb dies away at the same rate, and that rate is the rate that was asked for, in seconds, at any sample rate.
//! Second, the all-pass filters are true all-pass filters, and the all-pass filters of Freeverb are not exactly true ones.

use super::{Ramp, SILENCE, finite_or_zero, glide_frames, kept, settle};
use crate::memory;
use crate::parameter::Setting;

/// The settings of a reverb.
///
/// ```
/// use arioso::Reverb;
///
/// // A cathedral, on a bus of its own that other buses send to.
/// // The output has no sound as it came, only the reverberation.
/// let cathedral = Reverb { decay: 6.0, damping: 0.3, dry: 0.0, wet: 1.0 };
/// # assert_eq!(cathedral.dry, 0.0);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Reverb {
    /// The time that the reverberation takes to die away, in seconds.
    /// This is the time for the reverberation to fall by 60 dB, from 0.2 to 30.
    /// The default is 1.5.
    pub decay: f32,
    /// How much faster the high frequencies die away than the other frequencies, as they do in a room with soft surfaces.
    /// The value goes from 0 (no faster) to 1.
    /// The default is 0.5.
    pub damping: f32,
    /// The gain of the sound as it came.
    /// The default is 1.
    pub dry: f32,
    /// The gain of the reverberation.
    /// At 1, with a decay of one and a half seconds, the reverberation of a steady sound is about as loud as the sound itself.
    /// With a longer decay the reverberation is louder, as in a real room.
    /// The default is 0.3.
    pub wet: f32,
}

impl Default for Reverb {
    fn default() -> Self {
        Self {
            decay: 1.5,
            damping: 0.5,
            dry: 1.0,
            wet: 0.3,
        }
    }
}

/// The lengths of the delay lines of the comb filters, in frames at [`TUNED_AT`], and the lengths of the delay lines of the all-pass filters.
/// These are the lengths of Freeverb.
const COMB_FRAMES: [usize; 8] = [1116, 1188, 1277, 1356, 1422, 1491, 1557, 1617];
const ALLPASS_FRAMES: [usize; 4] = [556, 441, 341, 225];
/// The number of frames by which every line on the right side is longer.
const SPREAD_FRAMES: usize = 23;
/// The sample rate that these lengths are made for.
/// At another sample rate the lengths are scaled, so that the room keeps the same size.
const TUNED_AT: f32 = 44_100.0;

const ALLPASS_GAIN: f32 = 0.5;
/// The largest part of each new sample that the low-pass filter of a comb holds back, at a damping of 1.
const MOST_DAMPING: f32 = 0.4;
/// The factor that scales the sum of the two sides when the sum enters the tanks.
/// This factor makes a wet gain of 1 mean what [`Reverb::wet`] says.
const INPUT_GAIN: f32 = 0.12;

/// The number of frames that the tanks run at a time.
/// While the tanks glide to new settings, their settings move once per chunk.
const CHUNK: usize = 32;
/// How often, in seconds of silent input, a reverb checks whether it has rung down completely.
const LOOK_SECONDS: f32 = 0.05;

/// A comb filter: a delay line that is fed back on itself through a low-pass filter.
/// So each time the sound goes round, the sound is quieter and duller.
struct Comb {
    line: Box<[f32]>,
    at: usize,
    /// The memory of the low-pass filter.
    low: f32,
    feedback: f32,
    feedback_target: f32,
}

impl Comb {
    fn new(frames: usize) -> Self {
        Self {
            line: memory::silence(frames.max(1)),
            at: 0,
            low: 0.0,
            feedback: 0.0,
            feedback_target: 0.0,
        }
    }

    /// The feedback that this comb needs so that its ringing falls by 60 dB in `decay` seconds.
    /// One time round the line takes the length of the line, and 60 dB is a factor of one thousand.
    fn feedback_for(&self, decay: f32, sample_rate: f32) -> f32 {
        10f32.powf(-3.0 * self.line.len() as f32 / (decay * sample_rate))
    }

    /// Runs `input` through the comb, and adds the output to `out`.
    fn add(&mut self, input: &[f32], out: &mut [f32], damping: f32) {
        let (line, mut at, mut low) = (&mut self.line[..], self.at, self.low);
        for (input, out) in input.iter().zip(out) {
            let delayed = line[at];
            // After the sound stops, the memory of the filter becomes smaller by the same factor at every frame.
            // Within one hundred frames, the memory would reach the very small numbers that are slow to compute with.
            // The filter would then put these numbers in the line.
            // So the code sets the memory to zero before this happens.
            low = settle(delayed * (1.0 - damping) + low * damping);
            line[at] = input + low * self.feedback;
            at += 1;
            if at == line.len() {
                at = 0;
            }
            *out += delayed;
        }
        self.at = at;
        self.low = low;
    }
}

/// An all-pass filter.
/// Every frequency comes out at the same level as it went in, but the filter spreads the sound out in time.
struct Allpass {
    line: Box<[f32]>,
    at: usize,
}

impl Allpass {
    fn new(frames: usize) -> Self {
        Self {
            line: memory::silence(frames.max(1)),
            at: 0,
        }
    }

    fn run(&mut self, samples: &mut [f32]) {
        for sample in samples {
            let delayed = self.line[self.at];
            let out = delayed - ALLPASS_GAIN * *sample;
            self.line[self.at] = *sample + ALLPASS_GAIN * out;
            self.at += 1;
            if self.at == self.line.len() {
                self.at = 0;
            }
            *sample = out;
        }
    }
}

/// The reverberation of one side.
struct Tank {
    combs: [Comb; 8],
    allpasses: [Allpass; 4],
}

impl Tank {
    /// Creates a tank where every line is `spread` frames longer than its tuned length.
    fn new(spread: usize, sample_rate: f32) -> Self {
        let scaled =
            |frames: usize| ((frames + spread) as f32 * sample_rate / TUNED_AT).round() as usize;
        Self {
            combs: COMB_FRAMES.map(|frames| Comb::new(scaled(frames))),
            allpasses: ALLPASS_FRAMES.map(|frames| Allpass::new(scaled(frames))),
        }
    }

    /// Returns every line, with the lines of the all-pass filters first.
    /// The combs feed the all-pass filters, so the lines of the all-pass filters are the last lines where something still sounds.
    fn lines(&self) -> impl Iterator<Item = &[f32]> {
        let allpasses = self.allpasses.iter().map(|allpass| &allpass.line[..]);
        allpasses.chain(self.combs.iter().map(|comb| &comb.line[..]))
    }
}

/// A reverb that is working.
pub(crate) struct State {
    sample_rate: f32,
    /// The tank of the left side and the tank of the right side.
    tanks: [Tank; 2],
    damping: f32,
    damping_target: f32,
    /// The number of chunks that are left before the feedbacks of the combs and the damping reach their targets.
    steps: u32,
    dry: Ramp,
    wet: Ramp,
    /// The number of frames of silence that have come in since the last time the reverb checked whether its sound had fully faded.
    quiet: usize,
    /// The sound of the reverb has fully faded, and silence comes in.
    /// The reverb has nothing to do until sound comes in again.
    /// The reverb of an idle bus costs nothing.
    asleep: bool,
}

impl State {
    pub fn new(reverb: &Reverb, sample_rate: f32) -> Self {
        let mut state = Self {
            sample_rate,
            tanks: [
                Tank::new(0, sample_rate),
                Tank::new(SPREAD_FRAMES, sample_rate),
            ],
            damping: 0.0,
            damping_target: 0.0,
            steps: 0,
            dry: Ramp::at(0.0),
            wet: Ramp::at(0.0),
            quiet: 0,
            asleep: true,
        };
        // The reverb is asleep, so the reverb starts with the settings that were asked for, with no gradual change.
        state.set(reverb);
        state
    }

    pub fn set(&mut self, reverb: &Reverb) {
        let defaults = Reverb::default();
        let decay = kept(Setting::ReverbDecay, reverb.decay, defaults.decay);
        let damping = kept(Setting::ReverbDamping, reverb.damping, defaults.damping);
        for comb in self.tanks.iter_mut().flat_map(|tank| &mut tank.combs) {
            comb.feedback_target = comb.feedback_for(decay, self.sample_rate);
        }
        self.damping_target = damping * MOST_DAMPING;
        let glide = glide_frames(self.sample_rate);
        self.steps = (glide / CHUNK as u32).max(1);
        self.dry.set(finite_or_zero(reverb.dry), glide);
        self.wet.set(finite_or_zero(reverb.wet), glide);
        if self.asleep {
            // No sound is playing, so the listener cannot hear a sudden change.
            self.arrive();
        }
    }

    /// Puts every setting at its target value.
    pub fn arrive(&mut self) {
        for comb in self.tanks.iter_mut().flat_map(|tank| &mut tank.combs) {
            comb.feedback = comb.feedback_target;
        }
        self.damping = self.damping_target;
        self.steps = 0;
        self.dry.snap();
        self.wet.snap();
    }

    pub fn process(&mut self, samples: &mut [f32]) {
        for chunk in samples.chunks_mut(CHUNK * 2) {
            let silence = chunk.iter().all(|&sample| sample == 0.0);
            if self.asleep {
                if silence {
                    continue;
                }
                self.asleep = false;
            }
            self.run(chunk);

            // A tail fades for ever and never reaches zero.
            // The values of the tail go down to very small numbers that are slow to compute with.
            // So, from time to time while no sound comes in, the reverb checks its lines.
            // If nothing that matters is left in any line, the reverb empties the lines and sleeps.
            self.quiet = if silence {
                self.quiet + chunk.len() / 2
            } else {
                0
            };
            if self.quiet as f32 >= LOOK_SECONDS * self.sample_rate {
                self.quiet = 0;
                if self.has_rung_down() {
                    self.reset();
                }
            }
        }
    }

    /// Processes at most [`CHUNK`] frames.
    fn run(&mut self, chunk: &mut [f32]) {
        if self.steps > 0 {
            let part = 1.0 / self.steps as f32;
            self.steps -= 1;
            if self.steps == 0 {
                for comb in self.tanks.iter_mut().flat_map(|tank| &mut tank.combs) {
                    comb.feedback = comb.feedback_target;
                }
                self.damping = self.damping_target;
            } else {
                for comb in self.tanks.iter_mut().flat_map(|tank| &mut tank.combs) {
                    comb.feedback += (comb.feedback_target - comb.feedback) * part;
                }
                self.damping += (self.damping_target - self.damping) * part;
            }
        }

        let frames = chunk.len() / 2;
        // Both tanks receive the same input, which is the two sides together.
        // The differences between the two tanks make the left side and the right side differ.
        let mut input = [0.0f32; CHUNK];
        for (input, pair) in input.iter_mut().zip(chunk.chunks_exact(2)) {
            *input = (pair[0] + pair[1]) * INPUT_GAIN;
        }
        let mut wet = [[0.0f32; CHUNK]; 2];
        for (tank, wet) in self.tanks.iter_mut().zip(&mut wet) {
            let wet = &mut wet[..frames];
            for comb in &mut tank.combs {
                comb.add(&input[..frames], wet, self.damping);
            }
            for allpass in &mut tank.allpasses {
                allpass.run(wet);
            }
        }
        for (frame, pair) in chunk.chunks_exact_mut(2).enumerate() {
            let (dry, level) = (self.dry.advance(), self.wet.advance());
            pair[0] = pair[0] * dry + wet[0][frame] * level;
            pair[1] = pair[1] * dry + wet[1][frame] * level;
        }
    }

    /// Returns whether nothing that matters is left in any line.
    /// While something that matters is left, the check finds it within the first few samples that the check looks at (see [`Tank::lines`]).
    /// Only the last check, which finds nothing, goes through all the samples.
    fn has_rung_down(&self) -> bool {
        let silent = |value: &f32| value.abs() < SILENCE;
        self.tanks.iter().all(|tank| {
            tank.lines().all(|line| line.iter().all(silent))
                && tank.combs.iter().all(|comb| silent(&comb.low))
        })
    }

    pub fn reset(&mut self) {
        for tank in &mut self.tanks {
            for comb in &mut tank.combs {
                comb.line.fill(0.0);
                comb.low = 0.0;
            }
            for allpass in &mut tank.allpasses {
                allpass.line.fill(0.0);
            }
        }
        self.arrive();
        self.quiet = 0;
        self.asleep = true;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const RATE: f32 = 48_000.0;

    fn only_wet(decay: f32, damping: f32) -> Reverb {
        Reverb {
            decay,
            damping,
            dry: 0.0,
            wet: 1.0,
        }
    }

    /// Returns what comes out, for the left side and for the right side, of `frames` frames of silence after `first` has gone in.
    /// `first` holds stereo frames.
    fn response(state: &mut State, first: &[f32], frames: usize) -> (Vec<f32>, Vec<f32>) {
        let mut samples = first.to_vec();
        samples.resize(first.len() + frames * 2, 0.0);
        for block in samples.chunks_mut(2 * 500) {
            state.process(block);
        }
        (
            samples.chunks(2).map(|frame| frame[0]).collect(),
            samples.chunks(2).map(|frame| frame[1]).collect(),
        )
    }

    /// The time that `tail` takes to fall by 60 dB, in seconds.
    /// The function computes this time in the same way as it is measured in a real room.
    /// The function uses the energy that is left at each instant (Schroeder's backward integration).
    /// The function measures the time of the fall from -5 dB to -35 dB, and doubles this time.
    fn decay_time(tail: &[f32], rate: f32) -> f32 {
        let mut left = 0.0f64;
        let remaining: Vec<f64> = tail
            .iter()
            .rev()
            .map(|&sample| {
                left += sample as f64 * sample as f64;
                left
            })
            .collect();
        let total = left;
        let reached = |db: f64| {
            let level = total * 10f64.powf(db / 10.0);
            // `remaining` runs backwards, from the end of the tail.
            tail.len()
                - remaining
                    .iter()
                    .position(|&energy| energy >= level)
                    .unwrap()
        };
        2.0 * (reached(-35.0) - reached(-5.0)) as f32 / rate
    }

    #[test]
    fn the_reverberation_dies_away_in_the_time_asked_for() {
        for decay in [0.4, 1.5, 4.0] {
            for rate in [RATE, 44_100.0, 22_050.0] {
                let mut state = State::new(&only_wet(decay, 0.0), rate);
                let frames = (decay * 1.5 * rate) as usize;
                let (left, right) = response(&mut state, &[1.0, 1.0], frames);
                for (side, tail) in [("left", left), ("right", right)] {
                    let measured = decay_time(&tail, rate);
                    assert!(
                        (measured / decay - 1.0).abs() < 0.08,
                        "{side} at {rate} Hz: {measured} s for a decay of {decay} s"
                    );
                }
            }
        }
    }

    /// Returns `frames` stereo frames of a tone.
    /// The tone is the same on both sides.
    fn tone(frequency: f32, frames: usize) -> Vec<f32> {
        (0..frames)
            .flat_map(|n| {
                let value = (std::f32::consts::TAU * frequency * n as f32 / RATE).sin();
                [value, value]
            })
            .collect()
    }

    #[test]
    fn damping_shortens_the_high_frequencies_and_leaves_the_low_ones() {
        let burst = |frequency: f32, damping: f32| {
            let mut state = State::new(&only_wet(2.0, damping), RATE);
            let first = tone(frequency, 4800);
            let (left, _) = response(&mut state, &first, 3 * 48_000);
            decay_time(&left[4800..], RATE)
        };
        let low = burst(150.0, 1.0);
        assert!((low / 2.0 - 1.0).abs() < 0.1, "150 Hz: {low} s");
        let high = burst(8000.0, 1.0);
        assert!(high < 0.5, "8 kHz, damped: {high} s");
        let middling = burst(8000.0, 0.5);
        assert!(
            high < middling && middling < 1.2,
            "8 kHz, half damped: {middling} s"
        );
        let undamped = burst(8000.0, 0.0);
        assert!(
            (undamped / 2.0 - 1.0).abs() < 0.1,
            "8 kHz, undamped: {undamped} s"
        );
    }

    /// Returns noise between -1 and 1.
    /// The noise is the same on both sides.
    fn noise(frames: usize) -> Vec<f32> {
        let mut seed = 0x1234_5678u32;
        (0..frames)
            .flat_map(|_| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let value = (seed >> 8) as f32 / (1 << 23) as f32 - 1.0;
                [value, value]
            })
            .collect()
    }

    fn level_db(signal: &[f32]) -> f32 {
        let power = signal.iter().map(|&s| s as f64 * s as f64).sum::<f64>() / signal.len() as f64;
        (10.0 * power.log10()) as f32
    }

    #[test]
    fn at_a_wet_gain_of_one_a_steady_sound_reverberates_about_as_loud_as_it_is() {
        let mut samples = noise(6 * 48_000);
        let dry = level_db(&samples[8 * 48_000..]);
        let mut state = State::new(
            &Reverb {
                dry: 0.0,
                wet: 1.0,
                ..Reverb::default()
            },
            RATE,
        );
        for block in samples.chunks_mut(512) {
            state.process(block);
        }
        let wet = level_db(&samples[8 * 48_000..]);
        assert!(
            (wet - dry).abs() < 1.0,
            "{wet} dB of reverberation for {dry} dB"
        );
    }

    #[test]
    fn the_two_sides_differ_and_are_as_loud_as_each_other() {
        let mut state = State::new(&only_wet(1.5, 0.5), RATE);
        let (left, right) = response(&mut state, &[1.0, 1.0], 48_000);
        let (l, r) = (level_db(&left), level_db(&right));
        assert!(
            (l - r).abs() < 1.0,
            "{l} dB on the left, {r} dB on the right"
        );
        // The two sides are as similar as two different rooms are, which means almost not similar at all.
        let dot: f64 = left
            .iter()
            .zip(&right)
            .map(|(&a, &b)| a as f64 * b as f64)
            .sum();
        let norm = |side: &[f32]| {
            side.iter()
                .map(|&s| s as f64 * s as f64)
                .sum::<f64>()
                .sqrt()
        };
        let likeness = dot / (norm(&left) * norm(&right));
        assert!(likeness.abs() < 0.2, "likeness {likeness}");
    }

    #[test]
    fn nothing_comes_out_before_the_shortest_line_has_gone_round() {
        // There is no reflection before the first reflection.
        // The sound as it came in has the gain that was asked for.
        let reverb = Reverb {
            dry: 0.5,
            wet: 1.0,
            ..Reverb::default()
        };
        let mut state = State::new(&reverb, RATE);
        let (left, right) = response(&mut state, &[1.0, -0.5], 3000);
        assert_eq!((left[0], right[0]), (0.5, -0.25));
        let first = left.iter().skip(1).position(|&s| s != 0.0).unwrap() + 1;
        // This is the shortest path.
        // Every all-pass filter passes its input on at once, and the shortest comb is 1116 frames at 44.1 kHz.
        assert_eq!(first, (1116.0f32 * 48_000.0 / 44_100.0).round() as usize);
        assert!(right[..first].iter().skip(1).all(|&s| s == 0.0));
    }

    #[test]
    fn left_to_ring_down_it_ends_in_true_silence_and_sleeps() {
        let mut state = State::new(&only_wet(0.2, 1.0), RATE);
        assert!(state.asleep, "nothing has come in yet");
        state.process(&mut [0.0; 512]);
        assert!(state.asleep);

        state.process(&mut tone(12_000.0, 256));
        assert!(!state.asleep);
        let mut blocks = 0;
        while !state.asleep {
            let mut samples = [0.0; 512];
            state.process(&mut samples);
            // No value in the lines goes down to the very small numbers where arithmetic is slow.
            for tank in &state.tanks {
                for &value in tank.lines().flatten() {
                    assert!(value == 0.0 || value.abs() > 1e-30, "{value}");
                }
            }
            blocks += 1;
            assert!(blocks < 2000, "still ringing");
        }
        // This is far from the first block, so the reverb did ring.
        assert!(blocks > 50, "asleep after {blocks} blocks");
        assert!(
            state
                .tanks
                .iter()
                .all(|tank| tank.lines().flatten().all(|&v| v == 0.0))
        );

        // Sound wakes the reverb up, and the reverb is then the same as it was before.
        let mut again = State::new(&only_wet(0.2, 1.0), RATE);
        let (heard, _) = response(&mut state, &[1.0, 1.0], 4000);
        let (expected, _) = response(&mut again, &[1.0, 1.0], 4000);
        assert_eq!(heard, expected);
    }

    #[test]
    fn it_does_not_fall_asleep_while_sound_is_still_going_round() {
        // Silence comes in for a long time, but the tail lasts thirty seconds.
        let mut state = State::new(&only_wet(30.0, 0.0), RATE);
        state.process(&mut [0.5; 512]);
        for _ in 0..1000 {
            state.process(&mut [0.0; 512]);
        }
        assert!(!state.asleep);
        let (left, _) = response(&mut state, &[], 2000);
        assert!(left.iter().any(|&s| s.abs() > 1e-4));
    }

    #[test]
    fn new_settings_are_glided_to_while_it_sounds_and_taken_at_once_while_it_sleeps() {
        let mut state = State::new(&Reverb::default(), RATE);
        let lasting = Reverb {
            decay: 8.0,
            dry: 0.0,
            ..Reverb::default()
        };
        state.set(&lasting);
        assert_eq!(state.steps, 0);
        assert_eq!(state.dry.advance(), 0.0);

        // The reverb is sounding, and a steady level comes in.
        // The gain of the sound as it came in goes from 0 to 1, with no sudden change on the way.
        let mut samples = [0.25; 2 * 64];
        state.process(&mut samples);
        let before = state.tanks[0].combs[0].feedback;
        state.set(&Reverb {
            decay: 0.5,
            dry: 1.0,
            wet: 0.0,
            ..lasting
        });
        assert!(state.steps > 0);
        let mut samples = [0.25; 2 * 2000];
        state.process(&mut samples[..2 * 16]);
        let part_way = state.tanks[0].combs[0].feedback;
        assert!(part_way < before && part_way > state.tanks[0].combs[0].feedback_target);
        state.process(&mut samples[2 * 16..]);
        assert_eq!(state.steps, 0);
        let comb = &state.tanks[0].combs[0];
        assert_eq!(comb.feedback, comb.feedback_target);
        let mut previous = 0.0;
        for pair in samples.chunks(2) {
            assert!((pair[0] - previous).abs() < 0.002, "a jump");
            previous = pair[0];
        }
        assert!((previous - 0.25).abs() < 1e-6);
    }

    #[test]
    fn at_the_longest_decay_and_any_setting_it_stays_bounded() {
        let odd = [f32::NAN, f32::INFINITY, -1.0, 0.0, 1e30];
        for &decay in &odd {
            for &damping in &odd {
                for rate in [1.0, 8000.0, 48_000.0] {
                    let reverb = Reverb {
                        decay,
                        damping,
                        dry: 1.0,
                        wet: 1.0,
                    };
                    let mut state = State::new(&reverb, rate);
                    for _ in 0..40 {
                        let mut samples = [1.0; 1024];
                        state.process(&mut samples);
                        assert!(samples.iter().all(|s| s.is_finite() && s.abs() < 1000.0));
                    }
                }
            }
        }
    }
}
