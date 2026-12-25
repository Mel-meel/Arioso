// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
// If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Band-limited sample rate conversion for the mixer.
//! The conversion uses a sinc kernel with a Kaiser window.
//! The kernel is evaluated at any fractional position where the playhead of a voice is.
//! This code is written here and not taken from another crate, like the rest of this crate.
//!
//! Why this module exists: a clip is rarely at the sample rate of the output device.
//! Music is commonly at 44.1 kHz, and devices are commonly at 48 kHz.
//! At first, the mixer picked the nearest source frame.
//! This is fine for a burst of noise.
//! On music, this turns every high note into inharmonic images that the listener can hear.
//! On a 10 kHz tone, the peak of the error is above half of the amplitude of the tone.
//! The kernel rebuilds the continuous signal between the frames, and the mixer reads this signal at the playhead.
//! From 44.1 kHz to 48 kHz, this leaves an error that is 88 dB or more below the tone, up to 18 kHz.
//! Above 18 kHz, the finite width of the kernel starts to reduce the signal (about 1 dB less at 20 kHz).
//!
//! The kernel is the ideal low-pass `sinc(t)`, cut to a finite width by a Kaiser window.
//! When the rate goes *up* (or stays close), the kernel is used as it is, with its cutoff at the Nyquist frequency of the source.
//! When the rate goes *down*, the kernel is stretched by the rate ratio, so that the cutoff follows the lower Nyquist frequency of the output.
//! Without this stretch, everything that the output can no longer represent would fold back as aliasing.
//!
//! # Where it runs
//!
//! The kernel does not run on the audio thread, when this can be avoided.
//! A little more than thirty taps per output frame cost a few percent of a core for every voice.
//! The cost is several times higher in a build that is not optimized.
//! This time is spent inside a callback that has only milliseconds to give its buffer back.
//! With a few dozen voices, the device does not get its buffers in time.
//! So a source is brought to the rate of the device before it reaches the audio thread.
//! [`resample_clip`] converts a whole clip, once (see `crate::prepared`).
//! [`StreamResampler`] converts a stream while the stream is decoded, on its feeder thread (see `crate::stream`).
//! The mixer still reads through the kernel any source that reaches the mixer at another rate.
//! So nothing ever plays at the wrong pitch, but the mixer no longer needs to do this conversion.

use std::f64::consts::PI;
use std::sync::OnceLock;

use crate::clip::Clip;

/// The number of source frames that the kernel reaches on each side of the playhead when the kernel is not stretched.
/// The value 16 (a kernel of 32 taps) with [`KAISER_BETA`] gives a transition band of about 0.18 of the source rate, centred on the Nyquist frequency of the source.
/// This means that the response is flat up to about 18 kHz for a clip at 44.1 kHz.
const HALF_WIDTH: usize = 16;

/// How finely the kernel is stored in a table between two integer offsets.
/// The table is read with linear interpolation.
/// At this density, the error of the linear interpolation is far below the stopband of the window.
const SAMPLES_PER_UNIT: usize = 512;

/// The shape of the Kaiser window: about 90 dB of stopband attenuation.
const KAISER_BETA: f64 = 9.0;

/// The most that the kernel is ever stretched.
/// This limits the work done for each output frame on the audio thread (`2 * HALF_WIDTH * MAX_STRETCH` taps).
/// A clip at more than this many times the device rate is still played at the right pitch, but with some aliasing.
const MAX_STRETCH: f64 = 4.0;

/// The right half of the kernel, stored in a table (the kernel is symmetric).
pub struct Kernel {
    table: Vec<f32>,
}

impl Default for Kernel {
    fn default() -> Self {
        Self::new()
    }
}

impl Kernel {
    /// The kernel that everything outside the mixer shares.
    /// This kernel is built at its first use.
    /// (The mixer has its own kernel, built together with the mixer: what the audio thread reads is never behind a first-use check.)
    pub fn shared() -> &'static Kernel {
        static SHARED: OnceLock<Kernel> = OnceLock::new();
        SHARED.get_or_init(Kernel::new)
    }

    pub fn new() -> Self {
        let len = HALF_WIDTH * SAMPLES_PER_UNIT;
        let i0_beta = bessel_i0(KAISER_BETA);
        // The table has one more entry (zero) past the end.
        // So reading with linear interpolation never needs a special case for the bounds.
        let mut table = Vec::with_capacity(len + 2);
        for i in 0..=len {
            let t = i as f64 / SAMPLES_PER_UNIT as f64;
            let sinc = if i == 0 {
                1.0
            } else {
                (PI * t).sin() / (PI * t)
            };
            let x = t / HALF_WIDTH as f64;
            let window = bessel_i0(KAISER_BETA * (1.0 - x * x).max(0.0).sqrt()) / i0_beta;
            table.push((sinc * window) as f32);
        }
        table.push(0.0);
        Self { table }
    }

    /// The value of the kernel at `t` source frames away from its centre.
    fn at(&self, t: f64) -> f32 {
        let position = t.abs() * SAMPLES_PER_UNIT as f64;
        let index = position as usize;
        if index + 1 >= self.table.len() {
            return 0.0;
        }
        let fraction = (position - index as f64) as f32;
        self.table[index] + (self.table[index + 1] - self.table[index]) * fraction
    }

    /// How many source frames on each side of the playhead [`Kernel::interpolate`] may ask for at this `step`.
    /// A caller that reads from a stream must have this many frames ready before the call.
    pub fn reach(&self, step: f64) -> usize {
        (HALF_WIDTH as f64 / Self::scale(step)).ceil() as usize + 1
    }

    /// How much the kernel is narrowed in frequency (stretched in time) for this `step`.
    /// The kernel is not changed when the rate goes up.
    /// The kernel is changed by the rate ratio when the rate goes down.
    fn scale(step: f64) -> f64 {
        (1.0 / step).clamp(1.0 / MAX_STRETCH, 1.0)
    }

    /// The stereo signal at `fraction` (in `0.0..1.0`) of the way from one source frame to the next source frame.
    /// `frame(k)` returns the source frame that is `k` places away from the first of those two frames.
    /// The kernel can ask for any `k`, including negative offsets and offsets past the end.
    /// So the caller decides what is beyond the ends of a clip: silence for a one-shot, the other end for a loop.
    ///
    /// `step` is the number of source frames that one output frame spans (source rate divided by device rate).
    /// When `step` is above 1, the kernel is stretched to keep the output free of aliasing.
    pub fn interpolate(
        &self,
        fraction: f64,
        step: f64,
        mut frame: impl FnMut(isize) -> (f32, f32),
    ) -> (f32, f32) {
        let mut left = 0.0f32;
        let mut right = 0.0f32;
        let mut total = 0.0f32;
        for (k, weight) in self.taps(fraction, step) {
            let (l, r) = frame(k);
            left += weight * l;
            right += weight * r;
            total += weight;
        }
        // The result is divided by the sum of the weights.
        // This keeps a constant signal exactly constant at every phase.
        // This also removes the 1/scale gain of the stretched kernel.
        (left / total, right / total)
    }

    /// The same as [`Kernel::interpolate`], for a frame of any number of channels, written to `out` (one sample per channel).
    /// `frame(k)` returns the source frame `k` as a slice of that many samples, or an empty slice where there is only silence.
    ///
    /// This function is for converting a whole source before the mixer, when the source still has its own channels.
    /// The mixer folds the channels to stereo after that.
    /// For each channel, the arithmetic is the same as in `interpolate`.
    pub fn interpolate_into<'a>(
        &self,
        fraction: f64,
        step: f64,
        out: &mut [f32],
        mut frame: impl FnMut(isize) -> &'a [f32],
    ) {
        out.fill(0.0);
        let mut total = 0.0f32;
        for (k, weight) in self.taps(fraction, step) {
            for (slot, &sample) in out.iter_mut().zip(frame(k)) {
                *slot += weight * sample;
            }
            total += weight;
        }
        for slot in out {
            *slot /= total;
        }
    }

    /// The source frames that one output frame is made of.
    /// Each source frame is given as an offset from the frame just before the playhead, with its weight.
    fn taps(&self, fraction: f64, step: f64) -> impl Iterator<Item = (isize, f32)> + '_ {
        let scale = Self::scale(step);
        let reach = HALF_WIDTH as f64 / scale;
        let first = (fraction - reach).ceil() as isize;
        let last = (fraction + reach).floor() as isize;
        (first..=last).map(move |k| (k, self.at((k as f64 - fraction) * scale)))
    }
}

/// The position of the next output frame in a source.
/// The position advances by exactly `num / den` source frames for each output frame.
/// The position is kept as a whole frame and a remainder in `den`-ths, and not as one floating-point number.
/// So the position is still exact after hours of a stream.
/// And the way a source is cut into pieces can never change the output.
#[derive(Clone, Copy)]
struct Playhead {
    whole: u64,
    remainder: u64,
    num: u64,
    den: u64,
}

impl Playhead {
    fn new(num: u64, den: u64) -> Self {
        Self {
            whole: 0,
            remainder: 0,
            num,
            den,
        }
    }

    /// The number of source frames for each output frame.
    fn step(&self) -> f64 {
        self.num as f64 / self.den as f64
    }

    /// How far the position is past the whole frame, in `0.0..1.0`.
    fn fraction(&self) -> f64 {
        self.remainder as f64 / self.den as f64
    }

    fn advance(&mut self) {
        self.whole += self.num / self.den;
        self.remainder += self.num % self.den;
        if self.remainder >= self.den {
            self.remainder -= self.den;
            self.whole += 1;
        }
    }
}

/// Returns `clip` converted to `sample_rate`, as a whole.
/// The mixer would make the same result frame by frame.
/// Here the result is made once, away from the audio thread.
/// The channels of the clip stay as they are.
///
/// A one-shot comes out in the same way as the mixer plays a one-shot.
/// There is one output frame for every instant that falls inside the clip.
/// For the kernel, there is silence beyond the two ends of the clip.
///
/// A loop (`looping`) is read as the endless repetition that it will be played as.
/// So the seam of the loop is interpolated like any other point.
/// The loop must also come out with a whole number of frames.
/// The length of the loop times the rate ratio is rarely a whole number.
/// So the loop is stretched to the nearest whole number of frames.
/// The loop is not cut there, because a cut would leave a jump at the seam.
/// The stretch moves the pitch of the loop by at most half a frame in the length of the loop.
/// For a loop of a thousand frames, this is a twentieth of a percent, far below what a person can hear.
///
/// A clip that is already at `sample_rate`, or that has nothing to convert, comes back as a plain copy.
pub fn resample_clip(clip: &Clip, sample_rate: u32, looping: bool) -> Clip {
    let channels = clip.channels as usize;
    let frames = clip.frame_count();
    if frames == 0 || clip.sample_rate == 0 || sample_rate == 0 || clip.sample_rate == sample_rate {
        return clip.clone();
    }

    let (from, to) = (clip.sample_rate as u128, sample_rate as u128);
    let exact_length = frames as u128 * to;
    let (out_frames, mut playhead) = if looping {
        let out_frames = ((exact_length + from / 2) / from).max(1) as u64;
        (out_frames, Playhead::new(frames as u64, out_frames))
    } else {
        let out_frames = exact_length.div_ceil(from) as u64;
        (
            out_frames,
            Playhead::new(clip.sample_rate as u64, sample_rate as u64),
        )
    };

    let kernel = Kernel::shared();
    let step = playhead.step();
    let mut samples = vec![0.0f32; out_frames as usize * channels];
    for out in samples.chunks_exact_mut(channels) {
        let base = playhead.whole as isize;
        kernel.interpolate_into(playhead.fraction(), step, out, |k| {
            let index = base + k;
            let index = if looping {
                index.rem_euclid(frames as isize) as usize
            } else if index < 0 || index >= frames as isize {
                return &[];
            } else {
                index as usize
            };
            &clip.samples[index * channels..(index + 1) * channels]
        });
        playhead.advance();
    }

    Clip {
        samples,
        sample_rate,
        channels: clip.channels,
    }
}

/// Converts a clip that is played as an introduction and then a loop: from its start to frame `end`, and then again and again from frame `start` to frame `end`.
/// Returns the converted clip, which stops at the end of the loop, and the place of the loop in it.
///
/// The introduction and the loop each come out with a whole number of frames, for the reason that [`resample_clip`] gives for a loop.
/// The frames before the end of the loop are interpolated with the start of the loop, which follows them.
/// The frames after the start of the loop are interpolated with the end of the introduction, as they are heard the first time.
pub fn resample_region(
    clip: &Clip,
    sample_rate: u32,
    start: usize,
    end: usize,
) -> (Clip, (usize, usize)) {
    let channels = clip.channels as usize;
    let (from, to) = (clip.sample_rate as u128, sample_rate as u128);
    let converted = |frames: usize| ((frames as u128 * to + from / 2) / from).max(1) as usize;
    let lap = end - start;
    let (intro_out, lap_out) = (
        if start == 0 { 0 } else { converted(start) },
        converted(lap),
    );

    let kernel = Kernel::shared();
    let mut samples = Vec::with_capacity((intro_out + lap_out) * channels);
    // The two parts: where the part starts in the clip, its length, and its length in the result.
    for (offset, frames, out_frames) in [(0, start, intro_out), (start, lap, lap_out)] {
        if out_frames == 0 {
            continue;
        }
        let mut playhead = Playhead::new(frames as u64, out_frames as u64);
        let step = playhead.step();
        for _ in 0..out_frames {
            let at = samples.len();
            samples.resize(at + channels, 0.0);
            let base = (offset as u64 + playhead.whole) as isize;
            kernel.interpolate_into(playhead.fraction(), step, &mut samples[at..], |k| {
                let index = base + k;
                let index = if index >= end as isize {
                    start + (index as usize - end) % lap
                } else if index >= 0 {
                    index as usize
                } else if start == 0 {
                    index.rem_euclid(end as isize) as usize
                } else {
                    return &[];
                };
                &clip.samples[index * channels..(index + 1) * channels]
            });
            playhead.advance();
        }
    }
    let clip = Clip {
        samples,
        sample_rate,
        channels: clip.channels,
    };
    (clip, (intro_out, intro_out + lap_out))
}

/// Converts a stream from one sample rate to another while the stream arrives, one run of frames at a time.
/// This is for the feeder thread of a stream (see `crate::stream`).
/// The feeder thread gives the mixer audio that is already at the rate of the device.
///
/// For the resampler, the source is one unbroken signal, however the source is cut into runs.
/// A looping stream is simply pushed again and again.
/// The seam of the loop is interpolated like any other point.
pub struct StreamResampler {
    channels: usize,
    playhead: Playhead,
    step: f64,
    /// The number of source frames on each side of the playhead that one output frame is made from.
    reach: u64,
    /// Interleaved source frames that a future output frame can still reach.
    window: Vec<f32>,
    /// The source position of the first frame of `window`.
    window_start: u64,
}

impl StreamResampler {
    /// Makes a resampler from `from` Hz to `to` Hz for frames of `channels` samples.
    /// Returns `None` when there is nothing to convert: the two rates are the same, or the format cannot be used (a rate of zero, or no channels).
    pub fn between(from: u32, to: u32, channels: usize) -> Option<Self> {
        if from == to || from == 0 || to == 0 || channels == 0 {
            return None;
        }
        let playhead = Playhead::new(from as u64, to as u64);
        let step = playhead.step();
        Some(Self {
            channels,
            playhead,
            step,
            reach: Kernel::shared().reach(step) as u64,
            window: Vec::new(),
            window_start: 0,
        })
    }

    /// Takes the next run of interleaved frames of the source, and returns the output frames that this run completes.
    /// The result can be empty when the run is short.
    /// The reason is that an output frame needs the source up to `reach` frames past it.
    pub fn push(&mut self, frames: &[f32]) -> Vec<f32> {
        self.window.extend_from_slice(frames);
        self.produce(self.reach)
    }

    /// Call this when the source has ended.
    /// Returns the output frames that were still waiting for more of the source, made with silence past the end of the source.
    pub fn finish(&mut self) -> Vec<f32> {
        self.produce(0)
    }

    /// Makes every output frame that has at least `margin` source frames past it.
    /// Then drops the source frames that no later output frame can reach.
    fn produce(&mut self, margin: u64) -> Vec<f32> {
        let kernel = Kernel::shared();
        let channels = self.channels;
        let window_frames = (self.window.len() / channels) as u64;
        let window_end = self.window_start + window_frames;

        let mut out = Vec::new();
        while self.playhead.whole + margin < window_end {
            let at = out.len();
            out.resize(at + channels, 0.0);
            let window = &self.window;
            let base = self.playhead.whole as i64 - self.window_start as i64;
            kernel.interpolate_into(self.playhead.fraction(), self.step, &mut out[at..], |k| {
                // A frame before the start of the stream, or past what has arrived, is silence.
                // `margin` allows a frame past what has arrived only at the end of the stream.
                let Ok(frame) = usize::try_from(base + k as i64) else {
                    return &[];
                };
                window
                    .get(frame * channels..(frame + 1) * channels)
                    .unwrap_or(&[])
            });
            self.playhead.advance();
        }

        let behind = self
            .playhead
            .whole
            .saturating_sub(self.reach)
            .saturating_sub(self.window_start)
            .min(window_frames);
        self.window.drain(..behind as usize * channels);
        self.window_start += behind;
        out
    }
}

/// The modified Bessel function of the first kind and of order zero, computed with its power series.
/// The Kaiser window needs nothing more than this.
fn bessel_i0(x: f64) -> f64 {
    let half = x / 2.0;
    let mut term = 1.0;
    let mut sum = 1.0;
    for k in 1..64 {
        term *= half / k as f64;
        let squared = term * term;
        sum += squared;
        if squared < sum * 1e-18 {
            break;
        }
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Resamples a mono sine of `frequency` Hz from `source_rate` to `device_rate`.
    /// Returns the resampled frames, each with the time (in seconds) that it stands for.
    /// The resampling starts well inside the signal, so that the kernel never reaches past the ends of the signal.
    fn resample_sine(frequency: f64, source_rate: f64, device_rate: f64) -> Vec<(f64, f32)> {
        let source: Vec<f32> = (0..4000)
            .map(|n| (2.0 * PI * frequency * n as f64 / source_rate).sin() as f32)
            .collect();
        let kernel = Kernel::new();
        let step = source_rate / device_rate;
        let mut playhead = 200.0f64;
        let mut out = Vec::new();
        while playhead < 3800.0 {
            let base = playhead.floor() as isize;
            let (left, _) = kernel.interpolate(playhead.fract(), step, |k| {
                let sample = source[(base + k) as usize];
                (sample, sample)
            });
            out.push((playhead / source_rate, left));
            playhead += step;
        }
        out
    }

    fn peak_error_against_ideal(frequency: f64, source_rate: f64, device_rate: f64) -> f64 {
        resample_sine(frequency, source_rate, device_rate)
            .iter()
            .map(|&(time, value)| (value as f64 - (2.0 * PI * frequency * time).sin()).abs())
            .fold(0.0, f64::max)
    }

    #[test]
    fn bessel_i0_matches_known_values() {
        assert!((bessel_i0(0.0) - 1.0).abs() < 1e-12);
        assert!((bessel_i0(1.0) - 1.266_065_877_752_008).abs() < 1e-12);
        assert!((bessel_i0(9.0) - 1_093.588_354_511_374).abs() < 1e-8);
    }

    #[test]
    fn at_a_whole_frame_the_result_is_that_frame_exactly() {
        // The sinc function is zero at every integer that is not zero.
        // So with no fraction, only the centre tap adds to the result.
        let kernel = Kernel::new();
        let source = [0.3f32, -0.7, 0.9, 0.1, -0.2];
        let (left, right) = kernel.interpolate(0.0, 44_100.0 / 48_000.0, |k| {
            let index = 2 + k;
            if (0..5).contains(&index) {
                (source[index as usize], -source[index as usize])
            } else {
                (0.0, 0.0)
            }
        });
        assert!((left - 0.9).abs() < 1e-6, "left = {left}");
        assert!((right + 0.9).abs() < 1e-6, "right = {right}");
    }

    #[test]
    fn a_constant_signal_stays_constant_at_every_phase() {
        let kernel = Kernel::new();
        for step in [0.25, 44_100.0 / 48_000.0, 1.5, 3.0] {
            for phase in 0..16 {
                let fraction = phase as f64 / 16.0;
                let (left, _) = kernel.interpolate(fraction, step, |_| (0.5, 0.5));
                assert!(
                    (left - 0.5).abs() < 1e-6,
                    "step {step}, fraction {fraction}: {left}"
                );
            }
        }
    }

    #[test]
    fn going_up_in_rate_reconstructs_a_sine_between_its_samples() {
        // From 44.1 kHz to 48 kHz, the case that matters for music.
        // The measured peak errors go from 8e-6 at 440 Hz to 4e-5 at 16 kHz.
        // The bound leaves a margin and still stays 80 dB below the tone.
        for frequency in [440.0, 5_000.0, 10_000.0, 16_000.0] {
            let error = peak_error_against_ideal(frequency, 44_100.0, 48_000.0);
            assert!(error < 1e-4, "{frequency} Hz: peak error {error}");
        }
    }

    #[test]
    fn nearest_frame_picking_is_what_this_replaces() {
        // The same 10 kHz tone, read by rounding the playhead down to a whole frame, as the mixer did before.
        // The error is about as large as the signal itself.
        let source_rate = 44_100.0;
        let step = source_rate / 48_000.0;
        let mut worst = 0.0f64;
        let mut playhead = 200.0f64;
        while playhead < 3800.0 {
            let held = (2.0 * PI * 10_000.0 * playhead.floor() / source_rate).sin();
            let ideal = (2.0 * PI * 10_000.0 * playhead / source_rate).sin();
            worst = worst.max((held - ideal).abs());
            playhead += step;
        }
        assert!(worst > 0.5, "nearest-frame peak error {worst}");
    }

    #[test]
    fn going_down_in_rate_keeps_what_the_output_can_represent() {
        let error = peak_error_against_ideal(5_000.0, 96_000.0, 48_000.0);
        assert!(error < 1e-3, "peak error {error}");
    }

    #[test]
    fn any_number_of_channels_is_interpolated_just_like_a_stereo_pair() {
        let kernel = Kernel::new();
        let source: Vec<[f32; 2]> = (0..80)
            .map(|n| {
                [
                    ((n * 37 % 101) as f32 - 50.0) / 64.0,
                    ((n * 53 % 97) as f32 - 48.0) / 64.0,
                ]
            })
            .collect();
        for step in [0.5, 44_100.0 / 48_000.0, 2.0] {
            for fraction in [0.0, 0.3, 0.875] {
                let pair = kernel.interpolate(fraction, step, |k| {
                    let frame = source[(40 + k) as usize];
                    (frame[0], frame[1])
                });
                let mut frame = [0.0f32; 2];
                kernel.interpolate_into(fraction, step, &mut frame, |k| {
                    source[(40 + k) as usize].as_slice()
                });
                assert_eq!(
                    (frame[0], frame[1]),
                    pair,
                    "step {step}, fraction {fraction}"
                );
            }
        }
    }

    /// Returns `frames` frames of a mono 10 kHz tone at `rate`.
    fn tone(frames: usize, rate: f64) -> Vec<f32> {
        (0..frames)
            .map(|n| (2.0 * PI * 10_000.0 * n as f64 / rate).sin() as f32)
            .collect()
    }

    fn assert_on_the_tone(out: &[f32], rate: f64, frames: std::ops::Range<usize>) {
        for n in frames {
            let ideal = (2.0 * PI * 10_000.0 * n as f64 / rate).sin();
            let error = (out[n] as f64 - ideal).abs();
            assert!(error < 1e-4, "frame {n}: off by {error}");
        }
    }

    /// Runs `source` through a resampler in pieces of `piece` samples.
    fn resample_in_pieces(
        source: &[f32],
        from: u32,
        to: u32,
        channels: usize,
        piece: usize,
    ) -> Vec<f32> {
        let mut resampler = StreamResampler::between(from, to, channels).unwrap();
        let mut out = Vec::new();
        for run in source.chunks(piece) {
            out.extend(resampler.push(run));
        }
        out.extend(resampler.finish());
        out
    }

    #[test]
    fn a_stream_is_resampled_to_the_tone_between_its_samples() {
        // A tenth of a second of the tone arrives 200 frames at a time.
        // A tenth of a second comes out, and it is on the same tone.
        let out = resample_in_pieces(&tone(4410, 44_100.0), 44_100, 48_000, 1, 200);
        assert_eq!(out.len(), 4800);
        // The check stays away from the two ends, where the kernel reaches into the silence around the stream.
        assert_on_the_tone(&out, 48_000.0, 100..4700);
    }

    #[test]
    fn how_a_stream_is_cut_into_runs_changes_nothing() {
        let source = tone(2000, 44_100.0);
        let whole = resample_in_pieces(&source, 44_100, 48_000, 1, source.len());
        for piece in [1, 7, 333] {
            let pieced = resample_in_pieces(&source, 44_100, 48_000, 1, piece);
            assert!(pieced == whole, "runs of {piece} frames");
        }
    }

    #[test]
    fn a_stream_is_as_long_resampled_as_the_mixer_would_play_it() {
        // There is one output frame for every instant inside the source.
        // 100 frames at 3 Hz are 33.3 s, and at 2 Hz this is frames 0 to 66.
        assert_eq!(resample_in_pieces(&[0.5; 100], 3, 2, 1, 10).len(), 67);
        assert_eq!(resample_in_pieces(&[0.5; 100], 2, 3, 1, 10).len(), 150);
    }

    #[test]
    fn a_resampled_stream_keeps_its_channels_apart() {
        let source: Vec<f32> = (0..600).flat_map(|_| [0.5, -0.25, 0.125]).collect();
        // The source arrives in runs of 100 samples: a run does not need to end on a whole frame.
        let out = resample_in_pieces(&source, 44_100, 48_000, 3, 100);
        assert_eq!(out.len() % 3, 0);
        let frames: Vec<&[f32]> = out.chunks(3).collect();
        for frame in &frames[50..frames.len() - 50] {
            assert!((frame[0] - 0.5).abs() < 1e-6, "{frame:?}");
            assert!((frame[1] + 0.25).abs() < 1e-6, "{frame:?}");
            assert!((frame[2] - 0.125).abs() < 1e-6, "{frame:?}");
        }
    }

    #[test]
    fn there_is_no_resampler_where_there_is_nothing_to_convert() {
        assert!(StreamResampler::between(48_000, 48_000, 2).is_none());
        assert!(StreamResampler::between(0, 48_000, 2).is_none());
        assert!(StreamResampler::between(44_100, 0, 2).is_none());
        assert!(StreamResampler::between(44_100, 48_000, 0).is_none());
        assert!(StreamResampler::between(44_100, 48_000, 2).is_some());
    }

    fn mono_clip(samples: Vec<f32>, sample_rate: u32) -> Clip {
        Clip {
            samples,
            sample_rate,
            channels: 1,
        }
    }

    /// A mono clip that holds `periods` whole periods of a sine.
    fn sine_loop(periods: usize, frames: usize, sample_rate: u32) -> Clip {
        let samples = (0..frames)
            .map(|n| (2.0 * PI * periods as f64 * n as f64 / frames as f64).sin() as f32)
            .collect();
        mono_clip(samples, sample_rate)
    }

    fn assert_holds_whole_periods(clip: &Clip, periods: usize, tolerance: f64) {
        let frames = clip.frame_count();
        for (n, &value) in clip.samples.iter().enumerate() {
            let ideal = (2.0 * PI * periods as f64 * n as f64 / frames as f64).sin();
            let error = (value as f64 - ideal).abs();
            assert!(error < tolerance, "frame {n} of {frames}: off by {error}");
        }
    }

    #[test]
    fn a_one_shot_clip_is_resampled_to_the_same_length_in_time() {
        let clip = resample_clip(&mono_clip(tone(441, 44_100.0), 44_100), 48_000, false);
        assert_eq!(clip.sample_rate, 48_000);
        assert_eq!(clip.channels, 1);
        assert_eq!(clip.frame_count(), 480);
        assert_on_the_tone(&clip.samples, 48_000.0, 100..380);

        // One more source frame makes the clip 481.09 output frames long, so a 482nd frame starts inside the clip.
        let clip = resample_clip(&mono_clip(vec![0.5; 442], 44_100), 48_000, false);
        assert_eq!(clip.frame_count(), 482);
    }

    #[test]
    fn a_looping_clip_is_resampled_across_its_seam() {
        // 100 periods over 441 frames at 44.1 kHz: this is a 10 kHz tone, and exactly 480 frames at 48 kHz.
        // Every frame must be on the tone, including the first frame and the last frame.
        // The first frame and the last frame are interpolated from the other end of the loop.
        let clip = resample_clip(&sine_loop(100, 441, 44_100), 48_000, true);
        assert_eq!(clip.frame_count(), 480);
        assert_holds_whole_periods(&clip, 100, 1e-4);
    }

    #[test]
    fn a_looping_clip_comes_out_a_whole_number_of_frames_and_still_loops() {
        // 1000 frames at 44.1 kHz are 1088.4 frames at 48 kHz.
        // The loop is stretched onto 1088 frames, and not cut there.
        // The loop still holds exactly its ten periods, so its end still meets its start.
        let clip = resample_clip(&sine_loop(10, 1000, 44_100), 48_000, true);
        assert_eq!(clip.frame_count(), 1088);
        assert_holds_whole_periods(&clip, 10, 1e-4);

        // The same when the rate goes down.
        let clip = resample_clip(&sine_loop(10, 960, 96_000), 48_000, true);
        assert_eq!(clip.frame_count(), 480);
        assert_holds_whole_periods(&clip, 10, 1e-3);
    }

    #[test]
    fn a_resampled_clip_keeps_its_channels_apart() {
        let samples: Vec<f32> = (0..441).flat_map(|_| [0.5, -0.25, 0.125]).collect();
        let source = Clip {
            samples,
            sample_rate: 44_100,
            channels: 3,
        };
        let clip = resample_clip(&source, 48_000, true);
        assert_eq!(clip.channels, 3);
        assert_eq!(clip.frame_count(), 480);
        for frame in clip.samples.chunks(3) {
            assert!((frame[0] - 0.5).abs() < 1e-6, "{frame:?}");
            assert!((frame[1] + 0.25).abs() < 1e-6, "{frame:?}");
            assert!((frame[2] - 0.125).abs() < 1e-6, "{frame:?}");
        }
    }

    #[test]
    fn a_clip_with_nothing_to_convert_comes_back_as_it_is() {
        for (clip, rate) in [
            (mono_clip(vec![0.1, 0.2, 0.3], 48_000), 48_000),
            (mono_clip(vec![0.1, 0.2, 0.3], 0), 48_000),
            (mono_clip(vec![0.1, 0.2, 0.3], 44_100), 0),
            (mono_clip(Vec::new(), 44_100), 48_000),
        ] {
            let out = resample_clip(&clip, rate, false);
            assert_eq!(out.samples, clip.samples);
            assert_eq!(out.sample_rate, clip.sample_rate);
        }
    }

    #[test]
    fn going_down_in_rate_removes_what_would_alias() {
        // 36 kHz is above the 24 kHz that the 48 kHz output can carry.
        // If 36 kHz stayed in the signal, it would fold back to 12 kHz, which a person can hear.
        let peak = resample_sine(36_000.0, 96_000.0, 48_000.0)
            .iter()
            .map(|&(_, value)| value.abs())
            .fold(0.0f32, f32::max);
        assert!(peak < 1e-3, "aliased peak {peak}");
    }

    #[test]
    fn a_loop_with_an_introduction_is_converted_as_it_is_played() {
        // Samples with no order at all, so that every neighbour counts.
        let samples: Vec<f32> = (0..500u32)
            .map(|n| (n.wrapping_mul(2_654_435_761) >> 16) as f32 / 65_536.0 - 0.5)
            .collect();
        let clip = |samples: Vec<f32>| Clip {
            samples,
            sample_rate: 24_000,
            channels: 1,
        };
        for (start, end) in [(100, 400), (1, 500), (490, 497)] {
            // The sound as it is played, written out over many laps.
            let laps = samples[start..end].iter().cycle().take(20 * (end - start));
            let played: Vec<f32> = samples[..start].iter().chain(laps).copied().collect();
            let expected = resample_clip(&clip(played), 48_000, false);
            let (converted, region) = resample_region(&clip(samples.clone()), 48_000, start, end);
            assert_eq!(region, (2 * start, 2 * end));
            assert_eq!(converted.frame_count(), 2 * end);
            for (n, (sample, expected)) in
                converted.samples.iter().zip(&expected.samples).enumerate()
            {
                assert!(
                    (sample - expected).abs() < 1e-6,
                    "{start}..{end}, frame {n}"
                );
            }
        }
        // A rate that does not divide well still gives whole numbers of frames.
        let (converted, region) = resample_region(&clip(samples), 44_100, 100, 400);
        assert_eq!(region, (184, 184 + 551));
        assert_eq!(converted.frame_count(), region.1);
    }
}
