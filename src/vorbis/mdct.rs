// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
// If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! The inverse MDCT and the window of Vorbis.
//!
//! [`InverseMdct`] takes `N/2` frequency-domain coefficients and produces `N` time-domain samples.
//! These samples are not real output yet: they still need the window and the *overlap-add* with the end of the previous block.
//! See the decode loop of `mod.rs`, which owns that overlap state.
//! This module does not know about a "previous block", and this is deliberate: the module only knows how to transform one block alone.
//!
//! One formula defines the transform: `y[n] = sum_k X[k] * cos((2*pi/N) * (n + 0.5 + N/4) * (k + 0.5))`, **unscaled**.
//! For a long time this module simply computed this formula: `N` sums of `N/2` cosines per block.
//! That was a deliberate choice to limit the work, because decoding happens once, at load time.
//! This choice stopped being acceptable when the decoder became correct enough to use.
//! At 44.1 kHz the decoder ran at less than half of real time, so one music track took minutes to load.
//! [`InverseMdct`] computes the same numbers in `O(N log N)` with a complex FFT of `N/4` points.
//! The sum that defines the transform still exists as [`inverse_mdct_direct`], which is used only in tests.
//! The tests check the fast path against this reference at every block size that Vorbis allows.

use std::f64::consts::PI;

/// A complex number as a plain `(re, im)` pair.
/// This module needs only one operation of complex arithmetic: a multiplication.
type Complex = (f64, f64);

fn mul(a: Complex, b: Complex) -> Complex {
    (a.0 * b.0 - a.1 * b.1, a.0 * b.1 + a.1 * b.0)
}

/// `exp(-i * angle)`: every rotation in this module turns clockwise.
fn rotation(angle: f64) -> Complex {
    (angle.cos(), -angle.sin())
}

/// The inverse MDCT for one block size.
/// Everything that depends only on the size is computed once, at creation.
/// The reason is that a stream has only two block sizes, and thousands of blocks of each size.
///
/// The `N` outputs come from an FFT of `N/4` points, in two steps (`M = N/2` is the number of coefficients):
///
/// 1. **IMDCT to DCT-IV.**
///    Write `u[m] = sum_k X[k] * cos(pi/M * (m + 1/2) * (k + 1/2))`.
///    This sum is the DCT-IV of `X`, and it has `M` values.
///    The IMDCT is the same sum computed at `m = n + M/2`, which is after the end of `u`.
///    There, the symmetries of the cosine fold the sum back onto `u`: `u[2M - 1 - m] = -u[m]` and `u[m + 2M] = -u[m]`.
///    So the `N` outputs are only the `M` values of `u`, in a different order and with some signs changed (see the three ranges in [`InverseMdct::transform`]).
///    This is the time-domain aliasing that the window and the overlap-add then cancel.
/// 2. **DCT-IV to FFT.**
///    Group the coefficients in pairs to make `M/2` complex numbers `c[j] = X[2j] + i*X[M-1-2j]`.
///    Then, with `alpha = pi * (4k+1) * (4j+1) / (4M)`, the sum `W[k] = sum_j c[j] * exp(-i*alpha)` has `u[2k]` as its real part and `-u[M-1-2k]` as its imaginary part.
///    `alpha` splits into three terms.
///    The first term is `2*pi*j*k / (M/2)`, which is the kernel of an FFT of `M/2` points.
///    The second term depends only on `j`, and the third term depends only on `k`.
///    The second term becomes a rotation of each input before the FFT ([`Self::pre_twiddle`]).
///    The third term becomes a rotation of each output after the FFT ([`Self::post_twiddle`]).
///
/// All the computation uses `f64`, and the result is rounded to `f32` once at the end.
/// Speed is not a concern here.
/// This choice keeps the results of this path as close as possible to the results of the sum that defines the transform.
pub struct InverseMdct {
    /// `N`, the number of time-domain samples that the transform produces.
    n: usize,
    /// `exp(-i*pi*j / M)` for each of the `N/4` inputs of the FFT.
    pre_twiddle: Vec<Complex>,
    /// `exp(-i*pi*(4k+1) / (4M))` for each of the `N/4` outputs of the FFT.
    post_twiddle: Vec<Complex>,
    /// The roots of unity of the FFT, for one stage after another.
    /// The stage that pairs elements `span` apart uses `exp(-2*pi*i*k / (2*span))` for `k` below `span`.
    /// The roots of a stage are next to each other, so the processor reads them in order and works on several at a time.
    roots: Vec<Complex>,
    /// For each FFT index, the index with its bits in reverse order.
    /// An in-place radix-2 FFT needs its input in this order.
    bit_reversed: Vec<usize>,
}

impl InverseMdct {
    /// `n` is a block size.
    /// A block size is a power of two and is at least 4 (the block sizes of Vorbis are 64 to 8192).
    pub fn new(n: usize) -> Self {
        assert!(
            n.is_power_of_two() && n >= 4,
            "an MDCT block size is a power of two, at least 4 (got {n})"
        );
        let m = (n / 2) as f64;
        let quarter = n / 4;
        let bits = quarter.trailing_zeros();

        Self {
            n,
            pre_twiddle: (0..quarter).map(|j| rotation(PI * j as f64 / m)).collect(),
            post_twiddle: (0..quarter)
                .map(|k| rotation(PI * (4 * k + 1) as f64 / (4.0 * m)))
                .collect(),
            roots: (0..bits)
                .flat_map(|stage| {
                    let stride = quarter >> (stage + 1);
                    let root = move |k| rotation(2.0 * PI * (k * stride) as f64 / quarter as f64);
                    (0..1 << stage).map(root)
                })
                .collect(),
            bit_reversed: (0..quarter)
                .map(|i| {
                    if bits == 0 {
                        0
                    } else {
                        i.reverse_bits() >> (usize::BITS - bits)
                    }
                })
                .collect(),
        }
    }

    /// The block size that this transform was built for.
    pub fn block_size(&self) -> usize {
        self.n
    }

    /// Transforms `N/2` coefficients into `N` time-domain samples.
    pub fn transform(&self, coeffs: &[f32]) -> Vec<f32> {
        let m = self.n / 2;
        let quarter = self.n / 4;
        assert_eq!(coeffs.len(), m, "an N-sample block has N/2 coefficients");

        // Group the coefficients in pairs, apply the rotation that comes before the FFT, and put each value directly at its bit-reversed position.
        let mut work = vec![(0.0, 0.0); quarter];
        for j in 0..quarter {
            let paired = (coeffs[2 * j] as f64, coeffs[m - 1 - 2 * j] as f64);
            work[self.bit_reversed[j]] = mul(paired, self.pre_twiddle[j]);
        }

        self.fft_in_place(&mut work);

        // Apply the rotation that comes after the FFT, and unpack the result into the DCT-IV `u`.
        let mut u = vec![0.0f64; m];
        for k in 0..quarter {
            let w = mul(work[k], self.post_twiddle[k]);
            u[2 * k] = w.0;
            u[m - 1 - 2 * k] = -w.1;
        }

        // Unfold `u` into the `N` aliased outputs.
        // `y[n]` is the DCT-IV sum at `n + M/2`, folded back into `0..M`.
        let mut out = vec![0.0f32; self.n];
        let (start, rest) = out.split_at_mut(m / 2);
        let (middle, end) = rest.split_at_mut(m);
        for (slot, &value) in start.iter_mut().zip(&u[m / 2..]) {
            *slot = value as f32;
        }
        for (slot, &value) in middle.iter_mut().zip(u.iter().rev()) {
            *slot = -value as f32;
        }
        for (slot, &value) in end.iter_mut().zip(&u) {
            *slot = -value as f32;
        }
        out
    }

    /// The standard iterative radix-2 FFT, on input that is already in bit-reversed order.
    /// The FFT is the forward one: `exp(-2*pi*i*j*k / len)`.
    fn fft_in_place(&self, data: &mut [Complex]) {
        let mut span = 1;
        let mut roots = self.roots.as_slice();
        while span < data.len() {
            // The butterflies pair elements that are `span` apart.
            let (of_stage, later) = roots.split_at(span);
            roots = later;
            for block in data.chunks_exact_mut(2 * span) {
                let (low, high) = block.split_at_mut(span);
                for ((a, b), &root) in low.iter_mut().zip(high).zip(of_stage) {
                    let t = mul(*b, root);
                    *b = (a.0 - t.0, a.1 - t.1);
                    *a = (a.0 + t.0, a.1 + t.1);
                }
            }
            span *= 2;
        }
    }
}

/// The inverse MDCT computed directly from its definition: the sum over `k` of `X[k] * cos((2*pi/N) * (n + 0.5 + N/4) * (k + 0.5))`.
/// The cost is `O(N^2)`.
/// This function is the test reference for [`InverseMdct`].
/// This function is also the form that answered the one open question about the transform: the transform has **no** scale factor.
/// An earlier version multiplied the sum by `4/N`.
/// The reason was a belief that this pair needed the explicit normalization that a textbook MDCT/IMDCT pair usually has.
/// `mdct_backward` of Vorbis applies no normalization.
/// This was confirmed by a direct call of `mdct_backward` on a locally built `libvorbis 1.3.4`, with a unit impulse, at both `N=256` and `N=2048`.
/// `coeffs.len()` is `N/2`, and the returned vector has `N` values.
#[cfg(test)]
fn inverse_mdct_direct(coeffs: &[f32]) -> Vec<f32> {
    let n = coeffs.len() * 2;
    (0..n).map(|i| direct_sample(coeffs, i) as f32).collect()
}

/// One output sample of [`inverse_mdct_direct`], kept in `f64`.
#[cfg(test)]
fn direct_sample(coeffs: &[f32], i: usize) -> f64 {
    let n_f = (coeffs.len() * 2) as f64;
    coeffs
        .iter()
        .enumerate()
        .map(|(k, &x)| {
            let angle = (2.0 * PI / n_f) * (i as f64 + 0.5 + n_f / 4.0) * (k as f64 + 0.5);
            x as f64 * angle.cos()
        })
        .sum()
}

/// The window of Vorbis for one block of `n` samples, exactly as the spec describes it ("window shape decode").
/// Each side of the window tapers with the power-complementary curve `sin(pi/2 * sin^2(pi/2 * (i + 0.5) / taper))`.
/// The left side tapers over `left_taper` samples, and the right side tapers over `right_taper` samples.
/// The taper length is `n/2` for an ordinary side.
/// When one side of a long block is next to a short block, the taper length of that side is the half size of the *short* block.
/// The two window-shape bits of the packet signal this case.
///
/// The important point is **where** a shortened taper is placed.
/// An earlier version of this function placed it wrongly.
/// A shortened taper is centred on the quarter point of the block (`n/4` on the left, `3n/4` on the right).
/// On the edge side of the taper the window is exactly `0.0`, and on the centre side of the taper the window is exactly `1.0`.
/// A shortened taper is *not* pushed against the edge of the block.
/// The output of the inverse MDCT is time-aliased by a mirror around exactly those two quarter points.
/// The aliasing only cancels against the aliasing of the neighbouring block (TDAC) when both windows are power-complementary around the same mirror point.
/// A taper at the edge leaves the aliasing of the long block not cancelled over a whole quarter block, at every switch between a long block and a short block.
/// So the output is wrong exactly around transients, and transients are where encoders switch block size.
pub fn asymmetric_window(n: usize, left_taper: usize, right_taper: usize) -> Vec<f32> {
    let taper = |position: usize, length: usize| -> f32 {
        let phase = PI / 2.0 * (position as f64 + 0.5) / length as f64;
        (PI / 2.0 * phase.sin().powi(2)).sin() as f32
    };

    let left_start = n / 4 - left_taper / 2;
    let left_end = left_start + left_taper;
    let right_start = 3 * n / 4 - right_taper / 2;
    let right_end = right_start + right_taper;

    let mut w = vec![0.0f32; n];
    for (i, slot) in w.iter_mut().enumerate() {
        *slot = if i < left_start || i >= right_end {
            0.0
        } else if i < left_end {
            taper(i - left_start, left_taper)
        } else if i < right_start {
            1.0
        } else {
            // The falling side is the mirror of the rising side.
            taper(right_end - 1 - i, right_taper)
        };
    }
    w
}

/// Every window that the blocks of a stream can have.
/// A stream has two block sizes, so there are only five windows.
/// They are computed once, because their two sines for each sample cost more than the whole transform of the block.
pub struct Windows {
    short: Vec<f32>,
    /// The windows of a long block.
    /// The index says whether the block before is long, and whether the block after is long.
    long: [[Vec<f32>; 2]; 2],
}

impl Windows {
    /// `short` and `long` are the two block sizes of the stream.
    pub fn new(short: usize, long: usize) -> Self {
        let taper = |neighbour_is_long: bool| {
            if neighbour_is_long {
                long / 2
            } else {
                short / 2
            }
        };
        let window = |before, after| asymmetric_window(long, taper(before), taper(after));
        Self {
            short: asymmetric_window(short, short / 2, short / 2),
            long: [false, true].map(|before| [false, true].map(|after| window(before, after))),
        }
    }

    pub fn short(&self) -> &[f32] {
        &self.short
    }

    pub fn long(&self, previous_long: bool, next_long: bool) -> &[f32] {
        &self.long[usize::from(previous_long)][usize::from(next_long)]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A set of values that is the same at every run: some large values, some very small values, and both signs.
    /// This gives a spectrum with no symmetry, so that a bug cannot stay hidden because of a symmetry.
    fn test_spectrum(len: usize) -> Vec<f32> {
        let mut state = 0x2545_f491u32;
        (0..len)
            .map(|k| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                let unit = state as f32 / u32::MAX as f32 - 0.5;
                unit * if k % 7 == 0 { 40.0 } else { 0.3 }
            })
            .collect()
    }

    #[test]
    fn output_is_twice_the_input_length() {
        let coeffs = vec![1.0, 0.5, -0.5, 0.25];
        assert_eq!(InverseMdct::new(8).transform(&coeffs).len(), 8);
        assert_eq!(InverseMdct::new(8).block_size(), 8);
    }

    #[test]
    fn all_zero_coefficients_give_all_zero_output() {
        let out = InverseMdct::new(32).transform(&[0.0; 16]);
        assert!(out.iter().all(|&v| v == 0.0));
    }

    /// Checks the fast transform against the defining sum, for every output sample, at each size up to the common long block size.
    #[test]
    fn fast_transform_matches_the_defining_sum() {
        for n in [4usize, 8, 16, 64, 128, 256, 512, 1024, 2048] {
            let coeffs = test_spectrum(n / 2);
            let fast = InverseMdct::new(n).transform(&coeffs);
            let direct = inverse_mdct_direct(&coeffs);
            let scale = direct.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            for (i, (a, b)) in fast.iter().zip(&direct).enumerate() {
                assert!(
                    (a - b).abs() <= scale * 1e-6,
                    "N={n}, sample {i}: fast {a} vs direct {b}"
                );
            }
        }
    }

    /// The same check at the two largest sizes that Vorbis allows, on some output positions spread over the block.
    /// The check does not use all the positions, because the full defining sum is tens of millions of cosines at these sizes.
    #[test]
    fn fast_transform_matches_the_defining_sum_at_the_largest_block_sizes() {
        for n in [4096usize, 8192] {
            let coeffs = test_spectrum(n / 2);
            let fast = InverseMdct::new(n).transform(&coeffs);
            let positions = (0..n)
                .step_by(n / 32 + 1)
                .chain([n / 4 - 1, n / 4, 3 * n / 4, n - 1]);
            for i in positions {
                let direct = direct_sample(&coeffs, i);
                assert!(
                    (fast[i] as f64 - direct).abs() <= 1e-4,
                    "N={n}, sample {i}: fast {} vs direct {direct}",
                    fast[i]
                );
            }
        }
    }

    /// One coefficient goes in, and one cosine comes out, at unit amplitude.
    /// The transform has no scale factor of its own.
    /// The documentation of [`inverse_mdct_direct`] explains how this was checked against libvorbis.
    #[test]
    fn a_unit_impulse_transforms_to_a_unit_amplitude_cosine() {
        let n = 256usize;
        let mut coeffs = vec![0.0f32; n / 2];
        coeffs[3] = 1.0;
        let out = InverseMdct::new(n).transform(&coeffs);
        for (i, &v) in out.iter().enumerate() {
            let expected = ((2.0 * PI / n as f64) * (i as f64 + 0.5 + n as f64 / 4.0) * 3.5).cos();
            assert!(
                (v as f64 - expected).abs() < 1e-6,
                "sample {i}: {v} vs {expected}"
            );
        }
    }

    #[test]
    fn symmetric_window_starts_and_ends_near_zero_and_peaks_at_one_in_the_middle() {
        let w = asymmetric_window(8, 4, 4);
        assert_eq!(w.len(), 8);
        assert!(w[0] < 0.1, "window[0] = {} should be near 0", w[0]);
        assert!(w[7] < 0.1, "window[last] = {} should be near 0", w[7]);
        let mid = w[3].max(w[4]);
        assert!(mid > 0.9, "window midpoint = {mid} should be near 1");
    }

    #[test]
    fn symmetric_window_is_symmetric() {
        let w = asymmetric_window(16, 8, 8);
        for i in 0..8 {
            assert!(
                (w[i] - w[15 - i]).abs() < 1e-6,
                "window[{i}] = {} should mirror window[{}] = {}",
                w[i],
                15 - i,
                w[15 - i]
            );
        }
    }

    /// This is the shape that the spec requires for a long block (`n = 32`) that has short blocks on both sides (`blocksize_0 = 8`, so a taper of 4 samples).
    /// The window is zero up to `n/4 - 2`.
    /// The taper crosses the quarter point.
    /// The window is flat at `1.0` through the middle.
    /// The taper crosses the three-quarter point.
    /// The window is zero after `3n/4 + 2`.
    #[test]
    fn a_shortened_taper_is_centred_on_the_quarter_point_with_zeros_outside() {
        let w = asymmetric_window(32, 4, 4);
        for (i, &v) in w.iter().enumerate() {
            match i {
                0..=5 | 26..=31 => assert_eq!(v, 0.0, "w[{i}] should be 0"),
                6..=9 | 22..=25 => assert!(v > 0.0 && v < 1.0, "w[{i}] = {v} should taper"),
                _ => assert_eq!(v, 1.0, "w[{i}] should be 1"),
            }
        }
    }

    #[test]
    fn the_kept_windows_are_the_windows_of_each_kind_of_block() {
        let windows = Windows::new(8, 32);
        assert_eq!(windows.short(), asymmetric_window(8, 4, 4));
        assert_eq!(windows.long(false, false), asymmetric_window(32, 4, 4));
        assert_eq!(windows.long(true, false), asymmetric_window(32, 16, 4));
        assert_eq!(windows.long(false, true), asymmetric_window(32, 4, 16));
        assert_eq!(windows.long(true, true), asymmetric_window(32, 16, 16));
    }

    /// This is the property that TDAC really depends on.
    /// When the window is mirrored around a quarter point, the squares of the window values add up to 1.
    /// This is true for the full-length taper and also for a shortened taper.
    #[test]
    fn window_is_power_complementary_around_its_quarter_points() {
        for (n, taper) in [(32usize, 16usize), (32, 4), (2048, 128)] {
            let w = asymmetric_window(n, taper, taper);
            for quarter in [n / 4, 3 * n / 4] {
                for d in 0..n / 4 {
                    let (a, b) = (w[quarter + d] as f64, w[quarter - 1 - d] as f64);
                    assert!(
                        (a * a + b * b - 1.0).abs() < 1e-6,
                        "n={n} taper={taper}: w[{}]^2 + w[{}]^2 = {}",
                        quarter + d,
                        quarter - 1 - d,
                        a * a + b * b
                    );
                }
            }
        }
    }

    /// This test checks the transform itself from end to end.
    /// The test applies a forward MDCT to windowed blocks.
    /// The forward MDCT is the direct sum from the textbooks, and it is written here only for this test.
    /// Then the test applies the inverse transform, applies the window again, and does the overlap-add at the block spacing of the spec.
    /// The result must be the same as the input.
    /// The test goes across a long -> short -> long switch, because a taper in the wrong place would leave aliasing there.
    #[test]
    fn overlap_add_reconstructs_a_signal_across_a_block_size_switch() {
        let (long, short) = (64usize, 16usize);
        // Each item is (block size, left taper, right taper), in stream order.
        let blocks = [
            (long, long / 2, long / 2),
            (long, long / 2, short / 2),
            (short, short / 2, short / 2),
            (short, short / 2, short / 2),
            (long, short / 2, long / 2),
            (long, long / 2, long / 2),
        ];

        // The starts of the blocks: the quarter point of each block is on the three-quarter point of the previous block.
        let mut starts = vec![0i64];
        for pair in blocks.windows(2) {
            let (prev_n, n) = (pair[0].0 as i64, pair[1].0 as i64);
            starts.push(starts.last().unwrap() + 3 * prev_n / 4 - n / 4);
        }
        let total = (*starts.last().unwrap() as usize) + long;
        let signal: Vec<f64> = (0..total)
            .map(|i| (i as f64 * 0.37).sin() + 0.5 * (i as f64 * 1.3 + 0.4).cos())
            .collect();

        let mut rebuilt = vec![0.0f64; total];
        for (&(n, left, right), &start) in blocks.iter().zip(&starts) {
            let w = asymmetric_window(n, left, right);
            let n_f = n as f64;
            let coeffs: Vec<f32> = (0..n / 2)
                .map(|k| {
                    let sum: f64 = (0..n)
                        .map(|i| {
                            let angle = (2.0 * std::f64::consts::PI / n_f)
                                * (i as f64 + 0.5 + n_f / 4.0)
                                * (k as f64 + 0.5);
                            signal[start as usize + i] * w[i] as f64 * angle.cos()
                        })
                        .sum();
                    // This forward scale makes the unscaled inverse a true inverse after the windowed overlap-add.
                    // The reason is that the squared norm of the cosine basis is N/4.
                    (sum * 4.0 / n_f) as f32
                })
                .collect();
            let time = InverseMdct::new(n).transform(&coeffs);
            for i in 0..n {
                rebuilt[start as usize + i] += time[i] as f64 * w[i] as f64;
            }
        }

        // Only the span that two overlapping blocks cover is fully reconstructed.
        // This span goes from the centre of the first block to the centre of the last block.
        let from = long / 2;
        let to = *starts.last().unwrap() as usize + long / 2;
        for i in from..to {
            assert!(
                (rebuilt[i] - signal[i]).abs() < 1e-4,
                "sample {i}: rebuilt {} vs original {}",
                rebuilt[i],
                signal[i]
            );
        }
    }
}
