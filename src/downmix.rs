// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
// If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Folds a sound with more than two channels down to the stereo pair that the mixer works in.
//!
//! The mixer pans and attenuates a *stereo* signal, so a surround clip must become a stereo signal first.
//! In the past, the mixer took the first two channels of the clip.
//! This is wrong for two reasons.
//! First, everything in the other channels is lost (in a mix made in the style of a film, the centre channel is the dialogue).
//! Second, when there are more than two channels, the first two channels are not even left and right.
//!
//! # Channel order
//!
//! The only decoder in this crate that gives more than two channels is Vorbis (`wav.rs` accepts mono and stereo only).
//! So the order that is assumed here is the order that the Vorbis I specification fixes for each channel count.
//! This order is *not* the order of WAV.
//!
//! | channels | order |
//! |---|---|
//! | 3 | left, centre, right |
//! | 4 | front left, front right, rear left, rear right |
//! | 5 | front left, centre, front right, rear left, rear right |
//! | 6 | the same five, then LFE |
//! | 7 | front left, centre, front right, side left, side right, rear centre, LFE |
//! | 8 | front left, centre, front right, side left, side right, rear left, rear right, LFE |
//!
//! With more than eight channels, the specification leaves the meaning of each channel to the application.
//! There is then no information to use, and the first two channels are played as left and right.
//!
//! # The fold
//!
//! The fold is the usual one (ITU-R BS.775, and what `ffmpeg -ac 2` does).
//! Each front channel goes to its own side at full level.
//! The centre and each surround go to their side 3 dB down (`1/sqrt(2)`), and the side of the centre is both sides.
//! This level is used so that a sound shared between two speakers keeps its power.
//! A rear centre goes to both sides another 3 dB down.
//! The LFE channel is dropped, because on a stereo system it carries only what the bass of the main channels already implies.
//!
//! Each side is then scaled so that the gains of the side sum to 1.
//! So the result cannot exceed full scale, whatever the channels hold.
//! `ffmpeg` leaves its float output unscaled.
//! The cost of scaling is that a surround clip plays quieter than a stereo clip at the same voice gain (7.7 dB for 5.1).
//! The cost of not scaling is clipping on loud passages.
//!
//! The fold was checked against `ffmpeg -ac 2` on a real 5.1 stream in the tests of the mixer, and by measurement by hand on 3 to 8 channels.

use std::f32::consts::FRAC_1_SQRT_2 as HALF_POWER;

/// The share of one source channel in the left output and in the right output.
pub type Gains = (f32, f32);

const fn scale(table: &mut [Gains], side_total: f32) {
    let mut i = 0;
    while i < table.len() {
        table[i].0 /= side_total;
        table[i].1 /= side_total;
        i += 1;
    }
}

const fn scaled<const N: usize>(mut table: [Gains; N], side_total: f32) -> [Gains; N] {
    scale(&mut table, side_total);
    table
}

const FRONT_LEFT: Gains = (1.0, 0.0);
const FRONT_RIGHT: Gains = (0.0, 1.0);
const CENTRE: Gains = (HALF_POWER, HALF_POWER);
const SURROUND_LEFT: Gains = (HALF_POWER, 0.0);
const SURROUND_RIGHT: Gains = (0.0, HALF_POWER);
const REAR_CENTRE: Gains = (0.5, 0.5);
const LFE: Gains = (0.0, 0.0);

/// A mono sound goes to both sides at full level.
/// This is not a fold, and the gains are not scaled.
/// The panning of the mixer then places the sound.
const MONO: [Gains; 1] = [(1.0, 1.0)];
const STEREO: [Gains; 2] = [FRONT_LEFT, FRONT_RIGHT];
const THREE: [Gains; 3] = scaled([FRONT_LEFT, CENTRE, FRONT_RIGHT], 1.0 + HALF_POWER);
const FOUR: [Gains; 4] = scaled(
    [FRONT_LEFT, FRONT_RIGHT, SURROUND_LEFT, SURROUND_RIGHT],
    1.0 + HALF_POWER,
);
const FIVE: [Gains; 5] = scaled(
    [
        FRONT_LEFT,
        CENTRE,
        FRONT_RIGHT,
        SURROUND_LEFT,
        SURROUND_RIGHT,
    ],
    1.0 + 2.0 * HALF_POWER,
);
const SIX: [Gains; 6] = scaled(
    [
        FRONT_LEFT,
        CENTRE,
        FRONT_RIGHT,
        SURROUND_LEFT,
        SURROUND_RIGHT,
        LFE,
    ],
    1.0 + 2.0 * HALF_POWER,
);
const SEVEN: [Gains; 7] = scaled(
    [
        FRONT_LEFT,
        CENTRE,
        FRONT_RIGHT,
        SURROUND_LEFT,
        SURROUND_RIGHT,
        REAR_CENTRE,
        LFE,
    ],
    1.5 + 2.0 * HALF_POWER,
);
const EIGHT: [Gains; 8] = scaled(
    [
        FRONT_LEFT,
        CENTRE,
        FRONT_RIGHT,
        SURROUND_LEFT,
        SURROUND_RIGHT,
        SURROUND_LEFT,
        SURROUND_RIGHT,
        LFE,
    ],
    1.0 + 3.0 * HALF_POWER,
);

/// Returns the gains that fold a frame of `channels` channels to stereo.
/// There is one pair of gains for each channel that the fold uses (see the module documentation for the order that is assumed).
/// The result is shorter than `channels` when there are more than eight channels, because only the first two channels are then used.
pub fn stereo_gains(channels: usize) -> &'static [Gains] {
    match channels {
        0 => &[],
        1 => &MONO,
        2 => &STEREO,
        3 => &THREE,
        4 => &FOUR,
        5 => &FIVE,
        6 => &SIX,
        7 => &SEVEN,
        8 => &EIGHT,
        _ => &STEREO,
    }
}

/// Folds one frame to stereo.
/// `frame` gives the samples of the frame in channel order.
/// The samples beyond the length of the gains are ignored.
pub fn fold(gains: &[Gains], frame: impl IntoIterator<Item = f32>) -> (f32, f32) {
    let mut left = 0.0;
    let mut right = 0.0;
    for (&(to_left, to_right), sample) in gains.iter().zip(frame) {
        left += to_left * sample;
        right += to_right * sample;
    }
    (left, right)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mono_and_stereo_pass_through_untouched() {
        assert_eq!(fold(stereo_gains(1), [0.25]), (0.25, 0.25));
        assert_eq!(fold(stereo_gains(2), [0.25, -0.5]), (0.25, -0.5));
    }

    #[test]
    fn every_fold_keeps_full_scale_input_within_full_scale() {
        for channels in 3..=8 {
            let gains = stereo_gains(channels);
            assert_eq!(gains.len(), channels);
            let left: f32 = gains.iter().map(|g| g.0).sum();
            let right: f32 = gains.iter().map(|g| g.1).sum();
            assert!(
                (left - 1.0).abs() < 1e-6,
                "{channels} channels: left {left}"
            );
            assert!(
                (right - 1.0).abs() < 1e-6,
                "{channels} channels: right {right}"
            );
        }
    }

    #[test]
    fn every_fold_treats_left_and_right_alike() {
        // Swapping the two outputs must give the same set of gains.
        // Every channel that feeds the left by some amount has a twin channel that feeds the right by the same amount.
        for channels in 3..=8 {
            let mut direct: Vec<Gains> = stereo_gains(channels).to_vec();
            let mut mirrored: Vec<Gains> = direct.iter().map(|&(l, r)| (r, l)).collect();
            direct.sort_by(|a, b| a.partial_cmp(b).unwrap());
            mirrored.sort_by(|a, b| a.partial_cmp(b).unwrap());
            assert_eq!(direct, mirrored, "{channels} channels");
        }
    }

    #[test]
    fn a_three_channel_frame_is_left_centre_right() {
        let gains = stereo_gains(3);
        let (left, right) = fold(gains, [1.0, 0.0, 0.0]);
        assert!(left > 0.5 && right == 0.0, "first channel is the left");
        let (left, right) = fold(gains, [0.0, 1.0, 0.0]);
        assert!(left == right && left > 0.0, "second is the centre");
        let (left, right) = fold(gains, [0.0, 0.0, 1.0]);
        assert!(right > 0.5 && left == 0.0, "third is the right");
    }

    #[test]
    fn the_lfe_channel_is_left_out() {
        assert_eq!(
            fold(stereo_gains(6), [0.0, 0.0, 0.0, 0.0, 0.0, 1.0]),
            (0.0, 0.0)
        );
        assert_eq!(stereo_gains(7)[6], (0.0, 0.0));
        assert_eq!(stereo_gains(8)[7], (0.0, 0.0));
    }

    #[test]
    fn past_eight_channels_the_first_two_are_left_and_right() {
        let frame = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0];
        assert_eq!(fold(stereo_gains(10), frame), (0.1, 0.2));
    }

    #[test]
    fn no_channels_fold_to_silence() {
        assert_eq!(fold(stereo_gains(0), []), (0.0, 0.0));
    }
}
