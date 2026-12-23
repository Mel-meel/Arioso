// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
// If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! End-to-end checks of the WAV parser against reference readings of real `.wav` files.
//! Other programs wrote these files, and the test helpers of this crate did not build them.
//!
//! The unit tests of the parser build their files by hand, from the way this crate itself reads the format.
//! A file that the program of other people wrote, and that the program of other people read, is the only thing that catches a wrong reading that the code and its unit tests share.
//!
//! See `fixtures/generate_wav.py` for how the fixtures were made, and for what each fixture is there to test.

/// What the `fmt ` chunk of a fixture must say, so that the fixture still tests what it is there to test.
struct Layout {
    /// The format tag: 1 is PCM, 3 is floating-point, and `0xFFFE` says that the chunk has the extension.
    format_tag: u16,
    bits_per_sample: u16,
    channels: u16,
    sample_rate: u32,
}

/// Reads `wav` and requires the result to be exactly `reference` (raw interleaved little-endian `f32`).
/// The result must have the same channel count, the same sample rate, the same number of frames, and the same value for every sample.
/// No difference is allowed, because the parser only divides each sample by a power of two, and such a division has one right answer.
fn assert_reads_as(wav: &[u8], reference: &[u8], layout: Layout) {
    // This check protects the fixture itself.
    // A fixture that is made again with another header would still pass, but it would not test the same thing.
    let fmt = wav
        .windows(4)
        .position(|tag| tag == b"fmt ")
        .expect("fixture should have a fmt chunk")
        + 8;
    let field = |at: usize| u16::from_le_bytes([wav[fmt + at], wav[fmt + at + 1]]);
    assert_eq!(field(0), layout.format_tag, "format tag of the fixture");
    assert_eq!(field(14), layout.bits_per_sample, "bits of the fixture");

    let clip = arioso::parse_wav(wav).expect("fixture should parse");
    assert_eq!(clip.channels, layout.channels);
    assert_eq!(clip.sample_rate, layout.sample_rate);

    let expected: Vec<f32> = reference
        .chunks_exact(4)
        .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
        .collect();
    assert_eq!(
        clip.samples.len(),
        expected.len(),
        "read {} frames, reference has {}",
        clip.samples.len() / layout.channels as usize,
        expected.len() / layout.channels as usize
    );
    if let Some(index) = (0..expected.len()).find(|&index| clip.samples[index] != expected[index]) {
        panic!(
            "sample {index} is wrong (read {}, reference {})",
            clip.samples[index], expected[index]
        );
    }

    // This check protects the comparison itself.
    // A fixture of silence would pass against a parser that gives only zeros.
    let peak = expected.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    assert!(peak > 0.5, "reference is suspiciously quiet (peak {peak})");
    // A parser that loses the sign of the samples must not pass, so the reference must go both ways.
    let lowest = expected.iter().fold(0.0f32, |m, v| m.min(*v));
    assert!(lowest < -0.5, "reference never goes low (lowest {lowest})");
}

#[test]
fn reads_8_bit_samples_like_the_reference() {
    assert_reads_as(
        include_bytes!("fixtures/mono_8k_u8_ffmpeg.wav"),
        include_bytes!("fixtures/mono_8k_u8_ffmpeg.f32"),
        Layout {
            format_tag: 1,
            bits_per_sample: 8,
            channels: 1,
            sample_rate: 8000,
        },
    );
}

#[test]
fn reads_16_bit_samples_after_a_list_chunk_like_the_reference() {
    assert_reads_as(
        include_bytes!("fixtures/stereo_22k_s16_ffmpeg.wav"),
        include_bytes!("fixtures/stereo_22k_s16_ffmpeg.f32"),
        Layout {
            format_tag: 1,
            bits_per_sample: 16,
            channels: 2,
            sample_rate: 22_050,
        },
    );
}

#[test]
fn reads_24_bit_samples_with_the_extension_like_the_reference() {
    assert_reads_as(
        include_bytes!("fixtures/stereo_44k_s24_ffmpeg.wav"),
        include_bytes!("fixtures/stereo_44k_s24_ffmpeg.f32"),
        Layout {
            format_tag: 0xFFFE,
            bits_per_sample: 24,
            channels: 2,
            sample_rate: 44_100,
        },
    );
}

#[test]
fn reads_24_bit_samples_with_a_pad_byte_like_the_reference() {
    // 331 frames of 3 bytes make an odd number of bytes, so the `data` chunk is followed by one pad byte.
    let wav = include_bytes!("fixtures/mono_11k_s24_sox.wav");
    assert_eq!(wav.len() % 2, 0, "the fixture should end with a pad byte");
    assert_reads_as(
        wav,
        include_bytes!("fixtures/mono_11k_s24_sox.f32"),
        Layout {
            format_tag: 0xFFFE,
            bits_per_sample: 24,
            channels: 1,
            sample_rate: 11_025,
        },
    );
    let clip = arioso::parse_wav(wav).unwrap();
    assert_eq!(clip.frame_count(), 331);
}

#[test]
fn reads_32_bit_whole_numbers_like_the_reference() {
    assert_reads_as(
        include_bytes!("fixtures/stereo_22k_s32_sox.wav"),
        include_bytes!("fixtures/stereo_22k_s32_sox.f32"),
        Layout {
            format_tag: 0xFFFE,
            bits_per_sample: 32,
            channels: 2,
            sample_rate: 22_050,
        },
    );
}

#[test]
fn reads_32_bit_floats_like_the_reference() {
    assert_reads_as(
        include_bytes!("fixtures/mono_22k_f32_ffmpeg.wav"),
        include_bytes!("fixtures/mono_22k_f32_ffmpeg.f32"),
        Layout {
            format_tag: 3,
            bits_per_sample: 32,
            channels: 1,
            sample_rate: 22_050,
        },
    );
}

#[test]
fn reads_32_bit_floats_from_another_program_like_the_reference() {
    assert_reads_as(
        include_bytes!("fixtures/stereo_48k_f32_sox.wav"),
        include_bytes!("fixtures/stereo_48k_f32_sox.f32"),
        Layout {
            format_tag: 3,
            bits_per_sample: 32,
            channels: 2,
            sample_rate: 48_000,
        },
    );
}

#[test]
fn the_two_channels_of_a_stereo_fixture_are_not_the_same() {
    // The comparison would not see two channels that are exchanged if the left side and the right side held the same signal.
    for wav in [
        &include_bytes!("fixtures/stereo_22k_s16_ffmpeg.wav")[..],
        &include_bytes!("fixtures/stereo_44k_s24_ffmpeg.wav")[..],
        &include_bytes!("fixtures/stereo_22k_s32_sox.wav")[..],
        &include_bytes!("fixtures/stereo_48k_f32_sox.wav")[..],
    ] {
        let clip = arioso::parse_wav(wav).expect("fixture should parse");
        let apart = clip
            .samples
            .chunks_exact(2)
            .filter(|frame| (frame[0] - frame[1]).abs() > 0.1)
            .count();
        assert!(apart > clip.frame_count() / 2, "only {apart} frames differ");
    }
}
