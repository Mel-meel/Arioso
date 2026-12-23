// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
// If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! End-to-end checks of the Vorbis decoder against reference decodes of real `.ogg` files.
//! These files are the output of a real encoder, not bitstreams built by the test helpers of this crate.
//!
//! The decoder did not have this test for most of its life.
//! Every unit test of every stage passed, but real files decoded to audio that could be recognised in the best case, and to noise in the worst case.
//! The reason is that each stage was only checked against the way this crate itself reads the spec.
//! A fixture made by the encoder of other people, and checked against the decoder of other people, is the only thing that catches a wrong reading that the code and its tests share.
//!
//! See `fixtures/generate.py` for how the fixtures were made, and for what each fixture is there to test.

/// Decodes `ogg` and requires the result to match `reference` (raw interleaved little-endian `f32`).
/// The result must have the same channel count, the same sample rate, exactly the same number of frames, and every sample within `1e-5`.
/// This bound is about a third of one 16-bit step.
/// This bound is about fifty times looser than the ~2e-7 that this decoder really reaches.
/// So the bound has room for an honest change in the order of floating-point evaluation, but no room for a decoding error.
fn assert_decodes_to(ogg: &[u8], reference: &[u8], channels: u16, sample_rate: u32) {
    let clip = arioso::parse_ogg_vorbis(ogg).expect("fixture should decode");
    assert_eq!(clip.channels, channels);
    assert_eq!(clip.sample_rate, sample_rate);

    let expected: Vec<f32> = reference
        .chunks_exact(4)
        .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
        .collect();
    assert_eq!(
        clip.samples.len(),
        expected.len(),
        "decoded {} frames, reference has {}",
        clip.samples.len() / channels as usize,
        expected.len() / channels as usize
    );

    let (worst_index, worst) = clip
        .samples
        .iter()
        .zip(&expected)
        .map(|(a, b)| (a - b).abs())
        .enumerate()
        .fold(
            (0, 0.0f32),
            |worst, (i, d)| if d > worst.1 { (i, d) } else { worst },
        );
    assert!(
        worst < 1e-5,
        "sample {worst_index} is off by {worst} (decoded {}, reference {})",
        clip.samples[worst_index],
        expected[worst_index]
    );

    // This check protects the comparison itself.
    // A fixture of silence would pass against a decoder that outputs only zeros.
    let peak = expected.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    assert!(peak > 0.1, "reference is suspiciously quiet (peak {peak})");
}

#[test]
fn decodes_coupled_stereo_with_block_switching_like_the_reference() {
    assert_decodes_to(
        include_bytes!("fixtures/stereo_22k_libvorbis_q4.ogg"),
        include_bytes!("fixtures/stereo_22k_libvorbis_q4.f32"),
        2,
        22050,
    );
}

#[test]
fn decodes_a_single_mode_mono_stream_like_the_reference() {
    assert_decodes_to(
        include_bytes!("fixtures/mono_8k_libvorbis_q2.ogg"),
        include_bytes!("fixtures/mono_8k_libvorbis_q2.f32"),
        1,
        8000,
    );
}

#[test]
fn decodes_another_encoders_stream_like_the_reference() {
    assert_decodes_to(
        include_bytes!("fixtures/stereo_44k_ffmpeg_native.ogg"),
        include_bytes!("fixtures/stereo_44k_ffmpeg_native.f32"),
        2,
        44100,
    );
}

#[test]
fn decodes_a_six_channel_stream_like_the_reference() {
    // Two coupled pairs, one centre channel alone, and an LFE channel whose floor has no partitions.
    // The channels are in the channel order of Vorbis, and the reference was put back into this order (see `fixtures/generate.py`).
    assert_decodes_to(
        include_bytes!("fixtures/surround_51_libvorbis_q3.ogg"),
        include_bytes!("fixtures/surround_51_libvorbis_q3.f32"),
        6,
        22_050,
    );
}

/// Decodes `ogg` one packet at a time, to the end, as a stream plays it.
fn decode_progressively(decoder: &mut arioso::VorbisDecoder) -> Vec<f32> {
    let mut samples = Vec::new();
    while let Some(frames) = decoder.next_frames().expect("fixture should decode") {
        assert!(!frames.is_empty(), "a run of frames is never empty");
        samples.extend(frames);
    }
    samples
}

#[test]
fn decoding_progressively_gives_the_very_same_samples_and_can_start_over() {
    // The streamed path is how music really plays.
    // So the streamed path must not be a second decoder that only looks like the first decoder.
    // The streamed path must give the same samples, bit for bit, and the same samples again after a rewind (a loop does a rewind).
    for ogg in [
        &include_bytes!("fixtures/stereo_22k_libvorbis_q4.ogg")[..],
        &include_bytes!("fixtures/mono_8k_libvorbis_q2.ogg")[..],
        &include_bytes!("fixtures/stereo_44k_ffmpeg_native.ogg")[..],
        &include_bytes!("fixtures/surround_51_libvorbis_q3.ogg")[..],
    ] {
        let whole = arioso::parse_ogg_vorbis(ogg).expect("fixture should decode");
        let mut decoder = arioso::open_ogg_vorbis(ogg).expect("fixture should open");
        assert_eq!(decoder.sample_rate(), whole.sample_rate);
        assert_eq!(decoder.channels(), whole.channels);

        let first_pass = decode_progressively(&mut decoder);
        assert!(first_pass == whole.samples, "streamed samples differ");

        decoder.rewind();
        let second_pass = decode_progressively(&mut decoder);
        assert!(
            second_pass == whole.samples,
            "samples differ after a rewind"
        );
    }
}

#[test]
fn another_decoder_of_the_same_stream_starts_over_and_goes_its_own_way() {
    let file = std::fs::read(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/stereo_22k_libvorbis_q4.ogg"
    ))
    .unwrap();
    let whole = |mut decoder: arioso::VorbisDecoder| {
        let mut samples = Vec::new();
        while let Some(frames) = decoder.next_frames().unwrap() {
            samples.extend(frames);
        }
        samples
    };
    let expected = whole(arioso::open_ogg_vorbis(&file).unwrap());

    // Make a second decoder from a decoder that is part of the way through the stream.
    // The second decoder gives the stream from its start, and the first decoder is not disturbed.
    let mut first = arioso::open_ogg_vorbis(&file).unwrap();
    let mut head = Vec::new();
    for _ in 0..3 {
        head.extend(first.next_frames().unwrap().unwrap());
    }
    assert!(!head.is_empty() && head.len() < expected.len() / 2);
    let mut second = first.from_start();
    assert_eq!((second.sample_rate(), second.channels()), (22_050, 2));
    // The two decoders take turns, and neither decoder is affected by the other.
    let mut other: Vec<f32> = Vec::new();
    loop {
        let (a, b) = (first.next_frames().unwrap(), second.next_frames().unwrap());
        head.extend(a.iter().flatten().copied());
        other.extend(b.iter().flatten().copied());
        if a.is_none() && b.is_none() {
            break;
        }
    }
    assert_eq!(head, expected);
    assert_eq!(other, expected, "to its true length, too");
    // The same works from a decoder that has finished.
    // The same also works from a decoder that was itself made in that way, because that decoder knows as much about the stream.
    assert_eq!(whole(first.from_start()), expected);
    assert_eq!(whole(first.from_start().from_start()), expected);
}
