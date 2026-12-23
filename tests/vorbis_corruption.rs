// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
// If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! A damaged Vorbis stream must fail, or decode to something, but it must never panic.
//! The game loads audio at startup.
//! A truncated asset, or an asset with corrupted bits, should cost one missing sound, and not the whole process.
//!
//! Each round takes the packets of a real stream, damages one packet (flipped bits, an overwritten byte, a truncation), and decodes the stream.
//! The test does not check what the result sounds like, because much damage cannot be heard, or falls in bits that nothing reads.
//! The test checks only that `decode_vorbis` returns, and that a clip it returns holds samples of a size that audio can have.
//! A NaN, an infinity or a sample of 1e9 is not sound at all, and it ruins everything that it is mixed or resampled with.
//! The test applies the damage to the *packets*, after the Ogg layer.
//! Otherwise the page checksums of the Ogg layer would reject nearly all the damage before the Vorbis decoder saw anything.
//!
//! The sequence is fixed (same seed, same damage, every run), so a failure can be reproduced.
//! `ARIOSO_VORBIS_CORRUPTION_ROUNDS` raises the number of rounds per fixture, for a longer test campaign.
//!
//! Random damage only reaches streams that are a few flipped bits away from a real stream.
//! A failure that needs a header built on purpose has its own test below, written bit by bit.

/// xorshift32: this gives all the randomness that this test needs, with no dependency, and with the same sequence on every machine.
struct Rng(u32);

impl Rng {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        self.0
    }

    fn below(&mut self, bound: usize) -> usize {
        self.next() as usize % bound
    }
}

fn damage(packet: &mut Vec<u8>, rng: &mut Rng) {
    if packet.is_empty() {
        return;
    }
    match rng.below(4) {
        0 | 1 => {
            for _ in 0..1 + rng.below(4) {
                let byte = rng.below(packet.len());
                packet[byte] ^= 1 << rng.below(8);
            }
        }
        2 => {
            let byte = rng.below(packet.len());
            packet[byte] = rng.next() as u8;
        }
        _ => packet.truncate(rng.below(packet.len())),
    }
}

#[test]
fn damaged_streams_never_panic_or_decode_to_samples_out_of_all_range() {
    let rounds = std::env::var("ARIOSO_VORBIS_CORRUPTION_ROUNDS")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(60);

    let fixtures: [&[u8]; 4] = [
        include_bytes!("fixtures/stereo_22k_libvorbis_q4.ogg"),
        include_bytes!("fixtures/mono_8k_libvorbis_q2.ogg"),
        include_bytes!("fixtures/stereo_44k_ffmpeg_native.ogg"),
        include_bytes!("fixtures/surround_51_libvorbis_q3.ogg"),
    ];

    let mut rng = Rng(0x9e37_79b9);
    for fixture in fixtures {
        let packets = arioso::parse_ogg_packets(fixture).expect("fixture should demux");
        for _ in 0..rounds {
            let mut damaged = packets.clone();
            // Half of the rounds go to the setup header (packet 2), where nearly every bit controls how the rest is read.
            // The other rounds go to any packet.
            let target = if rng.below(2) == 0 {
                2
            } else {
                rng.below(damaged.len())
            };
            damage(&mut damaged[target], &mut rng);
            if let Ok(clip) = arioso::decode_vorbis(&damaged, None) {
                // The limit is two times the bound that the decoder itself puts on a block, because two blocks overlap on a sample.
                // A NaN also fails this check.
                assert!(
                    clip.samples.iter().all(|sample| sample.abs() <= 200.0),
                    "decoded to samples that are not numbers, or not audio"
                );
            }
        }
    }
}

/// Packs bit fields with the least significant bit first, as a Vorbis packet does.
/// This test has its own writer because the `BitWriter` of the crate is private to the unit tests of the crate.
#[derive(Default)]
struct BitWriter {
    bytes: Vec<u8>,
    bit_pos: u32,
}

impl BitWriter {
    /// Writes the low `n` bits of `value`.
    fn write(&mut self, value: u32, n: u32) {
        for i in 0..n {
            if self.bit_pos == 0 {
                self.bytes.push(0);
            }
            if (value >> i) & 1 != 0 {
                *self.bytes.last_mut().unwrap() |= 1 << self.bit_pos;
            }
            self.bit_pos = (self.bit_pos + 1) % 8;
        }
    }
}

/// A setup header whose only codebook lists its codeword lengths in "ordered" form.
/// One entry has 32 bits and the next entry has 33 bits, which is one more than a codeword can have.
/// Before, the decoder panicked on an out-of-bounds index while it built the Huffman code.
#[test]
fn a_codebook_length_list_running_past_32_bits_is_an_error_not_a_panic() {
    let mut setup = BitWriter::default();
    setup.write(5, 8); // The packet type: setup header.
    for &byte in b"vorbis" {
        setup.write(byte as u32, 8);
    }
    setup.write(0, 8); // The codebook count - 1.
    setup.write(0x0056_4342, 24); // The codebook sync pattern.
    setup.write(1, 16); // The dimensions.
    setup.write(2, 24); // The entries.
    setup.write(1, 1); // The codebook is ordered.
    setup.write(31, 5); // The first length - 1. The lengths start at 32.
    setup.write(1, 2); // One entry at 32 bits. 2 entries remain, so the count has 2 bits.
    setup.write(1, 1); // One entry at 33 bits. 1 entry remains, so the count has 1 bit.
    setup.write(0, 4); // Lookup type 0.

    let fixture = include_bytes!("fixtures/mono_8k_libvorbis_q2.ogg");
    let mut packets = arioso::parse_ogg_packets(fixture).expect("fixture should demux");
    packets[2] = setup.bytes;

    assert!(matches!(
        arioso::decode_vorbis(&packets, None),
        Err(arioso::AudioError::MalformedVorbisHeader(_))
    ));
}

/// A real stream with one change: the lower bound of the value table of its first codebook has the largest exponent that the float format of the header can express.
/// This gives 2^235, which is an infinity when it is in an `f32`.
/// Before, the decoder decoded this stream "successfully", to a clip that was NaN from the first block that used the table to the last block.
#[test]
fn a_codebook_value_past_what_a_float_holds_is_an_error_not_a_clip_of_nan() {
    let fixture = include_bytes!("fixtures/mono_8k_libvorbis_q2.ogg");
    let mut packets = arioso::parse_ogg_packets(fixture).expect("fixture should demux");
    // The ten bits of that exponent, in the setup header of this fixture.
    for bit in 3179..3189 {
        packets[2][bit / 8] |= 1 << (bit % 8);
    }

    assert_eq!(
        arioso::decode_vorbis(&packets, None).err(),
        Some(arioso::AudioError::MalformedVorbisHeader(
            "codebook lookup table holds a value that is not a finite number"
        ))
    );
}

/// The lower bound of the same table again, with one bit of its exponent set, and not all ten bits.
/// Every value of the table is finite, and is 2^32 times too large.
/// Before, more than half of the clip was samples of up to 1e9, and the mixer can only play such samples as full scale.
/// Now the blocks that decode to such samples are silent.
#[test]
fn a_codebook_scaled_out_of_all_range_decodes_to_silence_not_to_samples_of_a_billion() {
    let fixture = include_bytes!("fixtures/mono_8k_libvorbis_q2.ogg");
    let mut packets = arioso::parse_ogg_packets(fixture).expect("fixture should demux");
    let intact = arioso::decode_vorbis(&packets, None).expect("fixture should decode");
    packets[2][3184 / 8] |= 1 << (3184 % 8);

    let clip = arioso::decode_vorbis(&packets, None).expect("the stream is still well formed");
    assert_eq!(clip.samples.len(), intact.samples.len());
    let peak = clip
        .samples
        .iter()
        .fold(0.0f32, |peak, s| peak.max(s.abs()));
    assert!(peak <= 200.0, "peak {peak}");
}
