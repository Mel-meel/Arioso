// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
// If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Vorbis header packets.
//! This decoder parses only the identification header (packet 0) into a structure that the decoder uses.
//! The comment header (packet 1) holds nothing that changes the decoded audio: it holds only a vendor string and free-form tag metadata.
//! So the decoder only checks that the comment header has the framing that every header packet requires, and the decoder never interprets the content.
//! `crate::wav` makes the same simplification for a WAV chunk that it does not recognize: the chunk is skipped, not decoded.
//! The setup header (packet 2, by far the largest) is in its own modules (`codebook.rs`, `floor.rs`, `residue.rs`, `mapping.rs`).

use super::bitreader::BitReader;
use crate::error::AudioError;
use crate::reader::LOWEST_FILE_SAMPLE_RATE;

const VORBIS_MAGIC: &[u8; 6] = b"vorbis";

#[derive(Debug)]
pub struct IdentificationHeader {
    pub channels: u8,
    pub sample_rate: u32,
    /// The short block size and the long block size, as real numbers of samples.
    /// The packet stores each size as a 4-bit exponent of a power of two, and the values here are already converted.
    /// The sizes are always powers of two in `64..=8192`, with `blocksize_0 <= blocksize_1`.
    pub blocksize_0: u32,
    pub blocksize_1: u32,
}

/// Reads and checks the one-byte packet type field and the 6-byte `"vorbis"` magic that every header packet starts with.
/// This function is `pub(super)` and not private, because the parsing of the setup header (packet type 5) in `mod.rs` also uses this same check.
pub(super) fn read_header_preamble(r: &mut BitReader, expected_type: u8) -> Result<(), AudioError> {
    let packet_type = r.read(8)?;
    if packet_type != expected_type as u32 {
        return Err(AudioError::MalformedVorbisHeader(
            "header packet type byte doesn't match what was expected",
        ));
    }
    for &expected in VORBIS_MAGIC {
        if r.read(8)? != expected as u32 {
            return Err(AudioError::MalformedVorbisHeader(
                "header packet is missing the 'vorbis' magic string",
            ));
        }
    }
    Ok(())
}

pub fn parse_identification(packet: &[u8]) -> Result<IdentificationHeader, AudioError> {
    let mut r = BitReader::new(packet);
    read_header_preamble(&mut r, 1)?;

    let vorbis_version = r.read(32)?;
    if vorbis_version != 0 {
        return Err(AudioError::UnsupportedVorbisFeature(
            "vorbis_version field is not 0",
        ));
    }
    let channels = r.read(8)? as u8;
    if channels == 0 {
        return Err(AudioError::MalformedVorbisHeader("audio_channels is zero"));
    }
    let sample_rate = r.read(32)?;
    if sample_rate < LOWEST_FILE_SAMPLE_RATE {
        return Err(AudioError::MalformedVorbisHeader(
            "audio_sample_rate is too low for a recording",
        ));
    }
    let _bitrate_maximum = r.read(32)?;
    let _bitrate_nominal = r.read(32)?;
    let _bitrate_minimum = r.read(32)?;
    let blocksize_0_exp = r.read(4)?;
    let blocksize_1_exp = r.read(4)?;
    let framing_flag = r.read_bit()?;
    if !framing_flag {
        return Err(AudioError::MalformedVorbisHeader(
            "identification header framing bit is not set",
        ));
    }

    if !(6..=13).contains(&blocksize_0_exp) || !(6..=13).contains(&blocksize_1_exp) {
        return Err(AudioError::MalformedVorbisHeader(
            "a block size exponent is out of the valid 6..=13 range",
        ));
    }
    if blocksize_0_exp > blocksize_1_exp {
        return Err(AudioError::MalformedVorbisHeader(
            "blocksize_0 must not exceed blocksize_1",
        ));
    }

    Ok(IdentificationHeader {
        channels,
        sample_rate,
        blocksize_0: 1 << blocksize_0_exp,
        blocksize_1: 1 << blocksize_1_exp,
    })
}

fn read_u32_le(packet: &[u8], pos: &mut usize) -> Result<u32, AudioError> {
    let end = pos.checked_add(4).ok_or(AudioError::MalformedVorbisHeader(
        "comment header length overflow",
    ))?;
    let bytes: [u8; 4] = packet
        .get(*pos..end)
        .ok_or(AudioError::MalformedVorbisHeader(
            "truncated comment header",
        ))?
        .try_into()
        .expect("slice has exactly 4 bytes");

    *pos = end;
    Ok(u32::from_le_bytes(bytes))
}

fn skip_bytes(packet: &[u8], pos: &mut usize, len: u32) -> Result<(), AudioError> {
    let len = usize::try_from(len)
        .map_err(|_| AudioError::MalformedVorbisHeader("comment field length is too large"))?;
    let end = pos
        .checked_add(len)
        .ok_or(AudioError::MalformedVorbisHeader(
            "comment header length overflow",
        ))?;
    if end > packet.len() {
        return Err(AudioError::MalformedVorbisHeader(
            "truncated comment header",
        ));
    }
    *pos = end;
    Ok(())
}

/// Checks the comment-header structure and its framing bit, without interpreting
/// the vendor string or user comments.
pub fn validate_comment_header(packet: &[u8]) -> Result<(), AudioError> {
    // The packet type and "vorbis" signature occupy the first 7 bytes.
    if packet.len() < 7 {
        return Err(AudioError::MalformedVorbisHeader(
            "truncated comment header",
        ));
    }
    if packet[0] != 3 {
        return Err(AudioError::MalformedVorbisHeader(
            "header packet type byte doesn't match what was expected",
        ));
    }
    if &packet[1..7] != VORBIS_MAGIC {
        return Err(AudioError::MalformedVorbisHeader(
            "header packet is missing the 'vorbis' magic string",
        ));
    }
    let mut pos = 7;
    // Vendor string: length followed by that many bytes.
    let vendor_len = read_u32_le(packet, &mut pos)?;
    skip_bytes(packet, &mut pos, vendor_len)?;
    // User comments: count, then repeated length-and-bytes entries.
    let comment_count = read_u32_le(packet, &mut pos)?;
    for _ in 0..comment_count {
        let comment_len = read_u32_le(packet, &mut pos)?;
        skip_bytes(packet, &mut pos, comment_len)?;
    }
    // The framing bit is the low bit of the next byte.
    let framing_byte = *packet.get(pos).ok_or(AudioError::MalformedVorbisHeader(
        "truncated comment header",
    ))?;
    if framing_byte & 1 == 0 {
        return Err(AudioError::MalformedVorbisHeader(
            "comment header framing bit is not set",
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_identification_packet(
        channels: u8,
        sample_rate: u32,
        blocksize_0_exp: u8,
        blocksize_1_exp: u8,
        framing: bool,
    ) -> Vec<u8> {
        let mut p = Vec::new();
        p.push(1);
        p.extend_from_slice(VORBIS_MAGIC);
        p.extend_from_slice(&0u32.to_le_bytes()); // vorbis_version.
        p.push(channels);
        p.extend_from_slice(&sample_rate.to_le_bytes());
        p.extend_from_slice(&0u32.to_le_bytes()); // bitrate_maximum.
        p.extend_from_slice(&0u32.to_le_bytes()); // bitrate_nominal.
        p.extend_from_slice(&0u32.to_le_bytes()); // bitrate_minimum.
        p.push(blocksize_0_exp | (blocksize_1_exp << 4));
        p.push(u8::from(framing));
        p
    }

    #[test]
    fn parses_a_well_formed_identification_header() {
        let packet = build_identification_packet(2, 44_100, 8, 11, true);
        let header = parse_identification(&packet).expect("should parse");
        assert_eq!(header.channels, 2);
        assert_eq!(header.sample_rate, 44_100);
        assert_eq!(header.blocksize_0, 256);
        assert_eq!(header.blocksize_1, 2048);
    }

    #[test]
    fn rejects_a_missing_magic_string() {
        let mut packet = build_identification_packet(2, 44_100, 8, 11, true);
        packet[3] = b'X'; // Change one byte of "vorbis" to a wrong value.
        let err = parse_identification(&packet).unwrap_err();
        assert_eq!(
            err,
            AudioError::MalformedVorbisHeader("header packet is missing the 'vorbis' magic string")
        );
    }

    #[test]
    fn rejects_an_unset_framing_bit() {
        let packet = build_identification_packet(2, 44_100, 8, 11, false);
        let err = parse_identification(&packet).unwrap_err();
        assert_eq!(
            err,
            AudioError::MalformedVorbisHeader("identification header framing bit is not set")
        );
    }

    #[test]
    fn rejects_blocksize_0_greater_than_blocksize_1() {
        let packet = build_identification_packet(2, 44_100, 11, 8, true);
        let err = parse_identification(&packet).unwrap_err();
        assert_eq!(
            err,
            AudioError::MalformedVorbisHeader("blocksize_0 must not exceed blocksize_1")
        );
    }

    #[test]
    fn rejects_a_rate_that_no_recording_has() {
        for (rate, accepted) in [(0, false), (1, false), (999, false), (1000, true)] {
            let packet = build_identification_packet(1, rate, 8, 11, true);
            assert_eq!(parse_identification(&packet).is_ok(), accepted, "{rate} Hz");
        }
    }

    #[test]
    fn rejects_zero_channels() {
        let packet = build_identification_packet(0, 44_100, 8, 11, true);
        let err = parse_identification(&packet).unwrap_err();
        assert_eq!(
            err,
            AudioError::MalformedVorbisHeader("audio_channels is zero")
        );
    }

    #[test]
    fn validate_comment_header_rejects_the_wrong_packet_type() {
        let mut packet = vec![1]; // This is the type of the identification header, not 3.
        packet.extend_from_slice(VORBIS_MAGIC);
        let err = validate_comment_header(&packet).unwrap_err();
        assert_eq!(
            err,
            AudioError::MalformedVorbisHeader(
                "header packet type byte doesn't match what was expected"
            )
        );
    }

    #[test]
    fn validate_comment_header_accepts_a_well_formed_header() {
        let mut packet = vec![3];
        packet.extend_from_slice(VORBIS_MAGIC);
        let vendor = b"a vendor";
        packet.extend_from_slice(&(vendor.len() as u32).to_le_bytes());
        packet.extend_from_slice(vendor);
        // Two comments, and one of them is empty.
        packet.extend_from_slice(&2u32.to_le_bytes());
        let comment = b"TITLE=never interpreted";
        packet.extend_from_slice(&(comment.len() as u32).to_le_bytes());
        packet.extend_from_slice(comment);
        packet.extend_from_slice(&0u32.to_le_bytes());
        // The framing bit.
        packet.push(1);
        validate_comment_header(&packet).expect("should validate");
    }
}
