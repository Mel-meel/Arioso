// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
// If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Ogg container demuxing.
//! This module turns a byte stream of Ogg pages into the logical packets that the pages carry.
//! Ogg itself knows nothing about what is *inside* a packet.
//! For Vorbis, the packets are the identification, comment and setup headers, and then the audio packets (see `crate::vorbis`).
//! This module is only the layer that frames and reassembles the packets.
//! This module is a parser of the container format, and it does not know what the codec means.
//!
//! Page layout (RFC 3533):
//!
//! ```text
//! "OggS"                    4 bytes, capture pattern
//! stream_structure_version  1 byte (always 0)
//! header_type_flag          1 byte (bit 0: continued packet,
//!                                    bit 1: first page (bos),
//!                                    bit 2: last page (eos))
//! granule_position          8 bytes, signed LE (codec-defined units,
//!                                                -1 = no packet
//!                                                finishes on this
//!                                                page; passed on
//!                                                uninterpreted)
//! serial_number             4 bytes, LE (identifies one logical
//!                                         bitstream -- a file can
//!                                         multiplex several)
//! sequence_number           4 bytes, LE
//! checksum                  4 bytes, LE (CRC-32, this field itself
//!                                        zeroed while it's computed)
//! page_segments             1 byte
//! segment_table             page_segments bytes ("lacing values")
//! [segment data]            sum(segment_table) bytes
//! ```
//!
//! The total length of a packet is the sum of a run of segments.
//! A run ends at the first segment whose lacing value is less than 255.
//! A lacing value of 255 means "and a full segment more follows in the same packet".
//! The packet can then continue into the next page, and the continued-packet flag of that page must then be set.

use crate::error::AudioError;
use crate::reader::Reader;

const CAPTURE_PATTERN: &[u8; 4] = b"OggS";

/// The polynomial that the CRC-32 checksum of Ogg uses.
/// This polynomial is not the same as the (reflected) variant that `zip`, `png` and most other formats use.
/// So a generic `crc32` implementation would not work, even if this crate used one.
/// This crate does not use one: this crate writes its own checksums in the same way as it writes its own parsers.
const CRC_POLY: u32 = 0x04c1_1db7;

/// Computes the CRC-32 variant that is specific to Ogg: MSB-first (unreflected), initial value 0, no final XOR.
/// Every Ogg implementation has used this exact algorithm since the first stable release of the format, starting with the original libogg of Xiph.
/// The function computes the table entry of each byte at the moment it needs the entry, and does not use a static table of 256 entries that is computed in advance.
/// The function runs only once for each file load, not once for each frame.
/// So the cost of O(8) for each byte is not worth the extra code of a table that is generated at compile time.
fn crc32_ogg(data: &[u8]) -> u32 {
    let mut crc: u32 = 0;
    for &byte in data {
        let mut r = ((crc >> 24) ^ byte as u32) << 24;
        for _ in 0..8 {
            r = if r & 0x8000_0000 != 0 {
                (r << 1) ^ CRC_POLY
            } else {
                r << 1
            };
        }
        crc = (crc << 8) ^ r;
    }
    crc
}

/// The header fields of one parsed page that the reassembly of packets really needs, plus the granule position.
/// This framing layer never interprets the granule position, and only passes it on (see [`Demuxed::final_granule_position`]).
/// The parser reads the first-page flag and the last-page flag to move the cursor correctly, but does not keep them.
struct PageHeader {
    continued: bool,
    serial_number: u32,
    granule_position: i64,
}

struct Page<'a> {
    header: PageHeader,
    /// Each element is the raw bytes of one segment, already cut out according to the lacing table.
    /// The segments are not yet grouped into packets, because a packet can cover a run of segments and can even continue into the next page.
    segments: Vec<&'a [u8]>,
}

/// Parses one page that starts at `pos`, and verifies the checksum of the page.
/// Returns the page and the position immediately after the page.
fn parse_page(data: &[u8], pos: usize) -> Result<(Page<'_>, usize), AudioError> {
    let mut r = Reader::new(data);
    r.seek(pos);

    if r.bytes(4)? != CAPTURE_PATTERN {
        return Err(AudioError::NotOgg);
    }
    let _version = r.u8()?;
    let flags = r.u8()?;
    let granule_position = r.i64()?;
    let serial_number = r.u32()?;
    let sequence_number = r.u32()?;
    let checksum_offset = r.position();
    let stored_checksum = r.u32()?;
    let page_segments = r.u8()? as usize;
    let segment_table = r.bytes(page_segments)?;

    let segment_data_len: usize = segment_table.iter().map(|&b| b as usize).sum();
    let segment_data_start = r.position();
    r.bytes(segment_data_len)?; // This only checks the bounds of the segment data and moves past the segment data.
    let page_end = r.position();

    // Verify the checksum over the whole page, with the checksum field itself counted as zero.
    // This is exactly how the checksum was computed when the page was written.
    let mut page_bytes = data[pos..page_end].to_vec();
    let checksum_rel = checksum_offset - pos;
    page_bytes[checksum_rel..checksum_rel + 4].fill(0);
    let computed_checksum = crc32_ogg(&page_bytes);
    if computed_checksum != stored_checksum {
        return Err(AudioError::BadPageChecksum { sequence_number });
    }

    let segment_data = &data[segment_data_start..page_end];
    let mut segments = Vec::with_capacity(page_segments);
    let mut offset = 0;
    for &len in segment_table {
        let len = len as usize;
        segments.push(&segment_data[offset..offset + len]);
        offset += len;
    }

    let header = PageHeader {
        continued: flags & 0x01 != 0,
        serial_number,
        granule_position,
    };
    Ok((Page { header, segments }, page_end))
}

/// The data that [`demux`] gets out of an Ogg byte stream.
pub struct Demuxed {
    /// The logical packets, in the order of the stream.
    pub packets: Vec<Vec<u8>>,
    /// The granule position that is written on the last page that carries one.
    /// A page on which no packet finishes carries `-1` and does not count.
    /// Ogg lets the codec choose the unit.
    /// For Vorbis, the granule position is the running count of PCM frames at the end of the last packet that finishes on that page.
    /// So the final granule position is the true length of the stream.
    /// This is the only place where that length is recorded, because the last audio block always decodes to more samples than the encoder was really given.
    pub final_granule_position: Option<u64>,
}

/// Demuxes an Ogg byte stream into the logical packets that its first logical bitstream carries.
/// The serial number of the first page identifies this first logical bitstream.
/// The function skips the pages that belong to any other serial number (this happens in a file that multiplexes more than one logical stream at once).
/// Vorbis-in-Ogg files almost always have a single stream.
/// So this function covers the case that matters, without the extra complexity of demultiplexing several streams in parallel.
pub fn demux(data: &[u8]) -> Result<Demuxed, AudioError> {
    let mut packets = Vec::new();
    let mut pending: Vec<u8> = Vec::new();
    let mut stream_serial: Option<u32> = None;
    let mut final_granule_position = None;
    let mut pos = 0;

    while pos < data.len() {
        let (page, next_pos) = parse_page(data, pos)?;
        pos = next_pos;

        let serial = *stream_serial.get_or_insert(page.header.serial_number);
        if page.header.serial_number != serial {
            continue;
        }

        // The continued-packet flag of a page must agree with whether this stream really left a packet in progress.
        // If they do not agree, the stream is out of sync or corrupt.
        // The function must not hide this problem silently by guessing which one is right.
        if page.header.continued != !pending.is_empty() {
            return Err(AudioError::MalformedOggPage(
                "page's continued-packet flag disagrees with whether a packet was left in progress",
            ));
        }

        if let Ok(granule) = u64::try_from(page.header.granule_position) {
            final_granule_position = Some(granule);
        }

        for segment in &page.segments {
            pending.extend_from_slice(segment);
            if segment.len() < 255 {
                packets.push(std::mem::take(&mut pending));
            }
        }
    }

    if !pending.is_empty() {
        return Err(AudioError::MalformedOggPage(
            "stream ended with a packet left unterminated (truncated file?)",
        ));
    }

    Ok(Demuxed {
        packets,
        final_granule_position,
    })
}

/// Does the same as [`demux`], but keeps only the packets.
/// This function is for a caller that does not need the granule positions of the stream.
pub fn packets(data: &[u8]) -> Result<Vec<Vec<u8>>, AudioError> {
    demux(data).map(|stream| stream.packets)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Builds one well-formed Ogg page, with a correct checksum, from a list of segments that are already laced.
    /// Callers pass segments that are already split at 255-byte boundaries, as a real encoder would do.
    /// This helper does not compute the lacing from the packet boundaries itself.
    fn build_page(
        serial_number: u32,
        sequence_number: u32,
        continued: bool,
        segments: &[&[u8]],
    ) -> Vec<u8> {
        build_page_with_granule(serial_number, sequence_number, continued, 0, segments)
    }

    fn build_page_with_granule(
        serial_number: u32,
        sequence_number: u32,
        continued: bool,
        granule_position: i64,
        segments: &[&[u8]],
    ) -> Vec<u8> {
        let segment_table: Vec<u8> = segments.iter().map(|s| s.len() as u8).collect();

        let mut page = Vec::new();
        page.extend_from_slice(CAPTURE_PATTERN);
        page.push(0); // The stream_structure_version field.
        page.push(if continued { 0x01 } else { 0x00 }); // The header_type_flag field.
        page.extend_from_slice(&granule_position.to_le_bytes());
        page.extend_from_slice(&serial_number.to_le_bytes());
        page.extend_from_slice(&sequence_number.to_le_bytes());
        let checksum_offset = page.len();
        page.extend_from_slice(&0u32.to_le_bytes()); // A placeholder for the checksum.
        page.push(segment_table.len() as u8);
        page.extend_from_slice(&segment_table);
        for segment in segments {
            page.extend_from_slice(segment);
        }

        let checksum = crc32_ogg(&page);
        page[checksum_offset..checksum_offset + 4].copy_from_slice(&checksum.to_le_bytes());
        page
    }

    /// The final granule position is the last one that was really written.
    /// A last page on which no packet finishes carries `-1`.
    /// The value `-1` means "no position", and it is not a position.
    #[test]
    fn demux_reports_the_last_real_granule_position() {
        let full_segment = [7u8; 255];
        let mut data = build_page_with_granule(1, 0, false, 1234, &[b"abc"]);
        // A packet starts here but does not finish, so there is no granule position.
        data.extend(build_page_with_granule(1, 1, false, -1, &[&full_segment]));
        data.extend(build_page_with_granule(1, 2, true, 5678, &[b"end"]));
        // This is a page from another logical stream, and it does not count.
        data.extend(build_page_with_granule(2, 0, false, 9999, &[b"other"]));

        let stream = demux(&data).expect("should demux");
        assert_eq!(stream.packets.len(), 2);
        assert_eq!(stream.final_granule_position, Some(5678));
    }

    #[test]
    fn demux_reports_no_granule_position_when_no_page_carries_one() {
        let data = build_page_with_granule(1, 0, false, -1, &[b"abc"]);
        let stream = demux(&data).expect("should demux");
        assert_eq!(stream.final_granule_position, None);
    }

    #[test]
    fn crc32_of_empty_data_is_zero() {
        assert_eq!(crc32_ogg(&[]), 0);
    }

    #[test]
    fn crc32_changes_with_the_data() {
        assert_ne!(crc32_ogg(b"abc"), crc32_ogg(b"abd"));
    }

    #[test]
    fn parses_a_single_page_into_its_segments_worth_of_packets() {
        let page = build_page(1, 0, false, &[b"hello", b"world"]);
        let packets = packets(&page).expect("should parse");
        assert_eq!(packets, vec![b"hello".to_vec(), b"world".to_vec()]);
    }

    #[test]
    fn a_packet_spanning_two_pages_is_reassembled_whole() {
        // A 255-byte segment that is the *only* segment in a page is therefore also the *last* segment in that page.
        // This means "this packet is not finished yet".
        // The next page (continued=true) gives the rest.
        let first_part = vec![0xabu8; 255];
        let second_part = b"end".to_vec();
        let page1 = build_page(7, 0, false, &[&first_part]);
        let page2 = build_page(7, 1, true, &[&second_part]);

        let mut data = page1;
        data.extend_from_slice(&page2);

        let packets = packets(&data).expect("should parse");
        assert_eq!(packets.len(), 1);
        let mut expected = first_part;
        expected.extend_from_slice(b"end");
        assert_eq!(packets[0], expected);
    }

    #[test]
    fn pages_from_a_different_serial_number_are_skipped() {
        let page1 = build_page(1, 0, false, &[b"mine"]);
        let page2 = build_page(2, 0, false, &[b"not mine"]);
        let page3 = build_page(1, 1, false, &[b"mine too"]);

        let mut data = page1;
        data.extend_from_slice(&page2);
        data.extend_from_slice(&page3);

        let packets = packets(&data).expect("should parse");
        assert_eq!(packets, vec![b"mine".to_vec(), b"mine too".to_vec()]);
    }

    #[test]
    fn rejects_a_page_missing_the_capture_pattern() {
        let Err(err) = parse_page(b"NOPE", 0) else {
            panic!("expected an error");
        };
        assert_eq!(err, AudioError::NotOgg);
    }

    #[test]
    fn rejects_a_page_with_a_corrupted_checksum() {
        let mut page = build_page(1, 0, false, &[b"data"]);
        let last = page.len() - 1;
        page[last] ^= 0xff; // Flip bits in the segment data, so the checksum is no longer correct.
        let err = packets(&page).unwrap_err();
        assert_eq!(err, AudioError::BadPageChecksum { sequence_number: 0 });
    }

    #[test]
    fn rejects_a_continued_flag_with_nothing_pending() {
        // The page says that it continues a packet, but no earlier page left a packet in progress.
        let page = build_page(1, 0, true, &[b"orphan"]);
        let err = packets(&page).unwrap_err();
        assert_eq!(
            err,
            AudioError::MalformedOggPage(
                "page's continued-packet flag disagrees with whether a packet was left in progress"
            )
        );
    }

    #[test]
    fn rejects_a_stream_truncated_mid_packet() {
        // A full 255-byte segment with nothing after it.
        // The packet has no end when the stream ends.
        let page = build_page(1, 0, false, &[&vec![0u8; 255]]);
        let err = packets(&page).unwrap_err();
        assert_eq!(
            err,
            AudioError::MalformedOggPage(
                "stream ended with a packet left unterminated (truncated file?)"
            )
        );
    }
}
