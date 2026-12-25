// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
// If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! A cursor that reads the bytes of a Vorbis packet bit by bit.
//! `crate::reader::Reader` is different: it reads whole bytes and words for the WAV and Ogg container formats, which are aligned on bytes.
//! Vorbis packs almost every field bit by bit, with no alignment guarantee at all.
//! The reader takes the bits **LSB-first** within each byte.
//! The first bit that is read from a packet is bit 0 (the least significant bit) of its first byte, then bit 1, and so on up to bit 7, then bit 0 of the second byte, and so on.
//! This one detail is very important.
//! If the order is reversed, every field after it decodes to wrong values, but the decoder still "runs" without an error.

use crate::error::AudioError;

pub struct BitReader<'a> {
    data: &'a [u8],
    /// The position of the next bit to read, counted in bits from the start of `data`.
    position: u64,
}

impl<'a> BitReader<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        Self { data, position: 0 }
    }

    /// Returns the next 32 bits and does not move past them.
    /// The first bit in reading order is bit 0 of the result.
    /// The bits after the end of the packet are zero.
    pub fn peek(&self) -> u32 {
        let start = usize::try_from(self.position / 8).unwrap_or(usize::MAX);
        let rest = self.data.get(start..).unwrap_or(&[]);
        // Eight bytes hold the 32 bits wherever these bits start in the first byte.
        let bytes = match rest.first_chunk::<8>() {
            Some(bytes) => *bytes,
            None => {
                let mut bytes = [0; 8];
                bytes[..rest.len()].copy_from_slice(rest);
                bytes
            }
        };
        (u64::from_le_bytes(bytes) >> (self.position % 8)) as u32
    }

    /// Moves past the next `n` bits.
    /// If the packet has fewer bits than this, the reader moves to the end of the packet and returns an error.
    pub fn skip(&mut self, n: u32) -> Result<(), AudioError> {
        let end = self.data.len() as u64 * 8;
        self.position += u64::from(n);
        if self.position > end {
            self.position = end;
            return Err(AudioError::UnexpectedEof {
                at: self.data.len(),
                needed: 1,
                len: self.data.len(),
            });
        }
        Ok(())
    }

    pub fn read_bit(&mut self) -> Result<bool, AudioError> {
        Ok(self.read(1)? != 0)
    }

    /// Reads `n` (0..=32) bits and builds an integer from them, least significant bit first.
    /// The first bit that is read becomes bit 0 of the result.
    /// Every field of several bits in the Vorbis specification is defined in this way.
    pub fn read(&mut self, n: u32) -> Result<u32, AudioError> {
        debug_assert!(n <= 32, "read() only supports up to 32 bits at once");
        let bits = self.peek();
        self.skip(n)?;
        Ok((u64::from(bits) & ((1 << n) - 1)) as u32)
    }
}

/// The number of bits that are needed to represent `x` distinct values as an unsigned integer, which is `ceil(log2(x))`.
/// But the `ilog` of Vorbis is defined a little differently from a plain log2.
/// `ilog(0) = 0`, and for other values `ilog(x)` is "the position of the highest set bit, 1-indexed" (`ilog(1) = 1`, `ilog(2) = 2`, `ilog(4) = 3`).
/// The setup header uses this function in many places to give a size to fields whose width depends on a count that was read earlier.
/// For example, the setup header uses `ilog(codebook_entries - 1)` bits to number the codebook entries.
/// This function copies the definition exactly, and does not approximate it with another form of `u32::BITS - leading_zeros()`.
/// An error of one in this value makes every later bit read misaligned, without any error message.
pub fn ilog(x: u32) -> u32 {
    32 - x.leading_zeros()
}

/// The writer that matches [`BitReader`], for tests only.
/// The writer is also LSB-first, to match the reader.
/// Every Vorbis structure after the identification header (codebooks, floors, residues) is packed bit by bit, with no byte alignment at all.
/// The identification header is different.
/// So from this point it is no longer practical to build test data by hand one byte at a time, as the tests of `wav`/`ogg` do.
/// The writer is `pub(crate)` and not private to one test module, so that the test modules of `codebook.rs`/`floor.rs`/`residue.rs` can all share it.
#[cfg(test)]
pub(crate) struct BitWriter {
    bytes: Vec<u8>,
    bit_pos: u32,
}

#[cfg(test)]
impl BitWriter {
    pub(crate) fn new() -> Self {
        Self {
            bytes: Vec::new(),
            bit_pos: 0,
        }
    }

    pub(crate) fn write_bit(&mut self, bit: bool) {
        if self.bit_pos == 0 {
            self.bytes.push(0);
        }
        if bit {
            *self.bytes.last_mut().unwrap() |= 1 << self.bit_pos;
        }
        self.bit_pos = (self.bit_pos + 1) % 8;
    }

    /// Writes the low `n` bits of `value`, least significant bit first.
    /// This is the exact inverse of [`BitReader::read`].
    pub(crate) fn write(&mut self, value: u32, n: u32) {
        for i in 0..n {
            self.write_bit((value >> i) & 1 != 0);
        }
    }

    pub(crate) fn finish(self) -> Vec<u8> {
        self.bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bitwriter_and_bitreader_round_trip_arbitrary_field_widths() {
        let mut w = BitWriter::new();
        w.write(0b101, 3);
        w.write(0xabcd, 16);
        w.write(1, 1);
        w.write(0x7f, 7);
        let data = w.finish();

        let mut r = BitReader::new(&data);
        assert_eq!(r.read(3).unwrap(), 0b101);
        assert_eq!(r.read(16).unwrap(), 0xabcd);
        assert_eq!(r.read(1).unwrap(), 1);
        assert_eq!(r.read(7).unwrap(), 0x7f);
    }

    #[test]
    fn reads_bits_least_significant_first_within_a_byte() {
        // 0b1011_0010 -> bit0=0, bit1=1, bit2=0, bit3=0, bit4=1, bit5=1, bit6=0, bit7=1
        let data = [0b1011_0010u8];
        let mut r = BitReader::new(&data);
        let bits: Vec<bool> = (0..8).map(|_| r.read_bit().unwrap()).collect();
        assert_eq!(
            bits,
            vec![false, true, false, false, true, true, false, true]
        );
    }

    #[test]
    fn read_assembles_multiple_bits_lsb_first() {
        // The first 4 bits of 0b0000_1101 are 1,0,1,1 (LSB first), so the value is 0b1101 = 13.
        let data = [0b0000_1101u8];
        let mut r = BitReader::new(&data);
        assert_eq!(r.read(4).unwrap(), 0b1101);
    }

    #[test]
    fn read_can_cross_a_byte_boundary() {
        // The 12 bits cover two bytes: the low byte 0xff, and the high nibble 0x0a of the second byte, so the value is 0xaff.
        let data = [0xffu8, 0x0a];
        let mut r = BitReader::new(&data);
        assert_eq!(r.read(12).unwrap(), 0xaff);
    }

    #[test]
    fn reading_zero_bits_returns_zero_without_consuming_anything() {
        let data = [0xffu8];
        let mut r = BitReader::new(&data);
        assert_eq!(r.read(0).unwrap(), 0);
        // All 8 bits are still there to read, and after that there are no more bits.
        assert_eq!(r.read(8).unwrap(), 0xff);
        assert!(r.read_bit().is_err());
    }

    #[test]
    fn reading_past_the_end_is_an_error() {
        let data = [0xffu8];
        let mut r = BitReader::new(&data);
        r.read(8).unwrap();
        let err = r.read_bit().unwrap_err();
        assert_eq!(
            err,
            AudioError::UnexpectedEof {
                at: 1,
                needed: 1,
                len: 1
            }
        );
    }

    #[test]
    fn a_read_at_any_place_and_of_any_width_gives_the_bits_one_by_one() {
        // More than eight bytes, so that both ways to look at the next bits are used.
        let data: Vec<u8> = (0..13u32).map(|i| (i * 167 + 59) as u8).collect();
        let bit = |at: usize| u32::from(data[at / 8] >> (at % 8)) & 1;
        let total = data.len() * 8;
        for start in 0..=total {
            for n in 0..=32usize {
                let mut r = BitReader::new(&data);
                for _ in 0..start {
                    r.read_bit().unwrap();
                }
                let there = n.min(total - start);
                let expected = (0..there).fold(0, |value, i| value | bit(start + i) << i);
                let peeked = u64::from(r.peek()) & ((1 << n) - 1);
                assert_eq!(peeked, u64::from(expected), "{n} bits at {start}");
                if there == n {
                    assert_eq!(r.read(n as u32).unwrap(), expected);
                    assert_eq!(r.position, (start + n) as u64);
                } else {
                    // A read that fails uses up what is left of the packet.
                    assert!(r.read(n as u32).is_err());
                    assert_eq!(r.position, total as u64);
                }
            }
        }
    }

    #[test]
    fn ilog_matches_the_spec_definition() {
        assert_eq!(ilog(0), 0);
        assert_eq!(ilog(1), 1);
        assert_eq!(ilog(2), 2);
        assert_eq!(ilog(3), 2);
        assert_eq!(ilog(4), 3);
        assert_eq!(ilog(7), 3);
        assert_eq!(ilog(8), 4);
    }
}
