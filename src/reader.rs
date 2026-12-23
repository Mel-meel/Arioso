// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
// If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

use crate::error::AudioError;

/// A cursor over a byte slice, with little-endian reads (WAV and OGG are both little-endian).
/// The bounds checks return a proper [`AudioError`] and do not panic.
/// Audio files are untrusted input, and this crate must never crash on them.
pub struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    pub fn position(&self) -> usize {
        self.pos
    }

    pub fn seek(&mut self, pos: usize) {
        self.pos = pos;
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], AudioError> {
        if self.pos + n > self.data.len() {
            return Err(AudioError::UnexpectedEof {
                at: self.pos,
                needed: n,
                len: self.data.len(),
            });
        }
        let slice = &self.data[self.pos..self.pos + n];
        self.pos += n;
        Ok(slice)
    }

    pub fn u8(&mut self) -> Result<u8, AudioError> {
        Ok(self.take(1)?[0])
    }

    pub fn u16(&mut self) -> Result<u16, AudioError> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    pub fn u32(&mut self) -> Result<u32, AudioError> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    /// The headers of Ogg pages carry the granule position as a signed 64-bit LE field.
    /// The value `-1` means "no packets finish on this page".
    pub fn i64(&mut self) -> Result<i64, AudioError> {
        let b = self.take(8)?;
        Ok(i64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    pub fn bytes(&mut self, n: usize) -> Result<&'a [u8], AudioError> {
        self.take(n)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_little_endian_integers_of_every_width_in_sequence() {
        let data = [0x99, 0x34, 0x12, 0x9a, 0xbc, 0xde, 0xf0];
        let mut r = Reader::new(&data);
        assert_eq!(r.u8().unwrap(), 0x99);
        assert_eq!(r.u16().unwrap(), 0x1234);
        assert_eq!(r.u32().unwrap(), 0xf0debc9a);
    }

    #[test]
    fn i64_reads_eight_little_endian_bytes_signed() {
        let data = (-1i64).to_le_bytes();
        let mut r = Reader::new(&data);
        assert_eq!(r.i64().unwrap(), -1);
    }

    #[test]
    fn position_advances_by_exactly_how_much_was_read() {
        let data = [0u8; 8];
        let mut r = Reader::new(&data);
        assert_eq!(r.position(), 0);
        r.u16().unwrap();
        assert_eq!(r.position(), 2);
        r.bytes(5).unwrap();
        assert_eq!(r.position(), 7);
    }

    #[test]
    fn seek_jumps_to_an_arbitrary_position() {
        let data = [0xaa, 0xbb, 0xcc, 0xdd];
        let mut r = Reader::new(&data);
        r.seek(2);
        assert_eq!(r.bytes(1).unwrap(), [0xcc]);
    }

    #[test]
    fn reads_past_the_end_return_an_eof_error_without_advancing_position() {
        let data = [0x01, 0x02];
        let mut r = Reader::new(&data);
        r.seek(1);
        let err = r.u16().unwrap_err();
        assert_eq!(
            err,
            AudioError::UnexpectedEof {
                at: 1,
                needed: 2,
                len: 2
            }
        );
        assert_eq!(r.position(), 1);
    }
}
