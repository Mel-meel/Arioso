// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
// If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Parses and decodes a codebook.
//! The setup header can hold many codebooks.
//! A codebook is the one building block that Vorbis uses everywhere.
//! A codebook is a canonical Huffman code over `entries` symbols.
//! A codebook can also have a vector-quantization lookup table: `entries` real-valued vectors of `dimensions` values each.
//! With this table, one Huffman-decoded symbol can stand for a whole vector and not only for a scalar.
//! Floor curves, residue partitions, and the VQ tables of this file all read through the same [`Codebook::decode_scalar`]/[`Codebook::decode_vector`].
//!
//! The bits of a codeword make a number **most-significant-bit first**: each bit that comes from the stream goes below the bits before it (`code = (code << 1) | bit`).
//! The decoder does not collect them one at a time: it looks at the next bits of the stream together, and a table says which codeword they start with (see `Huffman`).
//! This is *not* the same convention that `BitReader::read` uses for ordinary fields of several bits (least-significant-bit first).
//! Both conventions are correct, for different reasons.
//! The bits of a plain field were written in a fixed, known order, and the decoder only needs to put them together again.
//! The whole *point* of a prefix code is that no codeword is a bit-for-bit prefix of another codeword when the bits are read in stream order.
//! This is only true when a canonical code is collected MSB-first.
//! If the order is reversed, the decoder still "runs", because every codeword length still exists somewhere in the lookup.
//! But the decoder then decodes every symbol wrong, without any error.

use super::bitreader::{BitReader, ilog};
use crate::error::AudioError;

pub const TOO_MANY_VALUES: &str = "the codebooks hold more than any encoder writes";

const SYNC_PATTERN: u32 = 0x0056_4342;

/// The most values that the codebooks of one stream hold together, where each entry counts for one value or for each of its dimensions.
/// The codebooks of the libvorbis streams that were measured, from 8 kHz to 192 kHz, hold 64 000 values at most.
/// A few bytes can name millions of entries, and a header can name 256 codebooks.
/// Without this limit, a header of three kilobytes would take gigabytes of memory and minutes of time.
pub const MAX_CODEBOOK_VALUES: usize = 1 << 20;

#[derive(Debug)]
pub struct Codebook {
    /// What this codebook counts for (see [`MAX_CODEBOOK_VALUES`]).
    pub values: usize,
    pub dimensions: usize,
    huffman: Huffman,
    /// The VQ lookup table, with one real-valued vector of `dimensions` values per entry, one after another, if this codebook has one (`lookup_type` 1 or 2 in the bitstream).
    /// The value is `None` for a codebook that is used only for entropy coding (residue partition classification, floor class assignment).
    /// Such a codebook never has a VQ lookup table.
    vq_lookup: Option<Vec<f32>>,
}

impl Codebook {
    pub fn parse(r: &mut BitReader) -> Result<Self, AudioError> {
        let sync = r.read(24)?;
        if sync != SYNC_PATTERN {
            return Err(AudioError::MalformedVorbisHeader(
                "codebook sync pattern mismatch",
            ));
        }
        let dimensions = r.read(16)? as usize;
        let entries = r.read(24)? as usize;
        // This is the same plausibility limit that libvorbis applies (`vorbis_staticbook_unpack`).
        // Both fields are free bit patterns, and a VQ table is built from their product.
        // Without this limit, a corrupt header could ask for terabytes.
        if ilog(dimensions as u32) + ilog(entries as u32) > 24 {
            return Err(AudioError::MalformedVorbisHeader(
                "codebook dimensions x entries is implausibly large",
            ));
        }
        let values = entries * dimensions.max(1);
        if values > MAX_CODEBOOK_VALUES {
            return Err(AudioError::MalformedVorbisHeader(TOO_MANY_VALUES));
        }
        let ordered = r.read_bit()?;

        let mut lengths: Vec<Option<u8>> = vec![None; entries];
        if !ordered {
            // A dense (non-sparse) codebook has no "used" bit per entry at all.
            // Every entry simply gets a 5-bit length.
            // Only a sparse codebook (with this flag set) has entries that can be completely absent.
            // The "used" bit of each entry decides this.
            let sparse = r.read_bit()?;
            for length_slot in lengths.iter_mut() {
                if sparse {
                    if r.read_bit()? {
                        *length_slot = Some(r.read(5)? as u8 + 1);
                    }
                } else {
                    *length_slot = Some(r.read(5)? as u8 + 1);
                }
            }
        } else {
            let mut current_entry = 0usize;
            let mut current_length = r.read(5)? as u8 + 1;
            while current_entry < entries {
                // Each run is one bit longer than the run before.
                // Nothing in the syntax of the list stops the length at 32.
                // 32 bits is the longest codeword that exists, and it is also as far as the per-length markers of `assign_codewords` go.
                // libvorbis rejects the same thing (`vorbis_staticbook_unpack`).
                if current_length > 32 {
                    return Err(AudioError::MalformedVorbisHeader(
                        "codebook ordered length list runs past 32-bit codewords",
                    ));
                }
                let remaining = (entries - current_entry) as u32;
                let number = r.read(ilog(remaining))? as usize;
                if current_entry + number > entries {
                    return Err(AudioError::MalformedVorbisHeader(
                        "codebook ordered length list overflows the entry count",
                    ));
                }
                for slot in &mut lengths[current_entry..current_entry + number] {
                    *slot = Some(current_length);
                }
                current_entry += number;
                current_length += 1;
            }
        }

        let huffman = Huffman::new(&lengths)?;

        let lookup_type = r.read(4)?;
        let vq_lookup = match lookup_type {
            0 => None,
            1 => Some(parse_lookup_type1(r, entries, dimensions)?),
            2 => Some(parse_lookup_type2(r, entries, dimensions)?),
            _ => {
                return Err(AudioError::UnsupportedVorbisFeature(
                    "codebook lookup type must be 0, 1, or 2",
                ));
            }
        };

        Ok(Codebook {
            values,
            dimensions,
            huffman,
            vq_lookup,
        })
    }

    /// Reads one Huffman-coded value (an entry index) from `r`.
    pub fn decode_scalar(&self, r: &mut BitReader) -> Result<usize, AudioError> {
        self.huffman.decode(r)
    }

    /// Reads one Huffman-coded value and returns its VQ lookup vector (`dimensions` values).
    pub fn decode_vector(&self, r: &mut BitReader) -> Result<&[f32], AudioError> {
        let entry = self.decode_scalar(r)?;
        self.vq_lookup
            .as_ref()
            .map(|table| &table[entry * self.dimensions..][..self.dimensions])
            .ok_or(AudioError::MalformedVorbisHeader(
                "codebook has no VQ lookup table",
            ))
    }
}

/// The most bits that the table of [`Huffman`] looks at in one step.
/// A real codebook has few codewords that are longer than this, and these codewords are the rare ones.
/// A larger table would hold more codewords, but it would no longer fit in the fastest memory of the processor.
const TABLE_BITS: u32 = 10;

/// The number of low bits that hold the length of the codeword in a slot of the table of [`Huffman`].
/// A length is at most 32, and the index of an entry is below 2^24, so the two fit in 32 bits.
const LENGTH_BITS: u32 = 6;

/// A Huffman code, in a form that decodes a codeword without reading its bits one at a time.
#[derive(Debug)]
struct Huffman {
    /// For each value of the next bits of the stream, the codeword that these bits start with.
    /// The first bit in reading order is bit 0 of the index, as [`BitReader::peek`] gives it.
    /// A slot holds `entry << LENGTH_BITS | length`.
    /// A slot is zero when no codeword is short enough to be known from these bits alone.
    table: Vec<u32>,
    /// The codewords that are longer than the table can hold: the codeword, its length and its entry.
    /// The first bit of the codeword is the highest bit of the number, whatever the length is.
    /// The list is in the order of these numbers.
    /// No codeword is the start of another one, so only the last codeword that is not above the bits of the stream can match them.
    long: Vec<(u32, u32, u32)>,
}

impl Huffman {
    /// Builds the code from the length of the codeword of each entry (see [`assign_codewords`]).
    fn new(lengths: &[Option<u8>]) -> Result<Self, AudioError> {
        let codewords = assign_codewords(lengths)?;
        let longest = lengths.iter().flatten().copied().max().unwrap_or(0);
        let bits = u32::from(longest).min(TABLE_BITS);
        let mut table = vec![0; 1 << bits];
        let mut long = Vec::new();
        for (entry, (length, codeword)) in lengths.iter().zip(codewords).enumerate() {
            let Some(length) = length.map(u32::from) else {
                continue;
            };
            let entry = entry as u32;
            // Move the first bit of the codeword to the highest bit.
            let codeword = codeword << (32 - length);
            if length > bits {
                long.push((codeword, length, entry));
                continue;
            }
            // Every index that starts with the codeword, whatever the bits after it are.
            let first = codeword.reverse_bits() as usize;
            for slot in table.iter_mut().skip(first).step_by(1 << length) {
                *slot = entry << LENGTH_BITS | length;
            }
        }
        long.sort_unstable();
        Ok(Self { table, long })
    }

    /// Reads one codeword from `r`, and returns its entry.
    fn decode(&self, r: &mut BitReader) -> Result<usize, AudioError> {
        let bits = r.peek();
        // The number of slots is a power of two.
        let slot = self.table[bits as usize & (self.table.len() - 1)];
        if slot == 0 {
            return self.decode_long(r, bits);
        }
        // The bits after the end of the packet look like zeros, so a codeword can seem to be there when it is not whole.
        // Then `skip` says that the packet is at its end.
        r.skip(slot & ((1 << LENGTH_BITS) - 1))?;
        Ok((slot >> LENGTH_BITS) as usize)
    }

    /// Reads a codeword that the table does not hold.
    /// `bits` holds the next bits of `r`.
    #[cold]
    fn decode_long(&self, r: &mut BitReader, bits: u32) -> Result<usize, AudioError> {
        let bits = bits.reverse_bits();
        let after = self
            .long
            .partition_point(|&(codeword, ..)| codeword <= bits);
        if let Some(&(codeword, length, entry)) = self.long[..after].last() {
            if (codeword ^ bits) >> (32 - length) == 0 {
                r.skip(length)?;
                return Ok(entry as usize);
            }
        }
        // No codeword starts with these bits.
        // If the packet ends before the longest codeword that can exist, the end of the packet is the reason.
        r.skip(32)?;
        Err(AudioError::MalformedVorbisHeader(
            "no Huffman codeword matched (corrupt stream or codebook)",
        ))
    }
}

/// Gives each entry its codeword in a canonical Huffman code, from a list of codeword lengths (one per entry, `None` for an unused entry).
/// A codeword of `length` bits is in the low `length` bits of its number, and the first bit in reading order is the highest of them.
/// The value for an unused entry means nothing.
/// This is **not** the textbook DEFLATE/RFC-1951 construction, which assigns codes one length group after the other, shortest first.
/// An earlier version of this function used the textbook construction.
/// The textbook construction produces a perfectly *valid* prefix code (the equality of Kraft holds), but not the *same* code that a real Vorbis encoder assigns.
/// The reference builder of libvorbis (`_make_words` in `sharedbook.c`) claims tree nodes strictly in **entry index order**, not grouped by length.
/// This was found by a bit-for-bit comparison with a libvorbis 1.3.4 that was built locally with added instrumentation.
/// This mismatch was the real cause of every later decode going wrong.
///
/// The algorithm walks the entries in order, and keeps one "next free node" marker per depth (`marker[length]`).
/// An entry claims `marker[length]` as its codeword, and then this claim must spread to other markers.
/// First, the markers of the chain of parents move past the subtree that is now taken.
/// This is the `j` loop, and it matches the part of `_make_words` that says "look to see if the next shorter marker points to the node above".
/// Second, any *longer* marker that was hanging from the newly claimed node gets a new parent: the node that the marker of this entry just moved to.
/// This is the second loop, "prune the tree".
/// The result is that an earlier, longer codeword can force a later, shorter codeword to a higher value than a simple assignment grouped by length would give.
/// This happens whenever the subtree claim of the earlier entry blocks the slot that the shorter code would normally take.
///
/// Lengths that ask for more codewords than a binary tree has room for (for example, three codewords of one bit) are an error, as they are in `_make_words`.
/// There is no code to build, and each entry past the capacity of the tree would receive a "codeword" that is wider than its own length.
/// This check is also what stops a header of a few bytes from becoming a table of millions of codewords.
/// Such a header holds an ordered list that gives the same short length to millions of entries.
fn assign_codewords(lengths: &[Option<u8>]) -> Result<Vec<u32>, AudioError> {
    let mut marker = [0u32; 33];
    let mut codeword = vec![0u32; lengths.len()];

    for (i, length) in lengths.iter().enumerate() {
        let Some(length) = *length else { continue };
        let length = length as usize;
        let entry = marker[length];
        // The marker has gone past the end of its level, so every node of that level is taken.
        // At 32 bits, the level is as wide as the marker itself, so going past the end cannot be seen.
        // It also cannot be reached, because there are at most 2^24 entries.
        if length < 32 && entry >> length != 0 {
            return Err(AudioError::MalformedVorbisHeader(
                "codebook codeword lengths ask for more codewords than a tree holds",
            ));
        }
        codeword[i] = entry;

        let mut j = length;
        loop {
            if j == 0 {
                break;
            }
            if marker[j] & 1 != 0 {
                if j == 1 {
                    marker[1] += 1;
                } else {
                    marker[j] = marker[j - 1] << 1;
                }
                break;
            }
            marker[j] += 1;
            j -= 1;
        }

        let mut claimed = entry;
        let mut j = length + 1;
        while j < 33 && (marker[j] >> 1) == claimed {
            claimed = marker[j];
            marker[j] = marker[j - 1] << 1;
            j += 1;
        }
    }

    Ok(codeword)
}

/// Decodes the packed 32-bit float format that Vorbis uses for the bounds of a VQ lookup table (`codebook_minimum_value`/`codebook_delta_value`).
/// This format is *not* IEEE-754.
/// The format has a sign (bit 31), a 10-bit exponent (bits 21-30), and a 21-bit mantissa (bits 0-20).
/// The value is `(sign ? -1 : 1) * mantissa * 2^(exponent - 788)`.
/// The exponent bias of 788 is a fixed constant of the specification, and it is not computed from anything.
fn float32_unpack(x: u32) -> f32 {
    let mantissa = (x & 0x1f_ffff) as i64;
    let sign = x & 0x8000_0000 != 0;
    let exponent = ((x & 0x7fe0_0000) >> 21) as i32;
    let mantissa = if sign { -mantissa } else { mantissa };
    (mantissa as f64 * 2f64.powi(exponent - 788)) as f32
}

/// Lookup type 1 is a "lattice" VQ table.
/// The vectors are `dimensions`-long, and they are built from a *shared* 1-D list of scalar multiplicands, by a mixed-radix decomposition of the entry index.
/// The table does not store each vector explicitly.
/// For lookup type 1, the number of distinct multiplicand values to read is the largest `vals` such that `vals^dimensions <= entries < (vals+1)^dimensions`.
/// The function finds this number by a search that starts from a floating-point estimate, and not by a closed formula.
/// The reason is that the estimate can be wrong by one because floats are not exact, and the reference decoder corrects itself in the same way.
fn book_maptype1_quantvals(entries: usize, dimensions: usize) -> usize {
    if dimensions == 0 {
        return 0;
    }
    let mut vals = (entries as f64).powf(1.0 / dimensions as f64).floor() as i64;
    if vals < 1 {
        vals = 1;
    }
    loop {
        let mut acc: i64 = 1;
        let mut acc1: i64 = 1;
        for _ in 0..dimensions {
            acc = acc.saturating_mul(vals);
            acc1 = acc1.saturating_mul(vals + 1);
        }
        if acc <= entries as i64 && acc1 > entries as i64 {
            return vals as usize;
        } else if acc > entries as i64 {
            vals -= 1;
        } else {
            vals += 1;
        }
    }
}

fn parse_lookup_type1(
    r: &mut BitReader,
    entries: usize,
    dimensions: usize,
) -> Result<Vec<f32>, AudioError> {
    let minimum_value = float32_unpack(r.read(32)?);
    let delta_value = float32_unpack(r.read(32)?);
    let value_bits = r.read(4)? + 1;
    let sequence_p = r.read_bit()?;

    let quantvals = book_maptype1_quantvals(entries, dimensions);
    let mut raw_multiplicands = Vec::with_capacity(quantvals);
    for _ in 0..quantvals {
        raw_multiplicands.push(r.read(value_bits)?);
    }

    let mut vectors = Vec::with_capacity(entries * dimensions);
    for entry in 0..entries {
        let mut last = 0.0f32;
        let mut index_divisor = 1usize;
        for _ in 0..dimensions {
            let multiplicand_index = if quantvals == 0 {
                0
            } else {
                (entry / index_divisor) % quantvals
            };
            let mut value =
                raw_multiplicands[multiplicand_index] as f32 * delta_value + minimum_value;
            if sequence_p {
                value += last;
                last = value;
            }
            vectors.push(finite_lookup_value(value)?);
            index_divisor *= quantvals.max(1);
        }
    }
    Ok(vectors)
}

/// Lookup type 2 stores the vector of each entry *explicitly* (there is no shared lattice).
/// There are `entries * dimensions` multiplicands in total, one per (entry, dimension) pair, in that order.
fn parse_lookup_type2(
    r: &mut BitReader,
    entries: usize,
    dimensions: usize,
) -> Result<Vec<f32>, AudioError> {
    let minimum_value = float32_unpack(r.read(32)?);
    let delta_value = float32_unpack(r.read(32)?);
    let value_bits = r.read(4)? + 1;
    let sequence_p = r.read_bit()?;

    let lookup_values = entries * dimensions;
    // The vector is deliberately not given a size in advance from the count in the header.
    // With a corrupt count, the reader reaches the end of the packet long before the memory runs out.
    let mut raw_multiplicands = Vec::new();
    for _ in 0..lookup_values {
        raw_multiplicands.push(r.read(value_bits)?);
    }

    let mut vectors = Vec::with_capacity(entries * dimensions);
    for entry in 0..entries {
        let mut last = 0.0f32;
        for d in 0..dimensions {
            let mut value =
                raw_multiplicands[entry * dimensions + d] as f32 * delta_value + minimum_value;
            if sequence_p {
                value += last;
                last = value;
            }
            vectors.push(finite_lookup_value(value)?);
        }
    }
    Ok(vectors)
}

/// A value of a VQ table, which is refused if it is not a finite number.
/// The float format of the header reaches 2^256, which is more than an `f32` can hold.
/// So the bounds of a table can unpack to an infinity.
/// Every block that is built from such a table would decode to NaN, with no error anywhere.
fn finite_lookup_value(value: f32) -> Result<f32, AudioError> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(AudioError::MalformedVorbisHeader(
            "codebook lookup table holds a value that is not a finite number",
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::super::bitreader::BitWriter;
    use super::*;
    use std::collections::HashMap;

    #[test]
    fn float32_unpack_of_zero_is_zero() {
        assert_eq!(float32_unpack(0), 0.0);
    }

    #[test]
    fn float32_unpack_matches_a_hand_computed_value() {
        // mantissa=1, exponent=788 (the bias), sign=0 -> 1 * 2^0 = 1.0.
        let encoded = (788u32 << 21) | 1;
        assert!((float32_unpack(encoded) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn float32_unpack_honors_the_sign_bit() {
        let encoded = 0x8000_0000 | (788u32 << 21) | 1;
        assert!((float32_unpack(encoded) - (-1.0)).abs() < 1e-6);
    }

    #[test]
    fn codewords_match_libvorbis_entry_order_tree_claiming() {
        // This is an example with 4 symbols and the lengths [2, 1, 3, 3], traced by hand against `_make_words` in `sharedbook.c`.
        // Entry 0 (length 2) claims the tree first (index order, not length order) and takes "00".
        // Entry 1 (length 1) would normally want "0", but entry 0 just claimed the subtree of that slot.
        // So the marker of entry 1 has already moved past that slot, and this forces "1".
        // Entries 2 and 3 (length 3) share the two remaining leaves under "01": "010" and "011".
        // This is *not* the result of the simple textbook construction grouped by length, which would be 10/0/110/111.
        // The difference between the two results is exactly the bug that this test now protects against.
        let lengths = vec![Some(2), Some(1), Some(3), Some(3)];
        let codewords = assign_codewords(&lengths).expect("a full tree, not an overfull one");
        assert_eq!(codewords, [0b00, 0b1, 0b010, 0b011]);
    }

    /// Reads one codeword of `code` from `r`, one bit at a time, straight from the definition of a prefix code.
    /// This is the reference for [`Huffman::decode`].
    fn decode_bit_by_bit(
        code: &HashMap<(u32, u32), usize>,
        r: &mut BitReader,
    ) -> Result<usize, AudioError> {
        let mut codeword = 0;
        for length in 1..=32 {
            codeword = codeword << 1 | u32::from(r.read_bit()?);
            if let Some(&entry) = code.get(&(length, codeword)) {
                return Ok(entry);
            }
        }
        Err(AudioError::MalformedVorbisHeader(
            "no Huffman codeword matched (corrupt stream or codebook)",
        ))
    }

    #[test]
    fn a_codeword_decodes_as_when_its_bits_are_read_one_at_a_time() {
        // Numbers that look random and are the same at every run.
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut random = |below: u32| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            ((state >> 32) % u64::from(below)) as u32
        };
        // What was seen: codewords from the table, long codewords, ends of packet, and bits that match nothing.
        let mut seen = [0; 4];
        for round in 0..300u32 {
            // Lengths up to 4, up to 14, or up to 32 bits, with some entries that are not used.
            // The entries whose codeword does not fit in the tree are left out.
            let longest = [4, 14, 32][round as usize % 3];
            let mut lengths: Vec<Option<u8>> = Vec::new();
            for _ in 0..random(200) {
                let length = (random(5) != 0).then(|| random(longest) as u8 + 1);
                lengths.push(length);
                if assign_codewords(&lengths).is_err() {
                    lengths.pop();
                }
            }
            let codewords = assign_codewords(&lengths).unwrap();
            let used = || (0..lengths.len()).filter_map(|entry| Some((entry, lengths[entry]?)));
            let reference: HashMap<(u32, u32), usize> = used()
                .map(|(entry, length)| ((u32::from(length), codewords[entry]), entry))
                .collect();
            let huffman = Huffman::new(&lengths).unwrap();

            // Each codeword one time, and then random bits.
            let mut w = BitWriter::new();
            for (entry, length) in used() {
                for bit in (0..length).rev() {
                    w.write_bit(codewords[entry] >> bit & 1 != 0);
                }
            }
            for _ in 0..random(200) {
                w.write_bit(random(2) != 0);
            }
            let packet = w.finish();
            let (mut fast, mut slow) = (BitReader::new(&packet), BitReader::new(&packet));
            loop {
                let expected = decode_bit_by_bit(&reference, &mut slow);
                assert_eq!(huffman.decode(&mut fast), expected, "{lengths:?}");
                assert_eq!(fast.peek(), slow.peek());
                match expected {
                    Ok(entry) => {
                        let is_long = lengths[entry].is_some_and(|l| u32::from(l) > TABLE_BITS);
                        seen[usize::from(is_long)] += 1;
                    }
                    Err(AudioError::UnexpectedEof { .. }) => {
                        seen[2] += 1;
                        break;
                    }
                    Err(_) => seen[3] += 1,
                }
            }
        }
        assert!(seen.iter().all(|&count| count > 100), "{seen:?}");
    }

    /// Builds a minimal, well-formed codebook (unordered lengths, `lookup_type` 0, which means no VQ table).
    /// Then checks that `decode_scalar` gives back a known sequence of entries that was encoded with the canonical codewords of `assign_codewords`.
    #[test]
    fn parses_and_decodes_an_unordered_lookup_type_0_codebook() {
        let lengths = [Some(2u8), Some(1), Some(3), Some(3)];

        let mut w = BitWriter::new();
        w.write(SYNC_PATTERN, 24);
        w.write(1, 16); // The number of dimensions.
        w.write(lengths.len() as u32, 24); // The number of entries.
        w.write(0, 1); // ordered = false.
        w.write(1, 1); // The sparse flag.
        for length in lengths.into_iter().flatten() {
            w.write(1, 1); // The used bit of this entry.
            w.write((length - 1) as u32, 5);
        }
        w.write(0, 4); // lookup_type = 0.
        let setup_bytes = w.finish();

        let mut r = BitReader::new(&setup_bytes);
        let book = Codebook::parse(&mut r).expect("should parse");

        // Now add real codeword data, and check that decode_scalar reads the data back correctly.
        // The data uses the canonical codes of libvorbis, which claim the tree in entry order, for the lengths [2,1,3,3]: entry 0 -> `00`, entry 1 -> `1`, entry 2 -> `010`, entry 3 -> `011`.
        let mut w2 = BitWriter::new();
        w2.write(0b1, 1); // Entry 1 has the codeword `1`.
        w2.write(0b00, 2); // Entry 0 has the codeword `00`, which is the same bits in both directions.
        w2.write(0b010, 3); // Entry 2 has the codeword `010`, which is the LSB-first storage of the MSB-first `010` (the same bits in both directions).
        w2.write(0b110, 3); // Entry 3 has the codeword `011`, and this is the LSB-first storage of the MSB-first `011`.
        let codeword_bytes = w2.finish();
        let mut r2 = BitReader::new(&codeword_bytes);

        assert_eq!(book.decode_scalar(&mut r2).unwrap(), 1);
        assert_eq!(book.decode_scalar(&mut r2).unwrap(), 0);
        assert_eq!(book.decode_scalar(&mut r2).unwrap(), 2);
        assert_eq!(book.decode_scalar(&mut r2).unwrap(), 3);
    }

    /// A codebook with two entries and one dimension, with a VQ table of the given lookup type.
    /// The values of the table are 0 and `delta` (in the float format of the header, see `float32_unpack`).
    fn codebook_with_a_lookup_table(lookup_type: u32, delta: u32) -> Vec<u8> {
        let mut w = BitWriter::new();
        w.write(SYNC_PATTERN, 24);
        w.write(1, 16); // The number of dimensions.
        w.write(2, 24); // The number of entries.
        w.write(0, 1); // ordered = false.
        w.write(0, 1); // sparse = false.
        w.write(0, 5); // Entry 0: length 1.
        w.write(0, 5); // Entry 1: length 1.
        w.write(lookup_type, 4);
        w.write(0, 32); // The minimum value: 0.
        w.write(delta, 32);
        w.write(0, 4); // The number of value bits, minus 1.
        w.write(0, 1); // sequence_p = false.
        w.write(0, 1); // The multiplicand of entry 0.
        w.write(1, 1); // The multiplicand of entry 1.
        w.finish()
    }

    #[test]
    fn rejects_a_lookup_table_whose_values_are_not_finite() {
        // The float format of the header has a 10-bit exponent.
        // At the largest exponent, the value is 2^235 times the mantissa, which is an infinity once it is in an `f32`.
        // Every block that was decoded with such a table came out as NaN, from a stream that "decoded" without an error.
        let one = (788 << 21) | 1;
        let past_f32 = (1023 << 21) | 1;
        for lookup_type in [1, 2] {
            let sane = codebook_with_a_lookup_table(lookup_type, one);
            let book = Codebook::parse(&mut BitReader::new(&sane)).expect("should parse");
            assert_eq!(book.vq_lookup, Some(vec![0.0, 1.0]));

            let forged = codebook_with_a_lookup_table(lookup_type, past_f32);
            assert_eq!(
                Codebook::parse(&mut BitReader::new(&forged)).err(),
                Some(AudioError::MalformedVorbisHeader(
                    "codebook lookup table holds a value that is not a finite number"
                )),
                "lookup type {lookup_type}"
            );
        }
    }

    #[test]
    fn rejects_a_bad_sync_pattern() {
        let mut w = BitWriter::new();
        w.write(0x1234, 24);
        let data = w.finish();
        let mut r = BitReader::new(&data);
        let err = Codebook::parse(&mut r).unwrap_err();
        assert_eq!(
            err,
            AudioError::MalformedVorbisHeader("codebook sync pattern mismatch")
        );
    }

    /// An ordered codebook.
    /// The length list of this codebook starts at `first_length` and gives one entry to each length from that length on.
    fn ordered_codebook_one_entry_per_length(first_length: u32, entries: u32) -> Vec<u8> {
        let mut w = BitWriter::new();
        w.write(SYNC_PATTERN, 24);
        w.write(1, 16); // The number of dimensions.
        w.write(entries, 24);
        w.write(1, 1); // ordered = true.
        w.write(first_length - 1, 5);
        for remaining in (1..=entries).rev() {
            w.write(1, ilog(remaining)); // One entry at the current length.
        }
        w.write(0, 4); // lookup_type = 0.
        w.finish()
    }

    /// The second entry here would get a 33-bit codeword.
    /// In the past, this used an index one place past the end of the markers of `assign_codewords`, and the program panicked.
    /// This happened with a setup header that is 18 bytes long.
    /// The random damage of `tests/vorbis_corruption.rs` never produced such a header.
    #[test]
    fn rejects_an_ordered_length_list_that_runs_past_32_bits() {
        let data = ordered_codebook_one_entry_per_length(32, 2);
        let err = Codebook::parse(&mut BitReader::new(&data)).unwrap_err();
        assert_eq!(
            err,
            AudioError::MalformedVorbisHeader(
                "codebook ordered length list runs past 32-bit codewords"
            )
        );
    }

    #[test]
    fn accepts_an_ordered_length_list_that_ends_on_32_bits() {
        // The length 32 itself is legal.
        // Only a length greater than 32 is refused.
        let data = ordered_codebook_one_entry_per_length(31, 2);
        Codebook::parse(&mut BitReader::new(&data)).expect("should parse");
    }

    #[test]
    fn book_maptype1_quantvals_finds_the_right_bracket() {
        // With 3 dimensions, the test wants the largest vals with vals^3 <= entries.
        // For entries=27, vals=3 exactly (3^3=27<=27, 4^3=64>27).
        assert_eq!(book_maptype1_quantvals(27, 3), 3);
        // For entries=26: 3^3=27>26, so vals must go down to 2 (2^3=8<=26, 3^3=27>26).
        assert_eq!(book_maptype1_quantvals(26, 3), 2);
    }

    #[test]
    fn parses_an_ordered_codebook_length_list() {
        let mut w = BitWriter::new();
        w.write(SYNC_PATTERN, 24);
        w.write(1, 16); // The number of dimensions.
        w.write(5, 24); // The number of entries.
        w.write(1, 1); // ordered = true.
        w.write(0, 5); // current_length starts at 1 (0 + 1).
        // One entry at each of the lengths 1, 2 and 3, then two entries at length 4.
        // This is a full tree: `0`, `10`, `110`, `1110`, `1111`.
        w.write(1, ilog(5)); // The entries at length 1 (5 remaining).
        w.write(1, ilog(4)); // The entries at length 2 (4 remaining).
        w.write(1, ilog(3)); // The entries at length 3 (3 remaining).
        w.write(2, ilog(2)); // The entries at length 4 (2 remaining).
        w.write(0, 4); // lookup_type = 0.
        let data = w.finish();

        let mut r = BitReader::new(&data);
        let book = Codebook::parse(&mut r).expect("should parse");
        // First `0`, then `1111` (the same bits in both directions), then `110`.
        // The codeword `110` is stored as `011`, because the first bit of a codeword goes in the lowest bit.
        let mut w2 = BitWriter::new();
        w2.write(0, 1);
        w2.write(0b1111, 4);
        w2.write(0b011, 3);
        let codewords = w2.finish();
        let mut r2 = BitReader::new(&codewords);
        assert_eq!(book.decode_scalar(&mut r2).unwrap(), 0);
        assert_eq!(book.decode_scalar(&mut r2).unwrap(), 4);
        assert_eq!(book.decode_scalar(&mut r2).unwrap(), 2);
    }

    #[test]
    fn rejects_codeword_lengths_that_overfill_the_tree() {
        let overfull = Err(AudioError::MalformedVorbisHeader(
            "codebook codeword lengths ask for more codewords than a tree holds",
        ));
        // There are only two one-bit codewords: `0` and `1`.
        assert_eq!(assign_codewords(&[Some(1), Some(1), Some(1)]), overfull);
        // These two codewords also leave no room below them.
        assert_eq!(assign_codewords(&[Some(1), Some(1), Some(2)]), overfull);
        // A longer codeword in first position does not create room that does not exist.
        assert_eq!(
            assign_codewords(&[Some(3), Some(1), Some(2), Some(3), Some(3)]),
            overfull
        );
        // Unused entries take no room, so this tree is only full, and not too full.
        assert!(assign_codewords(&[Some(1), None, Some(2), None, Some(2)]).is_ok());
    }

    /// In the past, twelve bytes of header became a table of a million codewords.
    /// For the largest count that the format can state, the table had sixteen million codewords, which is a few hundred megabytes.
    /// The reason is that an ordered length list names any number of entries in one field.
    #[test]
    fn a_few_bytes_cannot_claim_millions_of_codewords() {
        let entries: u32 = (1 << 20) - 1;
        let mut w = BitWriter::new();
        w.write(SYNC_PATTERN, 24);
        w.write(0, 16); // The number of dimensions.
        w.write(entries, 24);
        w.write(1, 1); // ordered = true.
        w.write(0, 5); // current_length starts at 1.
        w.write(entries, ilog(entries)); // Every entry, with a length of one bit.
        w.write(0, 4); // lookup_type = 0.
        let data = w.finish();
        assert_eq!(data.len(), 12);

        let err = Codebook::parse(&mut BitReader::new(&data)).unwrap_err();
        assert_eq!(
            err,
            AudioError::MalformedVorbisHeader(
                "codebook codeword lengths ask for more codewords than a tree holds"
            )
        );
    }
}
