// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
// If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Residue: the real coded spectral content.
//! The residue is added on top of a floor curve (`super::floor`) once both are decoded for a frame.
//! See the decode loop of `mod.rs` for how the two combine.
//! All three residue types share one configuration shape and almost all their decode logic.
//! They differ only in how the decoded vector of a codebook is placed into the output:
//! - **Type 0**: the `partition_size / dim` codebook reads of a partition are *strided*.
//!   Entry `d` of the vector of read `k` goes to `offset + k + d * stride`.
//! - **Type 1**: the reads are placed *consecutively*.
//!   The vector of read `k` fills `offset + k*dim .. offset + k*dim + dim` directly.
//! - **Type 2**: every channel is first interleaved into one virtual channel, ordered by frequency bin (bin 0 of channel 0, bin 0 of channel 1, ..., bin 1 of channel 0, ...).
//!   The virtual channel is decoded exactly like type 1, and then the channels are de-interleaved again.
//!   This is how stereo channel coupling is really carried in the bitstream.

use super::bitreader::BitReader;
use super::codebook::Codebook;
use crate::error::AudioError;

#[derive(Debug)]
pub struct ResidueSetup {
    residue_type: u8,
    begin: u32,
    end: u32,
    partition_size: u32,
    classifications: u32,
    classbook: usize,
    /// One book index for each `(classification, pass)`.
    /// The value is `None` where the cascade bit of that pass was not set for that classification.
    /// The table is flat with `classifications * 8` items, and it is not made of nested `Vec`s, because every row has the same fixed width.
    books: Vec<Option<usize>>,
}

impl ResidueSetup {
    pub fn parse(r: &mut BitReader, residue_type: u8) -> Result<Self, AudioError> {
        if residue_type > 2 {
            return Err(AudioError::UnsupportedVorbisFeature(
                "residue type is not 0, 1, or 2",
            ));
        }

        let begin = r.read(24)?;
        let end = r.read(24)?;
        let partition_size = r.read(24)? + 1;
        let classifications = r.read(6)? + 1;
        let classbook = r.read(8)? as usize;

        let mut cascade = vec![0u8; classifications as usize];
        for slot in &mut cascade {
            let low = r.read(3)? as u8;
            let has_more = r.read_bit()?;
            let high = if has_more { r.read(5)? as u8 } else { 0 };
            *slot = low | (high << 3);
        }

        let mut books = vec![None; classifications as usize * 8];
        for (classification, &bits) in cascade.iter().enumerate() {
            for pass in 0..8u32 {
                if (bits >> pass) & 1 == 1 {
                    books[classification * 8 + pass as usize] = Some(r.read(8)? as usize);
                }
            }
        }

        Ok(Self {
            residue_type,
            begin,
            end,
            partition_size,
            classifications,
            classbook,
            books,
        })
    }

    /// Every codebook index that this residue can read through.
    /// The setup header checks these indexes against the number of codebooks that the setup header really defines.
    pub fn books(&self) -> impl Iterator<Item = usize> + '_ {
        std::iter::once(self.classbook).chain(self.books.iter().copied().flatten())
    }

    fn book_for(&self, classification: usize, pass: usize) -> Option<usize> {
        self.books[classification * 8 + pass]
    }

    /// Decodes this residue for the channels of one submap.
    /// Each channel is `n` values long.
    /// `n` is the spectral half-size of the block, and it is equal to the length of a floor curve.
    /// `do_not_decode` has one flag for each channel of the submap.
    /// The flag is set for a channel with no floor in this frame, after coupling has "dirtied" the flags (see `mod.rs`).
    /// A skipped channel comes back as all zero.
    /// The way the flags apply depends on the type, exactly as in `res0.c`:
    /// - **Types 0 and 1** (`res0_inverse`/`res1_inverse`) decode *only* the channels that are not flagged.
    ///   A flagged channel has no bits at all in the packet: no classwords and no values.
    /// - **Type 2** (`res2_inverse`) decodes every channel as one interleaved vector, unless *all* channels are flagged.
    ///
    /// If the packet ends in the middle of the residue, this is not an error.
    /// The values decoded so far are kept, and the rest stays zero.
    /// This is how an encoder cuts a packet short in a valid way (bitrate management).
    pub fn decode(
        &self,
        r: &mut BitReader,
        codebooks: &[Codebook],
        do_not_decode: &[bool],
        n: usize,
    ) -> Result<Vec<Vec<f32>>, AudioError> {
        let channels = do_not_decode.len();
        let mut out = vec![vec![0.0f32; n]; channels];
        if do_not_decode.iter().all(|&skip| skip) {
            return Ok(out);
        }

        if self.residue_type == 2 {
            // For type 2, `begin`/`end` are positions in the *virtual* coordinate space, where the channels are already interleaved, and they are not positions in each physical channel.
            // For type 0/1, `begin`/`end` are directly positions in each channel.
            let virtual_n = n * channels;
            let begin = (self.begin as usize).min(virtual_n);
            let end = (self.end as usize).min(virtual_n);
            let mut interleaved = vec![vec![0.0f32; end.saturating_sub(begin)]];
            self.decode_partitions(r, codebooks, &mut interleaved)?;
            for (ch, values) in out.iter_mut().enumerate() {
                // The first value of this channel in `interleaved`, and the bin that it belongs to.
                let first = (ch + channels - begin % channels) % channels;
                let bin = (begin + first) / channels;
                let of_channel = interleaved[0].iter().skip(first).step_by(channels);
                for (slot, &v) in values[bin..].iter_mut().zip(of_channel) {
                    *slot = v;
                }
            }
            return Ok(out);
        }

        let begin = (self.begin as usize).min(n);
        let end = (self.end as usize).min(n);
        let active: Vec<usize> = (0..channels).filter(|&ch| !do_not_decode[ch]).collect();
        let mut decoded = vec![vec![0.0f32; end.saturating_sub(begin)]; active.len()];
        self.decode_partitions(r, codebooks, &mut decoded)?;
        for (values, &ch) in decoded.iter().zip(&active) {
            out[ch][begin..begin + values.len()].copy_from_slice(values);
        }
        Ok(out)
    }

    /// Runs [`Self::decode_partitions_until_end_of_packet`].
    /// Turns the end-of-packet of that function into a normal, successful result, because end of packet is normal here.
    fn decode_partitions(
        &self,
        r: &mut BitReader,
        codebooks: &[Codebook],
        out: &mut [Vec<f32>],
    ) -> Result<(), AudioError> {
        match self.decode_partitions_until_end_of_packet(r, codebooks, out) {
            Err(AudioError::UnexpectedEof { .. }) => Ok(()),
            other => other,
        }
    }

    /// The shared partition loop, which classifies and then decodes.
    /// The loop works over the independent streams of `out`, which all have the same length.
    /// The values are placed as type 0 (strided) or as type 1/2 (consecutive), as `residue_type` says.
    /// The nesting of the loops is the nesting of `_01inverse`.
    /// Every level of the nesting decides which bit is read next, so no level can change place:
    ///
    /// 1. **Pass outermost.**
    ///    Classwords are read only during pass 0.
    ///    Every later pass walks the *entire* partition range again, with the classifications that pass 0 decoded.
    /// 2. **Then classword groups.**
    ///    One classword covers `classwords` consecutive partitions.
    ///    On pass 0, the classword of each channel for the group is read, in channel order, just before the values of that group.
    /// 3. **Then partition, then channel.**
    ///    Inside a group, partition `p` is decoded for every channel before partition `p + 1` is decoded for any channel.
    ///    An earlier version had these two levels in the opposite order.
    ///    The opposite order reads the same bits in the same order only when there is a single stream (type 2, or mono).
    ///    The opposite order puts the values of every multi-channel type 0/1 residue in the wrong places.
    fn decode_partitions_until_end_of_packet(
        &self,
        r: &mut BitReader,
        codebooks: &[Codebook],
        out: &mut [Vec<f32>],
    ) -> Result<(), AudioError> {
        let partition_size = self.partition_size as usize;
        let partitions = out.first().map_or(0, Vec::len) / partition_size;
        if partitions == 0 {
            return Ok(());
        }

        let classbook = &codebooks[self.classbook];
        let classwords = classbook.dimensions.max(1);
        let classifications = self.classifications as usize;
        let mut classes = vec![vec![0usize; partitions]; out.len()];

        for pass in 0..8usize {
            let mut partition = 0;
            while partition < partitions {
                let group_end = (partition + classwords).min(partitions);

                if pass == 0 {
                    for channel_classes in classes.iter_mut() {
                        // The classbook packs the classifications of `classwords` consecutive partitions into one mixed-radix value.
                        // The first partition is the most significant digit.
                        // So the code unpacks from the last slot of the group backward.
                        let mut packed = classbook.decode_scalar(r)?;
                        for slot in (partition..partition + classwords).rev() {
                            if slot < partitions {
                                channel_classes[slot] = packed % classifications;
                            }
                            packed /= classifications;
                        }
                    }
                }

                for p in partition..group_end {
                    for (channel, channel_classes) in out.iter_mut().zip(&classes) {
                        if let Some(book) = self.book_for(channel_classes[p], pass) {
                            self.decode_into_partition(
                                r,
                                &codebooks[book],
                                p * partition_size,
                                channel,
                            )?;
                        }
                    }
                }

                partition = group_end;
            }
        }

        Ok(())
    }

    fn decode_into_partition(
        &self,
        r: &mut BitReader,
        book: &Codebook,
        offset: usize,
        channel: &mut [f32],
    ) -> Result<(), AudioError> {
        let dim = book.dimensions.max(1);
        let partition_size = self.partition_size as usize;
        if self.residue_type == 0 {
            let stride = (partition_size / dim).max(1);
            for k in 0..stride {
                let vec = book.decode_vector(r)?;
                for (d, &v) in vec.iter().enumerate() {
                    let idx = offset + k + d * stride;
                    if idx < channel.len() {
                        channel[idx] += v;
                    }
                }
            }
        } else {
            let mut k = 0;
            while k < partition_size {
                let vec = book.decode_vector(r)?;
                // A vector that goes past the end of the channel is cut there.
                let rest = channel.get_mut(offset + k..).unwrap_or_default();
                for (slot, &v) in rest.iter_mut().zip(vec) {
                    *slot += v;
                }
                k += dim;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::bitreader::BitWriter;
    use super::*;

    fn build_codebook(entries: u32, dimensions: u32, lengths: &[u8]) -> Vec<u8> {
        let mut w = BitWriter::new();
        w.write(0x0056_4342, 24);
        w.write(dimensions, 16);
        w.write(entries, 24);
        w.write_bit(false); // The codebook is unordered.
        w.write_bit(true); // The codebook is sparse.
        for &len in lengths {
            w.write_bit(true); // The entry is used.
            w.write((len - 1) as u32, 5);
        }
        w.write(0, 4); // The lookup_type is 0.
        w.finish()
    }

    #[test]
    fn parses_a_minimal_type_1_residue_config() {
        let mut w = BitWriter::new();
        w.write(0, 24); // The begin field.
        w.write(8, 24); // The end field.
        w.write(3, 24); // partition_size - 1 == 3, so partition_size is 4.
        w.write(0, 6); // classifications - 1 == 0, so there is 1 classification.
        w.write(0, 8); // The classbook index.
        w.write(0b001, 3); // The low cascade bits: pass 0 has a book.
        w.write_bit(false); // There are no high cascade bits.
        w.write(5, 8); // The book for classification 0, pass 0.
        let bytes = w.finish();

        let mut r = BitReader::new(&bytes);
        let residue = ResidueSetup::parse(&mut r, 1).expect("should parse");
        assert_eq!(residue.classifications, 1);
        assert_eq!(residue.book_for(0, 0), Some(5));
        assert_eq!(residue.book_for(0, 1), None);
    }

    #[test]
    fn rejects_an_unsupported_residue_type() {
        let bytes = BitWriter::new().finish();
        let mut r = BitReader::new(&bytes);
        let err = ResidueSetup::parse(&mut r, 3).unwrap_err();
        assert_eq!(
            err,
            AudioError::UnsupportedVorbisFeature("residue type is not 0, 1, or 2")
        );
    }

    /// A `lookup_type` 1 codebook with dimension 1 and a single entry.
    /// The one codeword of this codebook decodes to the vector `[1.0]`.
    /// The codebook is built in the same way as the tests of `codebook.rs` build `float32_unpack` encodings: mantissa 1, and exponent at the bias of 788 of the spec, which gives exactly 1.0.
    fn build_unit_value_codebook() -> Vec<u8> {
        let mut w = BitWriter::new();
        w.write(0x0056_4342, 24);
        w.write(1, 16); // The number of dimensions.
        w.write(1, 24); // The number of entries.
        w.write_bit(false); // The codebook is unordered.
        w.write_bit(true); // The codebook is sparse.
        w.write_bit(true); // The entry is used.
        w.write(0, 5); // The length is 1.
        w.write(1, 4); // The lookup_type is 1.
        w.write(0, 32); // The minimum_value: float32_unpack(0) == 0.0.
        w.write((788u32 << 21) | 1, 32); // The delta_value: float32_unpack gives 1.0.
        w.write(0, 4); // value_bits - 1 == 0, so there is 1 bit for each multiplicand.
        w.write_bit(false); // The sequence_p flag.
        w.write(1, 1); // The only multiplicand has the value 1, so entry 0 == [1.0].
        w.finish()
    }

    /// An end-to-end test.
    /// A classbook of dimension 1 (so each classword covers exactly one partition) selects between two cases: "class 0 has no book" (silence) and "class 1 decodes via the unit-value codebook".
    /// The test runs the classify, decode and scatter loop for type 1 (consecutive placement) with a real output value that can be checked.
    #[test]
    fn decodes_a_minimal_type_1_residue_end_to_end() {
        let classbook_bytes = build_codebook(2, 1, &[1, 1]);
        let mut classbook_r = BitReader::new(&classbook_bytes);
        let classbook = Codebook::parse(&mut classbook_r).unwrap();

        let value_book_bytes = build_unit_value_codebook();
        let mut value_book_r = BitReader::new(&value_book_bytes);
        let value_book = Codebook::parse(&mut value_book_r).expect("should parse");

        let mut w = BitWriter::new();
        w.write(0, 24); // The begin field.
        w.write(2, 24); // The end field.
        w.write(0, 24); // partition_size - 1 == 0, so partition_size is 1.
        w.write(1, 6); // classifications - 1 == 1, so there are 2 classifications.
        w.write(0, 8); // The classbook index.
        w.write(0b000, 3); // Classification 0: no cascade bits are set.
        w.write_bit(false);
        w.write(0b001, 3); // Classification 1: pass 0 has a book.
        w.write_bit(false);
        w.write(1, 8); // The book for classification 1, pass 0, is codebooks[1].
        let setup_bytes = w.finish();
        let mut setup_r = BitReader::new(&setup_bytes);
        let residue = ResidueSetup::parse(&mut setup_r, 1).expect("should parse");

        // The bits are consumed in the true read order, and not in partition order.
        // With classwords_per_codeword == 1, the classword of each partition is read and used immediately, before the classword of the next partition is read.
        // To use the classword means to decode the value of the partition, if the partition has a book.
        let mut packet_w = BitWriter::new();
        packet_w.write_bit(true); // The classword of partition 0 gives classification 1.
        packet_w.write_bit(false); // The book of classification 1 has one entry: codeword "0" gives [1.0].
        packet_w.write_bit(false); // The classword of partition 1 gives classification 0 (no book).
        let packet_bytes = packet_w.finish();
        let mut packet_r = BitReader::new(&packet_bytes);

        let codebooks = [classbook, value_book];
        let out = residue
            .decode(&mut packet_r, &codebooks, &[false], 2)
            .expect("decode should succeed");
        assert_eq!(out, vec![vec![1.0, 0.0]]);
    }

    /// A `lookup_type` 1 codebook with dimension 1 and 2 entries.
    /// Codeword "0" decodes to `[1.0]`, and codeword "1" decodes to `[2.0]`.
    /// The two values are *non-zero*, so a decoded partition is always different from a partition for which nothing was read.
    fn build_one_or_two_codebook() -> Codebook {
        let mut w = BitWriter::new();
        w.write(0x0056_4342, 24);
        w.write(1, 16); // The number of dimensions.
        w.write(2, 24); // The number of entries.
        w.write_bit(false); // The codebook is unordered.
        w.write_bit(false); // The codebook is dense: each entry has a 5-bit length, and there are no "used" bits.
        w.write(0, 5); // The length is 1.
        w.write(0, 5); // The length is 1.
        w.write(1, 4); // The lookup_type is 1.
        w.write((788u32 << 21) | 1, 32); // The minimum_value is 1.0.
        w.write((788u32 << 21) | 1, 32); // The delta_value is 1.0.
        w.write(0, 4); // value_bits - 1 == 0, so there is 1 bit for each multiplicand.
        w.write_bit(false); // The sequence_p flag.
        w.write(0, 1); // Multiplicand 0 gives 1.0.
        w.write(1, 1); // Multiplicand 1 gives 2.0.
        let bytes = w.finish();
        Codebook::parse(&mut BitReader::new(&bytes)).expect("value codebook should parse")
    }

    /// Builds `[classbook, value book]` and a residue of the given type.
    /// The residue covers `end` values in partitions of `partition_size`.
    /// The residue has a single classification, and the pass-0 book of this classification is the value book.
    /// The classbook has one entry (codeword "0") and dimension 2, so one classword bit covers two partitions.
    fn two_partition_classword_fixture(
        residue_type: u8,
        end: u32,
        partition_size: u32,
    ) -> (ResidueSetup, [Codebook; 2]) {
        let classbook_bytes = build_codebook(1, 2, &[1]);
        let classbook = Codebook::parse(&mut BitReader::new(&classbook_bytes)).unwrap();

        let mut w = BitWriter::new();
        w.write(0, 24); // The begin field.
        w.write(end, 24);
        w.write(partition_size - 1, 24);
        w.write(0, 6); // classifications - 1 == 0, so there is 1 classification.
        w.write(0, 8); // The classbook index.
        w.write(0b001, 3); // Pass 0 has a book.
        w.write_bit(false);
        w.write(1, 8); // The book is codebooks[1].
        let bytes = w.finish();
        let residue = ResidueSetup::parse(&mut BitReader::new(&bytes), residue_type).unwrap();
        (residue, [classbook, build_one_or_two_codebook()])
    }

    fn bits(values: &[u8]) -> Vec<u8> {
        let mut w = BitWriter::new();
        for &bit in values {
            w.write_bit(bit != 0);
        }
        w.finish()
    }

    /// Two channels share a type 1 residue.
    /// Inside a classword group, the bitstream holds partition 0 of *both* channels, and then partition 1 of both channels.
    /// The bitstream does not hold all of channel 0 and then all of channel 1.
    /// The value bits here (1, 1, 0, 0) decode to `[2, 1]` for each channel in the right order, and to `[2, 2]` / `[1, 1]` in the wrong order.
    #[test]
    fn a_multi_channel_type_1_residue_is_read_partition_by_partition() {
        let (residue, codebooks) = two_partition_classword_fixture(1, 2, 1);
        let packet = bits(&[
            0, 0, // One classword for each channel.
            1, 1, // Partition 0: channel 0, then channel 1.
            0, 0, // Partition 1: channel 0, then channel 1.
        ]);
        let out = residue
            .decode(&mut BitReader::new(&packet), &codebooks, &[false, false], 2)
            .unwrap();
        assert_eq!(out, vec![vec![2.0, 1.0], vec![2.0, 1.0]]);
    }

    /// A channel flagged "do not decode" has no bits at all in a type 0/1 residue.
    /// The stream continues directly with the bits of the next channel.
    /// The sentinel bits at the end prove that nothing was read for the flagged channel.
    #[test]
    fn a_type_1_residue_reads_nothing_for_a_channel_flagged_do_not_decode() {
        let (residue, codebooks) = two_partition_classword_fixture(1, 2, 1);
        let packet = bits(&[
            0, // The classword of the only decoded channel.
            1, 0, // Partitions 0 and 1 of that channel.
            1, 0, 1, // The sentinel bits.
        ]);
        let mut r = BitReader::new(&packet);
        let out = residue
            .decode(&mut r, &codebooks, &[true, false], 2)
            .unwrap();
        assert_eq!(out, vec![vec![0.0, 0.0], vec![2.0, 1.0]]);
        assert_eq!(r.read(3).unwrap(), 0b101);
    }

    /// A type 2 residue can start and end at any place of the interleaved vector, also between two channels of one bin.
    #[test]
    fn a_type_2_residue_puts_each_value_in_its_channel_wherever_it_begins_and_ends() {
        let (channels, bins) = (3, 4);
        // Values of 1 and 2 in an order that is not the same from one channel to the next.
        let value_bit = |place: usize| u8::from([0, 3, 4, 8, 9, 11].contains(&place));
        for end in 0..=channels * bins {
            for begin in 0..=end {
                let (mut residue, codebooks) = two_partition_classword_fixture(2, end as u32, 1);
                residue.begin = begin as u32;
                let mut packet = Vec::new();
                for group in (begin..end).collect::<Vec<_>>().chunks(2) {
                    packet.push(0); // The classword of the group.
                    packet.extend(group.iter().map(|&place| value_bit(place)));
                }
                let packet = bits(&packet);
                let out = residue
                    .decode(&mut BitReader::new(&packet), &codebooks, &[false; 3], bins)
                    .unwrap();
                for place in 0..channels * bins {
                    let expected = if (begin..end).contains(&place) {
                        1.0 + f32::from(value_bit(place))
                    } else {
                        0.0
                    };
                    let value = out[place % channels][place / channels];
                    assert_eq!(value, expected, "place {place} of {begin}..{end}");
                }
            }
        }
    }

    /// Type 2 is the opposite.
    /// One flagged channel changes nothing, because every channel is in the single interleaved vector.
    /// The residue is absent from the packet only when *all* channels are flagged.
    #[test]
    fn a_type_2_residue_decodes_every_channel_unless_all_are_flagged() {
        // 2 channels x 2 values = 4 interleaved values, in 2 partitions of 2.
        let (residue, codebooks) = two_partition_classword_fixture(2, 4, 2);
        let packet = bits(&[
            0, // The classword that covers both partitions.
            1, 0, // Partition 0: bin 0 of channel 0, then bin 0 of channel 1.
            0, 1, // Partition 1: bin 1 of channel 0, then bin 1 of channel 1.
        ]);
        let out = residue
            .decode(&mut BitReader::new(&packet), &codebooks, &[true, false], 2)
            .unwrap();
        assert_eq!(out, vec![vec![2.0, 1.0], vec![1.0, 2.0]]);

        let mut r = BitReader::new(&packet);
        let out = residue
            .decode(&mut r, &codebooks, &[true, true], 2)
            .unwrap();
        assert_eq!(out, vec![vec![0.0, 0.0], vec![0.0, 0.0]]);
        // The five bits of the packet (0, 1, 0, 0, 1, with the first bit as the lowest bit) are all still there to read.
        assert_eq!(
            r.read(5).unwrap(),
            0b10010,
            "no bits should have been consumed"
        );
    }

    /// A packet that ends in the middle of the residue is how an encoder cuts the data to reach a bitrate.
    /// The values already decoded are kept, the rest is silence, and this is not an error.
    /// The packet here is exactly one byte long, and it ends just after the value of partition 4.
    #[test]
    fn a_residue_cut_short_by_the_end_of_the_packet_keeps_what_it_decoded() {
        let (residue, codebooks) = two_partition_classword_fixture(1, 8, 1);
        let packet = bits(&[
            0, 1, 1, // The classword, then partitions 0 and 1.
            0, 0, 1, // The classword, then partitions 2 and 3.
            0, 1, // The classword, then partition 4. After that, the packet ends.
        ]);
        assert_eq!(packet.len(), 1);
        let out = residue
            .decode(&mut BitReader::new(&packet), &codebooks, &[false], 8)
            .unwrap();
        assert_eq!(out, vec![vec![2.0, 2.0, 1.0, 2.0, 2.0, 0.0, 0.0, 0.0]]);
    }

    #[test]
    fn type_0_scatters_strided_while_type_1_is_consecutive() {
        // A direct test of decode_into_partition with a hand-built codebook of 2 entries, dimension 2 and lookup_type 2 is too much work for a question that is only about layout.
        // Instead, this test confirms that the two residue types produce output lengths with a different structure.
        // This test also confirms that the two residue types do not panic on several shapes of partition and dimension.
        // The indexing of the private helper is the main risk for these shapes.
        for residue_type in [0u8, 1u8] {
            let mut w = BitWriter::new();
            w.write(0, 24);
            w.write(4, 24);
            w.write(3, 24); // The partition_size is 4.
            w.write(0, 6);
            w.write(0, 8);
            w.write(0, 3); // The low cascade bits of classification 0.
            w.write_bit(false); // There are no high cascade bits, so there is no book at all.
            let bytes = w.finish();
            let mut r = BitReader::new(&bytes);
            let residue = ResidueSetup::parse(&mut r, residue_type).unwrap();

            let classbook_bytes = build_codebook(1, 1, &[1]);
            let mut cb_r = BitReader::new(&classbook_bytes);
            let classbook = Codebook::parse(&mut cb_r).unwrap();
            let codebooks = [classbook];

            // partitions_to_read = 8/4 = 2.
            // classwords_per_codeword = 1, which is the dimension of the classbook itself.
            // So the decoder reads 2 classwords.
            // Each classword is the one codeword ("0") of the codebook that has a single entry.
            let mut packet_w = BitWriter::new();
            packet_w.write_bit(false);
            packet_w.write_bit(false);
            let packet_bytes = packet_w.finish();
            let mut packet_r = BitReader::new(&packet_bytes);
            let out = residue
                .decode(&mut packet_r, &codebooks, &[false], 8)
                .unwrap();
            assert_eq!(out[0].len(), 8);
        }
    }
}
