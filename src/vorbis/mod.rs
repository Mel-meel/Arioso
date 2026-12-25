// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
// If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! A Vorbis I decoder, written from nothing.
//! The decoder turns the packets that [`crate::ogg::packets`] demuxes into PCM.
//! This is the codec layer, and the container (`crate::ogg`) knows nothing about this layer on purpose.
//!
//! The scope was decided at the start, and it is not the result of things that were forgotten:
//! - **Floor type 1** is implemented.
//!   Floor type 1 is a spectral envelope made of straight line segments, coded with Huffman codes.
//!   It is the only floor type that real encoders (`libvorbis`, and therefore `oggenc`/`ffmpeg`/`sox`) really produce.
//!   **Floor type 0** is not implemented.
//!   Floor type 0 is an envelope made with LSP and Chebyshev polynomials, and it is a thing of the past even in real files.
//!   A stream that asks for floor type 0 fails with [`crate::AudioError::UnsupportedVorbisFeature`].
//!   The decoder does not decode such a stream in a wrong way without saying it: the rule is to reject completely, and not to support half of a feature.
//! - Residue types 0, 1, and 2 are all implemented.
//!   The three types share almost all their partition and classification logic.
//!   Type 2 carries stereo channel coupling, which is common in real encodes.
//! - Blocksize switching (short and long blocks, window shape bits) and channel coupling (magnitude and angle reconstruction) are both implemented, because real encoders use both.
//! - The decoder never parses the contents of the comment header (vendor string, user tags).
//!   The decoder only skips them, because nothing in the comment header changes the decoded audio.
//! - A stream decodes in one of two ways: all at once into a [`crate::Clip`] ([`decode`]), or one packet at a time while it plays ([`Decoder`]).
//!   Both ways use the same code, so both ways give the same samples.
//!   Clear code is preferred to fast code, except in the few places where measurements showed that the time goes:
//!   the inverse MDCT (`mdct::InverseMdct`, with an FFT), the windows (`mdct::Windows`, computed once), and the Huffman codes (`codebook`, with a table that reads a whole codeword in one step).
//!   None of this changes a sample: the first, slow form of each of them is still the reference in the tests.
//! - Any channel count decodes, in the channel order of Vorbis.
//!   This order is *not* the order of WAV when there are more than two channels: three channels are left, centre, right.
//!
//! # How far to trust this
//!
//! The decoded PCM matches the reference decoders.
//! Against the float output of `ffmpeg`, every sample is the same to about `2e-7`.
//! This is one or two units in the last place of an `f32`, because the two decoders only round in different ways.
//! Against `oggdec` (libvorbis itself), at 16 bits, the samples are never more than one step apart, and the number of frames is the same.
//! This is true for libvorbis encodes from quality 0 to 9, for managed-bitrate encodes, for mono, for stereo coupled and uncoupled, for 3 and 5.1 channels, from 8 to 48 kHz, for the encoder of `ffmpeg` itself, and for real files that are minutes long.
//! Every test run checks three small real streams with their reference decodes (`tests/vorbis_reference.rs`).
//!
//! The decoder did not reach this result in the way that was planned.
//! The decoder was first written from memory of the spec, with no reference available.
//! Each stage came with unit tests, and these tests passed.
//! But the tests were written from the same memory, so the tests agreed with the code about every wrong reading of the spec.
//! The list below gives what was wrong.
//! The list is kept because each mistake *ran without error*, and most mistakes produced audio that seemed correct.
//! These mistakes are the reason why the end-to-end reference test exists.
//! They are also the first places to look at if the reference test ever fails.
//!
//! These mistakes were found by adding trace output to a libvorbis built locally, and by comparing the traces:
//! - **Huffman codewords were assigned by the textbook rule** (shortest lengths first).
//!   Vorbis assigns the codewords in entry order: the lengths are the same, but the codes are different.
//!   See `codebook::assign_codewords`.
//! - **The inverse MDCT carried a `4/N` scale** that it must not have.
//!
//! These mistakes were found later, by reading `floor1.c`, `res0.c`, `mapping0.c` and the spec next to this code, line by line.
//! Measurement then confirmed them: the numbers at the stream level went from "0.07 correlation" to the numbers above.
//! - **The floor multiplier was never applied**.
//!   So every floor value was looked up at a half or a quarter of its true table index.
//! - **Floor lines were interpolated in floating point and rounded**.
//!   The reference walks the lines with integers and truncates.
//! - **A long block's shortened window taper was placed at the block edge** and not on the quarter point of the block.
//!   The blocks were spaced to match this, so the code agreed with itself, but it was wrong at every long/short switch.
//!   See `mdct::asymmetric_window`.
//! - **The mode number was read with at least one bit**.
//!   A stream with a single mode has zero bits.
//! - **Multi-channel type 0/1 residue was read channel by channel** inside a classword group.
//!   The stream is ordered partition by partition.
//!   Also, types 0 and 1 completely skip the channels that have no floor.
//!   An earlier fix had wrongly extended the "decode all of them" rule of type 2 to every type.
//! - **End of packet was an error** everywhere.
//!   End of packet is a normal way for a floor or a residue to end.
//! - **Coupling steps were undone in forward order**, which is visible only with more than two channels.
//!   Also, **a floor with no partitions** (the LFE channel of 5.1) broke the reading of the setup header.
//! - **The clip was never cut to the stream's real length**.
//!   The clip also started with the left half of the first block, which cannot be used.

mod bitreader;
mod codebook;
mod floor;
mod headers;
mod mapping;
mod mdct;
mod residue;

use bitreader::{BitReader, ilog};
use codebook::Codebook;
use floor::Floor1Setup;
use mapping::{Mapping, Mode};
use mdct::{InverseMdct, Windows};
use residue::ResidueSetup;
use std::sync::Arc;

use crate::Clip;
use crate::error::AudioError;

struct SetupHeader {
    codebooks: Vec<Codebook>,
    floors: Vec<Floor1Setup>,
    residues: Vec<ResidueSetup>,
    mappings: Vec<Mapping>,
    modes: Vec<Mode>,
}

impl SetupHeader {
    fn parse(packet: &[u8], channels: usize) -> Result<Self, AudioError> {
        let mut r = BitReader::new(packet);
        headers::read_header_preamble(&mut r, 5)?;

        let codebook_count = r.read(8)? as usize + 1;
        let mut codebooks = Vec::with_capacity(codebook_count);
        let mut values = 0;
        for _ in 0..codebook_count {
            let codebook = Codebook::parse(&mut r)?;
            values += codebook.values;
            if values > codebook::MAX_CODEBOOK_VALUES {
                return Err(AudioError::MalformedVorbisHeader(codebook::TOO_MANY_VALUES));
            }
            codebooks.push(codebook);
        }

        // This is the "time domain transform" section.
        // It is an old feature that no real encoder ever used.
        // But every stream still holds the count of this section and one placeholder for each entry.
        // The decoder must read them to stay aligned with the data that follows.
        let time_count = r.read(6)? as usize + 1;
        for _ in 0..time_count {
            let placeholder = r.read(16)?;
            if placeholder != 0 {
                return Err(AudioError::MalformedVorbisHeader(
                    "time domain transform placeholder is not 0",
                ));
            }
        }

        let floor_count = r.read(6)? as usize + 1;
        let mut floors = Vec::with_capacity(floor_count);
        for _ in 0..floor_count {
            let floor_type = r.read(16)?;
            match floor_type {
                1 => floors.push(Floor1Setup::parse(&mut r)?),
                0 => {
                    return Err(AudioError::UnsupportedVorbisFeature(
                        "floor type 0 is not supported",
                    ));
                }
                _ => return Err(AudioError::MalformedVorbisHeader("unknown floor type")),
            }
        }

        let residue_count = r.read(6)? as usize + 1;
        let mut residues = Vec::with_capacity(residue_count);
        for _ in 0..residue_count {
            let residue_type = r.read(16)?;
            residues.push(ResidueSetup::parse(&mut r, residue_type as u8)?);
        }

        let mapping_count = r.read(6)? as usize + 1;
        let mut mappings = Vec::with_capacity(mapping_count);
        for _ in 0..mapping_count {
            let mapping_type = r.read(16)?;
            if mapping_type != 0 {
                return Err(AudioError::UnsupportedVorbisFeature(
                    "mapping type is not 0",
                ));
            }
            mappings.push(Mapping::parse(&mut r, channels)?);
        }

        let mode_count = r.read(6)? as usize + 1;
        let mut modes = Vec::with_capacity(mode_count);
        for _ in 0..mode_count {
            modes.push(Mode::parse(&mut r)?);
        }

        let framing = r.read_bit()?;
        if !framing {
            return Err(AudioError::MalformedVorbisHeader(
                "setup header framing bit is not set",
            ));
        }

        let setup = Self {
            codebooks,
            floors,
            residues,
            mappings,
            modes,
        };
        setup.check_references(channels)?;
        Ok(setup)
    }

    /// Checks every index that one part of the setup uses to name another part.
    /// These indexes are the mapping of a mode, the floors, residues and channels of a mapping, and the codebooks of a floor or of a residue.
    /// Each index must name something that exists.
    /// The audio decode path uses all these indexes without checking them.
    /// So this check is the only protection between a corrupt header and a panic in the middle of a file.
    fn check_references(&self, channels: usize) -> Result<(), AudioError> {
        let dangling = |what| Err(AudioError::MalformedVorbisHeader(what));

        let book_exists = |book: usize| book < self.codebooks.len();
        if !self
            .floors
            .iter()
            .flat_map(Floor1Setup::books)
            .all(book_exists)
        {
            return dangling("a floor uses a codebook the setup header doesn't define");
        }
        if !self
            .residues
            .iter()
            .flat_map(ResidueSetup::books)
            .all(book_exists)
        {
            return dangling("a residue uses a codebook the setup header doesn't define");
        }

        for mapping in &self.mappings {
            let submaps = mapping.floor_numbers.len();
            if mapping
                .channel_submap
                .iter()
                .any(|&submap| submap >= submaps)
            {
                return dangling("a mapping assigns a channel to a submap it doesn't have");
            }
            if mapping
                .floor_numbers
                .iter()
                .any(|&floor| floor >= self.floors.len())
            {
                return dangling("a mapping uses a floor the setup header doesn't define");
            }
            if mapping
                .residue_numbers
                .iter()
                .any(|&residue| residue >= self.residues.len())
            {
                return dangling("a mapping uses a residue the setup header doesn't define");
            }
            if mapping.coupling.iter().any(|step| {
                step.magnitude_channel >= channels
                    || step.angle_channel >= channels
                    || step.magnitude_channel == step.angle_channel
            }) {
                return dangling(
                    "a mapping couples a channel that doesn't exist, or one with itself",
                );
            }
        }

        if self
            .modes
            .iter()
            .any(|mode| mode.mapping >= self.mappings.len())
        {
            return dangling("a mode uses a mapping the setup header doesn't define");
        }
        Ok(())
    }
}

/// One audio packet, decoded up to its own windowed samples in the time domain.
/// Everything is done except the overlap-add with the neighbour blocks.
struct Block {
    /// The size of the block in samples (`blocksize_0` or `blocksize_1`).
    n: usize,
    /// `n` windowed samples for each channel.
    /// No sample is beyond [`MAX_BLOCK_PEAK`].
    pcm: Vec<Vec<f32>>,
}

/// The largest sample that a block can hold and still be accepted as audio.
/// The value is one hundred times full scale, which is +40 dB.
/// When a sample is beyond this value, the block of that channel is played as silence, in the same way as a block whose floor cannot be read.
///
/// Nothing in the format limits the values that a stream decodes to.
/// The values of a codebook can be anything up to 2^127.
/// A stream with wrong tables gives blocks of 1e9 as easily as blocks of 0.5.
/// The tables can be wrong because of damage that the checksums of the container did not catch, or because the stream was built that way.
/// Such blocks hold no sound that is worth saving.
/// Once they are clamped to full scale, they cover every other voice in the mix.
/// They also overflow to infinities and NaN in the arithmetic that follows.
/// The limit is far from anything that an encoder makes: a block of real audio has a peak near 1, and a file that reached 100 would play as a square wave in any player.
/// The check is a comparison, so the check also stops a sample that is not a number at all.
const MAX_BLOCK_PEAK: f32 = 100.0;

/// Tells whether the block of samples of a channel can be played (see [`MAX_BLOCK_PEAK`]).
fn is_plausible(pcm: &[f32]) -> bool {
    pcm.iter().all(|sample| sample.abs() <= MAX_BLOCK_PEAK)
}

/// What the first few bits of an audio packet say about the block that the packet holds.
struct BlockHeader<'a> {
    mapping: &'a Mapping,
    n: usize,
    window: &'a [f32],
}

/// Reads the first fields of an audio packet: the packet type, the mode number, and the two window-shape bits.
/// Only long blocks have the two window-shape bits, and these bits say whether each neighbour block is also long.
/// `None` means a packet to skip and not to decode.
/// Such a packet has a type bit that marks it as a header, or a mode number that names no mode.
fn read_block_header<'a>(
    r: &mut BitReader,
    id: &headers::IdentificationHeader,
    setup: &'a SetupHeader,
    windows: &'a Windows,
) -> Result<Option<BlockHeader<'a>>, AudioError> {
    if r.read_bit()? {
        return Ok(None);
    }

    // The mode number takes `ilog(mode_count - 1)` bits.
    // This is *zero* bits for a stream with a single mode (low sample rates, where the encoder always uses only one block size).
    // An earlier version always read at least one bit.
    // On exactly these streams, that version consumed the first bit of the real content of the packet.
    let mode_bits = ilog(setup.modes.len() as u32 - 1);
    let Some(mode) = setup.modes.get(r.read(mode_bits)? as usize) else {
        return Ok(None);
    };

    let (n, window) = if mode.blockflag {
        let previous_long = r.read_bit()?;
        let next_long = r.read_bit()?;
        (id.blocksize_1, windows.long(previous_long, next_long))
    } else {
        (id.blocksize_0, windows.short())
    };

    Ok(Some(BlockHeader {
        mapping: &setup.mappings[mode.mapping],
        n: n as usize,
        window,
    }))
}

/// Decodes one audio packet into a [`Block`].
/// Returns `None` for a packet that carries no block (see [`read_block_header`]), and also for a packet that is too short to hold its header.
///
/// End of packet is normal here, and it is not a failure.
/// The spec gives each stage its own rule for end of packet.
/// In the header, the packet is dropped.
/// In the floor of a channel, that channel is silent for this block, exactly as if its floor were flagged as unused.
/// In the residue, decoding stops and the values already read are kept ([`ResidueSetup::decode`] handles this case).
/// Encoders depend on the residue rule: they reach a bitrate by cutting packets short.
///
/// A channel is also silent for the block if its decoded values are not audio at all (see [`MAX_BLOCK_PEAK`]).
fn decode_block(
    packet: &[u8],
    Headers {
        id,
        setup,
        transforms,
        windows,
    }: &Headers,
) -> Result<Option<Block>, AudioError> {
    let channels = id.channels as usize;
    let mut r = BitReader::new(packet);
    let header = match read_block_header(&mut r, id, setup, windows) {
        Ok(Some(header)) => header,
        Ok(None) | Err(AudioError::UnexpectedEof { .. }) => return Ok(None),
        Err(other) => return Err(other),
    };
    let BlockHeader { mapping, n, window } = header;
    let half = n / 2;

    let mut floor_curves: Vec<Option<Vec<f32>>> = Vec::with_capacity(channels);
    for ch in 0..channels {
        let floor = &setup.floors[mapping.floor_numbers[mapping.channel_submap[ch]]];
        let values = match floor.decode(&mut r, &setup.codebooks) {
            Ok(values) => values,
            Err(AudioError::UnexpectedEof { .. }) => None,
            Err(other) => return Err(other),
        };
        floor_curves.push(values.map(|values| floor.synthesize(&values, half)));
    }

    // Channel coupling "dirties" the no-residue flags.
    // If one channel of a coupled pair has a floor, the residue is decoded for *both* channels, even if the other channel has no floor (`mapping0_inverse`).
    let mut no_residue: Vec<bool> = floor_curves.iter().map(Option::is_none).collect();
    for step in &mapping.coupling {
        if !(no_residue[step.magnitude_channel] && no_residue[step.angle_channel]) {
            no_residue[step.magnitude_channel] = false;
            no_residue[step.angle_channel] = false;
        }
    }

    let mut residue: Vec<Vec<f32>> = vec![Vec::new(); channels];
    for (submap, &residue_index) in mapping.residue_numbers.iter().enumerate() {
        let members: Vec<usize> = (0..channels)
            .filter(|&ch| mapping.channel_submap[ch] == submap)
            .collect();
        let do_not_decode: Vec<bool> = members.iter().map(|&ch| no_residue[ch]).collect();
        let decoded =
            setup.residues[residue_index].decode(&mut r, &setup.codebooks, &do_not_decode, half)?;
        for (values, &ch) in decoded.into_iter().zip(&members) {
            residue[ch] = values;
        }
    }

    // The decoder undoes the steps in the reverse of the order in which the encoder applied them.
    for step in mapping.coupling.iter().rev() {
        // Both rows change at the same time, so one of them is taken out of `residue` for the time of the loop.
        // The two channels are never the same channel (see `SetupHeader::check_references`).
        let mut angles = std::mem::take(&mut residue[step.angle_channel]);
        for (m, a) in residue[step.magnitude_channel].iter_mut().zip(&mut angles) {
            (*m, *a) = mapping::decouple(*m, *a);
        }
        residue[step.angle_channel] = angles;
    }

    let pcm = floor_curves
        .iter()
        .zip(&residue)
        .map(|(curve, residue)| match curve {
            Some(curve) => {
                let spectrum: Vec<f32> = curve.iter().zip(residue).map(|(&f, &r)| f * r).collect();
                let transform = transforms
                    .iter()
                    .find(|transform| transform.block_size() == n)
                    .expect("a block is one of the stream's two sizes");
                let mut pcm = transform.transform(&spectrum);
                for (sample, &w) in pcm.iter_mut().zip(window) {
                    *sample *= w;
                }
                if is_plausible(&pcm) {
                    pcm
                } else {
                    vec![0.0; n]
                }
            }
            None => vec![0.0; n],
        })
        .collect();

    Ok(Some(Block { n, pcm }))
}

/// The parsed headers of a Vorbis stream, and the tables built from them.
/// The tables are built once, and not once for each block.
struct Headers {
    id: headers::IdentificationHeader,
    setup: SetupHeader,
    /// One inverse MDCT for each block size.
    transforms: [InverseMdct; 2],
    windows: Windows,
}

impl Headers {
    /// Packet 0 is the identification header.
    /// Packet 1 is the comment header, which is validated but never parsed.
    /// Packet 2 is the setup header.
    fn parse(packets: &[Vec<u8>]) -> Result<Self, AudioError> {
        if packets.len() < 3 {
            return Err(AudioError::MalformedVorbisHeader(
                "fewer than the 3 required header packets",
            ));
        }
        let id = headers::parse_identification(&packets[0])?;
        headers::validate_comment_header(&packets[1])?;
        let setup = SetupHeader::parse(&packets[2], id.channels as usize)?;
        let transforms = [
            InverseMdct::new(id.blocksize_0 as usize),
            InverseMdct::new(id.blocksize_1 as usize),
        ];
        let windows = Windows::new(id.blocksize_0 as usize, id.blocksize_1 as usize);
        Ok(Self {
            id,
            setup,
            transforms,
            windows,
        })
    }
}

/// Overlap-add, one block at a time.
/// This turns a sequence of decoded [`Block`]s into finished PCM.
/// It keeps only the part of the previous block that the next block must still complete.
///
/// The blocks are placed so that the quarter point of each block is on the three-quarter point of the previous block.
/// These are the two points around which the windows of the two blocks taper, for any two block sizes (see `mdct::asymmetric_window`).
/// So a block completes exactly the samples between the centre of the previous block and its own centre.
/// This is a quarter of the size of each block.
/// The first block completes nothing, because its left half overlaps nothing and is thrown away.
/// The half block after the last centre is also never completed.
struct Overlap {
    /// For each channel, the samples from the centre of the previous block onwards.
    /// These samples still wait for the next block to be added to them.
    pending: Vec<Vec<f32>>,
    /// The size of the previous block, or `None` before the first block.
    previous_n: Option<usize>,
    /// The number of frames given out so far.
    emitted: u64,
    /// The true length of the stream in frames, when the container records it.
    /// The output stops at this length.
    /// Without it, the output continues after the real end by up to one block.
    /// The reason is that the encoder pads its input to fill a whole last block, and only the container knows where the padding starts.
    total_frames: Option<u64>,
}

impl Overlap {
    fn new(channels: usize, total_frames: Option<u64>) -> Self {
        Self {
            pending: vec![Vec::new(); channels],
            previous_n: None,
            emitted: 0,
            total_frames,
        }
    }

    /// Returns to the state before the first block.
    fn reset(&mut self) {
        for channel in &mut self.pending {
            channel.clear();
        }
        self.previous_n = None;
        self.emitted = 0;
    }

    /// Adds one block, and appends the frames that this block completes (interleaved) to `out`.
    fn push(&mut self, block: &Block, out: &mut Vec<f32>) {
        let n = block.n;
        let Some(previous_n) = self.previous_n.replace(n) else {
            for (pending, pcm) in self.pending.iter_mut().zip(&block.pcm) {
                pending.extend_from_slice(&pcm[n / 2..]);
            }
            return;
        };

        // `pending` starts at the centre of the previous block.
        // This block starts a quarter of its own size before the three-quarter point of the previous block.
        // So this block starts at `previous_n / 4 - n / 4` from that centre.
        // The start is before that centre when a long block follows a short block, and in that part the window of the long block is still zero.
        let skipped = (n / 4).saturating_sub(previous_n / 4);
        let offset = (previous_n / 4).saturating_sub(n / 4);
        for (pending, pcm) in self.pending.iter_mut().zip(&block.pcm) {
            let incoming = &pcm[skipped..];
            if pending.len() < offset + incoming.len() {
                pending.resize(offset + incoming.len(), 0.0);
            }
            for (slot, &v) in pending[offset..].iter_mut().zip(incoming) {
                *slot += v;
            }
        }

        // From the centre of the previous block to the centre of this block.
        let completed = previous_n / 4 + n / 4;
        let wanted = match self.total_frames {
            Some(total) => completed
                .min(usize::try_from(total - self.emitted.min(total)).unwrap_or(usize::MAX)),
            None => completed,
        };
        let channels = self.pending.len();
        let start = out.len();
        out.resize(start + wanted * channels, 0.0);
        for (ch, channel) in self.pending.iter().enumerate() {
            let slots = out[start..].iter_mut().skip(ch).step_by(channels);
            for (slot, &sample) in slots.zip(&channel[..wanted]) {
                *slot = sample;
            }
        }
        self.emitted += wanted as u64;
        // The next block needs only the second half of this block.
        // The window of a damaged block can say that the next block is long when it is not, and the end of the block then goes on under two blocks.
        // Such an end is dropped here, so each frame depends on two blocks only, wherever the decoder started.
        for (pending, pcm) in self.pending.iter_mut().zip(&block.pcm) {
            pending.clear();
            pending.extend_from_slice(&pcm[n / 2..]);
        }
    }
}

/// Decodes the packets of a full Vorbis I stream (as demuxed by [`crate::ogg::demux`]) into PCM, all at once.
/// The first three packets are the header packets, and every packet after them is one audio block.
///
/// `total_frames` is the true length of the stream in PCM frames, when the container records it ([`crate::ogg::Demuxed::final_granule_position`]).
/// The decoded audio is cut to this length.
/// Without it, the result continues after the real end by up to one block of the padding of the encoder.
///
/// Every sample of the result is a finite number within ±200, for any stream.
/// No block holds a sample beyond 100, which is one hundred times full scale (`MAX_BLOCK_PEAK`).
/// A block that would hold such a sample is played as silence.
/// At most two blocks overlap on one sample.
///
/// This function is [`Decoder`] run to the end in one step.
/// Use [`Decoder`] directly to decode a long stream while it plays, without holding all of its PCM.
pub fn decode(packets: &[Vec<u8>], total_frames: Option<u64>) -> Result<Clip, AudioError> {
    let headers = Headers::parse(packets)?;
    let mut overlap = Overlap::new(headers.id.channels as usize, total_frames);
    let mut samples = Vec::new();
    for packet in &packets[3..] {
        if let Some(block) = decode_block(packet, &headers)? {
            overlap.push(&block, &mut samples);
        }
    }
    Ok(Clip {
        samples,
        sample_rate: headers.id.sample_rate,
        channels: headers.id.channels as u16,
    })
}

/// A Vorbis stream that is decoded a little at a time.
/// Each call to [`Decoder::next_frames`] decodes only enough packets to complete some more audio.
/// A long piece of music needs this: five minutes of stereo is 100 MB as PCM, but the packets that this decoder holds are 16 MB.
///
/// Produces exactly the same samples as [`decode`], in the same order.
pub struct Decoder {
    /// The packets are shared with every other decoder of the same stream (see [`Decoder::from_start`]), and so are the headers.
    /// The packets and the headers are never changed after they are read.
    packets: Arc<Vec<Vec<u8>>>,
    headers: Arc<Headers>,
    total_frames: Option<u64>,
    overlap: Overlap,
    /// The index into `packets` of the next audio packet to decode.
    next_packet: usize,
}

impl Decoder {
    /// Takes the packets and the true length of a stream (see [`decode`]) and parses the headers of the stream.
    /// No audio is decoded yet.
    pub fn new(packets: Vec<Vec<u8>>, total_frames: Option<u64>) -> Result<Self, AudioError> {
        let headers = Headers::parse(&packets)?;
        let overlap = Overlap::new(headers.id.channels as usize, total_frames);
        Ok(Self {
            packets: Arc::new(packets),
            headers: Arc::new(headers),
            total_frames,
            overlap,
            next_packet: 3,
        })
    }

    /// Makes another decoder of the same stream, placed at the start of the stream, wherever this decoder is now.
    /// The two decoders share the packets of the stream and the data built from its headers.
    /// So a second decoder costs almost nothing, in time or in memory.
    /// This makes it possible to play a piece of music any number of times, even over itself.
    pub fn from_start(&self) -> Decoder {
        Decoder {
            packets: self.packets.clone(),
            headers: self.headers.clone(),
            total_frames: self.total_frames,
            overlap: Overlap::new(self.headers.id.channels as usize, self.total_frames),
            next_packet: 3,
        }
    }

    /// The true length of the stream in frames, when the container records it.
    pub fn frame_count(&self) -> Option<u64> {
        self.total_frames
    }

    pub fn sample_rate(&self) -> u32 {
        self.headers.id.sample_rate
    }

    pub fn channels(&self) -> u16 {
        self.headers.id.channels as u16
    }

    /// The next run of interleaved frames, or `None` when the stream is finished.
    /// A run is what one packet completes.
    /// A run is at most half a long block (usually 1024 frames), and it is never empty.
    pub fn next_frames(&mut self) -> Result<Option<Vec<f32>>, AudioError> {
        let mut frames = Vec::new();
        while frames.is_empty() {
            let Some(packet) = self.packets.get(self.next_packet) else {
                return Ok(None);
            };
            self.next_packet += 1;
            if let Some(block) = decode_block(packet, &self.headers)? {
                self.overlap.push(&block, &mut frames);
            }
        }
        Ok(Some(frames))
    }

    /// Goes to the last place from which `frame` can be decoded, and returns the frame that [`Decoder::next_frames`] then starts with.
    /// This frame is at most half a long block before `frame`.
    /// If `frame` is past the end of the stream, the decoder goes to the end and returns the length of the stream.
    ///
    /// The frames are exactly the frames that the decoder gives there when it decodes from the start.
    /// Nothing is decoded here: the function reads only the first bits of each packet, which say how long its block is.
    pub fn seek(&mut self, frame: u64) -> u64 {
        self.overlap.reset();
        let total = self.total_frames.unwrap_or(u64::MAX);
        // The packet and the size of the last block, and the first frame that this block does not complete.
        let mut previous: Option<(usize, usize)> = None;
        let mut completed = 0u64;
        for (index, packet) in self.packets.iter().enumerate().skip(3) {
            let Headers {
                id, setup, windows, ..
            } = &*self.headers;
            let header = read_block_header(&mut BitReader::new(packet), id, setup, windows);
            let Ok(Some(BlockHeader { n, .. })) = header else {
                // A packet that carries no block completes nothing.
                continue;
            };
            if let Some((before, previous_n)) = previous {
                let next = completed + (previous_n / 4 + n / 4) as u64;
                if frame < next.min(total) {
                    // This block completes `frame`, with the second half of the block before it.
                    self.next_packet = before;
                    self.overlap.emitted = completed;
                    return completed;
                }
                completed = next;
            }
            previous = Some((index, n));
        }
        self.next_packet = self.packets.len();
        completed.min(total)
    }

    /// Returns to the start of the stream, to decode the stream again.
    pub fn rewind(&mut self) {
        self.next_packet = 3;
        self.overlap.reset();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // What this module decodes *to* is checked from end to end in `tests/vorbis_reference.rs`, against reference decodes of real files.
    // The logic of each stage is checked in the file of that stage.
    // Only the guards at the stream level are tested here.

    #[test]
    fn a_block_is_plausible_up_to_a_hundred_times_full_scale() {
        assert!(is_plausible(&[]));
        assert!(is_plausible(&[0.0, 0.9, -1.2, 0.3]));
        assert!(is_plausible(&[MAX_BLOCK_PEAK, -MAX_BLOCK_PEAK]));

        // One bad sample is enough, with a positive or a negative sign.
        // A sample with no value is also enough: an infinity, or a NaN.
        // A NaN is not beyond any value, but it is also not within any value.
        for bad in [
            100.5,
            -100.5,
            1e9,
            f32::MAX,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
        ] {
            assert!(!is_plausible(&[0.25, bad, 0.25]), "{bad}");
        }
    }

    #[test]
    fn rejects_a_stream_without_its_three_header_packets() {
        let err = decode(&[vec![1], vec![3]], None).unwrap_err();
        assert_eq!(
            err,
            AudioError::MalformedVorbisHeader("fewer than the 3 required header packets")
        );
    }

    #[test]
    fn a_decoder_goes_to_a_place_and_gives_the_same_frames_from_there() {
        let all = |decoder: &mut Decoder| {
            let mut samples = Vec::new();
            while let Some(frames) = decoder.next_frames().unwrap() {
                samples.extend(frames);
            }
            samples
        };
        for file in [
            &include_bytes!("../../tests/fixtures/mono_8k_libvorbis_q2.ogg")[..],
            include_bytes!("../../tests/fixtures/stereo_22k_libvorbis_q4.ogg"),
            include_bytes!("../../tests/fixtures/stereo_44k_ffmpeg_native.ogg"),
            include_bytes!("../../tests/fixtures/surround_51_libvorbis_q3.ogg"),
        ] {
            let mut decoder = crate::open_ogg_vorbis(file).unwrap();
            let channels = usize::from(decoder.channels());
            let half_block = u64::from(decoder.headers.id.blocksize_1 / 2);
            let whole = all(&mut decoder);
            let frames = (whole.len() / channels) as u64;
            assert_eq!(decoder.frame_count(), Some(frames));
            for frame in (0..frames).step_by(61).chain([1, frames - 1]) {
                let from = decoder.seek(frame);
                assert!(
                    from <= frame && frame - from < half_block,
                    "{from}, {frame}"
                );
                let rest = all(&mut decoder);
                assert!(rest == whole[from as usize * channels..], "from {frame}");
            }
            // Past the end, there is nothing left, and the decoder can still go back.
            for past in [frames, frames + 1, u64::MAX] {
                assert_eq!(decoder.seek(past), frames);
                assert_eq!(decoder.next_frames().unwrap(), None);
            }
            assert_eq!(decoder.seek(0), 0);
            assert!(all(&mut decoder) == whole);
        }
    }

    #[test]
    fn a_decoder_goes_to_the_same_frames_in_a_damaged_stream_too() {
        for file in [
            &include_bytes!("../../tests/fixtures/stereo_22k_libvorbis_q4.ogg")[..],
            include_bytes!("../../tests/fixtures/surround_51_libvorbis_q3.ogg"),
        ] {
            let sound = crate::open_ogg_vorbis(file).unwrap();
            // The first bits of a packet say the size of its block and of its neighbours, so these bits are the ones that matter.
            for (packet, bit) in (3..sound.packets.len().min(12))
                .flat_map(|packet| (0..4).map(move |bit| (packet, bit)))
            {
                let mut packets = (*sound.packets).clone();
                packets[packet][0] ^= 1 << bit;
                let open = || Decoder::new(packets.clone(), sound.total_frames).unwrap();
                // The frames up to the end, or up to the first packet that cannot be read.
                let all = |decoder: &mut Decoder| {
                    let mut samples = Vec::new();
                    while let Ok(Some(frames)) = decoder.next_frames() {
                        samples.extend(frames);
                    }
                    samples
                };
                let whole = all(&mut open());
                let channels = usize::from(sound.channels());
                for frame in (0..(whole.len() / channels) as u64).step_by(397) {
                    let mut decoder = open();
                    let from = decoder.seek(frame) as usize * channels;
                    let rest = all(&mut decoder);
                    assert!(rest == whole[from..], "packet {packet}, bit {bit}, {frame}");
                }
            }
        }
    }

    #[test]
    fn a_small_header_cannot_name_a_huge_number_of_codebooks() {
        use super::bitreader::{BitWriter, ilog};
        // Each codebook is small enough alone.
        let entries: u32 = 1 << 19;
        let mut w = BitWriter::new();
        w.write(5, 8);
        for byte in b"vorbis" {
            w.write(u32::from(*byte), 8);
        }
        w.write(255, 8);
        for _ in 0..256 {
            w.write(0x0056_4342, 24);
            w.write(1, 16);
            w.write(entries, 24);
            w.write(1, 1);
            w.write(23, 5);
            w.write(entries, ilog(entries));
            w.write(0, 4);
        }
        let header = w.finish();
        assert!(header.len() < 4000);
        assert_eq!(
            SetupHeader::parse(&header, 1).err(),
            Some(AudioError::MalformedVorbisHeader(codebook::TOO_MANY_VALUES))
        );
    }
}
