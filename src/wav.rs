// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
// If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Parser for the WAV (RIFF/WAVE) container.
//! WAV is the uncompressed format that this crate reads.
//! See `crate::ogg` and `crate::vorbis` for the compressed format.
//!
//! Layout: a RIFF header of 12 bytes (`"RIFF"`, chunk size, `"WAVE"`), then a sequence of chunks.
//! Each chunk has a tag of 4 bytes, then a `u32` LE size, then that many bytes of data, padded to an even length.
//! This parser only looks for `fmt ` and `data`.
//! The parser does not reject any other chunk (for example `LIST` metadata).
//! The parser skips such a chunk, using the size that the chunk declares.
//! Real WAV files often carry extra chunks, and a minimal reader has no reason to fail on them.
//!
//! The `fmt ` chunk says how the samples are stored, with a format tag and a number of bits per sample.
//! This parser reads PCM samples of 8, 16, 24 or 32 bits, and floating-point samples of 32 bits.
//! Programs that make sound files often write one of these formats, and a game should not need to convert its files first.
//! The parser does not read compressed WAV formats (A-law, mu-law, ADPCM), floating-point samples of 64 bits, or more than two channels.

use crate::clip::Clip;
use crate::error::AudioError;
use crate::reader::{LOWEST_FILE_SAMPLE_RATE, Reader};

const RIFF_TAG: &[u8; 4] = b"RIFF";
const WAVE_TAG: &[u8; 4] = b"WAVE";
const FMT_TAG: &[u8; 4] = b"fmt ";
const DATA_TAG: &[u8; 4] = b"data";

/// The format tag of the `fmt ` chunk for samples that are whole numbers (PCM).
const WAVE_FORMAT_PCM: u16 = 1;
/// The format tag for samples that are floating-point numbers.
const WAVE_FORMAT_IEEE_FLOAT: u16 = 3;
/// The format tag that says that the real format tag is in the extension of the `fmt ` chunk.
/// Many programs write this tag for every file that has more than 16 bits per sample.
const WAVE_FORMAT_EXTENSIBLE: u16 = 0xFFFE;

/// The smallest size of a `fmt ` chunk that has the extension.
/// This is 16 bytes for the core, 2 bytes for the size of the extension, and 22 bytes for the extension.
const EXTENSIBLE_FMT_SIZE: usize = 40;

/// The last 14 bytes of the sub-format in the extension, for the formats that this parser reads.
/// The sub-format is an identifier of 16 bytes.
/// Its first two bytes are a format tag, with the same meaning as in a `fmt ` chunk with no extension.
/// For PCM and for floating-point samples, the other bytes are always the bytes below.
/// An identifier with other bytes names another kind of data (for example Ambisonic sound), and the parser refuses it.
const SUB_FORMAT_TAIL: [u8; 14] = [
    0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
];

struct FmtChunk {
    /// The format tag of the samples.
    /// When the chunk has the extension, this is the format tag that the extension gives.
    format: u16,
    channels: u16,
    sample_rate: u32,
    bits_per_sample: u16,
}

/// How the `data` chunk stores one sample.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SampleFormat {
    /// One byte with no sign, where 128 is silence.
    /// This is the only size that WAV stores with no sign.
    Unsigned8,
    /// A whole number with a sign, in 2 bytes.
    Signed16,
    /// A whole number with a sign, in 3 bytes.
    Signed24,
    /// A whole number with a sign, in 4 bytes.
    Signed32,
    /// A floating-point number in 4 bytes, where full scale is 1.0.
    Float32,
}

impl SampleFormat {
    /// Gives the sample format for a format tag and a number of bits per sample.
    /// Gives `None` when this parser does not read this pair.
    fn of(format: u16, bits_per_sample: u16) -> Option<Self> {
        match (format, bits_per_sample) {
            (WAVE_FORMAT_PCM, 8) => Some(Self::Unsigned8),
            (WAVE_FORMAT_PCM, 16) => Some(Self::Signed16),
            (WAVE_FORMAT_PCM, 24) => Some(Self::Signed24),
            (WAVE_FORMAT_PCM, 32) => Some(Self::Signed32),
            (WAVE_FORMAT_IEEE_FLOAT, 32) => Some(Self::Float32),
            _ => None,
        }
    }

    /// The number of bytes that one sample takes in the file.
    fn bytes(self) -> usize {
        match self {
            Self::Unsigned8 => 1,
            Self::Signed16 => 2,
            Self::Signed24 => 3,
            Self::Signed32 | Self::Float32 => 4,
        }
    }

    /// Converts the bytes of the `data` chunk to samples where full scale is 1.0.
    /// Bytes at the end that do not make a complete sample are ignored.
    fn decode(self, data: &[u8]) -> Vec<f32> {
        match self {
            Self::Unsigned8 => data
                .iter()
                .map(|&byte| (byte as f32 - 128.0) / 128.0)
                .collect(),
            Self::Signed16 => data
                .chunks_exact(2)
                .map(|b| i16::from_le_bytes([b[0], b[1]]) as f32 / 32_768.0)
                .collect(),
            // The 3 bytes go in the high part of a number of 4 bytes.
            // Then the shift to the right brings the number back to its size and keeps its sign.
            Self::Signed24 => data
                .chunks_exact(3)
                .map(|b| (i32::from_le_bytes([0, b[0], b[1], b[2]]) >> 8) as f32 / 8_388_608.0)
                .collect(),
            // An `f32` cannot hold every value of 32 bits, so `as` gives the nearest value that an `f32` can hold.
            // The largest values become exactly 1.0.
            Self::Signed32 => data
                .chunks_exact(4)
                .map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f32 / 2_147_483_648.0)
                .collect(),
            // A file can hold a value that is not a number, or an infinite value.
            // Such a value would spoil everything that is mixed with it, so it becomes silence.
            Self::Float32 => data
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .map(|sample| if sample.is_finite() { sample } else { 0.0 })
                .collect(),
        }
    }
}

/// Parses a WAV file that is already read into memory.
///
/// The parser reads PCM samples of 8, 16, 24 or 32 bits, and floating-point samples of 32 bits, in mono or in stereo.
/// The parser also reads these formats when the `fmt ` chunk has the extension (`WAVE_FORMAT_EXTENSIBLE`).
/// For any other format, the parser gives [`AudioError::UnsupportedSampleFormat`].
///
/// Every format becomes samples of the same kind, where full scale is 1.0.
/// So a clip takes the same memory for each frame, whatever the format of its file.
pub fn parse(data: &[u8]) -> Result<Clip, AudioError> {
    let mut r = Reader::new(data);
    if r.bytes(4)? != RIFF_TAG {
        return Err(AudioError::NotRiff);
    }
    let _riff_size = r.u32()?;
    if r.bytes(4)? != WAVE_TAG {
        return Err(AudioError::NotWave);
    }

    let mut fmt: Option<FmtChunk> = None;
    let mut pcm_bytes: Option<&[u8]> = None;

    while r.position() + 8 <= data.len() {
        let tag = r.bytes(4)?;
        let size = r.u32()? as usize;

        if tag == FMT_TAG {
            let chunk_start = r.position();
            let mut format = r.u16()?;
            let channels = r.u16()?;
            let sample_rate = r.u32()?;
            let _byte_rate = r.u32()?;
            let _block_align = r.u16()?;
            let bits_per_sample = r.u16()?;
            if format == WAVE_FORMAT_EXTENSIBLE {
                if size < EXTENSIBLE_FMT_SIZE {
                    return Err(AudioError::MalformedWav(
                        "fmt chunk has the extensible format tag, but it is too short to hold the extension",
                    ));
                }
                let _extension_size = r.u16()?;
                // A file can use fewer bits than a sample has room for, for example 20 bits in 3 bytes.
                // The bits that are used are the high bits, so the samples are read in the same way and this number is not needed.
                let _valid_bits_per_sample = r.u16()?;
                let _channel_mask = r.u32()?;
                let sub_format = r.bytes(16)?;
                // With an unknown sub-format, the format tag stays the extensible tag, and the file is refused below.
                if sub_format[2..] == SUB_FORMAT_TAIL {
                    format = u16::from_le_bytes([sub_format[0], sub_format[1]]);
                }
            }
            fmt = Some(FmtChunk {
                format,
                channels,
                sample_rate,
                bits_per_sample,
            });
            // The `fmt ` chunk can carry more bytes after the bytes that were read above.
            // So skip to the declared end of the chunk, and do not assume a size.
            r.seek(chunk_start.saturating_add(size));
        } else if tag == DATA_TAG {
            pcm_bytes = Some(r.bytes(size)?);
        } else {
            r.seek(r.position().saturating_add(size));
        }

        // Chunks are padded to an even length.
        // Skip the pad byte if the data of this chunk had an odd number of bytes.
        if size % 2 == 1 {
            r.seek(r.position().saturating_add(1));
        }
    }

    let fmt = fmt.ok_or(AudioError::MissingChunk("fmt "))?;
    let pcm_bytes = pcm_bytes.ok_or(AudioError::MissingChunk("data"))?;

    let unsupported = AudioError::UnsupportedSampleFormat {
        format: fmt.format,
        bits_per_sample: fmt.bits_per_sample,
        channels: fmt.channels,
    };
    if !(1..=2).contains(&fmt.channels) {
        return Err(unsupported);
    }
    let format = SampleFormat::of(fmt.format, fmt.bits_per_sample).ok_or(unsupported)?;

    // The sample rate of a clip sets the step of its playback.
    // At 0 Hz, the playback would stay on the first frame for ever.
    // At a few hertz, a small file would become gigabytes at the rate of the device.
    if fmt.sample_rate < LOWEST_FILE_SAMPLE_RATE {
        return Err(AudioError::MalformedWav(
            "fmt chunk declares a sample rate that is too low for a recording",
        ));
    }

    // Keep only complete frames.
    // With half a frame at the end of a stereo file, the left side and the right side would not have the same number of samples.
    let frame_bytes = format.bytes() * fmt.channels as usize;
    let complete = pcm_bytes.len() - pcm_bytes.len() % frame_bytes;

    Ok(Clip {
        samples: format.decode(&pcm_bytes[..complete]),
        sample_rate: fmt.sample_rate,
        channels: fmt.channels,
    })
}

/// Writes `clip` as a WAV file in 16-bit PCM, which is one of the layouts that [`parse`] reads.
/// So [`parse`] reads back what was written, to the nearest of the 65 536 levels that a 16-bit sample has.
/// A sample beyond full scale is brought back to full scale.
/// A sample that is not a number is written as silence.
///
/// Use this function to put a clip made by the program in a sound bank (see `crate::bank`), or on disk.
pub fn encode(clip: &Clip) -> Vec<u8> {
    let channels = clip.channels.max(1);
    let data_bytes = (clip.samples.len() * 2).min(u32::MAX as usize - 36) & !1;
    let mut file = Vec::with_capacity(44 + data_bytes);
    file.extend_from_slice(b"RIFF");
    file.extend_from_slice(&(36 + data_bytes as u32).to_le_bytes());
    file.extend_from_slice(b"WAVE");
    file.extend_from_slice(b"fmt ");
    file.extend_from_slice(&16u32.to_le_bytes());
    // PCM.
    file.extend_from_slice(&1u16.to_le_bytes());
    file.extend_from_slice(&channels.to_le_bytes());
    file.extend_from_slice(&clip.sample_rate.to_le_bytes());
    let block_align = channels.saturating_mul(2);
    let byte_rate = clip.sample_rate.saturating_mul(block_align as u32);
    file.extend_from_slice(&byte_rate.to_le_bytes());
    file.extend_from_slice(&block_align.to_le_bytes());
    file.extend_from_slice(&16u16.to_le_bytes());
    file.extend_from_slice(b"data");
    file.extend_from_slice(&(data_bytes as u32).to_le_bytes());
    for &sample in &clip.samples[..data_bytes / 2] {
        // `as` converts a float to the nearest whole number that an `i16` can hold.
        // `as` converts a NaN to 0.
        let level = (sample * 32768.0).round() as i16;
        file.extend_from_slice(&level.to_le_bytes());
    }
    file
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_is_written_is_read_back() {
        let clip = Clip {
            samples: vec![
                0.0,
                0.5,
                -0.25,
                1.0,
                -1.0,
                3.0,
                -7.0,
                f32::NAN,
                1.0 / 32768.0,
            ],
            sample_rate: 22_050,
            channels: 1,
        };
        let file = encode(&clip);
        // The lengths in the header are the lengths of the file.
        // Other programs use these lengths, but `parse` uses the chunks.
        let field = |at: usize| u32::from_le_bytes(file[at..at + 4].try_into().unwrap()) as usize;
        assert_eq!(field(4), file.len() - 8, "what follows the RIFF header");
        assert_eq!(field(40), file.len() - 44, "the samples");
        assert_eq!(field(28), 22_050 * 2, "bytes per second");
        let read = parse(&file).unwrap();
        assert_eq!((read.sample_rate, read.channels), (22_050, 1));
        let top = 32767.0 / 32768.0;
        assert_eq!(
            read.samples,
            [0.0, 0.5, -0.25, top, -1.0, top, -1.0, 0.0, 1.0 / 32768.0]
        );

        // A stereo clip keeps its frames.
        // An empty clip gives an empty file.
        let stereo = Clip {
            samples: vec![0.25, -0.25, 0.5, -0.5],
            sample_rate: 48_000,
            channels: 2,
        };
        let read = parse(&encode(&stereo)).unwrap();
        assert_eq!((read.channels, read.frame_count()), (2, 2));
        assert_eq!(read.samples, stereo.samples);
        let empty = Clip {
            samples: Vec::new(),
            sample_rate: 8000,
            channels: 1,
        };
        assert_eq!(parse(&encode(&empty)).unwrap().frame_count(), 0);
    }

    /// Builds a minimal WAV file that is well formed: a PCM `fmt ` chunk (16 bytes, no extension), and a `data` chunk with the given i16 samples.
    fn build_wav(channels: u16, sample_rate: u32, samples: &[i16]) -> Vec<u8> {
        let bits_per_sample = 16u16;
        let block_align = channels * (bits_per_sample / 8);
        let byte_rate = sample_rate * block_align as u32;

        let mut fmt_chunk = Vec::new();
        fmt_chunk.extend_from_slice(&WAVE_FORMAT_PCM.to_le_bytes());
        fmt_chunk.extend_from_slice(&channels.to_le_bytes());
        fmt_chunk.extend_from_slice(&sample_rate.to_le_bytes());
        fmt_chunk.extend_from_slice(&byte_rate.to_le_bytes());
        fmt_chunk.extend_from_slice(&block_align.to_le_bytes());
        fmt_chunk.extend_from_slice(&bits_per_sample.to_le_bytes());

        let mut data_chunk = Vec::new();
        for &s in samples {
            data_chunk.extend_from_slice(&s.to_le_bytes());
        }

        let mut riff_body = Vec::new();
        riff_body.extend_from_slice(WAVE_TAG);
        riff_body.extend_from_slice(FMT_TAG);
        riff_body.extend_from_slice(&(fmt_chunk.len() as u32).to_le_bytes());
        riff_body.extend_from_slice(&fmt_chunk);
        riff_body.extend_from_slice(DATA_TAG);
        riff_body.extend_from_slice(&(data_chunk.len() as u32).to_le_bytes());
        riff_body.extend_from_slice(&data_chunk);

        let mut file = Vec::new();
        file.extend_from_slice(RIFF_TAG);
        file.extend_from_slice(&(riff_body.len() as u32).to_le_bytes());
        file.extend_from_slice(&riff_body);
        file
    }

    #[test]
    fn parses_a_minimal_mono_wav() {
        let samples = [0i16, 16384, -32768, 32767];
        let data = build_wav(1, 44_100, &samples);
        let clip = parse(&data).expect("should parse");
        assert_eq!(clip.channels, 1);
        assert_eq!(clip.sample_rate, 44_100);
        assert_eq!(clip.samples.len(), 4);
        assert_eq!(clip.samples[0], 0.0);
        assert!((clip.samples[1] - 0.5).abs() < 1e-4);
        assert_eq!(clip.samples[2], -1.0);
    }

    #[test]
    fn parses_a_stereo_wav_keeping_samples_interleaved() {
        // L0 R0 L1 R1
        let samples = [1000i16, -1000, 2000, -2000];
        let data = build_wav(2, 22_050, &samples);
        let clip = parse(&data).expect("should parse");
        assert_eq!(clip.channels, 2);
        assert_eq!(clip.frame_count(), 2);
    }

    #[test]
    fn skips_an_unknown_chunk_between_fmt_and_data() {
        let mut file = build_wav(1, 8_000, &[100, 200]);
        // Insert a fake "LIST" chunk of 6 bytes (padded to 6, which is even) just after the RIFF/WAVE header, before `fmt `.
        let mut extra = Vec::new();
        extra.extend_from_slice(b"LIST");
        extra.extend_from_slice(&6u32.to_le_bytes());
        extra.extend_from_slice(b"abcdef");
        file.splice(12..12, extra);
        // Correct the RIFF chunk size to count the inserted bytes.
        let new_riff_size = (file.len() - 8) as u32;
        file[4..8].copy_from_slice(&new_riff_size.to_le_bytes());

        let clip = parse(&file).expect("should parse despite the unknown chunk");
        assert_eq!(clip.samples.len(), 2);
    }

    #[test]
    fn skips_the_pad_byte_after_a_chunk_with_an_odd_size() {
        let mut file = build_wav(1, 8_000, &[100, 200]);
        // Insert a chunk of 5 bytes, and the pad byte that follows it, before `fmt `.
        // The size that the chunk declares does not count the pad byte.
        let mut extra = Vec::new();
        extra.extend_from_slice(b"LIST");
        extra.extend_from_slice(&5u32.to_le_bytes());
        extra.extend_from_slice(b"abcde");
        extra.push(0);
        file.splice(12..12, extra);
        let new_riff_size = (file.len() - 8) as u32;
        file[4..8].copy_from_slice(&new_riff_size.to_le_bytes());

        let clip = parse(&file).expect("should parse despite the odd chunk");
        assert_eq!(clip.samples.len(), 2);
    }

    #[test]
    fn rejects_a_file_without_the_riff_magic() {
        let err = parse(b"NOPE0000WAVE").unwrap_err();
        assert_eq!(err, AudioError::NotRiff);
    }

    #[test]
    fn rejects_a_riff_file_that_isnt_wave() {
        let mut file = Vec::new();
        file.extend_from_slice(RIFF_TAG);
        file.extend_from_slice(&4u32.to_le_bytes());
        file.extend_from_slice(b"AVI ");
        let err = parse(&file).unwrap_err();
        assert_eq!(err, AudioError::NotWave);
    }

    #[test]
    fn rejects_missing_data_chunk() {
        let mut riff_body = Vec::new();
        riff_body.extend_from_slice(WAVE_TAG);
        riff_body.extend_from_slice(FMT_TAG);
        let fmt_chunk = {
            let mut c = Vec::new();
            c.extend_from_slice(&WAVE_FORMAT_PCM.to_le_bytes());
            c.extend_from_slice(&1u16.to_le_bytes());
            c.extend_from_slice(&44_100u32.to_le_bytes());
            c.extend_from_slice(&88_200u32.to_le_bytes());
            c.extend_from_slice(&2u16.to_le_bytes());
            c.extend_from_slice(&16u16.to_le_bytes());
            c
        };
        riff_body.extend_from_slice(&(fmt_chunk.len() as u32).to_le_bytes());
        riff_body.extend_from_slice(&fmt_chunk);

        let mut file = Vec::new();
        file.extend_from_slice(RIFF_TAG);
        file.extend_from_slice(&(riff_body.len() as u32).to_le_bytes());
        file.extend_from_slice(&riff_body);

        let err = parse(&file).unwrap_err();
        assert_eq!(err, AudioError::MissingChunk("data"));
    }

    #[test]
    fn rejects_a_non_pcm_format_tag() {
        let mut file = build_wav(1, 44_100, &[0, 0]);
        // audioFormat is just after "fmt " and the size.
        // The offset is 12 (RIFF header) + 4 ("fmt ") + 4 (chunk size) = 20.
        let audio_format_offset = 20;
        file[audio_format_offset..audio_format_offset + 2].copy_from_slice(&3u16.to_le_bytes()); // This value is WAVE_FORMAT_IEEE_FLOAT.
        let err = parse(&file).unwrap_err();
        // Floating-point samples of 16 bits do not exist.
        assert_eq!(
            err,
            AudioError::UnsupportedSampleFormat {
                format: 3,
                bits_per_sample: 16,
                channels: 1
            }
        );
    }

    #[test]
    fn rejects_an_unsupported_bit_depth() {
        let mut file = build_wav(1, 44_100, &[0, 0]);
        // bits_per_sample is at a fixed offset inside the fmt chunk.
        // The offset is RIFF(12) + "fmt "(4) + size(4) + audioFormat(2) + channels(2) + sampleRate(4) + byteRate(4) + blockAlign(2) = 34.
        let bits_per_sample_offset = 34;
        file[bits_per_sample_offset..bits_per_sample_offset + 2]
            .copy_from_slice(&12u16.to_le_bytes());
        let err = parse(&file).unwrap_err();
        assert_eq!(
            err,
            AudioError::UnsupportedSampleFormat {
                format: 1,
                bits_per_sample: 12,
                channels: 1
            }
        );
    }

    /// Builds a WAV file with a `fmt ` chunk of 16 bytes and the given bytes in its `data` chunk.
    fn build_raw(format: u16, bits_per_sample: u16, channels: u16, data: &[u8]) -> Vec<u8> {
        let mut fmt_chunk = Vec::new();
        fmt_chunk.extend_from_slice(&format.to_le_bytes());
        fmt_chunk.extend_from_slice(&channels.to_le_bytes());
        fmt_chunk.extend_from_slice(&48_000u32.to_le_bytes());
        let block_align = channels * (bits_per_sample / 8);
        fmt_chunk.extend_from_slice(&(48_000 * block_align as u32).to_le_bytes());
        fmt_chunk.extend_from_slice(&block_align.to_le_bytes());
        fmt_chunk.extend_from_slice(&bits_per_sample.to_le_bytes());
        with_chunks(&fmt_chunk, data)
    }

    /// Builds a WAV file with a `fmt ` chunk that has the extension.
    /// `sub_format` is the identifier of 16 bytes that names the real format.
    fn build_extensible(
        bits_per_sample: u16,
        channels: u16,
        sub_format: [u8; 16],
        data: &[u8],
    ) -> Vec<u8> {
        let mut fmt_chunk = Vec::new();
        fmt_chunk.extend_from_slice(&WAVE_FORMAT_EXTENSIBLE.to_le_bytes());
        fmt_chunk.extend_from_slice(&channels.to_le_bytes());
        fmt_chunk.extend_from_slice(&48_000u32.to_le_bytes());
        let block_align = channels * (bits_per_sample / 8);
        fmt_chunk.extend_from_slice(&(48_000 * block_align as u32).to_le_bytes());
        fmt_chunk.extend_from_slice(&block_align.to_le_bytes());
        fmt_chunk.extend_from_slice(&bits_per_sample.to_le_bytes());
        // The size of the extension, the valid bits, and the mask of the channels (front left and front right).
        fmt_chunk.extend_from_slice(&22u16.to_le_bytes());
        fmt_chunk.extend_from_slice(&bits_per_sample.to_le_bytes());
        fmt_chunk.extend_from_slice(&3u32.to_le_bytes());
        fmt_chunk.extend_from_slice(&sub_format);
        with_chunks(&fmt_chunk, data)
    }

    /// The sub-format that names `format`, as the programs write it.
    fn sub_format(format: u16) -> [u8; 16] {
        let mut identifier = [0u8; 16];
        identifier[..2].copy_from_slice(&format.to_le_bytes());
        identifier[2..].copy_from_slice(&SUB_FORMAT_TAIL);
        identifier
    }

    fn with_chunks(fmt_chunk: &[u8], data: &[u8]) -> Vec<u8> {
        let mut riff_body = Vec::new();
        riff_body.extend_from_slice(WAVE_TAG);
        riff_body.extend_from_slice(FMT_TAG);
        riff_body.extend_from_slice(&(fmt_chunk.len() as u32).to_le_bytes());
        riff_body.extend_from_slice(fmt_chunk);
        riff_body.extend_from_slice(DATA_TAG);
        riff_body.extend_from_slice(&(data.len() as u32).to_le_bytes());
        riff_body.extend_from_slice(data);
        // A chunk with an odd number of bytes is followed by one pad byte.
        if data.len() % 2 == 1 {
            riff_body.push(0);
        }

        let mut file = Vec::new();
        file.extend_from_slice(RIFF_TAG);
        file.extend_from_slice(&(riff_body.len() as u32).to_le_bytes());
        file.extend_from_slice(&riff_body);
        file
    }

    #[test]
    fn reads_8_bit_samples_that_have_no_sign() {
        // 128 is silence, 0 is the lowest level and 255 is the highest level.
        let file = build_raw(WAVE_FORMAT_PCM, 8, 1, &[128, 0, 255, 192, 64]);
        let clip = parse(&file).expect("should parse");
        assert_eq!((clip.channels, clip.sample_rate), (1, 48_000));
        assert_eq!(clip.samples, [0.0, -1.0, 127.0 / 128.0, 0.5, -0.5]);
    }

    #[test]
    fn reads_24_bit_samples_with_their_sign() {
        let mut data = Vec::new();
        for level in [0i32, 0x40_0000, -0x40_0000, 0x7F_FFFF, -0x80_0000, 1, -1] {
            data.extend_from_slice(&level.to_le_bytes()[..3]);
        }
        let file = build_raw(WAVE_FORMAT_PCM, 24, 1, &data);
        let clip = parse(&file).expect("should parse");
        let step = 1.0 / 8_388_608.0;
        assert_eq!(
            clip.samples,
            [0.0, 0.5, -0.5, 1.0 - step, -1.0, step, -step]
        );
    }

    #[test]
    fn reads_32_bit_whole_numbers() {
        let mut data = Vec::new();
        for level in [
            0i32,
            0x4000_0000,
            -0x4000_0000,
            i32::MAX,
            i32::MIN,
            256,
            -256,
        ] {
            data.extend_from_slice(&level.to_le_bytes());
        }
        let file = build_raw(WAVE_FORMAT_PCM, 32, 1, &data);
        let clip = parse(&file).expect("should parse");
        let step = 256.0 / 2_147_483_648.0;
        // The highest level is not exactly 1.0 in the file, but an `f32` cannot tell the difference.
        assert_eq!(clip.samples, [0.0, 0.5, -0.5, 1.0, -1.0, step, -step]);
    }

    #[test]
    fn reads_32_bit_floats_and_silences_what_is_not_a_number() {
        let mut data = Vec::new();
        for level in [
            0.0f32,
            0.25,
            -0.75,
            1.5,
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            -1.0,
        ] {
            data.extend_from_slice(&level.to_le_bytes());
        }
        let file = build_raw(WAVE_FORMAT_IEEE_FLOAT, 32, 2, &data);
        let clip = parse(&file).expect("should parse");
        assert_eq!((clip.channels, clip.frame_count()), (2, 4));
        // A level above full scale is kept: the mixer limits the levels at its output.
        assert_eq!(clip.samples, [0.0, 0.25, -0.75, 1.5, 0.0, 0.0, 0.0, -1.0]);
    }

    #[test]
    fn every_bit_depth_gives_the_same_levels() {
        // The same four levels, written in each format.
        let levels = [0.0f32, 0.5, -0.5, -1.0];
        let mut u8s = Vec::new();
        let mut i16s = Vec::new();
        let mut i24s = Vec::new();
        let mut i32s = Vec::new();
        let mut f32s = Vec::new();
        for level in levels {
            u8s.push((level * 128.0 + 128.0) as u8);
            i16s.extend_from_slice(&((level * 32_768.0) as i16).to_le_bytes());
            i24s.extend_from_slice(&((level * 8_388_608.0) as i32).to_le_bytes()[..3]);
            i32s.extend_from_slice(&((level as f64 * 2_147_483_648.0) as i32).to_le_bytes());
            f32s.extend_from_slice(&level.to_le_bytes());
        }
        for (format, bits, data) in [
            (WAVE_FORMAT_PCM, 8, &u8s),
            (WAVE_FORMAT_PCM, 16, &i16s),
            (WAVE_FORMAT_PCM, 24, &i24s),
            (WAVE_FORMAT_PCM, 32, &i32s),
            (WAVE_FORMAT_IEEE_FLOAT, 32, &f32s),
        ] {
            let clip = parse(&build_raw(format, bits, 1, data)).expect("should parse");
            assert_eq!(clip.samples, levels, "format tag {format}, {bits} bits");
        }
    }

    #[test]
    fn reads_the_format_from_the_extension() {
        // 24-bit PCM, as many programs write it.
        let mut data = Vec::new();
        for level in [0x40_0000i32, -0x40_0000] {
            data.extend_from_slice(&level.to_le_bytes()[..3]);
        }
        let file = build_extensible(24, 2, sub_format(WAVE_FORMAT_PCM), &data);
        let clip = parse(&file).expect("should parse");
        assert_eq!((clip.channels, clip.sample_rate), (2, 48_000));
        assert_eq!(clip.samples, [0.5, -0.5]);

        // Floating-point samples.
        let mut data = Vec::new();
        for level in [0.25f32, -0.125] {
            data.extend_from_slice(&level.to_le_bytes());
        }
        let file = build_extensible(32, 1, sub_format(WAVE_FORMAT_IEEE_FLOAT), &data);
        assert_eq!(parse(&file).expect("should parse").samples, [0.25, -0.125]);

        // 16-bit PCM with the extension is the same as with no extension.
        let file = build_extensible(16, 1, sub_format(WAVE_FORMAT_PCM), &[0x00, 0x40]);
        assert_eq!(parse(&file).expect("should parse").samples, [0.5]);
    }

    #[test]
    fn rejects_an_extension_with_an_unknown_sub_format() {
        // The first two bytes say PCM, but the other bytes are not the bytes of a PCM identifier.
        let mut unknown = sub_format(WAVE_FORMAT_PCM);
        unknown[15] = 0x00;
        let file = build_extensible(16, 2, unknown, &[0, 0, 0, 0]);
        assert_eq!(
            parse(&file).unwrap_err(),
            AudioError::UnsupportedSampleFormat {
                format: WAVE_FORMAT_EXTENSIBLE,
                bits_per_sample: 16,
                channels: 2
            }
        );

        // A known identifier that names a format that the parser does not read: A-law.
        let file = build_extensible(8, 1, sub_format(6), &[0, 0]);
        assert_eq!(
            parse(&file).unwrap_err(),
            AudioError::UnsupportedSampleFormat {
                format: 6,
                bits_per_sample: 8,
                channels: 1
            }
        );
    }

    #[test]
    fn rejects_an_extensible_format_tag_with_no_extension() {
        let file = build_raw(WAVE_FORMAT_EXTENSIBLE, 24, 1, &[0, 0, 0]);
        assert_eq!(
            parse(&file).unwrap_err(),
            AudioError::MalformedWav(
                "fmt chunk has the extensible format tag, but it is too short to hold the extension"
            )
        );
    }

    #[test]
    fn rejects_formats_that_are_not_read() {
        for (format, bits, channels) in [
            // Floating-point samples of 64 bits.
            (WAVE_FORMAT_IEEE_FLOAT, 64, 1),
            // ADPCM, A-law and mu-law.
            (2, 4, 1),
            (6, 8, 1),
            (7, 8, 1),
            // No channel, and more than two channels.
            (WAVE_FORMAT_PCM, 24, 0),
            (WAVE_FORMAT_PCM, 24, 6),
            // No bits.
            (WAVE_FORMAT_PCM, 0, 1),
        ] {
            let file = build_raw(format, bits, channels, &[0; 48]);
            assert_eq!(
                parse(&file).unwrap_err(),
                AudioError::UnsupportedSampleFormat {
                    format,
                    bits_per_sample: bits,
                    channels
                },
                "format tag {format}, {bits} bits, {channels} channels"
            );
        }
    }

    #[test]
    fn keeps_only_complete_frames() {
        // Stereo in 24 bits: a frame has 6 bytes.
        // The file has one frame, then 5 bytes of a second frame.
        let mut data = Vec::new();
        for level in [0x40_0000i32, -0x40_0000, 0x20_0000] {
            data.extend_from_slice(&level.to_le_bytes()[..3]);
        }
        data.extend_from_slice(&[1, 2]);
        let file = build_raw(WAVE_FORMAT_PCM, 24, 2, &data);
        let clip = parse(&file).expect("should parse");
        assert_eq!(clip.frame_count(), 1);
        assert_eq!(clip.samples, [0.5, -0.5]);

        // Stereo in 16 bits, with a left sample that has no right sample.
        let file = build_raw(
            WAVE_FORMAT_PCM,
            16,
            2,
            &[0x00, 0x40, 0x00, 0xC0, 0x00, 0x20],
        );
        assert_eq!(parse(&file).expect("should parse").samples, [0.5, -0.5]);

        // A `data` chunk with nothing in it gives an empty clip, in every format.
        for (format, bits) in [(1, 8), (1, 16), (1, 24), (1, 32), (3, 32)] {
            let clip = parse(&build_raw(format, bits, 2, &[])).expect("should parse");
            assert_eq!(clip.frame_count(), 0);
        }
    }

    #[test]
    fn a_cut_file_never_makes_the_parser_panic() {
        // Each of these files is cut at every length: the parser gives a clip or an error.
        let files = [
            build_raw(WAVE_FORMAT_PCM, 24, 2, &[7; 24]),
            build_raw(WAVE_FORMAT_IEEE_FLOAT, 32, 1, &[7; 24]),
            build_extensible(24, 2, sub_format(WAVE_FORMAT_PCM), &[7; 24]),
        ];
        for file in &files {
            for length in 0..file.len() {
                let _ = parse(&file[..length]);
            }
        }
    }

    #[test]
    fn a_rate_that_no_recording_has_is_an_error() {
        // The rate is at byte 24 of the file.
        let mut file = build_raw(WAVE_FORMAT_PCM, 16, 1, &[7; 24]);
        for (rate, accepted) in [(0u32, false), (1, false), (999, false), (1000, true)] {
            file[24..28].copy_from_slice(&rate.to_le_bytes());
            assert_eq!(parse(&file).is_ok(), accepted, "{rate} Hz");
        }
    }
}
