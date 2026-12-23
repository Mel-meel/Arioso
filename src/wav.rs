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

use crate::clip::Clip;
use crate::error::AudioError;
use crate::reader::Reader;

const RIFF_TAG: &[u8; 4] = b"RIFF";
const WAVE_TAG: &[u8; 4] = b"WAVE";
const FMT_TAG: &[u8; 4] = b"fmt ";
const DATA_TAG: &[u8; 4] = b"data";

/// The PCM (uncompressed) format tag in the `fmt ` chunk.
/// This is the only format tag that this parser accepts.
/// Real WAV files can also carry `WAVE_FORMAT_IEEE_FLOAT` (3) or `WAVE_FORMAT_EXTENSIBLE` (0xFFFE) data.
/// This parser does not support these two formats for now.
const WAVE_FORMAT_PCM: u16 = 1;

struct FmtChunk {
    audio_format: u16,
    channels: u16,
    sample_rate: u32,
    bits_per_sample: u16,
}

/// Parses a WAV file that is already read into memory.
/// The parser supports only 16-bit PCM, mono or stereo (see [`AudioError::UnsupportedSampleFormat`]).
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
            let audio_format = r.u16()?;
            let channels = r.u16()?;
            let sample_rate = r.u32()?;
            let _byte_rate = r.u32()?;
            let _block_align = r.u16()?;
            let bits_per_sample = r.u16()?;
            fmt = Some(FmtChunk {
                audio_format,
                channels,
                sample_rate,
                bits_per_sample,
            });
            // The `fmt ` chunk can carry extra bytes (cbSize + extension data) after the 16 bytes of the PCM core that were read above.
            // So skip to the declared end of the chunk, and do not assume that the chunk has exactly 16 bytes.
            r.seek(chunk_start + size);
        } else if tag == DATA_TAG {
            pcm_bytes = Some(r.bytes(size)?);
        } else {
            r.seek(r.position() + size);
        }

        // Chunks are padded to an even length.
        // Skip the pad byte if the data of this chunk had an odd number of bytes.
        if size % 2 == 1 {
            r.seek(r.position() + 1);
        }
    }

    let fmt = fmt.ok_or(AudioError::MissingChunk("fmt "))?;
    let pcm_bytes = pcm_bytes.ok_or(AudioError::MissingChunk("data"))?;

    if fmt.audio_format != WAVE_FORMAT_PCM
        || fmt.bits_per_sample != 16
        || !(1..=2).contains(&fmt.channels)
    {
        return Err(AudioError::UnsupportedSampleFormat {
            bits_per_sample: fmt.bits_per_sample,
            channels: fmt.channels,
        });
    }

    // The sample rate of a clip sets the step of its playback.
    // At 0 Hz, the playback would stay on the first frame for ever.
    if fmt.sample_rate == 0 {
        return Err(AudioError::MalformedWav(
            "fmt chunk declares a sample rate of 0",
        ));
    }

    let samples = pcm_bytes
        .chunks_exact(2)
        .map(|b| i16::from_le_bytes([b[0], b[1]]) as f32 / 32768.0)
        .collect();

    Ok(Clip {
        samples,
        sample_rate: fmt.sample_rate,
        channels: fmt.channels,
    })
}

/// Writes `clip` as a WAV file in 16-bit PCM, which is the one layout that [`parse`] reads.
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
        assert_eq!(
            err,
            AudioError::UnsupportedSampleFormat {
                bits_per_sample: 16,
                channels: 1
            }
        );
    }

    #[test]
    fn rejects_a_sample_rate_of_zero() {
        let file = build_wav(1, 0, &[100, 200]);
        let err = parse(&file).unwrap_err();
        assert_eq!(
            err,
            AudioError::MalformedWav("fmt chunk declares a sample rate of 0")
        );
    }

    #[test]
    fn rejects_an_unsupported_bit_depth() {
        let mut file = build_wav(1, 44_100, &[0, 0]);
        // bits_per_sample is at a fixed offset inside the fmt chunk.
        // The offset is RIFF(12) + "fmt "(4) + size(4) + audioFormat(2) + channels(2) + sampleRate(4) + byteRate(4) + blockAlign(2) = 34.
        let bits_per_sample_offset = 34;
        file[bits_per_sample_offset..bits_per_sample_offset + 2]
            .copy_from_slice(&8u16.to_le_bytes());
        let err = parse(&file).unwrap_err();
        assert_eq!(
            err,
            AudioError::UnsupportedSampleFormat {
                bits_per_sample: 8,
                channels: 1
            }
        );
    }
}
