// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
// If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

use std::fmt;

/// Everything that can go wrong when the crate parses an audio file.
/// The enum is flat on purpose, with a little context in each variant, and it is not one generic "malformed audio" error.
/// With a precise error location, the problem is fixed in two minutes.
/// Without it, the user must look at a hex dump for a long time.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AudioError {
    /// The file is shorter than a structure that is being read expects.
    UnexpectedEof {
        at: usize,
        needed: usize,
        len: usize,
    },
    /// The file does not start with a `RIFF` chunk header.
    NotRiff,
    /// The form type of the RIFF container is not `WAVE`.
    NotWave,
    /// A required chunk (`fmt ` or `data`) did not appear before the end of the file.
    MissingChunk(&'static str),
    /// The `fmt ` chunk describes a sample layout that this crate does not decode.
    /// See the documentation of `wav::parse` for the exact list of the supported layouts.
    UnsupportedSampleFormat {
        /// The format tag of the samples: 1 is PCM, and 3 is floating-point.
        /// When the `fmt ` chunk has the extension, this is the format tag that the extension gives.
        /// The value 65534 (`0xFFFE`) means that the extension names a format that this crate does not know.
        format: u16,
        bits_per_sample: u16,
        channels: u16,
    },
    /// All the chunks of a WAV file are present and have a supported layout, but they say something that no audio can be made from.
    MalformedWav(&'static str),
    /// A page does not start with the `OggS` capture pattern.
    /// Either the file is not an Ogg file, or the stream is corrupt or out of sync.
    NotOgg,
    /// The structure of a page (segment table, declared lengths) does not agree with itself.
    MalformedOggPage(&'static str),
    /// The CRC-32 that is stored in a page does not match the real contents of the page.
    BadPageChecksum { sequence_number: u32 },
    /// A Vorbis header packet (identification or setup) does not match the fixed structure that the specification requires.
    MalformedVorbisHeader(&'static str),
    /// A Vorbis stream uses a feature that this decoder does not implement.
    /// See the documentation of the `vorbis` module for the exact list of what is supported.
    UnsupportedVorbisFeature(&'static str),
}

impl fmt::Display for AudioError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            AudioError::UnexpectedEof { at, needed, len } => {
                write!(
                    f,
                    "unexpected end of audio data at byte {at}: needed {needed} more bytes, only {len} in buffer"
                )
            }
            AudioError::NotRiff => write!(f, "not a RIFF file (missing 'RIFF' magic)"),
            AudioError::NotWave => write!(f, "RIFF file is not of form type 'WAVE'"),
            AudioError::MissingChunk(tag) => {
                write!(f, "WAV file is missing required chunk '{tag}'")
            }
            AudioError::UnsupportedSampleFormat {
                format,
                bits_per_sample,
                channels,
            } => write!(
                f,
                "unsupported WAV sample format: format tag {format}, {bits_per_sample}-bit, {channels} channel(s) (supported: PCM of 8, 16, 24 or 32 bits and 32-bit float, mono or stereo)"
            ),
            AudioError::MalformedWav(what) => write!(f, "malformed WAV file: {what}"),
            AudioError::NotOgg => write!(f, "not an Ogg file (missing 'OggS' capture pattern)"),
            AudioError::MalformedOggPage(what) => write!(f, "malformed Ogg page: {what}"),
            AudioError::BadPageChecksum { sequence_number } => write!(
                f,
                "Ogg page #{sequence_number} failed its CRC-32 checksum check"
            ),
            AudioError::MalformedVorbisHeader(what) => {
                write!(f, "malformed Vorbis header: {what}")
            }
            AudioError::UnsupportedVorbisFeature(what) => {
                write!(f, "unsupported Vorbis feature: {what}")
            }
        }
    }
}

impl std::error::Error for AudioError {}
