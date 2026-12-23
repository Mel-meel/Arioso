// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
// If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Mapping configs and mode configs.
//! These are the smallest and the simplest parts of the setup header.
//! They are kept together because each of them has only a few fields.
//! A mapping says which pair of floor and residue each channel uses.
//! The mapping does this through a "submap", so that several channels can share one floor and residue config.
//! A mapping also says which pairs of channels are *coupled*: a coupled pair is stored as stereo magnitude and angle, and not as independent left and right channels (see [`decouple`]).
//! A mode is a very small selector: a mode says which block size and which mapping a given audio packet uses.

use super::bitreader::{BitReader, ilog};
use crate::error::AudioError;

pub struct CouplingStep {
    pub magnitude_channel: usize,
    pub angle_channel: usize,
}

pub struct Mapping {
    /// For each physical channel, the submap that the channel uses.
    /// A submap is an index into `floor_numbers` and `residue_numbers`.
    pub channel_submap: Vec<usize>,
    pub floor_numbers: Vec<usize>,
    pub residue_numbers: Vec<usize>,
    pub coupling: Vec<CouplingStep>,
}

impl Mapping {
    pub fn parse(r: &mut BitReader, channels: usize) -> Result<Self, AudioError> {
        let submaps = if r.read_bit()? {
            r.read(4)? as usize + 1
        } else {
            1
        };

        let mut coupling = Vec::new();
        if r.read_bit()? {
            let coupling_steps = r.read(8)? as usize + 1;
            let channel_bits = ilog(channels as u32 - 1);
            for _ in 0..coupling_steps {
                coupling.push(CouplingStep {
                    magnitude_channel: r.read(channel_bits)? as usize,
                    angle_channel: r.read(channel_bits)? as usize,
                });
            }
        }

        let reserved = r.read(2)?;
        if reserved != 0 {
            return Err(AudioError::MalformedVorbisHeader(
                "mapping reserved field is not 0",
            ));
        }

        let mut channel_submap = vec![0usize; channels];
        if submaps > 1 {
            for slot in &mut channel_submap {
                *slot = r.read(4)? as usize;
            }
        }

        let mut floor_numbers = Vec::with_capacity(submaps);
        let mut residue_numbers = Vec::with_capacity(submaps);
        for _ in 0..submaps {
            let _time_config_placeholder = r.read(8)?;
            floor_numbers.push(r.read(8)? as usize);
            residue_numbers.push(r.read(8)? as usize);
        }

        Ok(Self {
            channel_submap,
            floor_numbers,
            residue_numbers,
            coupling,
        })
    }
}

#[derive(Debug)]
pub struct Mode {
    pub blockflag: bool,
    pub mapping: usize,
}

impl Mode {
    pub fn parse(r: &mut BitReader) -> Result<Self, AudioError> {
        let blockflag = r.read_bit()?;
        let windowtype = r.read(16)?;
        let transformtype = r.read(16)?;
        if windowtype != 0 || transformtype != 0 {
            return Err(AudioError::UnsupportedVorbisFeature(
                "mode window/transform type is not the standard 0",
            ));
        }
        let mapping = r.read(8)? as usize;
        Ok(Self { blockflag, mapping })
    }
}

/// Rebuilds the real spectral values of a coupled pair of channels from their decoded magnitude and angle form.
/// The spec does not use a plain `left = M+A, right = M-A` rotation.
/// The spec uses this exchange of values, which depends on the signs.
/// This scheme does not need a separate sign bit, because the branch that was taken carries the *sign of the smaller* value.
pub fn decouple(magnitude: f32, angle: f32) -> (f32, f32) {
    if magnitude > 0.0 {
        if angle > 0.0 {
            (magnitude, magnitude - angle)
        } else {
            (magnitude + angle, magnitude)
        }
    } else if angle > 0.0 {
        (magnitude, magnitude + angle)
    } else {
        (magnitude - angle, magnitude)
    }
}

#[cfg(test)]
mod tests {
    use super::super::bitreader::BitWriter;
    use super::*;

    #[test]
    fn parses_a_minimal_uncoupled_single_submap_mapping() {
        let mut w = BitWriter::new();
        w.write_bit(false); // No explicit submap count, so the count is 1.
        w.write_bit(false); // No coupling.
        w.write(0, 2); // Reserved bits.
        // submaps == 1, so the parser reads no mux bits for the channels.
        w.write(0, 8); // Placeholder for time_config.
        w.write(3, 8); // Floor number.
        w.write(5, 8); // Residue number.
        let bytes = w.finish();

        let mut r = BitReader::new(&bytes);
        let mapping = Mapping::parse(&mut r, 2).expect("should parse");
        assert_eq!(mapping.channel_submap, vec![0, 0]);
        assert_eq!(mapping.floor_numbers, vec![3]);
        assert_eq!(mapping.residue_numbers, vec![5]);
        assert!(mapping.coupling.is_empty());
    }

    #[test]
    fn parses_a_coupled_stereo_mapping() {
        let mut w = BitWriter::new();
        w.write_bit(false); // 1 submap.
        w.write_bit(true); // Coupling is present.
        w.write(0, 8); // coupling_steps - 1 == 0, so there is 1 step.
        w.write(0, 1); // magnitude_channel (ilog(2-1)=1 bit).
        w.write(1, 1); // angle_channel.
        w.write(0, 2); // Reserved bits.
        w.write(0, 8); // time_config.
        w.write(1, 8); // Floor number.
        w.write(2, 8); // Residue number.
        let bytes = w.finish();

        let mut r = BitReader::new(&bytes);
        let mapping = Mapping::parse(&mut r, 2).expect("should parse");
        assert_eq!(mapping.coupling.len(), 1);
        assert_eq!(mapping.coupling[0].magnitude_channel, 0);
        assert_eq!(mapping.coupling[0].angle_channel, 1);
    }

    #[test]
    fn parses_a_mode() {
        let mut w = BitWriter::new();
        w.write_bit(true); // Long block.
        w.write(0, 16); // windowtype.
        w.write(0, 16); // transformtype.
        w.write(4, 8); // Mapping number.
        let bytes = w.finish();

        let mut r = BitReader::new(&bytes);
        let mode = Mode::parse(&mut r).expect("should parse");
        assert!(mode.blockflag);
        assert_eq!(mode.mapping, 4);
    }

    #[test]
    fn rejects_a_nonzero_mode_transform_type() {
        let mut w = BitWriter::new();
        w.write_bit(false);
        w.write(0, 16);
        w.write(1, 16); // transformtype != 0.
        w.write(0, 8);
        let bytes = w.finish();

        let mut r = BitReader::new(&bytes);
        let err = Mode::parse(&mut r).unwrap_err();
        assert_eq!(
            err,
            AudioError::UnsupportedVorbisFeature(
                "mode window/transform type is not the standard 0"
            )
        );
    }

    #[test]
    fn decouple_matches_the_spec_sign_dependent_reconstruction() {
        assert_eq!(decouple(10.0, 4.0), (10.0, 6.0));
        assert_eq!(decouple(10.0, -4.0), (6.0, 10.0));
        assert_eq!(decouple(-10.0, 4.0), (-10.0, -6.0));
        assert_eq!(decouple(-10.0, -4.0), (-6.0, -10.0));
    }
}
