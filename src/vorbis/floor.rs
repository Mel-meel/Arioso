// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
// If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Floor type 1: a spectral envelope made of straight line pieces (piecewise-linear).
//! The envelope is Huffman-coded as a sparse set of (X, Y) control points, and not as one value per frequency bin.
//! Floor type 0 (an older scheme based on LSP and Chebyshev polynomials) is outside the scope of this decoder (see the module documentation of `super`).
//! So `Floor1Setup::parse` is the only floor parser here.
//! A stream that declares floor type 0 fails with [`AudioError::UnsupportedVorbisFeature`] one layer up, in `mod.rs`.

use super::bitreader::{BitReader, ilog};
use super::codebook::Codebook;
use crate::error::AudioError;

struct FloorClass {
    dimensions: u32,
    /// The book that selects one of `1 << subclass_bits` books for each dimension, with one extra Huffman read (see [`Floor1Setup::decode`]).
    /// The value is `None` when `subclass_bits == 0`.
    /// In that case, every dimension in this class always uses `subclass_books[0]` directly, and the decoder reads no selector.
    masterbook: Option<usize>,
    subclass_bits: u32,
    /// One book index for each value of the subclass selector.
    /// `None` means "unused": that dimension decodes to a flat 0 and the decoder reads nothing.
    subclass_books: Vec<Option<usize>>,
}

pub struct Floor1Setup {
    partition_class: Vec<usize>,
    classes: Vec<FloorClass>,
    multiplier: u32,
    /// The X positions of every control point, in the order in which they are read and decoded (*not* sorted).
    /// Index 0 and index 1 are always the two fixed end points (`0` and `1 << rangebits`).
    x_list: Vec<u32>,
    /// For each point (indices `2..`), the index of its low neighbor and the index of its high neighbor.
    /// Each index points into `x_list`, and it is always `<` the index of the point itself (see the documentation of [`compute_neighbors`]).
    /// These indices are computed once here, and not for each packet.
    neighbors: Vec<(usize, usize)>,
    /// The order that visits `x_list` by increasing X value.
    /// This order is computed once, for the curve walk of [`Floor1Setup::synthesize`].
    sorted_order: Vec<usize>,
}

impl Floor1Setup {
    pub fn parse(r: &mut BitReader) -> Result<Self, AudioError> {
        let partitions = r.read(5)?;
        let mut partition_class = Vec::with_capacity(partitions as usize);
        for _ in 0..partitions {
            partition_class.push(r.read(4)? as usize);
        }

        // The setup header holds one class config for each class number, up to the highest class number that a partition names.
        // So a floor with no partitions has *no class config at all*.
        // This is a real case: the 5.1 setups of libvorbis give the LFE channel exactly such a floor, with only the two fixed end posts.
        // If the decoder reads "at least one" class there, the decoder uses bits that belong to the next part.
        // Then the decoder reads the rest of the setup header wrongly.
        let class_count = partition_class
            .iter()
            .max()
            .map_or(0, |&highest| highest + 1);
        let mut classes = Vec::with_capacity(class_count);
        for _ in 0..class_count {
            let dimensions = r.read(3)? + 1;
            let subclass_bits = r.read(2)?;
            let masterbook = if subclass_bits > 0 {
                Some(r.read(8)? as usize)
            } else {
                None
            };
            let mut subclass_books = Vec::with_capacity(1 << subclass_bits);
            for _ in 0..(1u32 << subclass_bits) {
                let raw = r.read(8)? as i32 - 1;
                subclass_books.push(if raw < 0 { None } else { Some(raw as usize) });
            }
            classes.push(FloorClass {
                dimensions,
                masterbook,
                subclass_bits,
                subclass_books,
            });
        }

        let multiplier = r.read(2)? + 1;
        let rangebits = r.read(4)?;
        let mut x_list = vec![0u32, 1u32 << rangebits];
        for &class in &partition_class {
            for _ in 0..classes[class].dimensions {
                x_list.push(r.read(rangebits)?);
            }
        }

        let neighbors = compute_neighbors(&x_list);
        let mut sorted_order: Vec<usize> = (0..x_list.len()).collect();
        sorted_order.sort_by_key(|&i| x_list[i]);
        if sorted_order
            .windows(2)
            .any(|pair| x_list[pair[0]] == x_list[pair[1]])
        {
            return Err(AudioError::MalformedVorbisHeader(
                "floor 1 has two posts at the same X position",
            ));
        }

        Ok(Floor1Setup {
            partition_class,
            classes,
            multiplier,
            x_list,
            neighbors,
            sorted_order,
        })
    }

    /// Returns every codebook index that this floor can read through.
    /// The setup header checks these indexes against the number of codebooks that the setup header really defines.
    pub fn books(&self) -> impl Iterator<Item = usize> + '_ {
        self.classes.iter().flat_map(|class| {
            class
                .masterbook
                .into_iter()
                .chain(class.subclass_books.iter().copied().flatten())
        })
    }

    fn range(&self) -> u32 {
        match self.multiplier {
            1 => 256,
            2 => 128,
            3 => 86,
            4 => 64,
            _ => unreachable!("multiplier is always read(2)+1, so 1..=4"),
        }
    }

    /// Decodes the floor of one channel for the current audio packet.
    /// `None` means "this channel has no floor this frame".
    /// `None` does not mean a curve full of zeros.
    /// This case is valid and common.
    /// In this case the decoder also skips the whole residue of this channel (see the decode loop of `mod.rs`).
    pub fn decode(
        &self,
        r: &mut BitReader,
        codebooks: &[Codebook],
    ) -> Result<Option<Vec<u32>>, AudioError> {
        if !r.read_bit()? {
            return Ok(None);
        }

        let range = self.range();
        let range_bits = ilog(range - 1);
        let mut y = vec![0u32; self.x_list.len()];
        y[0] = r.read(range_bits)?;
        y[1] = r.read(range_bits)?;

        let mut offset = 2;
        for &class_index in &self.partition_class {
            let class = &self.classes[class_index];
            let mut class_value = match class.masterbook {
                Some(book) => codebooks[book].decode_scalar(r)? as u32,
                None => 0,
            };
            let mask = (1u32 << class.subclass_bits) - 1;
            for _ in 0..class.dimensions {
                let selector = if class.subclass_bits > 0 {
                    let s = class_value & mask;
                    class_value >>= class.subclass_bits;
                    s as usize
                } else {
                    0
                };
                y[offset] = match class.subclass_books.get(selector).copied().flatten() {
                    Some(book) => codebooks[book].decode_scalar(r)? as u32,
                    None => 0,
                };
                offset += 1;
            }
        }

        Ok(Some(self.finalize_values(&y, range)))
    }

    /// Converts the raw `y` values into the final value of each point, with the "step 2" algorithm of the spec.
    /// The raw `y` values come from the Huffman decoding, they are still in read order, and they still need to be rebuilt from the values of their neighbors.
    /// The two fixed endpoints are not coded in this way.
    /// Every other point is coded in one of two ways.
    /// In the first way, the point is coded as a direct offset from a prediction.
    /// The prediction is a linear interpolation between the values of the two neighbors of the point, and these values are *already final*.
    /// The function processes the points in index order for this reason: the neighbors of a point always have a smaller index, so the neighbors are already final.
    /// In the second way, the raw code is exactly 0, and the point keeps the value of the prediction.
    /// Such a point is marked insignificant: the curve that [`Floor1Setup::synthesize`] renders does not use this point.
    /// The value of this point still exists, because a later point can use this point as a neighbor.
    fn finalize_values(&self, y: &[u32], range: u32) -> Vec<u32> {
        let mut values = vec![0i32; y.len()];
        let mut significant = vec![false; y.len()];
        values[0] = y[0] as i32;
        values[1] = y[1] as i32;
        significant[0] = true;
        significant[1] = true;

        for i in 2..y.len() {
            let (low, high) = self.neighbors[i - 2];
            let predicted = render_point(
                self.x_list[low] as i32,
                values[low],
                self.x_list[high] as i32,
                values[high],
                self.x_list[i] as i32,
            );

            let val = y[i] as i32;
            let lowroom = predicted;
            let highroom = range as i32 - predicted;
            let room = 2 * lowroom.min(highroom);

            if val == 0 {
                values[i] = predicted;
            } else {
                significant[i] = true;
                significant[low] = true;
                significant[high] = true;
                if val >= room {
                    if highroom > lowroom {
                        values[i] = val - lowroom + predicted;
                    } else {
                        values[i] = predicted - val + highroom - 1;
                    }
                } else if val % 2 == 1 {
                    values[i] = predicted - (val + 1) / 2;
                } else {
                    values[i] = predicted + val / 2;
                }
                // In a stream that an encoder made, the value of a post is below `range`, and `range` is 256 at most.
                // In any other stream, the value of a post is any value that the codebook can decode, up to 2^24.
                // The prediction of the next post multiplies this value by a distance in X, and the result can be more than an `i32` can hold.
                // Here the code limits the value to 15 bits, the same 15 bits that libvorbis keeps (`floor1_inverse1`).
                // With this limit, the later arithmetic cannot overflow.
                values[i] = values[i].clamp(0, MAX_POST_VALUE);
            }
        }

        // The points that the encoder did not mark significant are not part of the rendered curve.
        // The code above needed the *values* of these points, but only as inputs of the prediction.
        // Now the code discards these values.
        // `synthesize` only looks at the `significant` points.
        (0..y.len())
            .map(|i| {
                if significant[i] {
                    values[i].max(0) as u32
                } else {
                    u32::MAX
                }
            })
            .collect()
    }

    /// Renders the few decoded control points into one amplitude multiplier for each frequency bin.
    /// There are `n` bins in total.
    /// `n` is half the block size, because the floor and the residue work on one half of the spectrum (Nyquist symmetry).
    /// This function is a line-for-line port of `floor1_inverse2` (`floor1.c`).
    /// The function goes through the *significant* points in ascending X order.
    /// The function multiplies the Y of each point by the `multiplier` of the floor, and clamps the result to the 0..=255 range of the dB table.
    /// The function draws an integer line between each pair of consecutive points with [`render_line`].
    /// [`Floor1Setup::finalize_values`] marks some points insignificant (encoded as `u32::MAX` there).
    /// The function skips these points, so the curve continues in a straight line through the place where these points would be.
    /// The bins after the last rendered point keep the value of that point.
    ///
    /// An earlier version of this function did not have the `multiplier` scaling at all: that version used the raw Y values to read the table.
    /// Real encoders use a multiplier of 2 for long blocks and of 4 for short blocks.
    /// With these multipliers, the error divides the level *in dB* of every bin by 2 or by 4.
    /// The result is not noise: the listener can recognize the signal, but the dynamics are strongly compressed and the signal is far too quiet.
    /// This is why the error stayed in the code for a long time.
    pub fn synthesize(&self, values: &[u32], n: usize) -> Vec<f32> {
        let mut curve = vec![0.0f32; n];
        let scale = |raw: u32| (raw as i32 * self.multiplier as i32).clamp(0, 255);

        let mut lx = 0usize;
        let mut hx = 0usize;
        let mut ly = scale(values[self.sorted_order[0]]);
        for &i in &self.sorted_order[1..] {
            if values[i] == u32::MAX {
                continue;
            }
            let hy = scale(values[i]);
            hx = self.x_list[i] as usize;
            render_line(n, lx, hx, ly, hy, &mut curve);
            lx = hx;
            ly = hy;
        }
        for bin in curve.iter_mut().skip(hx) {
            *bin = floor1_inverse_db(ly as u32);
        }

        curve
    }
}

/// The largest decoded value that a post can have: 15 bits.
/// This limit is far above any real value (see [`Floor1Setup::finalize_values`]).
/// The X positions also have 15 bits, so the product in [`render_point`] stays within 30 bits.
const MAX_POST_VALUE: i32 = 0x7fff;

/// Linear interpolation of `y` at `x`, from two known points.
/// The integer division truncates toward the lower point, like `render_point` in the reference.
fn render_point(x0: i32, y0: i32, x1: i32, y1: i32, x: i32) -> i32 {
    let dy = y1 - y0;
    let adx = x1 - x0;
    let ady = dy.abs();
    let err = ady * (x - x0);
    let off = err / adx;
    if dy < 0 { y0 - off } else { y0 + off }
}

/// Fills `curve[x0..x1.min(n)]` with the line from `(x0, y0)` to `(x1, y1)`.
/// The `y` values are already scaled by the multiplier, and they are indexes into the dB table.
/// The function converts each bin with [`floor1_inverse_db`] when the function writes the bin.
/// This function is exactly `render_line` of `floor1.c`.
/// The function is an *integer* walk that accumulates an error.
/// At each bin, `y` is `y0` plus the part that comes from the slope, **truncated toward `y0`**, and not rounded to the nearest value.
/// An earlier version interpolated in floating point and rounded the result.
/// On about half of all bins, that version was one table step away from the reference (about 0.55 dB, about 6.5% in amplitude).
/// The encoder computed its residue against the truncating curve, so only the truncating curve rebuilds the spectrum that the encoder wanted.
fn render_line(n: usize, x0: usize, x1: usize, y0: i32, y1: i32, curve: &mut [f32]) {
    let adx = x1 as i32 - x0 as i32;
    if adx <= 0 {
        // The X positions are all different, and the function visits them in ascending order.
        // So this case only happens with a malformed setup.
        // The function draws nothing here, to avoid a division by zero below.
        return;
    }
    let dy = y1 - y0;
    let base = dy / adx;
    let sy = if dy < 0 { base - 1 } else { base + 1 };
    let ady = dy.abs() - (base * adx).abs();
    let end = n.min(x1).min(curve.len());

    let mut y = y0;
    let mut err = 0;
    if x0 < end {
        curve[x0] = floor1_inverse_db(y as u32);
    }
    for bin in curve.iter_mut().take(end).skip(x0 + 1) {
        err += ady;
        if err >= adx {
            err -= adx;
            y += sy;
        } else {
            y += base;
        }
        *bin = floor1_inverse_db(y as u32);
    }
}

/// Converts a raw floor1 code (0..256) into a linear amplitude multiplier.
/// The function uses the `FLOOR1_fromdB_LOOKUP` table of `libvorbis` (`floor1.c`).
/// The table is copied exactly from a local copy of the `libvorbis 1.3.4` source.
/// An earlier version of this same table was rebuilt from memory.
/// That earlier table was the direct cause of a bug: the decoded audio had the correct *shape* (0.97 sample correlation against a reference decode made with `ffmpeg`), but its *amplitude* was near zero.
/// This table goes from about -139.45 dB to 0 dB in irregular steps (the ratio between two steps is not constant).
/// No simple formula gives exactly the same values.
#[rustfmt::skip]
// These numbers are copied exactly from `floor1.c`.
// The numbers are deliberately not shortened to the precision that an f32 can really hold.
// So the numbers stay a direct copy of the reference source, and a tool can compare the two texts.
#[allow(clippy::excessive_precision)]
const FLOOR1_FROM_DB: [f32; 256] = [
    1.0649863e-07, 1.1341951e-07, 1.2079015e-07, 1.2863978e-07,
    1.3699951e-07, 1.4590251e-07, 1.5538408e-07, 1.6548181e-07,
    1.7623575e-07, 1.8768855e-07, 1.9988561e-07, 2.128753e-07,
    2.2670913e-07, 2.4144197e-07, 2.5713223e-07, 2.7384213e-07,
    2.9163793e-07, 3.1059021e-07, 3.3077411e-07, 3.5226968e-07,
    3.7516214e-07, 3.9954229e-07, 4.2550680e-07, 4.5315863e-07,
    4.8260743e-07, 5.1396998e-07, 5.4737065e-07, 5.8294187e-07,
    6.2082472e-07, 6.6116941e-07, 7.0413592e-07, 7.4989464e-07,
    7.9862701e-07, 8.5052630e-07, 9.0579828e-07, 9.6466216e-07,
    1.0273513e-06, 1.0941144e-06, 1.1652161e-06, 1.2409384e-06,
    1.3215816e-06, 1.4074654e-06, 1.4989305e-06, 1.5963394e-06,
    1.7000785e-06, 1.8105592e-06, 1.9282195e-06, 2.0535261e-06,
    2.1869758e-06, 2.3290978e-06, 2.4804557e-06, 2.6416497e-06,
    2.8133190e-06, 2.9961443e-06, 3.1908506e-06, 3.3982101e-06,
    3.6190449e-06, 3.8542308e-06, 4.1047004e-06, 4.3714470e-06,
    4.6555282e-06, 4.9580707e-06, 5.2802740e-06, 5.6234160e-06,
    5.9888572e-06, 6.3780469e-06, 6.7925283e-06, 7.2339451e-06,
    7.7040476e-06, 8.2047000e-06, 8.7378876e-06, 9.3057248e-06,
    9.9104632e-06, 1.0554501e-05, 1.1240392e-05, 1.1970856e-05,
    1.2748789e-05, 1.3577278e-05, 1.4459606e-05, 1.5399272e-05,
    1.6400004e-05, 1.7465768e-05, 1.8600792e-05, 1.9809576e-05,
    2.1096914e-05, 2.2467911e-05, 2.3928002e-05, 2.5482978e-05,
    2.7139006e-05, 2.8902651e-05, 3.0780908e-05, 3.2781225e-05,
    3.4911534e-05, 3.7180282e-05, 3.9596466e-05, 4.2169667e-05,
    4.4910090e-05, 4.7828601e-05, 5.0936773e-05, 5.4246931e-05,
    5.7772202e-05, 6.1526565e-05, 6.5524908e-05, 6.9783085e-05,
    7.4317983e-05, 7.9147585e-05, 8.4291040e-05, 8.9768747e-05,
    9.5602426e-05, 0.00010181521, 0.00010843174, 0.00011547824,
    0.00012298267, 0.00013097477, 0.00013948625, 0.00014855085,
    0.00015820453, 0.00016848555, 0.00017943469, 0.00019109536,
    0.00020351382, 0.00021673929, 0.00023082423, 0.00024582449,
    0.00026179955, 0.00027881276, 0.00029693158, 0.00031622787,
    0.00033677814, 0.00035866388, 0.00038197188, 0.00040679456,
    0.00043323036, 0.00046138411, 0.00049136745, 0.00052329927,
    0.00055730621, 0.00059352311, 0.00063209358, 0.00067317058,
    0.00071691700, 0.00076350630, 0.00081312324, 0.00086596457,
    0.00092223983, 0.00098217216, 0.0010459992, 0.0011139742,
    0.0011863665, 0.0012634633, 0.0013455702, 0.0014330129,
    0.0015261382, 0.0016253153, 0.0017309374, 0.0018434235,
    0.0019632195, 0.0020908006, 0.0022266726, 0.0023713743,
    0.0025254795, 0.0026895994, 0.0028643847, 0.0030505286,
    0.0032487691, 0.0034598925, 0.0036847358, 0.0039241906,
    0.0041792066, 0.0044507950, 0.0047400328, 0.0050480668,
    0.0053761186, 0.0057254891, 0.0060975636, 0.0064938176,
    0.0069158225, 0.0073652516, 0.0078438871, 0.0083536271,
    0.0088964928, 0.009474637, 0.010090352, 0.010746080,
    0.011444421, 0.012188144, 0.012980198, 0.013823725,
    0.014722068, 0.015678791, 0.016697687, 0.017782797,
    0.018938423, 0.020169149, 0.021479854, 0.022875735,
    0.024362330, 0.025945531, 0.027631618, 0.029427276,
    0.031339626, 0.033376252, 0.035545228, 0.037855157,
    0.040315199, 0.042935108, 0.045725273, 0.048696758,
    0.051861348, 0.055231591, 0.058820850, 0.062643361,
    0.066714279, 0.071049749, 0.075666962, 0.080584227,
    0.085821044, 0.091398179, 0.097337747, 0.10366330,
    0.11039993, 0.11757434, 0.12521498, 0.13335215,
    0.14201813, 0.15124727, 0.16107617, 0.17154380,
    0.18269168, 0.19456402, 0.20720788, 0.22067342,
    0.23501402, 0.25028656, 0.26655159, 0.28387361,
    0.30232132, 0.32196786, 0.34289114, 0.36517414,
    0.38890521, 0.41417847, 0.44109412, 0.46975890,
    0.50028648, 0.53279791, 0.56742212, 0.60429640,
    0.64356699, 0.68538959, 0.72993007, 0.77736504,
    0.82788260, 0.88168307, 0.9389798, 1.0,
];

fn floor1_inverse_db(code: u32) -> f32 {
    FLOOR1_FROM_DB[code as usize]
}

/// For each point from index 2 onward, finds the low neighbor and the high neighbor of the point.
/// A neighbor is the closest point *on each side in X position, among the points with a smaller index only*.
/// The two fixed endpoints at indices 0 and 1 guarantee that every point has both a low candidate and a high candidate.
/// The reason is that the X values of the two endpoints are always the smallest and the largest of all: `0` and `1 << rangebits`.
/// Returns one `(low, high)` pair for each point in `2..x_list.len()`, in that order.
fn compute_neighbors(x_list: &[u32]) -> Vec<(usize, usize)> {
    let mut neighbors = Vec::with_capacity(x_list.len().saturating_sub(2));
    for i in 2..x_list.len() {
        // Index 0 (x=0) and index 1 (x=1<<rangebits) always have the smallest and the largest X of all.
        // So they are always valid limits to start with, even before the loop below finds a closer point.
        let mut low = 0usize;
        let mut high = 1usize;
        for j in 0..i {
            if x_list[j] < x_list[i] && x_list[j] > x_list[low] {
                low = j;
            }
            if x_list[j] > x_list[i] && x_list[j] < x_list[high] {
                high = j;
            }
        }
        neighbors.push((low, high));
    }
    neighbors
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn render_point_interpolates_linearly_between_two_points() {
        assert_eq!(render_point(0, 0, 10, 100, 5), 50);
        assert_eq!(render_point(0, 100, 10, 0, 5), 50);
    }

    #[test]
    fn compute_neighbors_only_considers_earlier_indexed_points() {
        // x_list = [0, 100, 50].
        // Point 2 (x=50) is between the two fixed endpoints (indices 0 and 1).
        // These two endpoints are the only earlier points.
        let neighbors = compute_neighbors(&[0, 100, 50]);
        assert_eq!(neighbors, vec![(0, 1)]);
    }

    #[test]
    fn compute_neighbors_prefers_the_closest_bracketing_point() {
        // x_list = [0, 100, 30, 60].
        // Point 3 (x=60) must be between point 2 and point 1.
        // Point 2 (x=30) is the closest lower point.
        // Point 1 (x=100) is the closest higher point, because no closer point exists yet.
        let neighbors = compute_neighbors(&[0, 100, 30, 60]);
        assert_eq!(neighbors[1], (2, 1));
    }

    /// A floor with the given posts, and with nothing to decode the posts from.
    /// The tests use this floor to check the curve synthesis on final values that are chosen by hand.
    fn floor_with_posts(x_list: Vec<u32>, multiplier: u32) -> Floor1Setup {
        let neighbors = compute_neighbors(&x_list);
        let mut sorted_order: Vec<usize> = (0..x_list.len()).collect();
        sorted_order.sort_by_key(|&i| x_list[i]);
        Floor1Setup {
            partition_class: Vec::new(),
            classes: Vec::new(),
            multiplier,
            x_list,
            neighbors,
            sorted_order,
        }
    }

    fn db(codes: &[u32]) -> Vec<f32> {
        codes.iter().map(|&code| floor1_inverse_db(code)).collect()
    }

    fn rendered(n: usize, x0: usize, x1: usize, y0: i32, y1: i32) -> Vec<f32> {
        let mut curve = vec![0.0; n];
        render_line(n, x0, x1, y0, y1, &mut curve);
        curve
    }

    /// Each expected value is the result of `render_line` of `floor1.c`, computed by hand, step by step.
    /// The cases with a small slope are the cases that show the difference between truncation and rounding.
    /// For (0,10)->(4,13), an interpolation that rounds gives 10, 11, 12, 12, which is a different result.
    #[test]
    fn render_line_steps_like_the_reference_integer_walk() {
        // The base is 0 and the remainder is 3/4 per step: err is 3, then 6 (carry), then 5 (carry).
        assert_eq!(rendered(4, 0, 4, 10, 13), db(&[10, 10, 11, 12]));
        // The same slope, going down: here also the walk moves *away from y0* late.
        assert_eq!(rendered(4, 0, 4, 13, 10), db(&[13, 13, 12, 11]));
        // A steep slope: the base is 2 and the remainder is 1/2 per step.
        assert_eq!(rendered(2, 0, 2, 0, 5), db(&[0, 2]));
        assert_eq!(rendered(2, 0, 2, 5, 0), db(&[5, 3]));
    }

    #[test]
    fn render_line_stops_at_the_end_of_the_curve() {
        // The line goes to x=8 but only 3 bins exist.
        assert_eq!(rendered(3, 0, 8, 10, 18), db(&[10, 11, 12]));
    }

    #[test]
    fn synthesize_scales_by_the_multiplier_and_holds_the_last_post_flat() {
        let floor = floor_with_posts(vec![0, 4], 2);
        // The posts at Y 5 and Y 7 become table steps 10 and 14 after the scaling by the multiplier.
        // After the last post (x=4), the curve keeps the value of the last post until the end of the block.
        let curve = floor.synthesize(&[5, 7], 8);
        assert_eq!(curve, db(&[10, 11, 12, 13, 14, 14, 14, 14]));
    }

    #[test]
    fn synthesize_clamps_scaled_values_to_the_top_of_the_table() {
        let floor = floor_with_posts(vec![0, 4], 4);
        // 100 * 4 is far above the last index of the table.
        let curve = floor.synthesize(&[100, 100], 4);
        assert_eq!(curve, db(&[255, 255, 255, 255]));
    }

    #[test]
    fn synthesize_draws_straight_through_an_insignificant_post() {
        // The post at x=4 (index 2) is not used this frame.
        // The line goes directly from (0,10) to (8,18).
        let floor = floor_with_posts(vec![0, 8, 4], 1);
        let curve = floor.synthesize(&[10, 18, u32::MAX], 8);
        assert_eq!(curve, db(&[10, 11, 12, 13, 14, 15, 16, 17]));
    }

    /// The 5.1 setups of libvorbis give the LFE channel a floor with *no* partitions, only the two end posts.
    /// No class config follows the (empty) partition list.
    /// If the parser reads a class config anyway, every later field of the setup header is shifted.
    /// The sentinel after the floor proves that the parser stopped exactly where the floor ends.
    #[test]
    fn parses_and_decodes_a_floor_with_no_partitions() {
        use super::super::bitreader::BitWriter;

        let mut w = BitWriter::new();
        w.write(0, 5); // Number of partitions.
        w.write(1, 2); // multiplier - 1 == 1, so the multiplier is 2 and the range is 128.
        w.write(4, 4); // rangebits = 4, so the end posts are at 0 and 16.
        w.write(0b101, 3); // Sentinel: it stands for the data that comes next in the setup header, whatever that data is.
        let bytes = w.finish();
        let mut r = BitReader::new(&bytes);
        let floor = Floor1Setup::parse(&mut r).expect("floor1 config should parse");
        assert_eq!(floor.x_list, vec![0, 16]);
        assert_eq!(floor.books().count(), 0);
        assert_eq!(r.read(3).unwrap(), 0b101);

        let mut packet_w = BitWriter::new();
        packet_w.write_bit(true); // The floor is present.
        packet_w.write(20, 7); // Y[0], on ilog(128 - 1) == 7 bits.
        packet_w.write(20, 7); // Y[1].
        let packet_bytes = packet_w.finish();
        let mut packet_r = BitReader::new(&packet_bytes);
        let values = floor
            .decode(&mut packet_r, &[])
            .expect("decode should succeed")
            .expect("floor should be present");
        assert_eq!(values, vec![20, 20]);
        assert_eq!(floor.synthesize(&values, 4), db(&[40, 40, 40, 40]));
    }

    #[test]
    fn rejects_two_posts_at_the_same_x_position() {
        use super::super::bitreader::BitWriter;

        let mut w = BitWriter::new();
        w.write(1, 5); // Number of partitions.
        w.write(0, 4); // partition_class[0] = 0.
        w.write(1, 3); // class 0 dimensions - 1 == 1, so class 0 has 2 dimensions.
        w.write(0, 2); // subclass_bits = 0.
        w.write(1, 8); // Raw value of subclass_books[0], which gives book 0.
        w.write(0, 2); // The multiplier is 1.
        w.write(4, 4); // rangebits.
        w.write(8, 4); // X = 8.
        w.write(8, 4); // X = 8 again.
        let bytes = w.finish();
        let mut r = BitReader::new(&bytes);
        assert_eq!(
            Floor1Setup::parse(&mut r).err(),
            Some(AudioError::MalformedVorbisHeader(
                "floor 1 has two posts at the same X position"
            ))
        );
    }

    /// A post can decode to any value that its codebook has an entry for, and a codebook can have millions of entries.
    /// The decoder predicts the next post from that value multiplied by a distance in X.
    /// This multiplication used to overflow: a panic in a debug build, and wrong values in a release build.
    #[test]
    fn a_post_value_far_out_of_range_is_bounded_instead_of_overflowing() {
        use super::super::bitreader::BitWriter;
        use super::super::codebook::Codebook;

        // A scalar book of 2^17 entries, where every codeword is 17 bits long.
        // The codeword of entry `e` is `e` itself.
        let mut w = BitWriter::new();
        w.write(0x0056_4342, 24); // Sync pattern.
        w.write(1, 16); // Number of dimensions.
        w.write(1 << 17, 24); // Number of entries.
        w.write_bit(true); // The codebook is ordered.
        w.write(16, 5); // The lengths start at 17.
        w.write(1 << 17, 18); // All the entries have that length.
        w.write(0, 4); // lookup_type 0.
        let bytes = w.finish();
        let book = Codebook::parse(&mut BitReader::new(&bytes)).expect("codebook should parse");

        let mut w = BitWriter::new();
        w.write(1, 5); // Number of partitions.
        w.write(0, 4); // partition_class[0] = 0.
        w.write(1, 3); // class 0 dimensions - 1 == 1, so class 0 has 2 dimensions.
        w.write(0, 2); // subclass_bits = 0.
        w.write(1, 8); // Raw value of subclass_books[0], which gives book 0.
        w.write(0, 2); // The multiplier is 1, so the range is 256.
        w.write(15, 4); // rangebits = 15, so the end posts are at 0 and 32768.
        w.write(100, 15); // X of the first post.
        w.write(30_000, 15); // X of the second post, at a distance of 29 900.
        let bytes = w.finish();
        let floor = Floor1Setup::parse(&mut BitReader::new(&bytes)).expect("floor should parse");

        let mut w = BitWriter::new();
        w.write_bit(true); // The floor is present.
        w.write(100, 8); // Y[0].
        w.write(150, 8); // Y[1].
        w.write(0x1_ffff, 17); // First post: entry 131 071.
        w.write(0, 17); // Second post: entry 0, so the value is the predicted value.
        let bytes = w.finish();
        let values = floor
            .decode(&mut BitReader::new(&bytes), &[book])
            .expect("decode should succeed")
            .expect("floor should be present");

        assert_eq!(values[..3], [100, 150, MAX_POST_VALUE as u32]);
        let curve = floor.synthesize(&values, 2048);
        assert!(curve.iter().all(|a| a.is_finite() && *a > 0.0 && *a <= 1.0));
    }

    #[test]
    fn floor1_inverse_db_is_monotonically_increasing() {
        let mut last = floor1_inverse_db(0);
        for code in 1..256 {
            let next = floor1_inverse_db(code);
            assert!(next > last, "code {code}: {next} should exceed {last}");
            last = next;
        }
    }

    /// A minimal complete test case: one partition, one class, dimension 1, no subclasses.
    /// The test case uses a single codebook with 2 entries (both codewords have length 1: "0" and "1").
    /// This is enough to test together the parsing of the config, the decoding of Y for each packet, the prediction from the low neighbor and the high neighbor, and the curve synthesis.
    /// The test does not need a real stream that is exact to the bit.
    #[test]
    fn parses_decodes_and_synthesizes_a_minimal_floor1_config() {
        use super::super::bitreader::BitWriter;
        use super::super::codebook::Codebook;

        let mut book_w = BitWriter::new();
        book_w.write(0x0056_4342, 24); // Sync pattern.
        book_w.write(1, 16); // Number of dimensions.
        book_w.write(2, 24); // Number of entries.
        book_w.write_bit(false); // The codebook is not ordered.
        book_w.write_bit(true); // The codebook is sparse.
        for _ in 0..2 {
            book_w.write_bit(true); // This entry is used.
            book_w.write(0, 5); // length - 1 == 0, so the length is 1.
        }
        book_w.write(0, 4); // lookup_type 0: there is no VQ table.
        let book_bytes = book_w.finish();
        let mut book_r = BitReader::new(&book_bytes);
        let codebook = Codebook::parse(&mut book_r).expect("codebook should parse");

        let mut w = BitWriter::new();
        w.write(1, 5); // Number of partitions.
        w.write(0, 4); // partition_class[0] = 0.
        w.write(0, 3); // class 0 dimensions - 1 == 0, so class 0 has dimension 1.
        w.write(0, 2); // class 0 subclass_bits = 0, so there is no masterbook.
        w.write(1, 8); // subclass_books[0] raw = 1, which gives book index 0.
        w.write(0, 2); // multiplier - 1 == 0, so the multiplier is 1 and the range is 256.
        w.write(4, 4); // rangebits = 4, so the endpoints are 0 and 16.
        w.write(8, 4); // The one X value of this partition: 8.
        let setup_bytes = w.finish();
        let mut setup_r = BitReader::new(&setup_bytes);
        let floor = Floor1Setup::parse(&mut setup_r).expect("floor1 config should parse");
        assert_eq!(floor.x_list, vec![0, 16, 8]);

        let mut packet_w = BitWriter::new();
        packet_w.write_bit(true); // Non-zero: the floor is present this frame.
        packet_w.write(100, 8); // Y[0].
        packet_w.write(150, 8); // Y[1].
        packet_w.write_bit(true); // Codeword "1": decode_scalar returns entry 1.
        let packet_bytes = packet_w.finish();
        let mut packet_r = BitReader::new(&packet_bytes);
        let codebooks = [codebook];
        let values = floor
            .decode(&mut packet_r, &codebooks)
            .expect("decode should succeed")
            .expect("floor should be present");

        // The predicted value at x=8, from the interpolation of (0,100)-(16,150), is 100 + 50*8/16 = 125.
        // val=1 is odd and less than room, so the value is 125 - (1+1)/2 = 124.
        assert_eq!(values, vec![100, 150, 124]);

        let curve = floor.synthesize(&values, 16);
        assert_eq!(curve.len(), 16);
        assert!(curve.iter().all(|&a| a > 0.0));
        // The curve must never go down.
        // Y goes up 100 -> 124 -> 150 over the X span of the curve, and floor1_inverse_db also never goes down when its input goes up.
        for pair in curve.windows(2) {
            assert!(pair[1] >= pair[0]);
        }
    }

    fn build_two_entry_codebook() -> Vec<u8> {
        use super::super::bitreader::BitWriter;
        let mut w = BitWriter::new();
        w.write(0x0056_4342, 24);
        w.write(1, 16); // Number of dimensions.
        w.write(2, 24); // Number of entries.
        w.write_bit(false); // The codebook is not ordered.
        w.write_bit(true); // The codebook is sparse.
        for _ in 0..2 {
            w.write_bit(true); // This entry is used.
            w.write(0, 5); // The length is 1.
        }
        w.write(0, 4); // lookup_type 0.
        w.finish()
    }

    /// The minimal test above only tests a single class with `subclass_bits == 0` (no masterbook, one dimension).
    /// Real configs often have *several* classes, and some of these classes have `subclass_bits > 0`.
    /// In such a class, a masterbook decodes a selector with Huffman decoding, and the selector chooses among several subclass books, with one read per dimension.
    /// This test builds a config with 2 classes and 2 partitions that tests exactly that combination.
    /// The expected value of every step is computed by hand, so the test checks more than "no panic".
    #[test]
    fn decodes_a_multi_class_config_with_a_masterbook_selector() {
        use super::super::bitreader::BitWriter;
        use super::super::codebook::Codebook;

        // 4 identical codebooks with 2 entries each.
        // Index 0 is the masterbook of class 0.
        // Indexes 1 and 2 are the two subclass books of class 0, and the decoded value of the masterbook selects one of them.
        // Index 3 is the one subclass book of class 1.
        let mut codebooks = Vec::new();
        for _ in 0..4 {
            let bytes = build_two_entry_codebook();
            let mut r = BitReader::new(&bytes);
            codebooks.push(Codebook::parse(&mut r).expect("codebook should parse"));
        }

        let mut w = BitWriter::new();
        w.write(2, 5); // Number of partitions.
        w.write(0, 4); // partition_class[0] = 0.
        w.write(1, 4); // partition_class[1] = 1.
        // Class 0: dimension 2, subclass_bits 1 (a masterbook and 2 subclass books).
        w.write(1, 3); // dimensions - 1 == 1, so there are 2 dimensions.
        w.write(1, 2); // subclass_bits = 1.
        w.write(0, 8); // Raw value of the masterbook = codebook index 0.
        w.write(2, 8); // Raw value of subclass_books[0], which gives index 1.
        w.write(3, 8); // Raw value of subclass_books[1], which gives index 2.
        // Class 1: dimension 1, subclass_bits 0 (no masterbook).
        w.write(0, 3); // dimensions - 1 == 0, so there is 1 dimension.
        w.write(0, 2); // subclass_bits = 0.
        w.write(4, 8); // Raw value of subclass_books[0], which gives index 3.
        w.write(0, 2); // multiplier - 1 == 0, so the multiplier is 1 and the range is 256.
        w.write(5, 4); // rangebits = 5, so the endpoints are 0 and 32.
        w.write(8, 5); // Partition 0 (class 0, dimension 2), X value number 1: 8.
        w.write(16, 5); // Partition 0, X value number 2: 16.
        w.write(24, 5); // Partition 1 (class 1, dimension 1), X value: 24.
        let setup_bytes = w.finish();
        let mut setup_r = BitReader::new(&setup_bytes);
        let floor = Floor1Setup::parse(&mut setup_r).expect("floor1 config should parse");
        assert_eq!(floor.x_list, vec![0, 32, 8, 16, 24]);

        let mut packet_w = BitWriter::new();
        packet_w.write_bit(true); // Non-zero: the floor is present.
        packet_w.write(50, 8); // Y[0].
        packet_w.write(200, 8); // Y[1].
        packet_w.write_bit(true); // The masterbook of class 0 gives entry 1 (class_value = 1).
        packet_w.write_bit(false); // Dimension 0 (selector 1) uses subclass_books[1] and reads entry 0.
        packet_w.write_bit(true); // Dimension 1 (selector 0) uses subclass_books[0] and reads entry 1.
        packet_w.write_bit(false); // Class 1 uses subclass_books[0] and reads entry 0.
        let packet_bytes = packet_w.finish();
        let mut packet_r = BitReader::new(&packet_bytes);
        let values = floor
            .decode(&mut packet_r, &codebooks)
            .expect("decode should succeed")
            .expect("floor should be present");

        // These values are computed by hand with render_point and finalize_values.
        // predicted(x=8) from (0,50)-(32,200) = 50 + 150*8/32 = 87.
        // raw y[2]=0, so values[2]=87 (insignificant by itself).
        // predicted(x=16) from (8,87)-(32,200) = 87 + 113*8/24 = 124.
        // raw y[3]=1 (odd, small), so values[3] = 124 - 1 = 123.
        // This point is significant, and it also marks its low neighbor (index 2) and its high neighbor (index 1) as significant.
        // predicted(x=24) from (16,123)-(32,200) = 123 + 77*8/16 = 161.
        // raw y[4]=0, so values[4]=161.
        // No later point uses this point as a neighbor, so this point stays insignificant.
        assert_eq!(values, vec![50, 200, 87, 123, u32::MAX]);
    }
}
