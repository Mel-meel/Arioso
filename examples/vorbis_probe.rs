// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
// If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Decodes an `.ogg` file with `arioso` and writes the result as raw interleaved little-endian `f32`.
//! This is the format that `ffmpeg -f f32le` produces from the same file, so the two results can be compared sample by sample.
//! Prints the shape of the clip and the time that the decoding took.
//!
//! ```sh
//! cargo run --release -p arioso --example vorbis_probe -- in.ogg out.f32
//! ffmpeg -c:a vorbis -i in.ogg -f f32le reference.f32
//! ```
//!
//! (`ffmpeg` changes the order of the channels when a stream has more than two channels.
//! On very short files, `ffmpeg` also keeps the padding of the last block, but the length field of the stream cuts this padding off.
//! So `oggdec`, which is libvorbis itself, is the reference for the length.)

use std::env;
use std::fs;
use std::io::{BufWriter, Write};
use std::process::ExitCode;
use std::time::Instant;

fn main() -> ExitCode {
    let args: Vec<String> = env::args().collect();
    let [_, input, output] = args.as_slice() else {
        eprintln!("usage: vorbis_probe <input.ogg> <output.f32>");
        return ExitCode::FAILURE;
    };

    let data = match fs::read(input) {
        Ok(data) => data,
        Err(err) => {
            eprintln!("cannot read {input}: {err}");
            return ExitCode::FAILURE;
        }
    };

    let started = Instant::now();
    let clip = match arioso::parse_ogg_vorbis(&data) {
        Ok(clip) => clip,
        Err(err) => {
            eprintln!("cannot decode {input}: {err}");
            return ExitCode::FAILURE;
        }
    };
    let elapsed = started.elapsed().as_secs_f64();
    eprintln!(
        "channels={} sample_rate={} frames={} duration={:.3}s decoded_in={:.3}s ({:.0}x real time)",
        clip.channels,
        clip.sample_rate,
        clip.frame_count(),
        clip.duration_secs(),
        elapsed,
        clip.duration_secs() / elapsed.max(1e-9),
    );

    let written = fs::File::create(output).and_then(|file| {
        let mut out = BufWriter::new(file);
        for sample in &clip.samples {
            out.write_all(&sample.to_le_bytes())?;
        }
        out.flush()
    });
    if let Err(err) = written {
        eprintln!("cannot write {output}: {err}");
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}
