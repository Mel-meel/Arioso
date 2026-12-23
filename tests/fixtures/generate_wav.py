#!/usr/bin/env python3
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Makes again the test files of the WAV parser.

Each test file is a pair.
The first part is a real `.wav` file. A program that other people wrote made it from a short artificial signal.
The second part is the PCM that `ffmpeg` reads from that `.wav` file (`.f32`: raw 32-bit floats, little-endian, the channels one after the other in each frame).
The test (`tests/wav_reference.rs`) reads the `.wav` file with `arioso` and compares the result sample by sample.

The unit tests of the parser build their files by hand, from the way this crate itself reads the format.
These test files are there to catch a wrong reading that the code and its unit tests share.

The files that are in the repository are the truth. This script only records how they were made.
Another version of a program can write a file that is a little different. This is not a problem, because each reference is made again from the `.wav` file next to it.

The script needs these programs on PATH: `ffmpeg` and `sox`.
Two programs write the files, on purpose, because they do not write the same headers.

What each test file tests:
- mono_8k_u8_ffmpeg: samples of 8 bits, which have no sign.
- stereo_22k_s16_ffmpeg: samples of 16 bits, with the `LIST` chunk that `ffmpeg` writes before the samples.
- stereo_44k_s24_ffmpeg: samples of 24 bits, with a `fmt ` chunk that has the extension (`WAVE_FORMAT_EXTENSIBLE`).
- mono_11k_s24_sox: samples of 24 bits from another program, with an odd number of frames.
  So the `data` chunk has an odd number of bytes, and one pad byte follows it.
- stereo_22k_s32_sox: whole numbers of 32 bits, with the extension.
- mono_22k_f32_ffmpeg: floating-point samples of 32 bits.
- stereo_48k_f32_sox: floating-point samples from another program, with the `fact` chunk that this program writes before the samples.

Run the script with no argument to make every test file again.
Run it with the names of test files to make only those again.
"""

import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).parent

# The source signal: two tones in each channel, at different frequencies on the left and on the right.
# So a file whose channels are exchanged does not pass.
# The peaks are near full scale, so the highest bits of the samples and their signs are used.
LEFT = "0.55*sin(2*PI*330*t)+0.4*sin(2*PI*1877*t+1)"
RIGHT = "0.5*sin(2*PI*495*t+2)+0.45*sin(2*PI*2311*t)"


def run(*args):
    subprocess.run([str(a) for a in args], check=True)


def source(folder, sample_rate, channels, frames):
    """The source signal as a file of floating-point samples, which each program then converts."""
    path = folder / "source.wav"
    signal = LEFT if channels == 1 else f"{LEFT}|{RIGHT}"
    run("ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "lavfi", "-i", f"aevalsrc={signal}:s={sample_rate}",
        "-af", f"atrim=end_sample={frames}", "-c:a", "pcm_f32le", path)
    return path


def with_ffmpeg(codec):
    def write(wav, target):
        run("ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", wav, "-c:a", codec, target)
    return write


def with_sox(*layout):
    def write(wav, target):
        # `-D` asks for no dither, so the file is the same each time.
        run("sox", "-D", wav, *layout, target)
    return write


def reference(name):
    """The test file as `ffmpeg` reads it, in floats."""
    run("ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-i", HERE / f"{name}.wav", "-f", "f32le", "-c:a", "pcm_f32le", HERE / f"{name}.f32")


# Each line: the name of the test file, the function that writes it, then for the source signal its sample rate, its number of channels and its number of frames.
FIXTURES = [
    ("mono_8k_u8_ffmpeg", with_ffmpeg("pcm_u8"), 8000, 1, 400),
    ("stereo_22k_s16_ffmpeg", with_ffmpeg("pcm_s16le"), 22050, 2, 600),
    ("stereo_44k_s24_ffmpeg", with_ffmpeg("pcm_s24le"), 44100, 2, 800),
    ("mono_11k_s24_sox", with_sox("-b", "24", "-e", "signed-integer"), 11025, 1, 331),
    ("stereo_22k_s32_sox", with_sox("-b", "32", "-e", "signed-integer"), 22050, 2, 600),
    ("mono_22k_f32_ffmpeg", with_ffmpeg("pcm_f32le"), 22050, 1, 600),
    ("stereo_48k_f32_sox", with_sox("-b", "32", "-e", "floating-point"), 48000, 2, 800),
]


def main():
    wanted = sys.argv[1:]
    unknown = set(wanted) - {fixture[0] for fixture in FIXTURES}
    if unknown:
        sys.exit(f"unknown fixture(s): {', '.join(sorted(unknown))}")
    with tempfile.TemporaryDirectory() as folder:
        for name, write, sample_rate, channels, frames in FIXTURES:
            if not wanted or name in wanted:
                write(source(Path(folder), sample_rate, channels, frames), HERE / f"{name}.wav")
                reference(name)


if __name__ == "__main__":
    main()
