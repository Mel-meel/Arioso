#!/usr/bin/env python3
# This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
# If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

"""Makes again the test files of the Vorbis decoder.

Each test file is a pair.
The first part is a real `.ogg` file. A real encoder made it from a short artificial signal.
The second part is the PCM that a reference decoder gets from that `.ogg` file (`.f32`: raw 32-bit floats, little-endian, the channels one after the other in each frame).
The test (`tests/vorbis_reference.rs`) decodes the `.ogg` file with `arioso` and compares the result sample by sample.

The files that are in the repository are the truth. This script only records how they were made.
If you run this script again, the `.ogg` files are never the same byte for byte, because each encoding takes a new random serial number for the Ogg stream.
But with the same versions of the encoders, the audio is the same, and the `.f32` references are identical.
Another version of an encoder can change both files. This is not a problem, because each reference is made again from the `.ogg` file next to it.

The script needs these programs on PATH: `oggenc` and `oggdec` (vorbis-tools, which is libvorbis itself) and `ffmpeg`.
The script needs numpy.

The script uses two reference decoders, on purpose:
- The Vorbis decoder of `ffmpeg` gives the *samples*, in float, so the comparison is tight (the two decoders agree to about 1e-7).
- `oggdec` (libvorbis, the reference implementation) gives the *length*.
  `oggdec` respects the last granule position of the stream.
  On files this short, `ffmpeg` also returns the padding of the last block.
  The float reference is cut to the length that `oggdec` gives.
  Over that length, the two decoders agree to within one 16-bit step.

What each test file tests:
- stereo_22k_libvorbis_q4: channel coupling, residue type 2, and a change of block size from long to short to long (the noise burst causes it).
- mono_8k_libvorbis_q2: a stream with one mode only (zero bits for the mode number in each packet), with residue type 1.
- stereo_44k_ffmpeg_native: a different encoder, so a setup header (codebooks, floor layout) that is different from the one of libvorbis.
- surround_51_libvorbis_q3: six channels. There are two coupled pairs, and an LFE channel whose floor has no partitions at all.
  This file has a second reference, `.stereo.f32`.
  It is the same stream folded down to stereo by `ffmpeg -ac 2`. The test checks the fold of the mixer against it.
  `ffmpeg` gives 5.1 in its own channel order (FL FR FC LFE BL BR).
  The six-channel reference is put back in the order of Vorbis (FL FC FR BL BR LFE), which is the order that `arioso` decodes to.

Run the script with no argument to make every test file again.
Run it with the names of test files to make only those again.
"""

import subprocess
import sys
import wave
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
rng = np.random.default_rng(11)


def write_wav(path, samples, sample_rate):
    pcm = (np.clip(samples, -1, 1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(samples.shape[1])
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm.tobytes())


def content(sample_rate, duration, channels, burst_at):
    """Two steady tones in each channel, and one sharp noise burst.

    The burst makes an encoder change to short blocks."""
    n = int(sample_rate * duration)
    t = np.arange(n) / sample_rate
    out = np.zeros((n, channels))
    for c in range(channels):
        f0 = 330 * (1 + 0.5 * c)
        x = 0.25 * np.sin(2 * np.pi * f0 * t) + 0.12 * np.sin(2 * np.pi * f0 * 2.7 * t + c)
        p = int(burst_at * sample_rate) + 7 * c
        length = int(0.012 * sample_rate)
        decay = np.exp(-np.arange(length) / (0.002 * sample_rate))
        x[p : p + length] += 0.5 * rng.standard_normal(length) * decay
        out[:, c] = x
    if channels == 2:
        out[:, 1] = 0.6 * out[:, 1] + 0.4 * out[:, 0]
    return out


def run(*args):
    subprocess.run([str(a) for a in args], check=True)


def decode_length(name):
    """The number of frames that libvorbis itself decodes the test file to."""
    dec = HERE / f"{name}.dec.wav"
    run("oggdec", "-Q", "-o", dec, HERE / f"{name}.ogg")
    with wave.open(str(dec)) as w:
        frames = w.getnframes()
    dec.unlink()
    return frames


def ffmpeg_decode(name, channels, *extra):
    """The test file decoded to floats by `ffmpeg`, with `channels` samples in each frame."""
    full = HERE / f"{name}.full.f32"
    run("ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-c:a", "vorbis",
        "-i", HERE / f"{name}.ogg", *extra, "-f", "f32le", full)
    samples = np.fromfile(full, dtype="<f4").reshape(-1, channels)
    full.unlink()
    return samples


def reference(name, channels, vorbis_order=None):
    samples = ffmpeg_decode(name, channels)[: decode_length(name)]
    if vorbis_order is not None:
        samples = samples[:, vorbis_order]
    samples.astype("<f4").tofile(HERE / f"{name}.f32")


def stereo_reference(name):
    samples = ffmpeg_decode(name, 2, "-ac", "2")[: decode_length(name)]
    samples.astype("<f4").tofile(HERE / f"{name}.stereo.f32")


def stereo_22k_libvorbis_q4(wav):
    run("oggenc", "-Q", "-q", "4", wav, "-o", HERE / "stereo_22k_libvorbis_q4.ogg")
    reference("stereo_22k_libvorbis_q4", 2)


def mono_8k_libvorbis_q2(wav):
    run("oggenc", "-Q", "-q", "2", wav, "-o", HERE / "mono_8k_libvorbis_q2.ogg")
    reference("mono_8k_libvorbis_q2", 1)


def stereo_44k_ffmpeg_native(wav):
    run("ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", wav,
        "-c:a", "vorbis", "-strict", "experimental", "-q:a", "4",
        HERE / "stereo_44k_ffmpeg_native.ogg")
    reference("stereo_44k_ffmpeg_native", 2)


def surround_51_libvorbis_q3(wav):
    run("oggenc", "-Q", "-q", "3", wav, "-o", HERE / "surround_51_libvorbis_q3.ogg")
    reference("surround_51_libvorbis_q3", 6, vorbis_order=[0, 2, 1, 4, 5, 3])
    stereo_reference("surround_51_libvorbis_q3")


# Each line: the function that encodes and makes the reference, then for the source signal its sample rate, its duration, its number of channels and the time of its burst.
FIXTURES = [
    (stereo_22k_libvorbis_q4, 22050, 0.16, 2, 0.085),
    (mono_8k_libvorbis_q2, 8000, 0.2, 1, 0.11),
    (stereo_44k_ffmpeg_native, 44100, 0.06, 2, 0.03),
    (surround_51_libvorbis_q3, 22050, 0.08, 6, 0.04),
]


def main():
    wanted = sys.argv[1:]
    unknown = set(wanted) - {fixture[0].__name__ for fixture in FIXTURES}
    if unknown:
        sys.exit(f"unknown fixture(s): {', '.join(sorted(unknown))}")
    wav = HERE / "source.wav"
    for build, sample_rate, duration, channels, burst_at in FIXTURES:
        # Every source signal is made, even when it is not wanted.
        # The signals take their noise bursts from one shared generator.
        # So each signal depends on the signals that were made before it.
        samples = content(sample_rate, duration, channels, burst_at)
        if not wanted or build.__name__ in wanted:
            write_wav(wav, samples, sample_rate)
            build(wav)
    wav.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
