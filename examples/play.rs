// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
// If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Plays a sound through the default output device.
//!
//! ```sh
//! # The built-in engine hum, which moves in a circle around the listener for eight seconds:
//! cargo run --release --example play
//! # A file, `.ogg` (Vorbis, decoded while it plays) or `.wav`:
//! cargo run --release --example play -- music.ogg
//! # The same file at one fifth of its volume:
//! cargo run --release --example play -- music.ogg 0.2
//! ```

use std::env;
use std::error::Error;
use std::f64::consts::TAU;
use std::fs;
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use arioso::{AudioEngine, Listener, Position, VoiceId, VoicePosition};

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = env::args().skip(1).collect();
    let (path, gain) = match args.as_slice() {
        [] => (None, 0.5),
        [first] => match first.parse() {
            Ok(gain) => (None, gain),
            Err(_) => (Some(first), 1.0),
        },
        [path, gain] => (Some(path), gain.parse()?),
        _ => return Err("usage: play [file.ogg|file.wav] [gain]".into()),
    };

    let engine = AudioEngine::new();
    // This example is made to be heard.
    // With no device to play the sound, the engine still runs, but nobody hears the sound.
    let Some(rate) = engine
        .device_sample_rate()
        .filter(|_| engine.has_output_device())
    else {
        return Err("no audio output device".into());
    };
    println!("output device at {rate} Hz");
    engine.set_listener(Listener::default());

    match path {
        Some(path) => play_file(&engine, path, gain),
        None => {
            circle_the_listener(&engine, rate, gain);
            Ok(())
        }
    }
}

/// Plays the file at `path` until the end of the file.
/// The sound is centered.
fn play_file(engine: &AudioEngine, path: &str, gain: f32) -> Result<(), Box<dyn Error>> {
    let data = fs::read(path)?;
    let voice = if data.starts_with(b"OggS") {
        // A background thread decodes the file one second ahead of playback.
        // So the sound starts immediately.
        // The memory never holds more than one second of decoded sound, however long the piece is.
        let decoder = arioso::open_ogg_vorbis(&data)?;
        engine.play_stream(decoder, VoicePosition::Fixed, false, gain)
    } else {
        let clip = Arc::new(arioso::parse_wav(&data)?);
        println!("{:.1} s", clip.duration_secs());
        engine.play_one_shot(clip, VoicePosition::Fixed, gain)
    };
    wait_for(engine, voice);
    Ok(())
}

/// Plays a looping hum that moves on a circle around the listener.
/// The hum goes around the listener two times in eight seconds: left, behind, right, ahead.
fn circle_the_listener(engine: &AudioEngine, rate: u32, gain: f32) {
    // The hum is generated at the sample rate of the device, so there is nothing to convert.
    let hum = Arc::new(arioso::synth::engine_hum(rate));
    let radius = 2000.0;
    // The default listener faces +X, with +Z up, so +Y is to the left of the listener.
    let on_circle = |turns: f64| {
        let angle = TAU * turns;
        Position::new(radius * angle.cos(), radius * angle.sin(), 0.0)
    };

    let voice = engine.play_looping(hum, VoicePosition::Spatial(on_circle(0.0)), gain);
    let started = Instant::now();
    let length = Duration::from_secs(8);
    while started.elapsed() < length {
        let turns = 2.0 * started.elapsed().as_secs_f64() / length.as_secs_f64();
        engine.update_voice_position(voice, on_circle(turns));
        thread::sleep(Duration::from_millis(10));
    }
    engine.stop(voice);
    wait_for(engine, voice);
}

fn wait_for(engine: &AudioEngine, voice: VoiceId) {
    while engine.is_voice_active(voice) {
        thread::sleep(Duration::from_millis(20));
    }
    // The device has not finished playing the last buffer that it received.
    thread::sleep(Duration::from_millis(100));
}
