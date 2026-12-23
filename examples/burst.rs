// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
// If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! This example starts one sound again and again, faster than the sound ends.
//! First, every instance is heard.
//! Then, a limit sets how many instances are heard.
//!
//! ```sh
//! # A thud 25 times per second, and then the same thud with two instances heard at the same time:
//! cargo run --release --example burst
//! # With a limit of four, at one quarter of the volume:
//! cargo run --release --example burst -- 4 0.25
//! ```

use std::env;
use std::error::Error;
use std::sync::Arc;
use std::thread;
use std::time::Duration;

use arioso::{AudioEngine, BusId, Limiter, VoicePosition};

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = env::args().skip(1).collect();
    let (limit, volume): (usize, f32) = match args.as_slice() {
        [] => (2, 0.5),
        [limit] => (limit.parse()?, 0.5),
        [limit, volume] => (limit.parse()?, volume.parse()?),
        _ => return Err("usage: burst [heard at once] [volume]".into()),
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
    engine.set_bus_gain(BusId::MASTER, volume);
    engine.add_effect(BusId::MASTER, Limiter::default())?;
    // The thud is one third of a second long.
    // The example starts the thud 25 times per second, so seven or eight thuds overlap at any moment.
    let thud = Arc::new(arioso::synth::impact_thud(rate));

    for limited in [None, Some(limit)] {
        engine.set_clip_voice_limit(&thud, limited);
        match limited {
            None => println!("every instance heard"),
            Some(limit) => println!("no more than {limit} heard at once: the last {limit}"),
        }
        for shot in 0..100 {
            engine.play_one_shot(thud.clone(), VoicePosition::Fixed, 0.5);
            thread::sleep(Duration::from_millis(40));
            if shot % 25 == 24 {
                println!(
                    "  {} playing, {} heard",
                    engine.active_voice_count(),
                    engine.audible_voice_count()
                );
            }
        }
        thread::sleep(Duration::from_millis(600));
    }
    Ok(())
}
