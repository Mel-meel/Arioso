// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
// If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! This example has many more sounds than the sounds that are heard at the same time.
//! Hums and rumbles are placed along a road.
//! A listener walks along the road from one end to the other end.
//! During the walk, the example says how many voices are playing and how many of these voices are heard.
//!
//! ```sh
//! # 200 sounds, and at most 16 sounds are heard at the same time:
//! cargo run --release --example crowd
//! # 800 sounds, 32 sounds heard at the same time, at one quarter of the volume:
//! cargo run --release --example crowd -- 800 32 0.25
//! ```

use std::env;
use std::error::Error;
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use arioso::{AudioEngine, BusId, Limiter, Listener, Playback, Position, Priority, VoicePosition};

/// The length of the road, in the unit of the world.
/// The road is five times as long as the distance at which a sound can still be heard.
const ROAD: f64 = 100_000.0;
/// The time that the walk takes.
const WALK: Duration = Duration::from_secs(15);

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = env::args().skip(1).collect();
    let (count, limit, volume): (usize, usize, f32) = match args.as_slice() {
        [] => (200, 16, 0.5),
        [count] => (count.parse()?, 16, 0.5),
        [count, limit] => (count.parse()?, limit.parse()?, 0.5),
        [count, limit, volume] => (count.parse()?, limit.parse()?, volume.parse()?),
        _ => return Err("usage: crowd [sounds] [heard at once] [volume]".into()),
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
    engine.set_bus_voice_limit(BusId::MASTER, Some(limit));
    engine.add_effect(BusId::MASTER, Limiter::default())?;
    let listener_at = |x: f64| Listener {
        position: Position::new(x, 0.0, 0.0),
        ..Listener::default()
    };
    engine.set_listener(listener_at(0.0));

    // The sounds are placed along both sides of the road.
    // Each sound starts a little after the sound before it, so that no two sounds are synchronized.
    // One sound in ten is more important than the other sounds.
    // These important sounds are heard from as far as they can be heard, even when other sounds are nearer.
    let hum = Arc::new(arioso::synth::engine_hum(rate));
    let roar = Arc::new(arioso::synth::reentry_roar(rate));
    println!("starting {count} sounds, of which {limit} are heard at once");
    for n in 0..count {
        let along = ROAD * n as f64 / count as f64;
        let side = if n % 2 == 0 { 1500.0 } else { -1500.0 };
        let playback = Playback {
            position: VoicePosition::Spatial(Position::new(along, side, 0.0)),
            looping: true,
            gain: 0.3,
            priority: if n % 10 == 0 {
                Priority::HIGH
            } else {
                Priority::NORMAL
            },
            ..Playback::default()
        };
        let clip = if n % 3 == 0 { &roar } else { &hum };
        engine.play_clip_with(clip.clone(), playback);
        thread::sleep(Duration::from_millis(2));
    }

    let started = Instant::now();
    let mut said = 0;
    while started.elapsed() < WALK {
        let walked = started.elapsed().as_secs_f64() / WALK.as_secs_f64();
        engine.set_listener(listener_at(ROAD * walked));
        // Do this two times per second.
        let halves = started.elapsed().as_millis() / 500;
        if halves >= said {
            said = halves + 1;
            println!(
                "{:3.0} % of the way: {} playing, {} heard",
                walked * 100.0,
                engine.active_voice_count(),
                engine.audible_voice_count()
            );
        }
        thread::sleep(Duration::from_millis(10));
    }

    // All the sounds fade out together with the master.
    engine.set_bus_gain(BusId::MASTER, 0.0);
    thread::sleep(Duration::from_millis(200));
    Ok(())
}
