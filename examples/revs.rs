// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
// If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! This example has two engines, one to the left and one to the right.
//! Each engine has its own engine speed, called "revs" here.
//! The revs of one engine go up while the revs of the other engine go down, and then the opposite happens.
//! The example says only one time what the revs do to the sound of an engine.
//! Each engine is an emitter with its own value of the revs.
//!
//! ```sh
//! cargo run --release --example revs
//! # At one quarter of the volume:
//! cargo run --release --example revs -- 0.25
//! ```

use std::env;
use std::error::Error;
use std::f32::consts::TAU;
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use arioso::{AudioEngine, BusId, Curve, Event, Limiter, Listener, Position, Target};

fn main() -> Result<(), Box<dyn Error>> {
    let volume: f32 = match env::args().nth(1) {
        Some(volume) => volume.parse()?,
        None => 0.5,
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
    engine.set_listener(Listener::default());

    // This is an engine, and what the revs do to the sound of the engine.
    // The revs go from 0 (the engine idles) to 1 (the engine runs at full speed).
    // When the revs go up, the sound is higher and louder.
    let running = engine.create_event(Event {
        looping: true,
        ..Event::new([Arc::new(arioso::synth::engine_hum(rate))])
    });
    let revs = engine.create_parameter(0.0);
    engine.bind(
        revs,
        Target::EventPitch(running),
        Curve::linear((0.0, 0.7), (1.0, 2.0)),
    )?;
    engine.bind(
        revs,
        Target::EventGain(running),
        Curve::linear((0.0, 0.25), (1.0, 0.6)),
    )?;

    // There are two engines.
    // The default listener faces +X, with +Z up, so +Y is to the left of the listener.
    let left = engine.create_emitter(Position::new(0.0, 3000.0, 0.0));
    let right = engine.create_emitter(Position::new(0.0, -3000.0, 0.0));
    engine.post_event_on(left, running);
    engine.post_event_on(right, running);

    let started = Instant::now();
    let length = Duration::from_secs(12);
    let mut said = 0;
    while started.elapsed() < length {
        // The revs of one engine are up while the revs of the other engine are down, and this happens two times.
        let turns = 2.0 * started.elapsed().as_secs_f32() / length.as_secs_f32();
        let wave = 0.5 - 0.5 * (TAU * turns).cos();
        engine.set_emitter_parameter(left, revs, wave);
        engine.set_emitter_parameter(right, revs, 1.0 - wave);
        if started.elapsed().as_millis() / 1000 >= said {
            said += 1;
            println!("left at {:.2}, right at {:.2}", wave, 1.0 - wave);
        }
        thread::sleep(Duration::from_millis(10));
    }
    engine.stop_emitter(left);
    engine.stop_emitter(right);
    thread::sleep(Duration::from_millis(300));
    Ok(())
}
