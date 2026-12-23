// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
// If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! A car drives past the listener, from left to right, two times.
//! The first time, the car sounds as a car is really heard: the note of its engine drops when the car goes past.
//! This is the Doppler effect.
//! The second time, the Doppler effect is turned off, so that the difference can be heard.
//! Both times, the car comes from far away and goes far away again.
//!
//! ```sh
//! cargo run --release --example flyby
//! # At one quarter of the volume:
//! cargo run --release --example flyby -- 0.25
//! ```

use std::env;
use std::error::Error;
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use arioso::{
    Attenuation, AudioEngine, BusId, DEFAULT_SPEED_OF_SOUND, Event, Limiter, Listener, Position,
    Velocity,
};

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
    // The unit of this world is the metre.
    // A car is heard from four hundred metres.
    // The car is at its loudest within ten metres.
    // The further away the car is, the duller it sounds.
    engine.set_attenuation(Attenuation::inverse(10.0, 400.0).with_far_cutoff(600.0));

    let running = engine.create_event(Event {
        looping: true,
        gain: 0.5,
        fade_in: 0.5,
        fade_out: 0.5,
        ..Event::new([Arc::new(arioso::synth::engine_hum(rate))])
    });

    // The default listener faces +X, with +Z up, so +Y is to the left of the listener.
    // The road crosses ten metres ahead of the listener.
    // The car comes along the road from the left at forty metres per second.
    // This speed is one eighth of the speed of sound.
    let speed = 40.0;
    let pass = Duration::from_secs(8);
    let at = |seconds: f32| {
        let along = speed * (pass.as_secs_f32() / 2.0 - seconds);
        Position::new(10.0, along as f64, 0.0)
    };
    let passes = [
        (DEFAULT_SPEED_OF_SOUND, "as it is heard"),
        (f32::INFINITY, "without the Doppler effect"),
    ];
    for (speed_of_sound, said) in passes {
        println!("{said}");
        engine.set_speed_of_sound(speed_of_sound);
        // The program tells the engine at every frame where the car is.
        // The program tells the engine only one time how the car moves, because the movement does not change.
        let car = engine.create_emitter(at(0.0));
        engine.set_emitter_velocity(car, Velocity::new(0.0, -speed, 0.0));
        engine.post_event_on(car, running);
        let started = Instant::now();
        while started.elapsed() < pass {
            engine.set_emitter_position(car, at(started.elapsed().as_secs_f32()));
            thread::sleep(Duration::from_millis(10));
        }
        engine.stop_emitter(car);
        thread::sleep(Duration::from_millis(700));
        engine.remove_emitter(car);
    }
    Ok(())
}
