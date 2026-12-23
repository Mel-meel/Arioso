// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
// If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! This example shows events and a game parameter.
//! The sounds are steps on a deck and the hum of an engine.
//! The sounds are heard from above the water, then from under the water, then from above the water again.
//! The game says only two things: "a step", and the depth.
//!
//! ```sh
//! cargo run --release --example dive
//! # At one quarter of the volume:
//! cargo run --release --example dive -- 0.25
//! ```

use std::env;
use std::error::Error;
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use arioso::{AudioEngine, BusId, Curve, Event, Filter, Limiter, Setting, Target, VoicePosition};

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

    // The example describes the sounds one time, here.
    // The sounds of the world go through a bus that has a filter.
    // At the start, the filter is fully open.
    let world = engine.create_bus(BusId::MASTER)?;
    let muffle = engine.add_effect(world, Filter::low_pass(20_000.0))?;
    let step = engine.create_event(Event {
        bus: world,
        gain: 0.8,
        gain_variation: 0.5,
        // No two steps sound exactly the same.
        // The pitch of each step changes by up to three semitones, up or down.
        pitch_variation: 3.0,
        limit: Some(2),
        ..Event::new([
            Arc::new(arioso::synth::impact_thud(rate)),
            Arc::new(arioso::synth::ui_click(rate)),
        ])
    });
    let hum = engine.create_event(Event {
        bus: world,
        gain: 0.3,
        looping: true,
        ..Event::new([Arc::new(arioso::synth::engine_hum(rate))])
    });

    // This part says what the depth does to the sounds.
    // The depth goes from 0, above the water, to 1, far under the water.
    // The depth muffles the world, and the muffling is fast at first.
    // The engine that hums is in the water, so its hum becomes louder while every other sound becomes quieter.
    let depth = engine.create_parameter(0.0);
    let cutoff = Curve::new([(0.0, 20_000.0), (0.15, 1500.0), (1.0, 250.0)]);
    engine.bind(
        depth,
        Target::Effect(muffle, Setting::FilterFrequency),
        cutoff,
    )?;
    engine.bind(
        depth,
        Target::BusGain(world),
        Curve::linear((0.0, 1.0), (1.0, 0.7)),
    )?;
    engine.bind(
        depth,
        Target::EventGain(hum),
        Curve::linear((0.0, 0.4), (1.0, 1.5)),
    )?;
    // The engine that hums also sounds like it works with difficulty.
    // The pitch of the hum goes down, and it is a musical fifth lower when the depth is at its highest.
    let labouring = Curve::linear((0.0, 1.0), (1.0, 0.67));
    engine.bind(depth, Target::EventPitch(hum), labouring)?;

    // From this point, the game knows nothing about filters or gains.
    engine.post_event(hum, VoicePosition::Fixed);
    let started = Instant::now();
    let length = Duration::from_secs(12);
    let mut steps = 0;
    while started.elapsed() < length {
        // The depth goes down during the first third of the time, stays under the water during the second third, and comes back up during the last third.
        let along = started.elapsed().as_secs_f32() / length.as_secs_f32();
        let deep = (1.5 - (along * 3.0 - 1.5).abs()).clamp(0.0, 1.0);
        engine.set_parameter(depth, deep);

        if started.elapsed().as_millis() / 450 >= steps {
            steps += 1;
            engine.post_event(step, VoicePosition::Fixed);
            println!("step {steps:2}, at a depth of {deep:.2}");
        }
        thread::sleep(Duration::from_millis(10));
    }
    engine.stop_event(hum);
    thread::sleep(Duration::from_millis(300));
    Ok(())
}
