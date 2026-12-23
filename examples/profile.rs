// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
// If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! This example plays a busy scene.
//! The scene has one hundred engines around the listener, and twelve of them are heard.
//! The scene also has thuds that start all the time, and a room in which all these sounds are heard.
//! Every few seconds, the example prints what the audio engine says about its own work: the time that mixing takes, the voices, and how loud the output of each bus is.
//! The example lasts twenty seconds, and during this time it also serves this information to `arioso-profile`.
//!
//! ```sh
//! cargo run --release --example profile
//! # At one quarter of the volume:
//! cargo run --release --example profile -- 0.25
//! # And from another terminal, while the example runs:
//! cargo run --release --bin arioso-profile
//! ```

use std::env;
use std::error::Error;
use std::f64::consts::TAU;
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use arioso::{
    Attenuation, AudioEngine, BusId, DEFAULT_PROFILE_ADDRESS, Event, Limiter, Listener, Playback,
    Position, Reverb, VoicePosition,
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
    engine.set_attenuation(Attenuation::inverse(5.0, 300.0).with_far_cutoff(1000.0));

    // This is the world, where twelve voices are heard at the same time.
    // This is also a room that the world sends to.
    let world = engine.create_bus(BusId::MASTER)?;
    let engines = engine.create_bus(world)?;
    let impacts = engine.create_bus(world)?;
    let room = engine.create_bus(BusId::MASTER)?;
    // The buses get names, for the person who reads the profile.
    for (bus, name) in [
        (world, "world"),
        (engines, "engines"),
        (impacts, "impacts"),
        (room, "room"),
    ] {
        engine.name_bus(bus, name)?;
    }
    engine.set_bus_voice_limit(world, Some(12));
    engine.set_bus_gain(engines, 0.4);
    let only_wet = Reverb {
        dry: 0.0,
        wet: 1.0,
        ..Reverb::default()
    };
    engine.add_effect(room, only_wet)?;
    engine.set_bus_send(world, room, 0.3)?;

    // One hundred engines are placed in rings around the listener.
    // Each engine is a little out of tune with the other engines.
    let hum = Arc::new(arioso::synth::engine_hum(rate));
    for n in 0..100 {
        let turn = TAU * n as f64 / 100.0 * 7.0;
        let distance = 10.0 + 2.5 * n as f64;
        let playback = Playback {
            bus: engines,
            looping: true,
            pitch: 0.8 + 0.004 * n as f32,
            position: VoicePosition::Spatial(Position::new(
                distance * turn.cos(),
                distance * turn.sin(),
                0.0,
            )),
            ..Playback::default()
        };
        engine.play_clip_with(hum.clone(), playback);
    }
    let thud = engine.create_event(Event {
        bus: impacts,
        gain: 0.6,
        gain_variation: 0.5,
        pitch_variation: 4.0,
        limit: Some(4),
        ..Event::new([Arc::new(arioso::synth::impact_thud(rate))])
    });
    engine.name_event(thud, "thud")?;
    // This parameter says where the thuds are around the listener.
    // The example uses a parameter here only to have one parameter to show.
    let turn = engine.create_parameter(0.0);
    engine.name_parameter(turn, "turn")?;

    engine.set_profiling(true);
    // Serve the profile, so that `arioso-profile` can look at it.
    // (The address may already be in use, for example by another run of this example, but this is not a reason to stop playing.)
    match engine.serve_profile(DEFAULT_PROFILE_ADDRESS) {
        Ok(address) => println!("serving the profile at {address}\n"),
        Err(error) => println!("not serving the profile: {error}\n"),
    }
    let started = Instant::now();
    let mut said = 0;
    while started.elapsed() < Duration::from_secs(20) {
        let around = TAU * started.elapsed().as_secs_f64() / 3.0;
        let at = Position::new(20.0 * around.cos(), 20.0 * around.sin(), 0.0);
        engine.post_event(thud, VoicePosition::Spatial(at));
        engine.set_parameter(turn, (around / TAU).fract() as f32);
        if started.elapsed().as_secs() >= said {
            said += 4;
            // The loudest level of each bus, and the worst buffer, are the values of the last second.
            println!("{}", engine.profile());
        }
        thread::sleep(Duration::from_millis(60));
    }
    Ok(())
}
