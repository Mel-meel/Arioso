// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
// If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Something hums in the next room.
//! A door is between the hum and the listener, and the door opens and shuts.
//! When the door is shut, the hum is quieter and duller: this is occlusion.
//! The hum takes one tenth of a second to become quieter and duller, and does not change all at once.
//! Then, with the door open, an object is put between the hum and the listener.
//! The object cuts off the sound that comes directly from the hum, but does not cut off the sound that the room makes from the hum: this is obstruction.
//!
//! ```sh
//! cargo run --release --example door
//! # At one quarter of the volume:
//! cargo run --release --example door -- 0.25
//! ```

use std::env;
use std::error::Error;
use std::sync::Arc;
use std::thread;
use std::time::Duration;

use arioso::{AudioEngine, BusId, Event, Limiter, Listener, Muffling, Position, Reverb, VoiceSend};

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
    // This is a solid door.
    // One quarter of the sound passes through the door, and no sound above 500 Hz passes.
    engine.set_occlusion(Muffling {
        gain: 0.25,
        cutoff: 500.0,
    });

    let humming = engine.create_event(Event {
        looping: true,
        gain: 0.5,
        fade_in: 0.3,
        fade_out: 0.3,
        ..Event::new([Arc::new(arioso::synth::engine_hum(rate))])
    });
    // The machine is a little ahead of the listener and to the left.
    // The program knows where the machine is and what is in the way.
    // The program tells the engine.
    let machine = engine.create_emitter(Position::new(4.0, 3.0, 0.0));
    engine.set_emitter_occlusion(machine, 1.0);
    // This is the room that the machine is in.
    // The room is a bus that holds only the reverberation of the room.
    // The machine itself sends its sound to this bus.
    let room = engine.create_bus(BusId::MASTER)?;
    let only_wet = Reverb {
        dry: 0.0,
        wet: 1.0,
        ..Reverb::default()
    };
    engine.add_effect(room, only_wet)?;
    engine.set_emitter_send(machine, Some(VoiceSend::new(room, 0.4)));
    engine.post_event_on(machine, humming);

    let doors = [
        (1.0, "the door is shut"),
        (0.0, "the door is open"),
        (1.0, "shut"),
        (0.5, "ajar"),
        (0.0, "open"),
    ];
    for (hidden, said) in doors {
        println!("{said}");
        engine.set_emitter_occlusion(machine, hidden);
        thread::sleep(Duration::from_millis(1500));
    }
    // The door stays open.
    // Now the thing that changes is what stands between the machine and the listener.
    // The room continues to sound as it did before.
    let in_the_way = [
        (1.0, "something is put in the way"),
        (0.0, "and taken away"),
    ];
    for (obstructed, said) in in_the_way {
        println!("{said}");
        engine.set_emitter_obstruction(machine, obstructed);
        thread::sleep(Duration::from_millis(1500));
    }
    engine.stop_emitter(machine);
    thread::sleep(Duration::from_millis(500));
    Ok(())
}
