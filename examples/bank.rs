// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
// If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! This example shows the full life of a sound bank.
//! The first half of the program builds the bank and writes the bank to a file.
//! The second half of the program reads the file back.
//! The second half knows nothing about the content of the bank, except the names: "step", "hum", "depth".
//!
//! ```sh
//! cargo run --release --example bank
//! # At one quarter of the volume, and the file is kept:
//! cargo run --release --example bank -- 0.25 demo.bank
//! ```

use std::env;
use std::error::Error;
use std::fs;
use std::path::PathBuf;
use std::thread;
use std::time::{Duration, Instant};

use arioso::{
    AudioEngine, Bank, BankBinding, BankBus, BankEvent, BankParameter, BankSound, BankTarget,
    BusId, Curve, Filter, Limiter, Setting, VoicePosition, encode_wav, synth,
};

/// This function does the work of an authoring tool.
/// The function returns the sounds, and what is done with the sounds, as a file.
fn build() -> Vec<u8> {
    let rate = 48_000;
    let mut bank = Bank::default();
    for (name, clip) in [
        ("thud", synth::impact_thud(rate)),
        ("click", synth::ui_click(rate)),
        ("hum", synth::engine_hum(rate)),
    ] {
        bank.sounds.push(BankSound::new(name, encode_wav(&clip)));
    }
    bank.buses.push(BankBus {
        effects: vec![Filter::low_pass(20_000.0).into()],
        ..BankBus::new("world")
    });
    bank.events.push(BankEvent {
        bus: "world".into(),
        gain: 0.8,
        gain_variation: 0.5,
        pitch_variation: 3.0,
        limit: Some(2),
        ..BankEvent::new("step", ["thud", "click"])
    });
    bank.events.push(BankEvent {
        bus: "world".into(),
        gain: 0.3,
        looping: true,
        ..BankEvent::new("hum", ["hum"])
    });
    bank.parameters.push(BankParameter::new("depth", 0.0));
    let driven_by_depth = |target, curve| BankBinding {
        parameter: "depth".into(),
        target,
        curve,
    };
    bank.bindings.push(driven_by_depth(
        BankTarget::Effect {
            bus: "world".into(),
            index: 0,
            setting: Setting::FilterFrequency,
        },
        Curve::new([(0.0, 20_000.0), (0.15, 1500.0), (1.0, 250.0)]),
    ));
    bank.bindings.push(driven_by_depth(
        BankTarget::EventPitch("hum".into()),
        Curve::linear((0.0, 1.0), (1.0, 0.67)),
    ));
    bank.to_bytes()
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = env::args().skip(1);
    let volume: f32 = match args.next() {
        Some(volume) => volume.parse()?,
        None => 0.5,
    };
    let kept = args.next().map(PathBuf::from);
    let path = kept
        .clone()
        .unwrap_or_else(|| env::temp_dir().join("arioso-example.bank"));
    fs::write(&path, build())?;
    println!("wrote {}", path.display());

    // This part does the work of a game.
    // The game uses only the file and the names.
    let engine = AudioEngine::new();
    if !engine.has_output_device() {
        return Err("no audio output device".into());
    }
    engine.set_bus_gain(BusId::MASTER, volume);
    engine.add_effect(BusId::MASTER, Limiter::default())?;
    let file = fs::read(&path)?;
    let bank = engine.load_bank(&Bank::from_bytes(&file)?)?;
    println!("loaded {} bytes", file.len());
    let step = engine.find_event("step").ok_or("no \"step\" in the bank")?;
    let hum = engine.find_event("hum").ok_or("no \"hum\" in the bank")?;
    let depth = engine
        .find_parameter("depth")
        .ok_or("no \"depth\" in the bank")?;

    engine.post_event(hum, VoicePosition::Fixed);
    let started = Instant::now();
    let length = Duration::from_secs(8);
    let mut steps = 0;
    while started.elapsed() < length {
        // Go under the water, then come back.
        let along = started.elapsed().as_secs_f32() / length.as_secs_f32();
        engine.set_parameter(depth, (1.5 - (along * 3.0 - 1.5).abs()).clamp(0.0, 1.0));
        if started.elapsed().as_millis() / 450 >= steps {
            steps += 1;
            engine.post_event(step, VoicePosition::Fixed);
        }
        thread::sleep(Duration::from_millis(10));
    }

    // Unload the bank.
    // Everything that the bank added to the engine goes away with the bank.
    engine.unload_bank(bank);
    thread::sleep(Duration::from_millis(300));
    if kept.is_none() {
        fs::remove_file(&path)?;
    }
    Ok(())
}
