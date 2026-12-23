// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
// If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Plays a sound through each built-in effect, one effect after the other.
//! Each effect is heard for a few seconds, and the example says which effect it is.
//!
//! ```sh
//! # With the built-in thud and click:
//! cargo run --release --example effects
//! # With a file, `.ogg` or `.wav`, that plays in a loop, and with an optional volume:
//! cargo run --release --example effects -- music.ogg 0.5
//! ```

use std::env;
use std::error::Error;
use std::fs;
use std::sync::Arc;
use std::thread;
use std::time::Duration;

use arioso::{
    AudioEngine, BusId, Clip, Compressor, Delay, Effect, Filter, Limiter, Reverb, VoicePosition,
};

/// The time that each effect is heard, in hundredths of a second.
/// First there are four seconds of sound.
/// Then there are one and a half seconds for what the effect leaves after the sound, such as echoes or a reverberation.
const SOUNDING: u32 = 400;
const TRAILING: u32 = 150;

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<String> = env::args().skip(1).collect();
    let (path, volume) = match args.as_slice() {
        [] => (None, 0.5),
        [first] => match first.parse() {
            Ok(volume) => (None, volume),
            Err(_) => (Some(first), 1.0),
        },
        [path, volume] => (Some(path), volume.parse()?),
        _ => return Err("usage: effects [file.ogg|file.wav] [volume]".into()),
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
    // The sound stays under full scale, whatever the effects do to the sound.
    engine.add_effect(BusId::MASTER, Limiter::default())?;
    // The sound plays into its own bus, and the effects go on this bus.
    let bus = engine.create_bus(BusId::MASTER)?;

    // With a file, the file plays in a loop during the whole example.
    // Without a file, the example plays a thud, then a click, then a thud again, and so on.
    let file = match path {
        Some(path) => {
            let data = fs::read(path)?;
            Some(if data.starts_with(b"OggS") {
                let decoder = arioso::open_ogg_vorbis(&data)?;
                engine.play_stream_on(bus, decoder, VoicePosition::Fixed, true, 1.0)
            } else {
                let clip = Arc::new(arioso::parse_wav(&data)?);
                engine.play_looping_on(bus, clip, VoicePosition::Fixed, 1.0)
            })
        }
        None => None,
    };
    let thud = Arc::new(arioso::synth::impact_thud(rate));
    let click = Arc::new(arioso::synth::ui_click(rate));
    let pulse = |tick: u32| {
        let clip: &Arc<Clip> = match tick % 80 {
            0 => &thud,
            40 => &click,
            _ => return,
        };
        engine.play_one_shot_on(bus, clip.clone(), VoicePosition::Fixed, 1.0);
    };

    let stages: [(&str, Option<Effect>); 6] = [
        ("as it is", None),
        (
            "a low-pass filter, opening from 150 Hz to 10 kHz",
            Some(Filter::low_pass(150.0).into()),
        ),
        (
            "a peak filter: 15 dB more around 1.5 kHz",
            Some(Filter::peak(1500.0, 15.0).with_q(2.0).into()),
        ),
        (
            "a delay: echoes a third of a second apart",
            Some(
                Delay {
                    time: 0.33,
                    feedback: 0.5,
                    ..Delay::default()
                }
                .into(),
            ),
        ),
        (
            "a reverb: a hall that takes three seconds to die away",
            Some(
                Reverb {
                    decay: 3.0,
                    wet: 0.5,
                    ..Reverb::default()
                }
                .into(),
            ),
        ),
        (
            "a compressor: the quiet parts brought up to the loud ones",
            Some(
                Compressor {
                    threshold_db: -36.0,
                    ratio: 8.0,
                    makeup_db: 18.0,
                    ..Compressor::default()
                }
                .into(),
            ),
        ),
    ];

    for (name, effect) in stages {
        println!("{name}");
        let id = match effect {
            Some(effect) => Some(engine.add_effect(bus, effect)?),
            None => None,
        };
        for tick in 0..SOUNDING + TRAILING {
            if file.is_none() && tick < SOUNDING {
                pulse(tick);
            }
            // The example sends new settings one hundred times per second, as a game sends them.
            // The filter moves smoothly from each setting to the next setting.
            if let (Some(id), Some(Effect::Filter(filter))) = (id, effect) {
                if filter.gain_db == 0.0 {
                    let along = (tick as f32 / SOUNDING as f32).min(1.0);
                    let frequency = 150.0 * (10_000.0f32 / 150.0).powf(along);
                    engine.set_effect(id, Filter::low_pass(frequency))?;
                }
            }
            thread::sleep(Duration::from_millis(10));
        }
        if let Some(id) = id {
            // The effect fades out before the example removes the effect.
            engine.set_effect_enabled(id, false)?;
            thread::sleep(Duration::from_millis(50));
            engine.remove_effect(id)?;
        }
    }

    if let Some(voice) = file {
        engine.stop(voice);
    }
    // The device has not finished playing the last buffer that it received.
    thread::sleep(Duration::from_millis(200));
    Ok(())
}
