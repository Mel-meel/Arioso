// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
// If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! This example plays music as a game does.
//! The music has an introduction, which is heard one time, and then a part that repeats.
//! The example puts the music on pause, goes to another place in it, and stops it and starts it again where it was.
//! Then two characters talk over the music, and each line starts when the line before it has ended.
//! Two times per second, the example prints the place that the music has reached.
//!
//! ```sh
//! cargo run --release --example music
//! # At one quarter of the volume:
//! cargo run --release --example music -- 0.25
//! ```

use std::env;
use std::error::Error;
use std::f32::consts::TAU;
use std::sync::Arc;
use std::thread;
use std::time::Duration;

use arioso::{
    AudioEngine, BusId, Clip, EndReason, Event, EventId, Limiter, LoopRegion, VoiceId,
    VoicePosition,
};

/// The time that one note of the music takes, in seconds.
const BEAT: f64 = 0.25;
/// The notes of the introduction, which go up, in semitones above the lowest note.
const INTRODUCTION: [i32; 8] = [0, 2, 3, 5, 7, 8, 10, 11];
/// The notes that repeat after the introduction.
const REFRAIN: [i32; 16] = [12, 7, 15, 7, 14, 7, 12, 7, 8, 3, 12, 3, 10, 5, 14, 11];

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

    // The music has its own bus, so a pause of this bus stops the music and nothing else.
    let music_bus = engine.create_bus(BusId::MASTER)?;
    let tune = [&INTRODUCTION[..], &REFRAIN[..]].concat();
    let music = engine.create_event(Event {
        bus: music_bus,
        gain: 0.4,
        looping: true,
        // The part that repeats starts after the introduction and goes to the end of the sound.
        loop_region: Some(LoopRegion {
            start: INTRODUCTION.len() as f64 * BEAT,
            end: None,
        }),
        fade_out: 0.5,
        ..Event::new([Arc::new(melody(&tune, BEAT, 220.0, rate))])
    });

    println!("the introduction, and then the part that repeats:");
    let voice = engine.post_event(music, VoicePosition::Fixed);
    watch(&engine, voice, 8.0);

    println!("a pause:");
    engine.set_bus_paused(music_bus, true);
    watch(&engine, voice, 1.5);
    println!("the music goes on:");
    engine.set_bus_paused(music_bus, false);
    watch(&engine, voice, 2.0);

    println!("back to the introduction:");
    engine.seek(voice, 0.0);
    watch(&engine, voice, 3.0);

    // The game keeps the place, and the voice does not have to stay.
    println!("the music stops, and starts again where it was:");
    let place = engine
        .voice_progress(voice)
        .map_or(0.0, |progress| progress.position);
    engine.stop_event(music);
    thread::sleep(Duration::from_millis(1500));
    let voice = engine.post_event(music, VoicePosition::Fixed);
    // Nobody has heard this voice yet, so it goes there directly.
    engine.seek(voice, place);
    watch(&engine, voice, 2.0);

    println!("two characters talk:");
    talk(&engine, rate);

    println!("the end");
    engine.stop_event(music);
    while engine.is_voice_active(voice) {
        thread::sleep(Duration::from_millis(20));
    }
    // The device has not finished playing the last buffer that it received.
    thread::sleep(Duration::from_millis(100));
    Ok(())
}

/// Prints the place that `voice` has reached, two times per second, for `seconds`.
fn watch(engine: &AudioEngine, voice: VoiceId, seconds: f32) {
    for _ in 0..(seconds * 2.0) as usize {
        thread::sleep(Duration::from_millis(500));
        if let Some(progress) = engine.voice_progress(voice) {
            // For a sound that repeats, the length goes to the end of the part that repeats.
            let length = progress.length.unwrap_or(0.0);
            println!("  {:.1} s of {length:.1} s", progress.position);
        }
    }
}

/// Plays the lines of a dialogue, one after the other.
/// The "voices" of the characters are only notes, one character high and one character low.
fn talk(engine: &AudioEngine, rate: u32) {
    let line = |text: &'static str, notes: &[i32], lowest: f32| -> (&'static str, EventId) {
        let clip = Arc::new(melody(notes, 0.12, lowest, rate));
        (text, engine.create_event(Event::new([clip])))
    };
    let lines = [
        line("Do you hear the music?", &[0, 0, 2, 0, 4, 7], 660.0),
        line("Yes. It never ends.", &[7, 5, 3, 0], 330.0),
        line("It ends now.", &[4, 2, 0], 660.0),
    ];

    // The voices that ended before the dialogue are of no interest here.
    engine.ended_voices();
    let mut next = lines.iter();
    let mut say_next = || {
        let &(text, event) = next.next()?;
        println!("  {text}");
        engine.post_event(event, VoicePosition::Fixed);
        Some(event)
    };
    let mut speaking = say_next();
    while let Some(event) = speaking {
        // This is what a game does at each frame.
        for ended in engine.ended_voices() {
            // A line that somebody stopped would end the dialogue here.
            if ended.event == Some(event) {
                speaking = match ended.why {
                    EndReason::Stopped => None,
                    _ => say_next(),
                };
            }
        }
        thread::sleep(Duration::from_millis(16));
    }
    for (_, event) in lines {
        engine.remove_event(event);
    }
}

/// Makes a melody of plucked notes, each `beat` seconds long.
/// The notes are in semitones above `lowest`, which is in hertz.
/// Each note ends in silence, so the melody can repeat from the start of any note without a click.
fn melody(notes: &[i32], beat: f64, lowest: f32, rate: u32) -> Clip {
    let start_of = |note: usize| (note as f64 * beat * f64::from(rate)).round() as usize;
    let mut samples = Vec::with_capacity(start_of(notes.len()));
    for (index, &semitones) in notes.iter().enumerate() {
        let frequency = lowest * 2.0f32.powf(semitones as f32 / 12.0);
        let length = start_of(index + 1) - start_of(index);
        samples.extend((0..length).map(|frame| {
            let time = frame as f32 / rate as f32;
            let left = 1.0 - frame as f32 / length as f32;
            let phase = TAU * frequency * time;
            // The note rises in a few milliseconds and then dies away.
            let level = (time / 0.005).min(1.0) * left * left;
            level * (0.6 * phase.sin() + 0.2 * (2.0 * phase).sin())
        }));
    }
    Clip {
        samples,
        sample_rate: rate,
        channels: 1,
    }
}
