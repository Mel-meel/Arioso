// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
// If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Makes a sound bank from its description.
//!
//! ```sh
//! # Make the bank that game.ron describes, and write the bank to game.bank:
//! arioso-bank game.ron game.bank
//! # Only check that the description is correct:
//! arioso-bank --check game.ron
//! # Show what a bank holds:
//! arioso-bank --list game.bank
//! ```
//!
//! A description is a text in RON that says what the bank holds.
//! The sounds of the bank are files, and their names are relative to the description (see the documentation of `arioso::Bank::from_description`).
//! The tool reports a mistake in the description in the same way that compilers report their mistakes: `file:line:column: what is wrong`.
//! When there is a mistake, the tool writes nothing.

use std::env;
use std::fs;
use std::process::ExitCode;

use arioso::{AudioEngine, Bank, BankTarget};

const USAGE: &str = "usage: arioso-bank <description.ron> <bank>   make the bank
       arioso-bank --check <description.ron>  say whether it could be made
       arioso-bank --list <bank>              say what a bank holds";

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let done = match args.as_slice() {
        ["--check", description] => make(description, None),
        ["--list", bank] => list(bank),
        [description, bank] if !description.starts_with("--") => make(description, Some(bank)),
        _ => Err(USAGE.to_owned()),
    };
    match done {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("{message}");
            ExitCode::FAILURE
        }
    }
}

/// Reads the description at `path`.
/// Checks that an engine can load the bank that the description describes.
/// Writes the bank to `output` if `output` is given.
fn make(path: &str, output: Option<&str>) -> Result<(), String> {
    let bank = Bank::from_description_file(path).map_err(|error| match error.line {
        0 => error.message,
        line => format!("{path}:{line}:{}: {}", error.column, error.message),
    })?;
    // Load the bank into an engine that nobody hears.
    // In this way, every sound is decoded, and every name is followed to the thing that it names.
    AudioEngine::without_output()
        .load_bank(&bank)
        .map_err(|error| format!("{path}: {error}"))?;
    match output {
        Some(output) => {
            let file = bank.to_bytes();
            fs::write(output, &file).map_err(|error| format!("cannot write {output}: {error}"))?;
            println!("{output}: {} bytes, {}", file.len(), summary(&bank));
        }
        None => println!("{path}: {}", summary(&bank)),
    }
    Ok(())
}

fn summary(bank: &Bank) -> String {
    let count = |count: usize, one: &str, several: &str| match count {
        1 => format!("1 {one}"),
        count => format!("{count} {several}"),
    };
    [
        count(bank.sounds.len(), "sound", "sounds"),
        count(bank.buses.len(), "bus", "buses"),
        count(bank.events.len(), "event", "events"),
        count(bank.parameters.len(), "parameter", "parameters"),
        count(bank.bindings.len(), "binding", "bindings"),
    ]
    .join(", ")
}

/// Prints what the bank at `path` holds, with one line for each thing.
fn list(path: &str) -> Result<(), String> {
    let file = fs::read(path).map_err(|error| format!("cannot read {path}: {error}"))?;
    let bank = Bank::from_bytes(&file).map_err(|error| format!("{path}: {error}"))?;
    println!("{path}: {} bytes, {}", file.len(), summary(&bank));
    for sound in &bank.sounds {
        let format = match sound.data.get(..4) {
            Some(b"OggS") => "Ogg Vorbis",
            Some(b"RIFF") => "WAV",
            _ => "unknown format",
        };
        let streamed = if sound.streamed { ", streamed" } else { "" };
        let bytes = sound.data.len();
        println!(
            "  sound \"{}\": {format}, {bytes} bytes{streamed}",
            sound.name
        );
    }
    for bus in &bank.buses {
        let into = match bus.output.as_str() {
            "" => "the master".to_owned(),
            output => format!("\"{output}\""),
        };
        let effects = bus.effects.len();
        let sends = bus.sends.len();
        println!(
            "  bus \"{}\": into {into}, gain {}, {effects} effect(s), {sends} send(s)",
            bus.name, bus.gain
        );
    }
    for parameter in &bank.parameters {
        println!("  parameter \"{}\": {}", parameter.name, parameter.value);
    }
    for event in &bank.events {
        let on = match event.bus.as_str() {
            "" => "the master".to_owned(),
            bus => format!("\"{bus}\""),
        };
        println!("  event \"{}\": {:?} on {on}", event.name, event.sounds);
    }
    for binding in &bank.bindings {
        let target = match &binding.target {
            BankTarget::BusGain(bus) => format!("the gain of bus \"{bus}\""),
            BankTarget::EventGain(event) => format!("the gain of event \"{event}\""),
            BankTarget::EventPitch(event) => format!("the pitch of event \"{event}\""),
            BankTarget::Effect {
                bus,
                index,
                setting,
            } => format!("{setting:?} of effect {index} of bus \"{bus}\""),
        };
        println!("  parameter \"{}\" drives {target}", binding.parameter);
    }
    Ok(())
}
