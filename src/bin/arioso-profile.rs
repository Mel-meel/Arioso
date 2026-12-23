// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
// If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Watches what an engine is doing, from outside the program that the engine runs in.
//!
//! ```sh
//! # The engine of the game that runs on this machine:
//! arioso-profile
//! # An engine that serves its profile at another address:
//! arioso-profile 192.168.1.20:7979
//! # Print the profile one time, as text, and then stop:
//! arioso-profile --once
//! # Watch the engine, and keep the profiles in a file as they arrive:
//! arioso-profile --record session.profiles
//! # Show the summary of a file of profiles, and show the profiles themselves:
//! arioso-profile --summary session.profiles
//! arioso-profile --replay session.profiles
//! ```
//!
//! The game must serve its profile (see `arioso::AudioEngine::serve_profile`).
//! The tool shows what the engine prints about itself: the time that mixing takes, the voices, each bus and how loud the output of the bus is.
//! The tool shows this four times per second.
//! The loudest values and the worst values are those of the last quarter of a second.
//! On a terminal, each profile replaces the profile before it, above a line that shows how the load changed during the last half minute.
//! In any other place, the profiles follow one another.

use std::env;
use std::fs::File;
use std::io::{self, BufReader, ErrorKind, IsTerminal, Write};
use std::process::ExitCode;
use std::time::Instant;

use arioso::{DEFAULT_PROFILE_ADDRESS, ProfileClient, ProfileHistory, ProfileRecorder};

const USAGE: &str = "usage: arioso-profile [address]                  watch an engine's profile
       arioso-profile --once [address]           print it once and leave
       arioso-profile --record <file> [address]  watch it, and keep it in a file
       arioso-profile --summary <file>           what a file of profiles comes to
       arioso-profile --replay <file>            the profiles of a file, in turn
the address is 127.0.0.1:7979 unless given";

/// The number of profiles that the line under a watched profile covers: half a minute of profiles, at four profiles per second.
const RECENT: usize = 120;

/// The largest number of profiles that the tool reads from a file: more than one day of profiles.
const MOST: usize = 1_000_000;

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let named = |name: &str| !name.starts_with('-');
    let here = DEFAULT_PROFILE_ADDRESS;
    let done = match args.as_slice() {
        [] => watch(here, false, None),
        ["--once"] => watch(here, true, None),
        ["--once", address] if named(address) => watch(address, true, None),
        ["--record", file] if named(file) => watch(here, false, Some(file)),
        ["--record", file, address] if named(file) && named(address) => {
            watch(address, false, Some(file))
        }
        ["--summary", file] if named(file) => summary(file),
        ["--replay", file] if named(file) => replay(file),
        [address] if named(address) => watch(address, false, None),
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

/// Shows how a load changed, as a line of bars.
/// There is one bar for each value of `loads`, and the tallest bar is for the highest value.
fn curve(loads: &[f32]) -> String {
    const BARS: [char; 8] = [
        '\u{2581}', '\u{2582}', '\u{2583}', '\u{2584}', '\u{2585}', '\u{2586}', '\u{2587}',
        '\u{2588}',
    ];
    let highest = loads.iter().fold(
        0.0f32,
        |highest, &load| {
            if load > highest { load } else { highest }
        },
    );
    loads
        .iter()
        .map(|&load| {
            // (A value that is not a number, or that is below zero, counts as zero.)
            let part = if highest > 0.0 && load > 0.0 {
                (load / highest).min(1.0)
            } else {
                0.0
            };
            BARS[(part * (BARS.len() - 1) as f32).round() as usize]
        })
        .collect()
}

/// The text that goes under a watched profile.
/// The text shows how the load changed over the profiles of `history`, with the worst buffer of each profile.
fn recent(history: &ProfileHistory) -> String {
    let summary = history.summary();
    let loads: Vec<f32> = history
        .entries()
        .map(|(_, profile)| profile.peak_load)
        .collect();
    format!(
        "load {} {:.1} % on average, {:.1} % at worst over the last {:.0} s",
        curve(&loads),
        summary.load.mean * 100.0,
        summary.worst_load * 100.0,
        history.seconds()
    )
}

/// Shows the profiles of the engine at `address` as they arrive.
/// If `once` is true, the function shows the first profile and then stops.
/// Otherwise, the function continues as long as the engine sends profiles.
/// The function also keeps the profiles in the file `record`, if `record` is given.
fn watch(address: &str, once: bool, record: Option<&str>) -> Result<(), String> {
    let mut engine = ProfileClient::connect(address)
        .map_err(|error| format!("cannot connect to an engine at {address}: {error}"))?;
    let cannot_write = |file: &str, error: io::Error| format!("cannot write {file}: {error}");
    let mut recorder = match record {
        Some(file) => {
            let recorder = File::create(file).and_then(ProfileRecorder::new);
            Some(recorder.map_err(|error| cannot_write(file, error))?)
        }
        None => None,
    };
    let mut out = io::stdout();
    // Each profile replaces the profile before it, when this is possible.
    let in_place = !once && out.is_terminal();
    let started = Instant::now();
    let mut history = ProfileHistory::new(RECENT);
    let mut shown = 0;
    loop {
        let profile = match engine.read() {
            Ok(profile) => profile,
            // When an engine that was watched goes away, this is the normal end of watching.
            Err(error) if error.kind() == ErrorKind::UnexpectedEof && shown > 0 => {
                eprintln!("the engine at {address} is gone");
                if let Some(file) = record {
                    eprintln!("{shown} profiles kept in {file}");
                }
                return Ok(());
            }
            Err(error) => return Err(format!("{address}: {error}")),
        };
        let at = started.elapsed().as_secs_f64();
        if let (Some(recorder), Some(file)) = (&mut recorder, record) {
            recorder
                .record(at, &profile)
                .map_err(|error| cannot_write(file, error))?;
        }
        let written = if in_place {
            history.push(at, profile.clone());
            write!(
                out,
                "\x1b[H\x1b[2J{address}\n{profile}{}\n",
                recent(&history)
            )
        } else {
            writeln!(out, "{profile}")
        };
        // Nobody is left to read the profile, so there is nothing more to do.
        if written.and_then(|()| out.flush()).is_err() || once {
            return Ok(());
        }
        shown += 1;
    }
}

/// The profiles that are kept in `file`.
fn kept_in(file: &str) -> Result<ProfileHistory, String> {
    let cannot_read = |error: io::Error| format!("cannot read {file}: {error}");
    let opened = File::open(file).map_err(cannot_read)?;
    ProfileHistory::read_from(BufReader::new(opened), MOST).map_err(cannot_read)
}

/// Prints the summary of the profiles that are kept in `file`.
fn summary(file: &str) -> Result<(), String> {
    print!("{}", kept_in(file)?.summary());
    Ok(())
}

/// Shows the profiles that are kept in `file`, one after another.
/// Each profile is shown under the time at which it arrived.
fn replay(file: &str) -> Result<(), String> {
    let mut out = io::stdout().lock();
    for (at, profile) in kept_in(file)?.entries() {
        // Nobody is left to read the profiles, so there is nothing more to do.
        if writeln!(out, "at {at:.2} s\n{profile}").is_err() {
            break;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_curve_has_a_bar_for_each_load_the_tallest_for_the_highest() {
        let drawn = |loads: &[f32]| curve(loads);
        assert_eq!(drawn(&[]), "");
        assert_eq!(drawn(&[0.0, 0.5, 1.0]), "\u{2581}\u{2585}\u{2588}");
        // Each bar is measured against the highest value, whatever this value is.
        assert_eq!(drawn(&[0.0, 0.01, 0.02]), "\u{2581}\u{2585}\u{2588}");
        assert_eq!(drawn(&[3.0]), "\u{2588}");
        let rising: Vec<f32> = (0..8).map(|n| n as f32).collect();
        assert_eq!(
            drawn(&rising),
            "\u{2581}\u{2582}\u{2583}\u{2584}\u{2585}\u{2586}\u{2587}\u{2588}"
        );
        // A value of zero gives the lowest bar, and not an empty place.
        // A value that is not a load at all also gives the lowest bar.
        assert_eq!(drawn(&[0.0, 0.0]), "\u{2581}\u{2581}");
        assert_eq!(
            drawn(&[f32::NAN, -1.0, 2.0, f32::NAN]),
            "\u{2581}\u{2581}\u{2588}\u{2581}"
        );
        assert_eq!(drawn(&[f32::NAN]), "\u{2581}");
        assert_eq!(drawn(&[f32::INFINITY, 1.0]), "\u{2588}\u{2581}");
    }
}
