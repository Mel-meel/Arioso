// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
// If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! What the engine has done over a period of time.
//! This module holds the profiles that the engine gave one after another ([`ProfileHistory`]), and the summary of these profiles ([`ProfileSummary`]).
//! The module also keeps the same data in a file, to look at later or in another place ([`ProfileRecorder`], [`ProfileHistory::read_from`]).
//!
//! A profile describes one moment.
//! A problem in a mix is rarely present at the moment when someone looks.
//! The buffer that took too long was ten seconds ago, and the bus that clipped did so only once.
//! A history is the place where these problems can still be found.
//!
//! A capture is a text file.
//! The file starts with a line that says what the file is.
//! Then, for each profile, the file holds the time when the profile came, and the lines that the profile is served as (see `crate::remote`).
//! Like any file that this crate reads, a capture can be damaged, or made to cause harm.
//! Reading a capture gives an error or a history, and never a panic.
//! A capture can be cut short, when the program that wrote it was stopped.
//! Such a capture is read for all the profiles that are whole.

use std::collections::VecDeque;
use std::fmt;
use std::io::{self, BufRead, Write};

use crate::bus::BusId;
use crate::effect::{EffectId, EffectKind};
use crate::event::EventId;
use crate::parameter::ParameterId;
use crate::profile::{Profile, bus_label, decibels, tree_of};
use crate::remote::{Form, decode, encode, read_line};

/// The first line of a capture.
/// This line says what the file is, and which version of it.
const CAPTURE: &str = "arioso-profile-capture 2";

/// The first line of a capture that was written by version 0.0.3 or earlier.
/// Such a capture is still read.
const FIRST_CAPTURE: &str = "arioso-profile-capture 1";

/// The profiles that an engine gave one after another, each with the time when it came.
/// The history keeps a set number of the last profiles, and the oldest profile leaves to make room for the newest profile.
///
/// ```no_run
/// use arioso::{DEFAULT_PROFILE_ADDRESS, ProfileClient, ProfileHistory};
/// use std::time::Instant;
///
/// // The last minute of a game, at four profiles per second.
/// let mut game = ProfileClient::connect(DEFAULT_PROFILE_ADDRESS)?;
/// let mut history = ProfileHistory::new(240);
/// let started = Instant::now();
/// loop {
///     history.push(started.elapsed().as_secs_f64(), game.read()?);
///     if history.summary().worst_load > 0.5 {
///         println!("{}", history.summary());
///         break;
///     }
/// }
/// # Ok::<(), std::io::Error>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct ProfileHistory {
    capacity: usize,
    /// The entries, oldest first.
    /// Each entry holds the time when the profile came, in seconds from the moment when the counting started, and the profile itself.
    entries: VecDeque<(f64, Profile)>,
}

impl ProfileHistory {
    /// Creates a history of the last `capacity` profiles.
    /// The history always has room for the last profile at least.
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity,
            entries: VecDeque::new(),
        }
    }

    /// Adds a profile that came at `seconds`.
    /// The caller chooses the moment from which `seconds` is counted.
    /// When the history is full, the history forgets the oldest profile.
    pub fn push(&mut self, seconds: f64, profile: Profile) {
        if self.entries.len() >= self.capacity {
            self.entries.pop_front();
        }
        self.entries.push_back((seconds, profile));
    }

    /// The number of profiles that the history holds.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// The profiles that the history holds, oldest first, each with the time when it came.
    pub fn entries(&self) -> impl Iterator<Item = (f64, &Profile)> + '_ {
        self.entries.iter().map(|(at, profile)| (*at, profile))
    }

    /// The last profile that the history was given.
    pub fn latest(&self) -> Option<&Profile> {
        self.entries.back().map(|(_, profile)| profile)
    }

    /// The time that the history covers, from its oldest profile to its newest profile, in seconds.
    pub fn seconds(&self) -> f64 {
        match (self.entries.front(), self.entries.back()) {
            (Some((first, _)), Some((last, _))) => (last - first).max(0.0),
            _ => 0.0,
        }
    }

    /// The summary of the profiles of the history (see [`ProfileSummary`]).
    pub fn summary(&self) -> ProfileSummary {
        let mut summary = Summing::default();
        for (_, profile) in &self.entries {
            summary.add(profile);
        }
        summary.done(self.entries.len(), self.seconds())
    }

    /// Writes the history as a capture, which is what [`ProfileHistory::read_from`] reads.
    pub fn write_to(&self, out: impl Write) -> io::Result<()> {
        let mut recorder = ProfileRecorder::new(out)?;
        for (at, profile) in &self.entries {
            recorder.record(*at, profile)?;
        }
        Ok(())
    }

    /// Reads a capture, and keeps the last `capacity` profiles that the capture holds.
    /// Returns an error if the input is not a capture, or if what is in it is not profiles.
    /// A capture that stops in the middle of a profile is read up to the last profile that is whole.
    /// A capture that an earlier version of this crate wrote is read too.
    pub fn read_from(mut input: impl BufRead, capacity: usize) -> io::Result<Self> {
        let form = match read_line(&mut input)?.as_str() {
            CAPTURE => Form::Current,
            FIRST_CAPTURE => Form::First,
            _ => return Err(not_a_capture("it does not start as one")),
        };
        let mut history = Self::new(capacity);
        loop {
            let at = match read_line(&mut input) {
                Ok(line) => line,
                // This is the end, or the start of a line that the writer never finished.
                Err(error) if error.kind() == io::ErrorKind::UnexpectedEof => break,
                Err(error) => return Err(error),
            };
            let seconds: f64 = at
                .strip_prefix("at ")
                .and_then(|seconds| seconds.parse().ok())
                .filter(|seconds: &f64| seconds.is_finite())
                .ok_or_else(|| not_a_capture("a profile with no time it came at"))?;
            match decode(form, || read_line(&mut input)) {
                Ok(profile) => history.push(seconds, profile),
                // The capture was cut short, so what came before is the capture.
                Err(error) if error.kind() == io::ErrorKind::UnexpectedEof => break,
                Err(error) => return Err(error),
            }
        }
        Ok(history)
    }
}

fn not_a_capture(what: &str) -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        format!("not a capture of profiles: {what}"),
    )
}

/// Writes profiles to a capture as they come, and writes each profile whole before the next profile.
/// If the recorder is stopped at any moment, what the recorder has written is a capture.
pub struct ProfileRecorder<W: Write> {
    out: W,
}

impl<W: Write> ProfileRecorder<W> {
    /// Starts a capture in `out`.
    pub fn new(mut out: W) -> io::Result<Self> {
        writeln!(out, "{CAPTURE}")?;
        out.flush()?;
        Ok(Self { out })
    }

    /// Adds a profile that came at `seconds`.
    /// The caller chooses the moment from which `seconds` is counted.
    /// Returns an error if `seconds` is not a finite number, or if the profile cannot be written.
    pub fn record(&mut self, seconds: f64, profile: &Profile) -> io::Result<()> {
        if !seconds.is_finite() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a time that is not a finite number",
            ));
        }
        // Write the entry in one piece, so that a capture that is cut short is cut between two entries.
        let entry = format!("at {seconds}\n{}", encode(profile));
        self.out.write_all(entry.as_bytes())?;
        self.out.flush()
    }
}

/// The lowest value, the highest value and the mean value of something over a history.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Spread {
    pub least: f32,
    pub mean: f32,
    pub most: f32,
}

/// A [`Spread`] that is being built.
#[derive(Debug, Clone, Copy)]
struct Tally {
    least: f32,
    most: f32,
    sum: f64,
    count: u32,
}

impl Tally {
    fn new() -> Self {
        Self {
            least: f32::INFINITY,
            most: f32::NEG_INFINITY,
            sum: 0.0,
            count: 0,
        }
    }

    /// Adds `value` to the count.
    /// A value that is not a number is not counted.
    fn add(&mut self, value: f32) {
        if value.is_nan() {
            return;
        }
        self.least = self.least.min(value);
        self.most = self.most.max(value);
        self.sum += value as f64;
        self.count += 1;
    }

    /// The result of the count.
    /// If nothing was counted, the result is nothing.
    fn spread(&self) -> Spread {
        if self.count == 0 {
            return Spread {
                least: 0.0,
                mean: 0.0,
                most: 0.0,
            };
        }
        Spread {
            least: self.least,
            mean: (self.sum / self.count as f64) as f32,
            most: self.most,
        }
    }
}

/// The summary of the profiles of a [`ProfileHistory`].
/// Over the time that the profiles cover, the summary says how much time mixing took, and how much at worst.
/// The summary also says how many voices there were, how loud each bus got, what each effect cost, how many instances each event had, and where the value of each parameter went.
///
/// A summary prints as a table, like a [`Profile`].
#[derive(Debug, Clone, PartialEq)]
pub struct ProfileSummary {
    /// The number of profiles that the summary covers.
    pub profiles: usize,
    /// The time that these profiles cover, in seconds.
    pub seconds: f64,
    /// The part of real time that mixing took, as each profile gave it (see [`Profile::load`]).
    pub load: Spread,
    /// The part of real time that mixing took for the one buffer that took the longest of all (see [`Profile::peak_load`]).
    pub worst_load: f32,
    /// How many voices there were, and how many of them were heard.
    pub voices: Spread,
    pub heard: Spread,
    /// The highest number of voices that were streams at the same time.
    pub streams: usize,
    /// The highest number of commands that the audio thread still had to take.
    pub pending_commands: usize,
    /// Every bus that existed at some time, in the order in which the buses first appeared.
    pub buses: Vec<BusSummary>,
    /// Every event that had instances playing at some time.
    pub events: Vec<EventSummary>,
    /// Every parameter that existed at some time.
    pub parameters: Vec<ParameterSummary>,
}

/// One bus in a [`ProfileSummary`].
#[derive(Debug, Clone, PartialEq)]
pub struct BusSummary {
    pub id: BusId,
    /// The name of the bus and the bus that it played into, as they were last seen.
    pub name: Option<String>,
    pub output: Option<BusId>,
    /// The highest number of voices that played straight into the bus at the same time, and the highest number of them that were heard.
    pub voices: usize,
    pub heard: usize,
    /// The loudest level that came out of the bus, for the left side and for the right side.
    pub peak: (f32, f32),
    /// Every effect that the bus had at some time, in the order in which the effects first appeared.
    pub effects: Vec<EffectSummary>,
}

/// One effect of a bus in a [`ProfileSummary`].
#[derive(Debug, Clone, PartialEq)]
pub struct EffectSummary {
    pub id: EffectId,
    pub kind: EffectKind,
    /// The part of real time that the effect took (see [`EffectProfile::load`](crate::EffectProfile::load)).
    pub load: Spread,
}

/// One event in a [`ProfileSummary`].
#[derive(Debug, Clone, PartialEq)]
pub struct EventSummary {
    pub id: EventId,
    pub name: Option<String>,
    /// The highest number of instances of the event that played at the same time.
    pub instances: usize,
}

/// One parameter in a [`ProfileSummary`].
#[derive(Debug, Clone, PartialEq)]
pub struct ParameterSummary {
    pub id: ParameterId,
    pub name: Option<String>,
    /// Where the value of the parameter went.
    pub value: Spread,
}

/// A [`ProfileSummary`] that is being built.
struct Summing {
    load: Tally,
    worst_load: f32,
    voices: Tally,
    heard: Tally,
    streams: usize,
    pending_commands: usize,
    buses: Vec<(BusSummary, Vec<Tally>)>,
    events: Vec<EventSummary>,
    parameters: Vec<(ParameterSummary, Tally)>,
}

impl Default for Summing {
    fn default() -> Self {
        Self {
            load: Tally::new(),
            worst_load: 0.0,
            voices: Tally::new(),
            heard: Tally::new(),
            streams: 0,
            pending_commands: 0,
            buses: Vec::new(),
            events: Vec::new(),
            parameters: Vec::new(),
        }
    }
}

/// Returns `most`, or returns `value` if `value` is greater than `most` and is a number.
fn most(most: f32, value: f32) -> f32 {
    if value > most { value } else { most }
}

impl Summing {
    fn add(&mut self, profile: &Profile) {
        self.load.add(profile.load);
        self.worst_load = most(self.worst_load, profile.peak_load);
        self.voices.add(profile.voices as f32);
        self.heard.add(profile.heard as f32);
        self.streams = self.streams.max(profile.streams);
        self.pending_commands = self.pending_commands.max(profile.pending_commands);

        for bus in &profile.buses {
            let known = self.buses.iter().position(|(seen, _)| seen.id == bus.id);
            let place = known.unwrap_or_else(|| {
                let new = BusSummary {
                    id: bus.id,
                    name: None,
                    output: None,
                    voices: 0,
                    heard: 0,
                    peak: (0.0, 0.0),
                    effects: Vec::new(),
                };
                self.buses.push((new, Vec::new()));
                self.buses.len() - 1
            });
            let (seen, loads) = &mut self.buses[place];
            seen.name.clone_from(&bus.name);
            seen.output = bus.output;
            seen.voices = seen.voices.max(bus.voices);
            seen.heard = seen.heard.max(bus.heard);
            seen.peak = (most(seen.peak.0, bus.peak.0), most(seen.peak.1, bus.peak.1));
            for effect in &bus.effects {
                let known = seen.effects.iter().position(|had| had.id == effect.id);
                let place = known.unwrap_or_else(|| {
                    seen.effects.push(EffectSummary {
                        id: effect.id,
                        kind: effect.kind,
                        load: Tally::new().spread(),
                    });
                    loads.push(Tally::new());
                    loads.len() - 1
                });
                loads[place].add(effect.load);
            }
        }
        for event in &profile.events {
            match self.events.iter_mut().find(|seen| seen.id == event.id) {
                Some(seen) => {
                    seen.name.clone_from(&event.name);
                    seen.instances = seen.instances.max(event.instances);
                }
                None => self.events.push(EventSummary {
                    id: event.id,
                    name: event.name.clone(),
                    instances: event.instances,
                }),
            }
        }
        for parameter in &profile.parameters {
            let known = self
                .parameters
                .iter()
                .position(|(seen, _)| seen.id == parameter.id);
            let place = known.unwrap_or_else(|| {
                let new = ParameterSummary {
                    id: parameter.id,
                    name: None,
                    value: Tally::new().spread(),
                };
                self.parameters.push((new, Tally::new()));
                self.parameters.len() - 1
            });
            let (seen, values) = &mut self.parameters[place];
            seen.name.clone_from(&parameter.name);
            values.add(parameter.value);
        }
    }

    fn done(self, profiles: usize, seconds: f64) -> ProfileSummary {
        ProfileSummary {
            profiles,
            seconds,
            load: self.load.spread(),
            worst_load: self.worst_load,
            voices: self.voices.spread(),
            heard: self.heard.spread(),
            streams: self.streams,
            pending_commands: self.pending_commands,
            buses: self
                .buses
                .into_iter()
                .map(|(mut bus, loads)| {
                    for (effect, load) in bus.effects.iter_mut().zip(&loads) {
                        effect.load = load.spread();
                    }
                    bus
                })
                .collect(),
            events: self.events,
            parameters: self
                .parameters
                .into_iter()
                .map(|(mut parameter, values)| {
                    parameter.value = values.spread();
                    parameter
                })
                .collect(),
        }
    }
}

impl fmt::Display for ProfileSummary {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.profiles == 0 {
            return writeln!(f, "no profile");
        }
        writeln!(
            f,
            "{} profiles over {:.1} s; mixing takes {:.1} % of the time on average, \
             {:.1} % at worst",
            self.profiles,
            self.seconds,
            self.load.mean * 100.0,
            self.worst_load * 100.0
        )?;
        writeln!(
            f,
            "{:.0} to {:.0} voices, {:.0} heard at most, {} streamed at most; \
             commands waiting: {} at most",
            self.voices.least,
            self.voices.most,
            self.heard.most,
            self.streams,
            self.pending_commands
        )?;
        writeln!(
            f,
            "{:<24}{:>8}{:>7}{:>11}{:>11}",
            "bus", "voices", "heard", "left", "right"
        )?;
        let tree = tree_of(&self.buses, |bus| bus.id, |bus| bus.output);
        for (depth, bus) in tree {
            let label = format!("{}{}", "  ".repeat(depth), bus_label(bus.id, &bus.name));
            writeln!(
                f,
                "{label:<24}{:>8}{:>7}{:>11}{:>11}",
                bus.voices,
                bus.heard,
                decibels(bus.peak.0),
                decibels(bus.peak.1)
            )?;
            for effect in &bus.effects {
                let label = format!("{}- {}", "  ".repeat(depth + 1), effect.kind);
                let cost = format!(
                    "{:.2} %, {:.2} % at most",
                    effect.load.mean * 100.0,
                    effect.load.most * 100.0
                );
                writeln!(f, "{label:<24}{cost:>37}")?;
            }
        }
        if !self.events.is_empty() {
            writeln!(f, "{:<24}{:>8}", "event", "playing")?;
        }
        for event in &self.events {
            let label = match &event.name {
                Some(name) => name.clone(),
                None => format!("{:?}", event.id),
            };
            writeln!(f, "{label:<24}{:>8}", event.instances)?;
        }
        if !self.parameters.is_empty() {
            writeln!(f, "{:<24}{:>12}{:>12}", "parameter", "from", "to")?;
        }
        for parameter in &self.parameters {
            let label = match &parameter.name {
                Some(name) => name.clone(),
                None => format!("{:?}", parameter.id),
            };
            writeln!(
                f,
                "{label:<24}{:>12.3}{:>12.3}",
                parameter.value.least, parameter.value.most
            )?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::profile::{BusProfile, EffectProfile, EventProfile, ParameterProfile};

    fn profile(load: f32, worst: f32, voices: usize, heard: usize) -> Profile {
        Profile {
            profiling: true,
            sample_rate: Some(48_000),
            buffer_frames: 512,
            buffers: 100,
            load,
            peak_load: worst,
            voices,
            heard,
            streams: 0,
            pending_commands: 0,
            buses: Vec::new(),
            events: Vec::new(),
            parameters: Vec::new(),
        }
    }

    fn bus(slot: u16, name: Option<&str>, counts: (usize, usize), peak: (f32, f32)) -> BusProfile {
        BusProfile {
            id: BusId::from_parts(slot, 0),
            name: name.map(str::to_owned),
            output: (slot != 0).then_some(BusId::MASTER),
            gain: 1.0,
            effects: Vec::new(),
            voices: counts.0,
            heard: counts.1,
            peak,
            paused: slot == 1,
            waits: slot == 1,
        }
    }

    fn effect(id: u64, kind: EffectKind, load: f32) -> EffectProfile {
        EffectProfile {
            id: EffectId::from_raw(id),
            kind,
            enabled: true,
            load,
        }
    }

    fn event(id: u64, name: Option<&str>, instances: usize) -> EventProfile {
        EventProfile {
            id: EventId::from_raw(id),
            name: name.map(str::to_owned),
            instances,
        }
    }

    fn parameter(id: u64, name: Option<&str>, value: f32) -> ParameterProfile {
        ParameterProfile {
            id: ParameterId::from_raw(id),
            name: name.map(str::to_owned),
            value,
        }
    }

    /// Three profiles, a quarter of a second apart.
    /// Things appear and disappear over these three profiles.
    fn history() -> ProfileHistory {
        let mut first = profile(0.02, 0.03, 10, 4);
        first.streams = 2;
        let mut master = bus(0, None, (1, 1), (0.5, 0.25));
        master.effects = vec![effect(1, EffectKind::Limiter, 0.001)];
        let mut world = bus(1, Some("world"), (9, 3), (0.1, 0.2));
        world.effects = vec![
            effect(2, EffectKind::Filter, 0.000_2),
            effect(3, EffectKind::Reverb, 0.003),
        ];
        first.buses = vec![master, world];
        first.events = vec![event(5, Some("footstep"), 3)];
        first.parameters = vec![parameter(7, Some("depth"), 0.0)];

        let mut second = profile(0.04, 0.09, 20, 8);
        second.pending_commands = 2;
        let mut master = bus(0, None, (3, 2), (0.25, 1.5));
        master.effects = vec![effect(1, EffectKind::Limiter, 0.003)];
        // The filter is gone, and there is one more bus.
        let mut world = bus(1, Some("world"), (19, 7), (0.3, 0.1));
        world.effects = vec![effect(3, EffectKind::Reverb, 0.005)];
        second.buses = vec![master, world, bus(2, None, (0, 0), (0.0, 0.0))];
        second.events = vec![event(5, Some("footstep"), 1), event(6, None, 2)];
        second.parameters = vec![
            parameter(7, Some("depth"), 0.5),
            parameter(8, Some("speed"), -2.0),
        ];

        let mut third = profile(0.03, 0.05, 15, 6);
        third.streams = 1;
        third.pending_commands = 1;
        let mut master = bus(0, None, (1, 1), (0.1, 0.1));
        master.effects = vec![effect(1, EffectKind::Limiter, 0.002)];
        third.buses = vec![master];
        third.parameters = vec![parameter(7, Some("depth"), 0.25)];

        let mut history = ProfileHistory::new(10);
        history.push(10.0, first);
        history.push(10.25, second);
        history.push(10.5, third);
        history
    }

    #[test]
    fn a_history_keeps_the_last_profiles_it_was_given() {
        let mut history = ProfileHistory::new(3);
        assert!(history.is_empty());
        assert_eq!((history.len(), history.seconds()), (0, 0.0));
        assert_eq!(history.latest(), None);
        assert_eq!(history.summary().profiles, 0);
        for n in 0..5 {
            history.push(1.0 + 0.25 * n as f64, profile(0.01 * n as f32, 0.0, n, 0));
        }
        // The history keeps the last three profiles, and the oldest profile left to make room.
        assert_eq!(history.len(), 3);
        assert!(!history.is_empty());
        let kept: Vec<(f64, usize)> = history.entries().map(|(at, p)| (at, p.voices)).collect();
        assert_eq!(kept, [(1.5, 2), (1.75, 3), (2.0, 4)]);
        assert_eq!(history.latest().map(|profile| profile.voices), Some(4));
        assert_eq!(history.seconds(), 0.5);
        assert_eq!(history.summary().profiles, 3);

        // One profile covers no time.
        // A history always holds one profile at least.
        let mut one = ProfileHistory::new(0);
        one.push(7.0, profile(0.5, 0.5, 1, 1));
        one.push(9.0, profile(0.25, 0.25, 2, 1));
        assert_eq!((one.len(), one.seconds()), (1, 0.0));
        assert_eq!(one.latest().map(|profile| profile.voices), Some(2));
        // Times that go backwards also cover no time.
        let mut backwards = ProfileHistory::new(2);
        backwards.push(5.0, profile(0.0, 0.0, 0, 0));
        backwards.push(3.0, profile(0.0, 0.0, 0, 0));
        assert_eq!(backwards.seconds(), 0.0);
    }

    #[test]
    fn a_summary_is_what_the_profiles_come_to() {
        let summary = history().summary();
        let near = |spread: Spread, (least, mean, most): (f32, f32, f32)| {
            for (heard, expected) in [
                (spread.least, least),
                (spread.mean, mean),
                (spread.most, most),
            ] {
                assert!((heard - expected).abs() < 1e-6, "{spread:?}");
            }
        };
        assert_eq!((summary.profiles, summary.seconds), (3, 0.5));
        near(summary.load, (0.02, 0.03, 0.04));
        assert_eq!(summary.worst_load, 0.09);
        near(summary.voices, (10.0, 15.0, 20.0));
        near(summary.heard, (4.0, 6.0, 8.0));
        assert_eq!((summary.streams, summary.pending_commands), (2, 2));

        // Every bus that existed, in the order in which the buses came.
        // For each bus, the summary gives the highest counts, and the loudest level that each side reached.
        let ids: Vec<BusId> = summary.buses.iter().map(|bus| bus.id).collect();
        let slot = |slot| BusId::from_parts(slot, 0);
        assert_eq!(ids, [slot(0), slot(1), slot(2)]);
        let master = &summary.buses[0];
        assert_eq!(
            (master.voices, master.heard, master.peak),
            (3, 2, (0.5, 1.5))
        );
        assert_eq!((&master.name, master.output), (&None, None));
        let world = &summary.buses[1];
        assert_eq!((world.voices, world.heard, world.peak), (19, 7, (0.3, 0.2)));
        assert_eq!(world.name.as_deref(), Some("world"));
        assert_eq!(world.output, Some(BusId::MASTER));
        let room = &summary.buses[2];
        assert_eq!((room.voices, room.heard, room.peak), (0, 0, (0.0, 0.0)));
        assert!(room.effects.is_empty());
        // Every effect that a bus had, for as long as the bus had the effect.
        assert_eq!(master.effects.len(), 1);
        assert_eq!(master.effects[0].kind, EffectKind::Limiter);
        near(master.effects[0].load, (0.001, 0.002, 0.003));
        let kinds: Vec<EffectKind> = world.effects.iter().map(|effect| effect.kind).collect();
        assert_eq!(kinds, [EffectKind::Filter, EffectKind::Reverb]);
        near(world.effects[0].load, (0.000_2, 0.000_2, 0.000_2));
        near(world.effects[1].load, (0.003, 0.004, 0.005));
        assert_eq!(world.effects[1].id, EffectId::from_raw(3));

        // The events with their highest counts, and the parameters with where their values went.
        let events: Vec<(Option<&str>, usize)> = summary
            .events
            .iter()
            .map(|event| (event.name.as_deref(), event.instances))
            .collect();
        assert_eq!(events, [(Some("footstep"), 3), (None, 2)]);
        assert_eq!(summary.parameters.len(), 2);
        assert_eq!(summary.parameters[0].name.as_deref(), Some("depth"));
        near(summary.parameters[0].value, (0.0, 0.25, 0.5));
        assert_eq!(summary.parameters[1].id, ParameterId::from_raw(8));
        near(summary.parameters[1].value, (-2.0, -2.0, -2.0));
    }

    #[test]
    fn what_is_not_a_number_is_left_out_of_a_summary() {
        let mut history = ProfileHistory::new(4);
        history.push(0.0, profile(f32::NAN, f32::NAN, 5, 2));
        let mut odd = profile(0.25, 0.5, 7, 3);
        let mut master = bus(0, None, (1, 1), (f32::NAN, 0.25));
        master.effects = vec![effect(1, EffectKind::Custom, f32::NAN)];
        odd.buses = vec![master];
        odd.parameters = vec![parameter(1, None, f32::NAN)];
        history.push(1.0, odd);
        let summary = history.summary();
        assert_eq!(
            (summary.load.least, summary.load.mean, summary.load.most),
            (0.25, 0.25, 0.25)
        );
        assert_eq!(summary.worst_load, 0.5);
        assert_eq!(summary.buses[0].peak, (0.0, 0.25));
        // When nothing is counted, the result is nothing.
        let nothing = Spread {
            least: 0.0,
            mean: 0.0,
            most: 0.0,
        };
        assert_eq!(summary.buses[0].effects[0].load, nothing);
        assert_eq!(summary.parameters[0].value, nothing);
    }

    #[test]
    fn a_summary_prints_as_a_table() {
        let printed = history().summary().to_string();
        let lines: Vec<&str> = printed.lines().collect();
        let effect = |label: &str, cost: &str| format!("{label:<24}{cost:>37}");
        assert_eq!(effect("", "").len(), lines[2].len(), "as wide as the table");
        let expected = [
            "3 profiles over 0.5 s; mixing takes 3.0 % of the time on average, 9.0 % at worst"
                .to_owned(),
            "10 to 20 voices, 8 heard at most, 2 streamed at most; commands waiting: 2 at most"
                .to_owned(),
            "bus                       voices  heard       left      right".to_owned(),
            "master                         3      2    -6.0 dB     3.5 dB".to_owned(),
            effect("  - limiter", "0.20 %, 0.30 % at most"),
            "  world                       19      7   -10.5 dB   -14.0 dB".to_owned(),
            effect("    - filter", "0.02 %, 0.02 % at most"),
            effect("    - reverb", "0.40 %, 0.50 % at most"),
            "  bus 2                        0      0          -          -".to_owned(),
            "event                    playing".to_owned(),
            "footstep                       3".to_owned(),
            format!("{:<24}{:>8}", format!("{:?}", EventId::from_raw(6)), 2),
            "parameter                       from          to".to_owned(),
            "depth                          0.000       0.500".to_owned(),
            "speed                         -2.000      -2.000".to_owned(),
        ];
        assert_eq!(lines, expected);
        assert!(printed.ends_with('\n'));

        // For a history that holds nothing, there is nothing to say.
        // For one profile with no event and no parameter, the summary says less.
        assert_eq!(ProfileHistory::new(4).summary().to_string(), "no profile\n");
        let mut bare = ProfileHistory::new(4);
        let mut only = profile(0.5, 0.75, 1, 1);
        only.buses = vec![bus(0, None, (1, 1), (1.0, 1.0))];
        only.parameters = vec![parameter(9, None, 1.5)];
        bare.push(3.0, only);
        let printed = bare.summary().to_string();
        let lines: Vec<&str> = printed.lines().collect();
        assert_eq!(lines.len(), 6, "{printed}");
        assert!(lines[0].starts_with("1 profiles over 0.0 s; mixing takes 50.0 %"));
        assert_eq!(
            lines[3],
            "master                         1      1     0.0 dB     0.0 dB"
        );
        let unnamed = format!(
            "{:<24}{:>12}{:>12}",
            format!("{:?}", ParameterId::from_raw(9)),
            "1.500",
            "1.500"
        );
        assert_eq!(lines[5], unnamed);
    }

    /// Returns what `file` is read as, and keeps the last `capacity` profiles.
    fn read(file: &[u8], capacity: usize) -> io::Result<ProfileHistory> {
        ProfileHistory::read_from(file, capacity)
    }

    #[test]
    fn a_history_comes_back_from_a_capture_as_it_was() {
        let kept = history();
        let mut file = Vec::new();
        kept.write_to(&mut file).unwrap();
        assert!(file.starts_with(b"arioso-profile-capture 2\nat 10\nprofile 1 48000 "));
        assert_eq!(read(&file, 10).unwrap(), kept);
        // When the capture is read into a shorter history, the history holds the last part of the capture.
        let last = read(&file, 2).unwrap();
        assert_eq!(last.len(), 2);
        let times: Vec<f64> = last.entries().map(|(at, _)| at).collect();
        assert_eq!(times, [10.25, 10.5]);
        assert_eq!(last.latest(), kept.latest());

        // The profiles are written as they come, one at a time.
        // The result is the same file, and the file is a capture after each profile.
        let mut growing = Vec::new();
        let mut recorder = ProfileRecorder::new(&mut growing).unwrap();
        for (at, profile) in kept.entries() {
            recorder.record(at, profile).unwrap();
        }
        assert_eq!(growing, file);
        // Times of any kind, if they are real times, come back exactly as they were, to the last bit.
        let mut odd = ProfileHistory::new(4);
        for at in [0.1 + 0.2, -3.5e-9, 1e300, 0.0] {
            odd.push(at, profile(0.5, 0.5, 1, 1));
        }
        let mut file = Vec::new();
        odd.write_to(&mut file).unwrap();
        assert_eq!(read(&file, 4).unwrap(), odd);
        // A time that is not a real time is not written at all.
        for never in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut file = Vec::new();
            let mut recorder = ProfileRecorder::new(&mut file).unwrap();
            let refused = recorder
                .record(never, &profile(0.5, 0.5, 1, 1))
                .unwrap_err();
            assert_eq!(refused.kind(), io::ErrorKind::InvalidInput);
            assert_eq!(file, b"arioso-profile-capture 2\n");
        }

        // A history that holds nothing gives a capture that holds nothing.
        let mut file = Vec::new();
        ProfileHistory::new(4).write_to(&mut file).unwrap();
        assert_eq!(file, b"arioso-profile-capture 2\n");
        assert!(read(&file, 4).unwrap().is_empty());
    }

    #[test]
    fn a_capture_cut_short_is_read_for_the_profiles_that_are_whole() {
        let kept = history();
        let mut file = Vec::new();
        kept.write_to(&mut file).unwrap();
        // The position in the file where each profile ends.
        let all: Vec<(f64, Profile)> = kept.entries().map(|(at, p)| (at, p.clone())).collect();
        let mut ends = Vec::new();
        let mut so_far = Vec::new();
        let mut recorder = ProfileRecorder::new(&mut so_far).unwrap();
        for (at, profile) in &all {
            recorder.record(*at, profile).unwrap();
            ends.push(recorder.out.len());
        }
        assert_eq!(*ends.last().unwrap(), file.len());

        let header = b"arioso-profile-capture 2\n".len();
        for length in 0..=file.len() {
            let cut = read(&file[..length], 10);
            if length < header {
                // The file does not even hold the line that says that it is a capture.
                assert_eq!(
                    cut.unwrap_err().kind(),
                    io::ErrorKind::UnexpectedEof,
                    "{length}"
                );
                continue;
            }
            // The history holds as many profiles as end at or before this position, and these profiles are the profiles that were written.
            let whole = ends.iter().filter(|&&end| end <= length).count();
            let cut = cut.unwrap_or_else(|error| panic!("cut at {length}: {error}"));
            assert_eq!(cut.len(), whole, "cut at {length}");
            for ((at, profile), (kept_at, kept)) in cut.entries().zip(&all) {
                assert_eq!((at, profile), (*kept_at, kept), "cut at {length}");
            }
        }
    }

    #[test]
    fn a_capture_of_an_earlier_version_is_still_read() {
        let body = "at 1.5\nprofile 1 48000 512 9 0.5 0.75 3 2 1 0 1 0 0\nbus 0 0 - - 1 0 3 2 0.5 0.25 1 world\n";
        let old = read(format!("{FIRST_CAPTURE}\n{body}").as_bytes(), 10).unwrap();
        let bus = &old.latest().unwrap().buses[0];
        assert_eq!(bus.name.as_deref(), Some("world"));
        assert_eq!((bus.paused, bus.waits), (false, false));
        // When this history is written again, it is written as captures are written now, and it holds the same things.
        let mut again = Vec::new();
        old.write_to(&mut again).unwrap();
        assert!(again.starts_with(CAPTURE.as_bytes()));
        assert_eq!(read(&again, 10).unwrap(), old);
        // The same lines are not a capture of the version of now.
        assert!(read(format!("{CAPTURE}\n{body}").as_bytes(), 10).is_err());
    }

    #[test]
    fn what_is_not_a_capture_is_an_error() {
        let invalid = |file: &[u8]| {
            let error = read(file, 10).expect_err("not a capture");
            assert_eq!(
                error.kind(),
                io::ErrorKind::InvalidData,
                "{:?}",
                String::from_utf8_lossy(file)
            );
        };
        let line = "profile 1 48000 512 9 0.5 0.75 3 2 1 0 0 0 0\n";
        let capture = |body: &str| format!("arioso-profile-capture 1\n{body}").into_bytes();
        assert_eq!(
            read(&capture(&format!("at 1.5\n{line}")), 10)
                .unwrap()
                .len(),
            1
        );
        // The file is something else, or another version of a capture.
        invalid(b"profile 1 48000 512 9 0.5 0.75 3 2 1 0 0 0 0\n");
        invalid(b"arioso-profile-capture 3\nat 1.5\n");
        invalid(b"arioso-profile 1\n");
        invalid(b"\n");
        // A profile with no time, or with a time that is not a real time.
        invalid(&capture(line));
        for time in [
            "at\n",
            "at \n",
            "at soon\n",
            "at NaN\n",
            "at inf\n",
            "at -inf\n",
            "1.5\n",
            "At 1.5\n",
            "at 1.5 s\n",
        ] {
            invalid(&capture(&format!("{time}{line}")));
        }
        // A time followed by something that is not a profile.
        invalid(&capture("at 1.5\nat 1.75\n"));
        invalid(&capture(
            "at 1.5\nprofile 1 48000 512 9 half 0.75 3 2 1 0 0 0 0\n",
        ));
        invalid(b"arioso-profile-capture 1\nat 1.5\nprofile \xff\xfe\n");
        // A line that never ends.
        let mut endless = capture("at 1.5\nprofile ");
        endless.extend(vec![b'1'; 1 << 20]);
        invalid(&endless);
        let mut endless = b"arioso-profile-capture 1 ".to_vec();
        endless.extend(vec![b'1'; 1 << 20]);
        invalid(&endless);
    }

    #[test]
    fn a_damaged_capture_is_an_error_or_a_history_never_a_panic() {
        let mut file = Vec::new();
        history().write_to(&mut file).unwrap();
        let text = String::from_utf8(file).unwrap();
        let places: Vec<(usize, char)> = text.char_indices().collect();
        let (mut histories, mut errors) = (0, 0);
        for (round, &(at, c)) in places.iter().enumerate() {
            let after = at + c.len_utf8();
            let replacement = [' ', '\n', '-', '0', '9', 'a', '.', 'e', 't', '1'][round % 10];
            for damaged in [
                format!("{}{}", &text[..at], &text[after..]),
                format!("{}{c}{}", &text[..after], &text[after..]),
                format!("{}{replacement}{}", &text[..at], &text[after..]),
            ] {
                match read(damaged.as_bytes(), 10) {
                    Ok(read) => {
                        assert!(read.len() <= 3);
                        // Whatever the history holds, a summary can be made of it.
                        let _ = read.summary().to_string();
                        histories += 1;
                    }
                    Err(_) => errors += 1,
                }
            }
        }
        assert!(
            histories > 100 && errors > 100,
            "{histories} histories, {errors} errors"
        );
    }
}
