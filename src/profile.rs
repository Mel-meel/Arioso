// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
// If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! What the engine is doing, as measured numbers.
//! The numbers are: how much of its time the audio thread spends on mixing, how many voices there are, how many of these voices are heard, and how loud each bus is (see [`AudioEngine::profile`](crate::AudioEngine::profile)).
//!
//! The audio thread measures and writes.
//! The code that asks for the numbers reads.
//! Between the two there are only numbers that one thread can write while another thread reads them ([`Meters`]).
//! So measuring takes no lock, and the audio thread never waits for a reader.
//! The engine measures nothing until a program asks for it.

use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

use crate::bus::{BusId, MAX_BUSES};
use crate::effect::{EffectCost, EffectId, EffectKind, MAX_BUS_EFFECTS};
use crate::event::EventId;
use crate::parameter::ParameterId;

/// The weight of each new buffer in the running mean of the time that mixing takes.
/// The weight is small, so that the value is steady when it is read.
const LOAD_WEIGHT: f32 = 1.0 / 16.0;

/// The numbers that the audio thread keeps up to date while profiling is on.
/// The control reads these numbers.
pub(crate) struct Meters {
    /// The program itself asked for profiling...
    on: AtomicBool,
    /// ...or someone who looks in from outside the program asked for profiling (see `crate::remote`).
    /// Each of the two is enough reason to measure.
    watched: AtomicBool,
    /// The number of buffers that were filled since profiling was turned on.
    buffers: AtomicU64,
    /// The length of the last buffer, in frames, and the rate at which the buffer was filled.
    frames: AtomicU32,
    rate: AtomicU32,
    /// The part of real time that mixing takes, stored as the bits of an `f32`.
    /// There is one value for mixing in general, and one value for the worst buffer since the value was last read.
    load: AtomicU32,
    worst: AtomicU32,
    voices: AtomicU32,
    heard: AtomicU32,
    streams: AtomicU32,
    buses: [BusMeters; MAX_BUSES],
}

/// The numbers of one bus.
/// They are: the voices that play into the bus, how many of these voices are heard, and the loudest level of the bus on each side since the last read.
struct BusMeters {
    voices: AtomicU32,
    heard: AtomicU32,
    peak: [AtomicU32; 2],
    effects: [EffectMeters; MAX_BUS_EFFECTS],
}

/// The numbers of one effect, stored by the place of the effect among the effects of its bus.
/// The first number says which effect it is: it is the number of the id of the effect, or 0 when there is no effect at this place.
/// The second number is the part of real time that the effect takes, stored as the bits of an `f32`.
struct EffectMeters {
    id: AtomicU64,
    load: AtomicU32,
}

/// Returns a level as bits.
/// A higher level gives larger bits, whatever the sign of the level is.
/// A level that is not a number gives zero.
fn level_bits(level: f32) -> u32 {
    if level.is_nan() {
        0
    } else {
        level.abs().to_bits()
    }
}

/// Returns the part of real time that `nanos` nanoseconds are, compared with the duration of `frames` frames at `rate` frames per second.
fn load_of(nanos: u64, frames: usize, rate: u32) -> f32 {
    if frames == 0 || rate == 0 {
        return 0.0;
    }
    let lasts = frames as f64 / rate as f64;
    (nanos as f64 * 1e-9 / lasts) as f32
}

impl Meters {
    pub fn new() -> Self {
        Self {
            on: AtomicBool::new(false),
            watched: AtomicBool::new(false),
            buffers: AtomicU64::new(0),
            frames: AtomicU32::new(0),
            rate: AtomicU32::new(0),
            load: AtomicU32::new(0),
            worst: AtomicU32::new(0),
            voices: AtomicU32::new(0),
            heard: AtomicU32::new(0),
            streams: AtomicU32::new(0),
            buses: std::array::from_fn(|_| BusMeters {
                voices: AtomicU32::new(0),
                heard: AtomicU32::new(0),
                peak: [AtomicU32::new(0), AtomicU32::new(0)],
                effects: std::array::from_fn(|_| EffectMeters {
                    id: AtomicU64::new(0),
                    load: AtomicU32::new(0),
                }),
            }),
        }
    }

    pub fn is_on(&self) -> bool {
        self.on.load(Ordering::Relaxed) || self.watched.load(Ordering::Relaxed)
    }

    /// Starts the measures from zero, if nothing was being measured.
    fn start(&self) {
        if !self.is_on() {
            self.buffers.store(0, Ordering::Relaxed);
            self.worst.store(0, Ordering::Relaxed);
        }
    }

    /// Turns measuring on or off, on the side of the program itself.
    /// When measuring is turned on, the measures start from zero.
    pub fn turn(&self, on: bool) {
        if on {
            self.start();
        }
        self.on.store(on, Ordering::Relaxed);
    }

    /// Says whether someone is looking in from outside the program.
    /// For as long as someone is looking in, the engine measures, whatever the program asked.
    pub fn watch(&self, watched: bool) {
        if watched {
            self.start();
        }
        self.watched.store(watched, Ordering::Relaxed);
    }

    /// The audio thread calls this function.
    /// It says that a buffer of `frames` frames at `rate` took `nanos` nanoseconds to fill.
    pub fn buffer(&self, nanos: u64, frames: usize, rate: u32) {
        let load = load_of(nanos, frames, rate);
        let mean = if self.buffers.fetch_add(1, Ordering::Relaxed) == 0 {
            load
        } else {
            let mean = f32::from_bits(self.load.load(Ordering::Relaxed));
            mean + (load - mean) * LOAD_WEIGHT
        };
        self.load.store(mean.to_bits(), Ordering::Relaxed);
        self.worst.fetch_max(level_bits(load), Ordering::Relaxed);
        self.frames.store(frames as u32, Ordering::Relaxed);
        self.rate.store(rate, Ordering::Relaxed);
    }

    /// The audio thread calls this function.
    /// It says how many voices there are, how many of these voices were mixed, and how many voices are streams.
    pub fn voices(&self, voices: u32, heard: u32, streams: u32) {
        self.voices.store(voices, Ordering::Relaxed);
        self.heard.store(heard, Ordering::Relaxed);
        self.streams.store(streams, Ordering::Relaxed);
    }

    /// The audio thread calls this function.
    /// It says what the bus in `slot` was in the last block: the voices that play into the bus, the voices among them that were mixed, and the loudest level that came out of the bus on each side.
    pub fn bus(&self, slot: usize, voices: u32, heard: u32, peak: (f32, f32)) {
        let Some(bus) = self.buses.get(slot) else {
            return;
        };
        bus.voices.store(voices, Ordering::Relaxed);
        bus.heard.store(heard, Ordering::Relaxed);
        bus.peak[0].fetch_max(level_bits(peak.0), Ordering::Relaxed);
        bus.peak[1].fetch_max(level_bits(peak.1), Ordering::Relaxed);
    }

    /// The audio thread calls this function.
    /// It says how long each effect of the bus in `slot` took for a buffer of `frames` frames at `rate`, in the order in which the effects run.
    /// Each stored value is the running mean of what the same effect took before, at the same place.
    /// An effect that is new at its place starts from what it took this one time.
    pub fn effects(
        &self,
        slot: usize,
        costs: &[EffectCost; MAX_BUS_EFFECTS],
        frames: usize,
        rate: u32,
    ) {
        let Some(bus) = self.buses.get(slot) else {
            return;
        };
        for (meter, cost) in bus.effects.iter().zip(costs) {
            let before = meter.id.swap(cost.id, Ordering::Relaxed);
            if cost.id == 0 {
                // There is no effect at this place, and no effect after it, so nothing more is read.
                break;
            }
            let load = load_of(cost.nanos, frames, rate);
            let mean = if before == cost.id {
                let mean = f32::from_bits(meter.load.load(Ordering::Relaxed));
                mean + (load - mean) * LOAD_WEIGHT
            } else {
                load
            };
            meter.load.store(mean.to_bits(), Ordering::Relaxed);
        }
    }

    /// Returns the part of real time that the effect `id` takes, if the effect `id` is the effect that was measured at the place `place` of the bus in `slot`.
    /// Returns zero if the effect was not measured there.
    fn effect_load(&self, slot: usize, place: usize, id: EffectId) -> f32 {
        let meter = self.buses.get(slot).and_then(|bus| bus.effects.get(place));
        match meter {
            Some(meter) if meter.id.load(Ordering::Relaxed) == id.raw() => {
                f32::from_bits(meter.load.load(Ordering::Relaxed))
            }
            _ => 0.0,
        }
    }

    /// Returns the numbers of the bus in `slot`, as they were last written.
    /// After this call, the loudest level of the bus is counted again from zero.
    fn take_bus(&self, slot: usize) -> (usize, usize, (f32, f32)) {
        let Some(bus) = self.buses.get(slot) else {
            return (0, 0, (0.0, 0.0));
        };
        let peak = |side: &AtomicU32| f32::from_bits(side.swap(0, Ordering::Relaxed));
        (
            bus.voices.load(Ordering::Relaxed) as usize,
            bus.heard.load(Ordering::Relaxed) as usize,
            (peak(&bus.peak[0]), peak(&bus.peak[1])),
        )
    }

    /// Starts a [`Profile`] with what the audio thread has measured.
    /// After this call, the worst buffer is counted again from zero.
    pub fn read(&self) -> Profile {
        let rate = self.rate.load(Ordering::Relaxed);
        Profile {
            profiling: self.is_on(),
            sample_rate: (rate != 0).then_some(rate),
            buffer_frames: self.frames.load(Ordering::Relaxed) as usize,
            buffers: self.buffers.load(Ordering::Relaxed),
            load: f32::from_bits(self.load.load(Ordering::Relaxed)),
            peak_load: f32::from_bits(self.worst.swap(0, Ordering::Relaxed)),
            voices: self.voices.load(Ordering::Relaxed) as usize,
            heard: self.heard.load(Ordering::Relaxed) as usize,
            streams: self.streams.load(Ordering::Relaxed) as usize,
            pending_commands: 0,
            buses: Vec::new(),
            events: Vec::new(),
            parameters: Vec::new(),
        }
    }

    /// Makes one bus of a [`Profile`], with what the audio thread has measured for the bus and for `effects`.
    /// `effects` are the effects on the bus, in the order in which they run.
    /// The last value says whether the bus was put on pause, and whether the bus waits.
    pub fn read_bus(
        &self,
        id: BusId,
        output: Option<BusId>,
        gain: f32,
        effects: Vec<(EffectId, EffectKind, bool)>,
        (paused, waits): (bool, bool),
    ) -> BusProfile {
        let slot = id.slot() as usize;
        let (voices, heard, peak) = self.take_bus(slot);
        let effects = effects
            .into_iter()
            .enumerate()
            .map(|(place, (id, kind, enabled))| EffectProfile {
                id,
                kind,
                enabled,
                load: self.effect_load(slot, place, id),
            })
            .collect();
        BusProfile {
            id,
            name: None,
            output,
            gain,
            effects,
            voices,
            heard,
            peak,
            paused,
            waits,
        }
    }
}

/// What the engine is doing, at the moment when the engine was asked (see [`AudioEngine::profile`](crate::AudioEngine::profile)).
///
/// A profile prints as a table.
/// The table shows the load, the voices, and each bus under the bus that it plays into.
///
/// ```no_run
/// # let engine = arioso::AudioEngine::new();
/// engine.set_profiling(true);
/// // Later, and then from time to time:
/// println!("{}", engine.profile());
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct Profile {
    /// Whether the engine is measuring at all (see [`AudioEngine::set_profiling`](crate::AudioEngine::set_profiling)).
    /// If the engine is not measuring, the fields that follow hold what the engine last measured, or nothing.
    pub profiling: bool,
    /// The rate at which buffers are filled.
    /// The value is `None` before the first buffer.
    pub sample_rate: Option<u32>,
    /// The length of the last buffer that was filled, in frames.
    pub buffer_frames: usize,
    /// The number of buffers that were filled since profiling was turned on.
    pub buffers: u64,
    /// The part of real time that the audio thread spends on mixing, as a running mean.
    /// The value starts from 0, and 0.02 is two per cent of one core.
    /// At 1, the audio thread can no longer keep up.
    /// Long before 1, a busy machine makes the audio thread late from time to time.
    pub load: f32,
    /// The same value for the one buffer that took the longest time since the engine was last asked.
    /// The listener hears the worst buffer as a glitch, not the mean.
    pub peak_load: f32,
    /// The number of voices that exist, heard or not heard...
    pub voices: usize,
    /// ...the number of these voices that are heard.
    /// The other voices wait for room under the limits (see [`AudioEngine::set_bus_voice_limit`](crate::AudioEngine::set_bus_voice_limit))...
    pub heard: usize,
    /// ...and the number of voices that are decoded while they play.
    pub streams: usize,
    /// The number of commands that the audio thread has not taken yet.
    /// If this number is more than a few for more than a moment, the audio thread has stopped taking commands.
    pub pending_commands: usize,
    /// Every bus, with the master first.
    pub buses: Vec<BusProfile>,
    /// The events that have instances that are playing.
    pub events: Vec<EventProfile>,
    /// The parameters of the game, in the order in which they were made.
    pub parameters: Vec<ParameterProfile>,
}

/// One bus in a [`Profile`].
#[derive(Debug, Clone, PartialEq)]
pub struct BusProfile {
    pub id: BusId,
    /// The name that a sound bank or the program gave to the bus, if one of them gave a name.
    pub name: Option<String>,
    /// The bus that this bus plays into.
    /// The value is `None` for the master.
    pub output: Option<BusId>,
    /// The gain of the bus.
    /// It is the gain that the bus was given, multiplied by the result of the parameters that drive the gain.
    pub gain: f32,
    /// The effects on the bus, in the order in which they run.
    pub effects: Vec<EffectProfile>,
    /// The number of voices that play directly into the bus, and the number of these voices that are heard.
    pub voices: usize,
    pub heard: usize,
    /// The loudest level that came out of the bus, left and right, since the engine was last asked.
    /// The level is measured after the effects and the gain of the bus, and 1 is full scale.
    /// On the master, a level of more than 1 is more than the device takes.
    pub peak: (f32, f32),
    /// Whether the bus itself was put on pause, and has not gone on since (see [`AudioEngine::set_bus_paused`](crate::AudioEngine::set_bus_paused)).
    pub paused: bool,
    /// Whether the bus waits.
    /// A bus waits when it was put on pause itself, and also when a bus that it plays through was put on pause.
    /// A bus that waits gives no sound, and its voices stay where they are.
    ///
    /// An engine of version 0.0.3 or earlier does not say these two things.
    /// In a profile that comes from such an engine, or from a capture that such an engine is in, both values are `false`.
    pub waits: bool,
}

/// One effect of a bus in a [`Profile`].
#[derive(Debug, Clone, PartialEq)]
pub struct EffectProfile {
    pub id: EffectId,
    /// The kind of the effect.
    pub kind: EffectKind,
    /// Whether the effect is switched on.
    pub enabled: bool,
    /// The part of real time that the effect takes, as a running mean.
    /// This is the share of the effect in [`Profile::load`], which is everything that the audio thread does.
    /// The value is almost zero for an effect that has nothing to work on, or that is switched off.
    pub load: f32,
}

/// One event in a [`Profile`].
#[derive(Debug, Clone, PartialEq)]
pub struct EventProfile {
    pub id: EventId,
    /// The name that a sound bank or the program gave to the event, if one of them gave a name.
    pub name: Option<String>,
    /// The number of instances of the event that are playing.
    pub instances: usize,
}

/// One game parameter in a [`Profile`].
#[derive(Debug, Clone, PartialEq)]
pub struct ParameterProfile {
    pub id: ParameterId,
    /// The name that a sound bank or the program gave to the parameter, if one of them gave a name.
    pub name: Option<String>,
    /// The value of the parameter.
    /// This is the value that everybody shares, not the value that an emitter can have of its own.
    pub value: f32,
}

/// The label of a bus.
/// The label is the name of the bus, or, if the bus has no name, the place where the bus is kept.
pub(crate) fn bus_label(id: BusId, name: &Option<String>) -> String {
    match name {
        Some(name) => name.clone(),
        None if id == BusId::MASTER => "master".to_owned(),
        None => format!("bus {}", id.slot()),
    }
}

/// A level in decibels, where full scale is 0.
/// Silence is shown as a dash.
pub(crate) fn decibels(level: f32) -> String {
    if level > 0.0 {
        format!("{:.1} dB", 20.0 * level.log10())
    } else {
        "-".to_owned()
    }
}

/// Returns `buses` in the order in which they are shown, each with its depth under the master.
/// Each bus comes after the bus that it plays into, and before the next bus that is at the same level as that bus.
/// `id` says which bus a bus is, and `output` says which bus it plays into.
pub(crate) fn tree_of<T>(
    buses: &[T],
    id: impl Fn(&T) -> BusId,
    output: impl Fn(&T) -> Option<BusId>,
) -> Vec<(usize, &T)> {
    let mut shown = Vec::with_capacity(buses.len());
    // The buses that are still to show, with the last one first.
    // No bus is shown twice, whatever the buses say about each other.
    let mut next: Vec<(usize, &T)> = buses
        .iter()
        .rev()
        .filter(|bus| output(bus).is_none())
        .map(|bus| (0, bus))
        .collect();
    while let Some((depth, bus)) = next.pop() {
        if shown.len() == buses.len() {
            break;
        }
        shown.push((depth, bus));
        let into_it = buses
            .iter()
            .rev()
            .filter(|other| output(other) == Some(id(bus)));
        next.extend(into_it.map(|other| (depth + 1, other)));
    }
    shown
}

impl fmt::Display for Profile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if !self.profiling {
            writeln!(f, "not profiling (see AudioEngine::set_profiling)")?;
        }
        match self.sample_rate {
            Some(rate) => writeln!(
                f,
                "{rate} Hz, buffers of {} frames, {} filled; mixing takes {:.1} % of the time, \
                 {:.1} % at worst",
                self.buffer_frames,
                self.buffers,
                self.load * 100.0,
                self.peak_load * 100.0
            )?,
            None => writeln!(f, "no buffer filled yet")?,
        }
        writeln!(
            f,
            "{} voices, {} heard, {} streamed; commands waiting: {}",
            self.voices, self.heard, self.streams, self.pending_commands
        )?;
        writeln!(
            f,
            "{:<24}{:>6}{:>8}{:>7}{:>11}{:>11}{:>9}",
            "bus", "gain", "voices", "heard", "left", "right", "effects"
        )?;
        for (depth, bus) in tree_of(&self.buses, |bus| bus.id, |bus| bus.output) {
            let label = format!("{}{}", "  ".repeat(depth), bus_label(bus.id, &bus.name));
            writeln!(
                f,
                "{label:<24}{:>6.2}{:>8}{:>7}{:>11}{:>11}{:>9}{}",
                bus.gain,
                bus.voices,
                bus.heard,
                decibels(bus.peak.0),
                decibels(bus.peak.1),
                bus.effects.len(),
                // A bus that waits is silent, so the line says why.
                match (bus.paused, bus.waits) {
                    (true, _) => "  on pause",
                    (false, true) => "  waits",
                    (false, false) => "",
                }
            )?;
            // The effects of the bus come under the bus, in the order in which they run, each with its cost.
            for effect in &bus.effects {
                let label = format!("{}- {}", "  ".repeat(depth + 1), effect.kind);
                let cost = if effect.enabled {
                    format!("{:.2} %", effect.load * 100.0)
                } else {
                    "off".to_owned()
                };
                writeln!(f, "{label:<24}{cost:>52}")?;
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
            writeln!(f, "{:<24}{:>8}", "parameter", "value")?;
        }
        for parameter in &self.parameters {
            let label = match &parameter.name {
                Some(name) => name.clone(),
                None => format!("{:?}", parameter.id),
            };
            writeln!(f, "{label:<24}{:>8.3}", parameter.value)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_load_is_the_part_of_real_time_a_buffer_took() {
        // One millisecond for 480 frames at 48 kHz, and these frames last ten milliseconds.
        assert!((load_of(1_000_000, 480, 48_000) - 0.1).abs() < 1e-7);
        assert!((load_of(1_000_000, 480, 96_000) - 0.2).abs() < 1e-7);
        assert!((load_of(20_000_000, 480, 48_000) - 2.0).abs() < 1e-6);
        assert_eq!(load_of(0, 480, 48_000), 0.0);
        // A buffer with no length, or with no rate, takes no part of real time.
        assert_eq!(load_of(1_000_000, 0, 48_000), 0.0);
        assert_eq!(load_of(1_000_000, 480, 0), 0.0);
    }

    #[test]
    fn levels_are_kept_as_bits_that_grow_with_them() {
        let levels = [0.0, 1e-30, 0.001, 0.5, 1.0, 1.5, 1e30, f32::INFINITY];
        for pair in levels.windows(2) {
            assert!(level_bits(pair[0]) < level_bits(pair[1]), "{pair:?}");
        }
        assert_eq!(level_bits(-0.5), level_bits(0.5));
        assert_eq!(level_bits(f32::NAN), 0);
    }

    #[test]
    fn the_meters_keep_the_mean_the_worst_and_the_last_of_what_they_are_told() {
        let meters = Meters::new();
        assert!(!meters.is_on());
        let nothing = meters.read();
        assert!(!nothing.profiling);
        assert_eq!((nothing.sample_rate, nothing.buffers), (None, 0));

        meters.turn(true);
        // The first buffer is the mean.
        // Each buffer after the first counts for one sixteenth.
        meters.buffer(1_000_000, 480, 48_000);
        meters.buffer(2_600_000, 480, 48_000);
        meters.voices(7, 4, 2);
        let read = meters.read();
        assert!(read.profiling);
        assert_eq!(read.sample_rate, Some(48_000));
        assert_eq!((read.buffer_frames, read.buffers), (480, 2));
        assert!((read.load - 0.11).abs() < 1e-6, "{}", read.load);
        assert!((read.peak_load - 0.26).abs() < 1e-6, "{}", read.peak_load);
        assert_eq!((read.voices, read.heard, read.streams), (7, 4, 2));
        // The worst buffer is the worst buffer since the last read, at whatever position it came among the buffers.
        meters.buffer(3_000_000, 480, 48_000);
        meters.buffer(400_000, 480, 48_000);
        assert!((meters.read().peak_load - 0.3).abs() < 1e-6);
        meters.buffer(500_000, 512, 44_100);
        let read = meters.read();
        assert!((read.peak_load - load_of(500_000, 512, 44_100)).abs() < 1e-7);
        assert!(read.load > read.peak_load);
        assert_eq!((read.sample_rate, read.buffer_frames), (Some(44_100), 512));
        assert_eq!(meters.read().peak_load, 0.0);

        // When measuring is turned on while it is already on, measuring continues.
        // When measuring is turned off and then on again, measuring starts from zero.
        meters.turn(true);
        assert_eq!(meters.read().buffers, 5);
        meters.turn(false);
        assert!(!meters.is_on() && !meters.read().profiling);
        meters.buffer(9_000_000, 480, 48_000);
        meters.turn(true);
        assert_eq!((meters.read().buffers, meters.read().peak_load), (0, 0.0));
        meters.buffer(1_000_000, 480, 48_000);
        assert!((meters.read().load - 0.1).abs() < 1e-6);
    }

    #[test]
    fn a_bus_is_as_loud_as_it_has_been_since_it_was_last_read() {
        let meters = Meters::new();
        let id = BusId::MASTER;
        meters.bus(0, 5, 3, (0.25, 0.5));
        meters.bus(0, 6, 2, (0.75, -0.125));
        meters.bus(0, 4, 1, (f32::NAN, 0.0));
        let bus = meters.read_bus(id, None, 0.5, Vec::new(), (false, false));
        // The counts are the last counts that were written.
        // The levels are the highest levels, on each side.
        assert_eq!((bus.voices, bus.heard), (4, 1));
        assert_eq!(bus.peak, (0.75, 0.5));
        assert_eq!((bus.id, bus.output, bus.gain), (id, None, 0.5));
        assert_eq!((bus.name, bus.effects.len()), (None, 0));
        // After a read, the levels start again.
        // The counts stay what they were.
        let again = meters.read_bus(id, None, 0.5, Vec::new(), (false, false));
        assert_eq!(again.peak, (0.0, 0.0));
        assert_eq!((again.voices, again.heard), (4, 1));
        // Each bus has its own numbers.
        meters.bus(MAX_BUSES - 1, 1, 1, (1.0, 1.0));
        assert_eq!(
            meters
                .read_bus(id, None, 1.0, Vec::new(), (false, false))
                .peak,
            (0.0, 0.0)
        );
        assert_eq!(meters.take_bus(MAX_BUSES - 1), (1, 1, (1.0, 1.0)));
        // And a slot that does not exist holds nothing.
        meters.bus(MAX_BUSES, 9, 9, (1.0, 1.0));
        assert_eq!(meters.take_bus(MAX_BUSES), (0, 0, (0.0, 0.0)));
    }

    #[test]
    fn each_effect_has_the_mean_of_what_it_took_in_its_place() {
        let meters = Meters::new();
        let bus = BusId::from_parts(3, 0);
        let (reverb, custom) = (EffectId::from_raw(7), EffectId::from_raw(9));
        let on_it = |effects: &[EffectId]| {
            let listed = effects
                .iter()
                .map(|&id| (id, EffectKind::Reverb, id == reverb))
                .collect();
            meters
                .read_bus(bus, None, 1.0, listed, (false, false))
                .effects
        };
        let loads = |effects: &[EffectId]| -> Vec<f32> {
            on_it(effects).iter().map(|effect| effect.load).collect()
        };
        let took = |nanos: &[(u64, u64)]| {
            let mut costs = [EffectCost::default(); MAX_BUS_EFFECTS];
            for (cost, &(id, nanos)) in costs.iter_mut().zip(nanos) {
                *cost = EffectCost { id, nanos };
            }
            meters.effects(3, &costs, 480, 48_000);
        };
        let near = |heard: &[f32], expected: &[f32]| {
            assert_eq!(heard.len(), expected.len(), "{heard:?}");
            for (heard, expected) in heard.iter().zip(expected) {
                assert!((heard - expected).abs() < 1e-6, "{heard}, not {expected}");
            }
        };

        // The effects are not measured yet: they are present, and they take no time that is known.
        let unmeasured = on_it(&[reverb, custom]);
        assert_eq!(unmeasured.len(), 2);
        assert_eq!((unmeasured[0].id, unmeasured[0].enabled), (reverb, true));
        assert_eq!((unmeasured[1].id, unmeasured[1].enabled), (custom, false));
        assert_eq!(unmeasured[1].kind, EffectKind::Reverb);
        near(&loads(&[reverb, custom]), &[0.0, 0.0]);

        // The effects take one millisecond and two milliseconds, out of the ten milliseconds that a buffer lasts.
        // First comes what each effect took, then the running mean of it.
        took(&[(7, 1_000_000), (9, 2_000_000)]);
        near(&loads(&[reverb, custom]), &[0.1, 0.2]);
        took(&[(7, 2_600_000), (9, 2_000_000)]);
        near(&loads(&[reverb, custom]), &[0.11, 0.2]);
        // The values can be read any number of times: a read does not make anything start again.
        near(&loads(&[reverb, custom]), &[0.11, 0.2]);

        // The first effect is removed.
        // The second effect is now at the place of the first effect, and it starts from what it takes there, not from what the first effect took.
        took(&[(9, 500_000)]);
        near(&loads(&[custom]), &[0.05]);
        // What was measured at a place says nothing about another effect at that place.
        // What was measured for this effect at another place says nothing about this effect here.
        near(&loads(&[reverb]), &[0.0]);
        near(&loads(&[custom, EffectId::from_raw(11)]), &[0.05, 0.0]);
        near(&loads(&[reverb, custom]), &[0.0, 0.0]);
        // Each bus has its own numbers, and a slot that does not exist holds nothing.
        let other = meters.read_bus(
            BusId::from_parts(4, 0),
            None,
            1.0,
            vec![(custom, EffectKind::Custom, true)],
            (false, false),
        );
        assert_eq!(other.effects[0].load, 0.0);
        let mut costs = [EffectCost::default(); MAX_BUS_EFFECTS];
        costs[0] = EffectCost { id: 9, nanos: 1 };
        meters.effects(MAX_BUSES, &costs, 480, 48_000);
        assert_eq!(meters.effect_load(MAX_BUSES, 0, custom), 0.0);
        assert_eq!(meters.effect_load(3, MAX_BUS_EFFECTS, custom), 0.0);
        // As many effects as a bus has room for, each at its place.
        let full: Vec<(u64, u64)> = (0..MAX_BUS_EFFECTS as u64)
            .map(|n| (20 + n, 1_000_000 * (n + 1)))
            .collect();
        took(&full);
        let ids: Vec<EffectId> = (0..MAX_BUS_EFFECTS as u64)
            .map(|n| EffectId::from_raw(20 + n))
            .collect();
        let expected: Vec<f32> = (1..=MAX_BUS_EFFECTS).map(|n| 0.1 * n as f32).collect();
        near(&loads(&ids), &expected);
    }

    /// Makes effects of the given kinds, switched on or off, each taking the given part of real time.
    fn effects(of: &[(EffectKind, bool, f32)]) -> Vec<EffectProfile> {
        of.iter()
            .enumerate()
            .map(|(place, &(kind, enabled, load))| EffectProfile {
                id: EffectId::from_raw(place as u64 + 1),
                kind,
                enabled,
                load,
            })
            .collect()
    }

    /// Makes a profile with a master, two buses under the master, and one bus under the first of these two buses.
    /// The buses are given in an order that does not help.
    fn profile() -> Profile {
        let table = crate::bus::BusTable::new();
        let mut table = table;
        let (world, ..) = table.create(BusId::MASTER).unwrap();
        let (room, ..) = table.create(BusId::MASTER).unwrap();
        let (footsteps, ..) = table.create(world).unwrap();
        let bus = |id, name: Option<&str>, output, gain, counts: (usize, usize), peak, effects| {
            BusProfile {
                id,
                name: name.map(str::to_owned),
                output,
                gain,
                effects,
                voices: counts.0,
                heard: counts.1,
                peak,
                paused: false,
                waits: false,
            }
        };
        Profile {
            profiling: true,
            sample_rate: Some(48_000),
            buffer_frames: 512,
            buffers: 931,
            load: 0.0191,
            peak_load: 0.0338,
            voices: 212,
            heard: 16,
            streams: 1,
            pending_commands: 0,
            buses: vec![
                bus(
                    room,
                    None,
                    Some(BusId::MASTER),
                    1.0,
                    (0, 0),
                    (0.0, 0.0),
                    effects(&[(EffectKind::Reverb, true, 0.0031)]),
                ),
                bus(
                    footsteps,
                    Some("footsteps"),
                    Some(world),
                    1.0,
                    (11, 3),
                    (0.1, 0.05),
                    Vec::new(),
                ),
                bus(
                    BusId::MASTER,
                    None,
                    None,
                    1.0,
                    (1, 1),
                    (0.5, 1.0),
                    effects(&[(EffectKind::Limiter, true, 0.000_8)]),
                ),
                bus(
                    world,
                    Some("world"),
                    Some(BusId::MASTER),
                    0.5,
                    (200, 12),
                    (0.25, 2.0),
                    effects(&[
                        (EffectKind::Filter, true, 0.000_21),
                        (EffectKind::Delay, false, 0.004),
                    ]),
                ),
            ],
            events: vec![EventProfile {
                id: crate::event::Events::new().create(crate::Event::default(), 1),
                name: Some("footstep".to_owned()),
                instances: 11,
            }],
            parameters: Vec::new(),
        }
    }

    #[test]
    fn a_profile_prints_as_a_table_each_bus_under_the_one_it_plays_into() {
        let printed = profile().to_string();
        let lines: Vec<&str> = printed.lines().collect();
        // The line of an effect, under its bus: what the effect is, and what the effect costs.
        let effect = |label: &str, cost: &str| format!("{label:<24}{cost:>52}");
        assert_eq!(effect("", "").len(), lines[2].len(), "as wide as the table");
        let expected = [
            "48000 Hz, buffers of 512 frames, 931 filled; mixing takes 1.9 % of the time, \
             3.4 % at worst"
                .to_owned(),
            "212 voices, 16 heard, 1 streamed; commands waiting: 0".to_owned(),
            "bus                       gain  voices  heard       left      right  effects"
                .to_owned(),
            "master                    1.00       1      1    -6.0 dB     0.0 dB        1"
                .to_owned(),
            effect("  - limiter", "0.08 %"),
            // (The buses that play into the same bus are shown in the order in which they were given.)
            "  bus 2                   1.00       0      0          -          -        1"
                .to_owned(),
            effect("    - reverb", "0.31 %"),
            "  world                   0.50     200     12   -12.0 dB     6.0 dB        2"
                .to_owned(),
            effect("    - filter", "0.02 %"),
            effect("    - delay", "off"),
            "    footsteps             1.00      11      3   -20.0 dB   -26.0 dB        0"
                .to_owned(),
            "event                    playing".to_owned(),
            "footstep                      11".to_owned(),
        ];
        assert_eq!(lines, expected);
        assert!(printed.ends_with('\n'));
    }

    #[test]
    fn a_profile_says_which_buses_are_on_pause_and_which_buses_wait() {
        let mut held = profile();
        // World is on pause, and footsteps plays into world.
        (held.buses[3].paused, held.buses[3].waits) = (true, true);
        held.buses[1].waits = true;
        let (before, printed) = (profile().to_string(), held.to_string());
        for (before, line) in before.lines().zip(printed.lines()) {
            let added = match line.split_whitespace().next() {
                Some("world") => "  on pause",
                Some("footsteps") => "  waits",
                _ => "",
            };
            assert_eq!(line, format!("{before}{added}"));
        }
    }

    #[test]
    fn a_profile_ends_with_the_games_parameters_if_it_has_any() {
        let mut with = profile();
        let depth = ParameterId::from_raw(3);
        with.parameters = vec![
            ParameterProfile {
                id: depth,
                name: Some("depth".to_owned()),
                value: 0.35,
            },
            ParameterProfile {
                id: ParameterId::from_raw(4),
                name: None,
                value: -1234.5,
            },
        ];
        let printed = with.to_string();
        let lines: Vec<&str> = printed.lines().collect();
        assert_eq!(lines.len(), 13 + 3, "{printed}");
        assert_eq!(lines[12], "footstep                      11");
        assert_eq!(lines[13], "parameter                  value");
        assert_eq!(lines[14], "depth                      0.350");
        let unnamed = format!(
            "{:<24}{:>8}",
            format!("{:?}", ParameterId::from_raw(4)),
            "-1234.500"
        );
        assert_eq!(lines[15], unnamed);
        // When no event is playing, the parameters come after the buses.
        with.events.clear();
        let printed = with.to_string();
        assert_eq!(
            printed.lines().nth(11),
            Some("parameter                  value")
        );
    }

    #[test]
    fn a_profile_says_what_it_does_not_know() {
        // The cases here: the engine is not measuring, nothing was measured, no event is playing, and an event has no name.
        let mut bare = profile();
        bare.profiling = false;
        bare.sample_rate = None;
        bare.events.clear();
        let printed = bare.to_string();
        let lines: Vec<&str> = printed.lines().collect();
        assert_eq!(lines[0], "not profiling (see AudioEngine::set_profiling)");
        assert_eq!(lines[1], "no buffer filled yet");
        assert_eq!(lines.len(), 12, "{printed}");
        let mut unnamed = profile();
        unnamed.events[0].name = None;
        let label = format!("{:?}", unnamed.events[0].id);
        assert!(
            unnamed
                .to_string()
                .lines()
                .last()
                .unwrap()
                .starts_with(&label)
        );

        // Buses that say nonsense about each other are shown once each, or not at all.
        // The table never goes on for ever.
        let mut looped = profile();
        let (world, footsteps) = (looped.buses[3].id, looped.buses[1].id);
        looped.buses[3].output = Some(footsteps);
        assert_eq!(looped.to_string().lines().count(), 9);
        looped.buses[2].output = Some(world);
        assert_eq!(looped.to_string().lines().count(), 5);
        let mut twice = profile();
        let again = twice.buses[3].clone();
        twice.buses.push(again);
        assert!(twice.to_string().lines().count() <= 5 + 3 * twice.buses.len());
    }
}
