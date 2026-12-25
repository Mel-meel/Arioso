// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
// If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! The bus graph: the things that the voices are mixed *through* on their way to the device.
//!
//! A bus is a sub-mix.
//! Every voice plays into one bus.
//! Every bus except the master plays into another bus, which is its *output*.
//! The master plays into the device.
//! So the buses form a tree.
//! A gain that is set on one bus, for example "music", scales everything under this bus at the same time.
//! A bus can also *send* a copy of what comes out of it, with a separate gain for the copy, to buses other than its output.
//! In this way, several sub-mixes share one reverb.
//! A bus can also have effects.
//! The effects process the sum of what plays into the bus, before the gain of the bus is applied (see `crate::effect`).
//!
//! ```text
//! voices ──> ambience ──┐
//! voices ──> impacts ───┼──> effects ──┐
//! voices ──> music ─────│──────────────┼──> master ──> device
//!                       └ ─ send ─ ─ > reverb ──┘
//! ```
//!
//! Sound flows in one direction only.
//! The engine refuses an output or a send that would close a loop.
//!
//! Like the mixer, the graph has two halves (see `crate::mixer`).
//! The [`BusTable`] lives with the control.
//! The [`BusTable`] gives out the [`BusId`]s, knows the shape of the graph, and refuses what the graph cannot be.
//! The [`Buses`] live with the audio thread.
//! The [`Buses`] hold the samples, and they only see changes that the table has already accepted.
//!
//! A bus can be put on pause (see [`Flow`]).
//! Time then stops for the bus, for its effects, for the voices that play into it, and for the buses that play into it.
//! All of them continue later from the place where they stopped.
//!
//! A bus is stereo, whatever the device is.
//! The layout of the device is given only to the sum of the master, as the last step (see [`Buses::mix_down`]).

use std::fmt;

use crate::effect::{Chain, Effect, EffectCost, EffectId, MAX_BUS_EFFECTS, Unit};
use crate::memory;
use crate::voices::{DEFAULT_VOICE_LIMIT, Limits};

/// The largest number of buses that can exist, including the master.
/// The table of buses of the audio thread has this size from the start.
/// The memory that a bus mixes in is allocated only when the bus is created.
pub const MAX_BUSES: usize = 64;

/// The largest number of sends that one bus can have.
pub const MAX_BUS_SENDS: usize = 8;

/// The largest number of frames that are mixed in one step.
/// The buffer of a bus holds this number of frames, and the buffer is allocated once.
/// When a device asks for more frames at one time, the device gets them in several steps.
/// This number is longer than the glide of any gain at any usual rate, because the glide must fit in one step.
pub(crate) const BLOCK_FRAMES: usize = 4096;

/// Identifies a bus.
/// The id belongs to this bus only.
/// After the bus is removed, the id names nothing, even after another bus has taken the place of the bus.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BusId {
    slot: u16,
    /// The number of buses that had the slot before this bus.
    generation: u32,
}

impl BusId {
    /// The bus that everything ends in.
    /// A voice plays into this bus when the voice is given no other bus.
    /// This bus is always there.
    /// The gain of this bus is the master volume.
    pub const MASTER: BusId = BusId {
        slot: 0,
        generation: 0,
    };

    /// The place where the audio thread keeps the bus, for an id that the table has checked (see [`BusTable::slot`]).
    pub(crate) fn slot(self) -> u16 {
        self.slot
    }

    /// The number of buses that had the slot of this bus before it.
    pub(crate) fn generation(self) -> u32 {
        self.generation
    }

    /// The id that has this slot and this generation.
    /// This function is for an id that does not come from the table (see `crate::remote`), and that names a bus of another engine.
    pub(crate) fn from_parts(slot: u16, generation: u32) -> Self {
        Self { slot, generation }
    }
}

/// The reason why a change to the bus graph was refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BusError {
    /// There is no such bus: the bus was removed, or the id belongs to another engine.
    UnknownBus,
    /// There are already [`MAX_BUSES`] buses.
    TooManyBuses,
    /// The bus already has [`MAX_BUS_SENDS`] sends.
    TooManySends,
    /// The master bus cannot be removed, and the master bus has no output to change.
    Master,
    /// The output or the send would make a bus feed itself, directly or through other buses.
    WouldLoop,
}

impl fmt::Display for BusError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BusError::UnknownBus => write!(f, "no such bus"),
            BusError::TooManyBuses => write!(f, "there are {MAX_BUSES} buses already"),
            BusError::TooManySends => {
                write!(f, "the bus has {MAX_BUS_SENDS} sends already")
            }
            BusError::Master => write!(f, "not something the master bus allows"),
            BusError::WouldLoop => write!(f, "a bus would feed itself"),
        }
    }
}

impl std::error::Error for BusError {}

/// The shape of the graph, as the control knows it.
/// This is enough to give out ids, and to refuse a change that makes no sense before anything is sent to the audio thread.
pub(crate) struct BusTable {
    /// One entry for each slot, and the entry is `None` where there is no bus.
    entries: Vec<Option<Entry>>,
    /// One number for each slot: the number of buses that have been removed from this slot.
    generations: Vec<u32>,
}

struct Entry {
    /// `None` for the master only.
    output: Option<u16>,
    sends: Vec<u16>,
}

impl BusTable {
    /// A table that holds the master bus and nothing else.
    pub fn new() -> Self {
        let mut entries: Vec<Option<Entry>> = (0..MAX_BUSES).map(|_| None).collect();
        entries[0] = Some(Entry {
            output: None,
            sends: Vec::new(),
        });
        Self {
            entries,
            generations: vec![0; MAX_BUSES],
        }
    }

    /// The slot of bus `id`, if this bus exists.
    pub fn slot(&self, id: BusId) -> Result<u16, BusError> {
        let slot = id.slot as usize;
        let exists = self.entries.get(slot).is_some_and(Option::is_some)
            && self.generations[slot] == id.generation;
        if exists {
            Ok(id.slot)
        } else {
            Err(BusError::UnknownBus)
        }
    }

    /// Every bus that exists, with the master first.
    /// Each bus comes with the bus that it plays into.
    pub fn all(&self) -> Vec<(BusId, Option<BusId>)> {
        let id = |slot: u16| BusId {
            slot,
            generation: self.generations[slot as usize],
        };
        self.entries
            .iter()
            .enumerate()
            .filter_map(|(slot, entry)| {
                let entry = entry.as_ref()?;
                Some((id(slot as u16), entry.output.map(id)))
            })
            .collect()
    }

    fn entry(&mut self, slot: u16) -> &mut Entry {
        self.entries[slot as usize]
            .as_mut()
            .expect("a slot the table itself gave out")
    }

    /// Adds a bus that plays into `output`.
    /// Returns the id of the new bus, its slot, and the slot of its output.
    pub fn create(&mut self, output: BusId) -> Result<(BusId, u16, u16), BusError> {
        let output = self.slot(output)?;
        let slot = self
            .entries
            .iter()
            .position(Option::is_none)
            .ok_or(BusError::TooManyBuses)?;
        self.entries[slot] = Some(Entry {
            output: Some(output),
            sends: Vec::new(),
        });
        let id = BusId {
            slot: slot as u16,
            generation: self.generations[slot],
        };
        Ok((id, slot as u16, output))
    }

    /// Removes a bus.
    /// After that, everything that played into the bus plays into the output of the bus.
    /// The sends to the bus and the sends from the bus are removed.
    /// Returns the slot of the bus.
    pub fn remove(&mut self, id: BusId) -> Result<u16, BusError> {
        let slot = self.slot(id)?;
        let Some(output) = self.entry(slot).output else {
            return Err(BusError::Master);
        };
        self.entries[slot as usize] = None;
        self.generations[slot as usize] += 1;
        for entry in self.entries.iter_mut().flatten() {
            if entry.output == Some(slot) {
                entry.output = Some(output);
            }
            entry.sends.retain(|&to| to != slot);
        }
        Ok(slot)
    }

    /// Whether sound that leaves bus `from` reaches bus `target`, through outputs and sends.
    fn reaches(&self, from: u16, target: u16) -> bool {
        // Look at each bus only once, even when many paths lead to the bus.
        let mut seen = [false; MAX_BUSES];
        let mut to_visit = vec![from];
        while let Some(slot) = to_visit.pop() {
            if slot == target {
                return true;
            }
            if std::mem::replace(&mut seen[slot as usize], true) {
                continue;
            }
            if let Some(entry) = &self.entries[slot as usize] {
                to_visit.extend(entry.output.iter().chain(&entry.sends));
            }
        }
        false
    }

    /// Makes bus `id` play into `output` instead of its old output.
    /// Returns the two slots.
    pub fn set_output(&mut self, id: BusId, output: BusId) -> Result<(u16, u16), BusError> {
        let slot = self.slot(id)?;
        let output = self.slot(output)?;
        if self.entry(slot).output.is_none() {
            return Err(BusError::Master);
        }
        if self.reaches(output, slot) {
            return Err(BusError::WouldLoop);
        }
        self.entry(slot).output = Some(output);
        Ok((slot, output))
    }

    /// Makes bus `from` send to bus `to`, if bus `from` did not already send to bus `to`.
    /// Returns the two slots.
    pub fn add_send(&mut self, from: BusId, to: BusId) -> Result<(u16, u16), BusError> {
        let from = self.slot(from)?;
        let to = self.slot(to)?;
        if self.entry(from).sends.contains(&to) {
            return Ok((from, to));
        }
        if self.reaches(to, from) {
            return Err(BusError::WouldLoop);
        }
        if self.entry(from).sends.len() == MAX_BUS_SENDS {
            return Err(BusError::TooManySends);
        }
        self.entry(from).sends.push(to);
        Ok((from, to))
    }

    /// Ends the send from bus `from` to bus `to`, if there is one.
    /// Returns the two slots.
    pub fn remove_send(&mut self, from: BusId, to: BusId) -> Result<(u16, u16), BusError> {
        let from = self.slot(from)?;
        let to = self.slot(to)?;
        self.entry(from).sends.retain(|&sent| sent != to);
        Ok((from, to))
    }
}

/// How time passes on a bus during one block.
///
/// A bus is *held* when it was put on pause, or when the bus that it plays into is held.
/// So a pause on one bus holds everything that plays into this bus, directly or through other buses.
/// A send does not hold a bus: a bus that only receives a send from a held bus continues to run.
///
/// A held bus does not stop at the frame where it is held, and a bus that is no longer held does not come back at once.
/// A sound that is cut in the middle of its wave makes a click.
/// So the bus takes a few milliseconds to stop and a few milliseconds to come back, the same few milliseconds as a change of gain (see `DECLICK_SECONDS` in `crate::mixer`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Flow {
    /// The bus runs as usual.
    Running,
    /// The bus has just been held.
    /// The bus runs for the first frames of the block only, and what leaves the bus goes down to silence over these frames.
    Stopping,
    /// The bus is held.
    /// The bus does nothing: no voice moves forward, no effect runs, and nothing leaves the bus.
    Frozen,
    /// The bus is no longer held.
    /// The bus runs for the whole block, and what leaves the bus comes up from silence over the first frames.
    Starting,
}

impl Flow {
    /// The state of a bus in a new block.
    /// `self` is the state of the bus in the previous block, and `held` says whether the bus is held now.
    fn next(self, held: bool) -> Flow {
        let ran = matches!(self, Flow::Running | Flow::Starting);
        match (ran, held) {
            (true, false) => Flow::Running,
            (true, true) => Flow::Stopping,
            (false, true) => Flow::Frozen,
            (false, false) => Flow::Starting,
        }
    }

    /// Whether the bus is held in this block.
    pub fn held(self) -> bool {
        matches!(self, Flow::Stopping | Flow::Frozen)
    }

    /// The number of frames that the bus runs for, in a block of `frames` frames.
    /// A change of state takes `declick` frames.
    /// The voices that play into the bus move forward by the same number of frames.
    pub fn span(self, frames: usize, declick: usize) -> usize {
        match self {
            Flow::Running | Flow::Starting => frames,
            Flow::Stopping => declick.min(frames),
            Flow::Frozen => 0,
        }
    }

    /// How much of what leaves the bus passes at `frame`, from 0 (nothing) to 1 (all of it).
    fn level(self, frame: usize, declick: usize) -> f32 {
        let along = ((frame + 1) as f32 / declick.max(1) as f32).min(1.0);
        match self {
            Flow::Running => 1.0,
            Flow::Stopping => 1.0 - along,
            Flow::Frozen => 0.0,
            Flow::Starting => along,
        }
    }
}

/// What passes from one bus to another bus during one block.
/// This is also what passes from a voice to the bus that the voice sends to.
///
/// When both ends run as usual, everything passes.
/// When one end is frozen, nothing passes: a frozen bus gives nothing, and a frozen bus takes nothing.
/// When one end is stopping or starting, the sound goes down to silence, or comes up from silence.
/// The sound does this even when both ends stop together, or start together.
/// The two ends can come back at two different times, and then one end would find a jump in what the other end gives.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Gate {
    from: Flow,
    to: Flow,
    /// The number of frames that a bus takes to stop or to start.
    declick: usize,
}

impl Gate {
    /// Everything passes, at every frame.
    pub fn is_open(&self) -> bool {
        self.from == Flow::Running && self.to == Flow::Running
    }

    /// Nothing passes, at any frame.
    pub fn is_shut(&self) -> bool {
        self.from == Flow::Frozen || self.to == Flow::Frozen
    }

    /// How much passes at `frame`, a frame of the block: from 0 (nothing) to 1 (all of it).
    pub fn at(&self, frame: usize) -> f32 {
        self.from.level(frame, self.declick) * self.to.level(frame, self.declick)
    }
}

/// A gain that moves from the value at the end of the previous block to the value that was set.
/// The gain reaches the new value after `frames` frames, and keeps this value after that.
/// The move takes the same few milliseconds as the gains of a voice, for the same reason (see `DECLICK_SECONDS` in `crate::mixer`).
#[derive(Clone, Copy)]
struct Glide {
    from: f32,
    to: f32,
    frames: usize,
}

impl Glide {
    /// Makes a glide from the value that `settled` holds towards `to`.
    /// The first time, there is no value to glide from, so the glide starts directly at `to`.
    /// After this call, `settled` holds `to`.
    fn towards(settled: &mut Option<f32>, to: f32, frames: usize) -> Self {
        let from = settled.replace(to).unwrap_or(to);
        Self {
            from,
            to,
            frames: if from == to { 0 } else { frames },
        }
    }

    fn at(&self, frame: usize) -> f32 {
        if frame >= self.frames {
            self.to
        } else {
            self.from + (self.to - self.from) * ((frame + 1) as f32 / self.frames as f32)
        }
    }
}

/// Returns `value`, or 0 if `value` is a NaN or an infinity (see `crate::mixer`).
fn finite_or_zero(value: f32) -> f32 {
    if value.is_finite() { value } else { 0.0 }
}

/// Returns `value`, kept inside the range of the finite `f32` values, so that the result is never an infinity.
///
/// The values that go into a bus are finite, but the sum of these values can overflow.
/// A sample multiplied by a gain can overflow too.
/// An infinity must not go further.
/// An infinity multiplied by a gain of zero is a NaN.
/// An infinity added to the opposite infinity is also a NaN.
/// A NaN in a sum makes every other sound in the sum silent.
fn bounded(value: f32) -> f32 {
    value.clamp(-f32::MAX, f32::MAX)
}

#[derive(Clone, Copy)]
struct Send {
    to: u16,
    gain: f32,
    /// The gain at the end of the previous block.
    settled: Option<f32>,
}

/// A bus, as the audio thread holds it.
/// The control makes the bus, so the control allocates the memory of the bus.
/// The control also frees this memory, after the bus is removed and sent back.
pub(crate) struct Bus {
    /// The audio that is mixed into the bus.
    /// The buffer holds [`BLOCK_FRAMES`] stereo frames, interleaved.
    buffer: Box<[f32]>,
    gain: f32,
    /// The gain at the end of the previous block.
    settled_gain: Option<f32>,
    /// The slot of the bus that this bus plays into.
    /// The value is `None` for the master.
    output: Option<u16>,
    /// The list has room for [`MAX_BUS_SENDS`] sends from the start.
    sends: Vec<Send>,
    /// The effects that process the sum before the gain is applied.
    /// The effects belong to the bus.
    /// The effects are removed with the bus, and the effects are sent back inside the bus.
    effects: Chain,
    /// The number of voices that can be heard at the same time, among the voices that play into the bus, directly or through other buses.
    /// The value is `None` when all the voices can be heard (see `crate::voices`).
    voice_limit: Option<u16>,
    /// The bus was put on pause (see [`Flow`]).
    paused: bool,
}

impl Bus {
    /// Makes a bus with a gain of 1, with no sends and no effects, that plays into the slot `output`.
    /// The master is the bus that plays into no slot.
    /// If the bus is the master, the bus limits its voices to [`DEFAULT_VOICE_LIMIT`].
    /// Any other bus does not limit its voices.
    pub fn new(output: Option<u16>) -> Self {
        Self {
            buffer: memory::silence(BLOCK_FRAMES * 2),
            gain: 1.0,
            settled_gain: None,
            output,
            sends: Vec::with_capacity(MAX_BUS_SENDS),
            effects: Chain::new(),
            voice_limit: match output {
                Some(_) => None,
                None => Some(DEFAULT_VOICE_LIMIT as u16),
            },
            paused: false,
        }
    }

    /// Returns the slot of the bus that this bus plays into.
    /// The value is `None` for the master.
    pub fn output(&self) -> Option<u16> {
        self.output
    }
}

/// All the buses, as the audio thread holds them.
/// Nothing here allocates or frees memory.
/// A bus arrives complete from the control, and a bus goes back complete.
pub(crate) struct Buses {
    /// The buses, by slot.
    /// There are [`MAX_BUSES`] slots.
    /// The master is in slot 0.
    slots: Vec<Option<Bus>>,
    /// The slots that hold a bus, in the order in which the buses are mixed down.
    /// Each bus comes after every bus that plays or sends into it.
    order: [u16; MAX_BUSES],
    ordered: usize,
    /// Memory for one block, where the effects do their work.
    spare: Box<[f32]>,
    /// The lowest limit that any bus puts on its voices, if at least one bus has a limit.
    lowest_voice_limit: Option<u16>,
    /// Whether the level of each bus is measured (see `crate::profile`).
    /// Also the loudest level that each bus has output, left and right, since the last time that these levels were taken.
    metering: bool,
    peaks: [(f32, f32); MAX_BUSES],
    /// While the levels are measured, the time that each effect of each bus has used since the last time that these times were taken.
    costs: [[EffectCost; MAX_BUS_EFFECTS]; MAX_BUSES],
    /// How time passes on each bus in the block that is being mixed (see [`Buses::settle_flows`]).
    /// The value for a slot that has no bus means nothing.
    flows: [Flow; MAX_BUSES],
}

impl Buses {
    /// Makes the buses with the master bus and no other bus.
    pub fn new() -> Self {
        let mut slots: Vec<Option<Bus>> = (0..MAX_BUSES).map(|_| None).collect();
        slots[0] = Some(Bus::new(None));
        let mut buses = Self {
            slots,
            order: [0; MAX_BUSES],
            ordered: 0,
            spare: memory::silence(BLOCK_FRAMES * 2),
            lowest_voice_limit: None,
            metering: false,
            peaks: [(0.0, 0.0); MAX_BUSES],
            costs: [[EffectCost::default(); MAX_BUS_EFFECTS]; MAX_BUSES],
            flows: [Flow::Running; MAX_BUSES],
        };
        buses.reorder();
        buses
    }

    /// Turns on or off the measurement of the level of each bus while the bus is mixed down.
    pub fn meter(&mut self, on: bool) {
        self.metering = on;
    }

    /// Returns the loudest level that the bus in `slot` has output, left and right, since the last call.
    pub fn take_peak(&mut self, slot: usize) -> (f32, f32) {
        self.peaks.get_mut(slot).map_or((0.0, 0.0), std::mem::take)
    }

    /// Returns the time that each effect of the bus in `slot` has used since the last call, in the order in which the effects run.
    /// The result holds nothing for a slot that has no bus, or for a bus that has not been mixed.
    pub fn take_costs(&mut self, slot: usize) -> [EffectCost; MAX_BUS_EFFECTS] {
        self.costs
            .get_mut(slot)
            .map_or([EffectCost::default(); MAX_BUS_EFFECTS], std::mem::take)
    }

    fn bus(&mut self, slot: u16) -> Option<&mut Bus> {
        self.slots.get_mut(slot as usize)?.as_mut()
    }

    /// Returns whether `slot` is free for a new bus.
    pub fn is_free(&self, slot: u16) -> bool {
        self.slots
            .get(slot as usize)
            .is_some_and(|bus| bus.is_none())
    }

    /// Puts `bus` in `slot`.
    /// Returns the bus that was in the slot before, if there was one.
    /// If the slot does not exist, returns `bus` itself.
    /// In both cases, the returned bus is a bus to send back.
    pub fn insert(&mut self, slot: u16, bus: Bus) -> Option<Bus> {
        let Some(place) = self.slots.get_mut(slot as usize) else {
            return Some(bus);
        };
        let previous = place.replace(bus);
        // A bus that is made under a held bus is frozen from the start, so the voices that are started on it lose none of their first frames.
        // A bus never takes over the pause of a bus that had its slot before.
        self.flows[slot as usize] = if self.is_held(slot) {
            Flow::Frozen
        } else {
            Flow::Running
        };
        self.reorder();
        previous
    }

    /// Takes the bus out of `slot`, except if it is the master.
    /// From then on, the buses that played into the removed bus play into the output of the removed bus.
    /// The sends to the removed bus are deleted.
    /// The caller must move the voices to the output that the returned bus still names.
    pub fn remove(&mut self, slot: u16) -> Option<Bus> {
        let output = self.bus(slot)?.output?;
        let removed = self.slots[slot as usize].take();
        for bus in self.slots.iter_mut().flatten() {
            if bus.output == Some(slot) {
                bus.output = Some(output);
            }
            bus.sends.retain(|send| send.to != slot);
        }
        self.reorder();
        removed
    }

    /// Limits the number of voices that can be heard at the same time, among the voices that play into the bus in `slot`.
    /// With `None`, all the voices can be heard.
    pub fn set_voice_limit(&mut self, slot: u16, limit: Option<u16>) {
        if let Some(bus) = self.bus(slot) {
            bus.voice_limit = limit;
        }
        self.reorder();
    }

    /// Returns the slot that a voice plays into when the voice is aimed at `slot`.
    /// If `slot` has no bus, the result is the slot of the master.
    pub fn resolve(&self, slot: u16) -> u16 {
        match self.slots.get(slot as usize) {
            Some(Some(_)) => slot,
            _ => 0,
        }
    }

    pub fn set_gain(&mut self, slot: u16, gain: f32) {
        if let Some(bus) = self.bus(slot) {
            bus.gain = gain;
        }
    }

    /// Puts the bus in `slot` on pause, or lets the bus go on.
    /// The change is seen at the start of the next block (see [`Buses::settle_flows`]).
    pub fn set_paused(&mut self, slot: u16, paused: bool) {
        if let Some(bus) = self.bus(slot) {
            bus.paused = paused;
        }
    }

    /// Whether the bus that a voice aimed at `slot` plays into is held now: the bus is on pause, or a bus that it plays through is on pause.
    /// This is what the pauses say now, and the block that is mixed next will follow it.
    pub fn is_held(&self, slot: u16) -> bool {
        let mut slot = self.resolve(slot);
        // The graph has no loop, so the way down to the master is never longer than the number of buses.
        for _ in 0..MAX_BUSES {
            let Some(Some(bus)) = self.slots.get(slot as usize) else {
                return false;
            };
            if bus.paused {
                return true;
            }
            match bus.output {
                Some(output) => slot = output,
                None => return false,
            }
        }
        false
    }

    /// Finds how time passes on each bus in the block that starts now, from how it passed in the previous block and from the pauses.
    /// The mixer calls this once for each block, before it mixes anything.
    pub fn settle_flows(&mut self) {
        // A bus comes after the bus that it plays into, so the state of that bus is already the state for this block.
        for index in (0..self.ordered).rev() {
            let slot = self.order[index] as usize;
            let Some(bus) = &self.slots[slot] else {
                continue;
            };
            let under_a_held_bus = bus
                .output
                .and_then(|output| self.flows.get(output as usize))
                .is_some_and(|flow| flow.held());
            self.flows[slot] = self.flows[slot].next(bus.paused || under_a_held_bus);
        }
    }

    /// How time passes, in the block that is being mixed, on the bus that a voice aimed at `slot` plays into.
    pub fn flow(&self, slot: u16) -> Flow {
        self.flows[self.resolve(slot) as usize]
    }

    /// What passes, in the block that is being mixed, from something that runs as `from` says to the bus in `slot`.
    /// A change of state takes `declick` frames.
    pub fn gate(&self, from: Flow, slot: u16, declick: usize) -> Gate {
        let to = self.flows.get(slot as usize).copied();
        Gate {
            from,
            to: to.unwrap_or(Flow::Running),
            declick,
        }
    }

    pub fn set_output(&mut self, slot: u16, output: u16) {
        if let Some(bus) = self.bus(slot).filter(|bus| bus.output.is_some()) {
            bus.output = Some(output);
        }
        self.reorder();
    }

    /// Sets the gain of the send from `from` to `to`.
    /// If there was no such send, the send is started.
    pub fn set_send(&mut self, from: u16, to: u16, gain: f32) {
        let Some(bus) = self.bus(from) else {
            return;
        };
        if let Some(send) = bus.sends.iter_mut().find(|send| send.to == to) {
            send.gain = gain;
        } else if bus.sends.len() < bus.sends.capacity() {
            // A new send is added only if there is room in the memory that the list was made with.
            // If there is no room, the send is not added at all, because growing the list would allocate memory.
            bus.sends.push(Send {
                to,
                gain,
                settled: None,
            });
        }
        self.reorder();
    }

    pub fn remove_send(&mut self, from: u16, to: u16) {
        if let Some(bus) = self.bus(from) {
            bus.sends.retain(|send| send.to != to);
        }
        self.reorder();
    }

    /// Adds `unit` after the effects that the bus in `slot` already has.
    /// Returns `unit` if there is no such bus, or if the bus has no room for it.
    /// The returned effect is an effect to send back.
    pub fn add_effect(&mut self, slot: u16, unit: Box<Unit>) -> Option<Box<Unit>> {
        match self.bus(slot) {
            Some(bus) => bus.effects.add(unit),
            None => Some(unit),
        }
    }

    /// Takes the effect `id` off the bus in `slot`.
    /// The returned effect is an effect to send back.
    pub fn remove_effect(&mut self, slot: u16, id: EffectId) -> Option<Box<Unit>> {
        self.bus(slot)?.effects.remove(id)
    }

    pub fn set_effect(&mut self, slot: u16, id: EffectId, effect: &Effect) {
        if let Some(bus) = self.bus(slot) {
            bus.effects.set(id, effect);
        }
    }

    pub fn set_effect_enabled(&mut self, slot: u16, id: EffectId, enabled: bool) {
        if let Some(bus) = self.bus(slot) {
            bus.effects.set_enabled(id, enabled);
        }
    }

    /// Finds the order in which the buses are mixed down, after the graph has changed.
    ///
    /// Each bus gets a rank.
    /// The rank of the master is 0.
    /// The rank of any other bus is one more than the highest rank among the buses that it plays or sends into.
    /// Buses with higher ranks are mixed down first.
    /// The ranks are found by going over the buses again and again until nothing changes.
    /// The number of passes is equal to the depth of the graph.
    /// The number of passes is never more than the number of buses, even if the graph holds a loop.
    /// The control is there to refuse such a loop.
    fn reorder(&mut self) {
        // The graph has changed, so the lowest voice limit may have changed too.
        self.lowest_voice_limit = self
            .slots
            .iter()
            .flatten()
            .filter_map(|bus| bus.voice_limit)
            .min();

        let mut ranks = [0u16; MAX_BUSES];
        for _ in 0..MAX_BUSES {
            let mut changed = false;
            for (slot, bus) in self.slots.iter().enumerate() {
                let Some(bus) = bus else { continue };
                let targets = bus.output.into_iter().chain(bus.sends.iter().map(|s| s.to));
                for target in targets {
                    let above = ranks
                        .get(target as usize)
                        .map_or(0, |rank| (rank + 1).min(MAX_BUSES as u16));
                    if ranks[slot] < above {
                        ranks[slot] = above;
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }

        self.ordered = 0;
        for rank in (0..=MAX_BUSES as u16).rev() {
            for (slot, bus) in self.slots.iter().enumerate() {
                if bus.is_some() && ranks[slot] == rank {
                    self.order[self.ordered] = slot as u16;
                    self.ordered += 1;
                }
            }
        }
    }

    /// Empties every bus, so that the buses are ready for a block of `frames` frames.
    /// A frozen bus is left as it is, because nothing reads what is in it.
    pub fn clear(&mut self, frames: usize) {
        for (bus, flow) in self.slots.iter_mut().zip(&self.flows) {
            if let Some(bus) = bus.as_mut().filter(|_| *flow != Flow::Frozen) {
                bus.buffer[..frames * 2].fill(0.0);
            }
        }
    }

    /// Returns the buffer where a voice that plays into `slot` adds its `frames` stereo frames.
    /// If the slot has no bus, this is the buffer of the master.
    pub fn input(&mut self, slot: u16, frames: usize) -> &mut [f32] {
        let slot = self.resolve(slot) as usize;
        match &mut self.slots[slot] {
            Some(bus) => &mut bus.buffer[..frames * 2],
            // The master is always present.
            None => &mut [],
        }
    }

    /// Returns the buffer where a voice that sends to the bus in `slot` adds its `frames` stereo frames.
    /// Returns nothing if there is no such bus.
    /// A sound that is sent to a removed bus is not heard in another place instead.
    pub fn send_input(&mut self, slot: u16, frames: usize) -> Option<&mut [f32]> {
        let bus = self.slots.get_mut(slot as usize)?.as_mut()?;
        Some(&mut bus.buffer[..frames * 2])
    }

    /// Mixes every bus down into the bus that it plays into, and mixes the master into `out`.
    /// `out` is one block of frames in the layout of the device, with `channels` samples in each frame.
    /// Left and right go to the first two channels.
    /// The mean of left and right goes to every further channel, or to the only channel if there is only one.
    ///
    /// During this work, the effects of each bus process the sum of the bus, and then the gain of the bus is applied.
    /// The gain of the bus, and the gain of each send, glide to their new values over `declick` frames.
    ///
    /// A bus that is frozen is left out (see [`Flow`]).
    /// A bus that stops is mixed down for its first `declick` frames only.
    /// What goes from a bus to another bus, or to the device, goes through a [`Gate`].
    pub fn mix_down(&mut self, out: &mut [f32], channels: usize, declick: usize) {
        let frames = out.len() / channels;
        for index in 0..self.ordered {
            let slot = self.order[index] as usize;
            let flow = self.flows[slot];
            // The bus is taken out of the table while it is mixed down, so that the buses that it plays into can be reached.
            let Some(mut bus) = self.slots[slot].take() else {
                continue;
            };
            if flow == Flow::Frozen {
                // The effects of the bus keep what they hold, and the gains of the bus stay where they are.
                // Nothing leaves the bus, so a master that is frozen gives silence to the device.
                if bus.output.is_none() {
                    out.fill(0.0);
                }
                self.slots[slot] = Some(bus);
                continue;
            }
            let ran = flow.span(frames, declick);
            let gain = Glide::towards(&mut bus.settled_gain, finite_or_zero(bus.gain), declick);
            let samples = &mut bus.buffer[..ran * 2];
            let costs = self.metering.then_some(&mut self.costs[slot]);
            bus.effects
                .process(samples, &mut self.spare, declick, costs);
            for (frame, pair) in samples.chunks_exact_mut(2).enumerate() {
                let gain = gain.at(frame);
                pair[0] = bounded(bounded(pair[0]) * gain);
                pair[1] = bounded(bounded(pair[1]) * gain);
            }
            if self.metering {
                // Measure the loudest level of what the bus sends on.
                // This measurement is a separate pass over the samples, and the pass runs only when it is asked for.
                let held = &mut self.peaks[slot];
                for pair in samples.chunks_exact(2) {
                    held.0 = held.0.max(pair[0].abs());
                    held.1 = held.1.max(pair[1].abs());
                }
            }

            match bus.output {
                Some(output) => {
                    let gate = self.gate(flow, output, declick);
                    if let Some(target) = self.bus(output).filter(|_| !gate.is_shut()) {
                        if gate.is_open() {
                            for (into, sample) in target.buffer.iter_mut().zip(samples.iter()) {
                                *into += sample;
                            }
                        } else {
                            let pairs = target
                                .buffer
                                .chunks_exact_mut(2)
                                .zip(samples.chunks_exact(2));
                            for (frame, (into, pair)) in pairs.enumerate() {
                                let level = gate.at(frame);
                                into[0] += pair[0] * level;
                                into[1] += pair[1] * level;
                            }
                        }
                    }
                }
                None => {
                    // The device always runs.
                    let gate = Gate {
                        from: flow,
                        to: Flow::Running,
                        declick,
                    };
                    let open = gate.is_open();
                    let (heard, silent) = out.split_at_mut(ran * channels);
                    let pairs = heard
                        .chunks_exact_mut(channels)
                        .zip(samples.chunks_exact(2));
                    for (index, (frame, pair)) in pairs.enumerate() {
                        let level = if open { 1.0 } else { gate.at(index) };
                        let (left, right) = (pair[0] * level, pair[1] * level);
                        // Each value is halved before the addition, not after.
                        // The sum of two finite numbers can be an infinity.
                        let mean = 0.5 * left + 0.5 * right;
                        if channels >= 2 {
                            frame[0] = left;
                            frame[1] = right;
                            frame[2..].fill(mean);
                        } else {
                            frame[0] = mean;
                        }
                    }
                    // A master that stops gives nothing after its last frame.
                    silent.fill(0.0);
                }
            }

            // The sends are done after the gain, because a send follows the fader of its bus.
            for send in &mut bus.sends {
                let gate = self.gate(flow, send.to, declick);
                if gate.is_shut() {
                    continue;
                }
                let gain = Glide::towards(&mut send.settled, finite_or_zero(send.gain), declick);
                let Some(target) = self
                    .slots
                    .get_mut(send.to as usize)
                    .and_then(Option::as_mut)
                else {
                    continue;
                };
                let open = gate.is_open();
                let pairs = target
                    .buffer
                    .chunks_exact_mut(2)
                    .zip(samples.chunks_exact(2));
                for (frame, (into, pair)) in pairs.enumerate() {
                    let gain = if open {
                        gain.at(frame)
                    } else {
                        gain.at(frame) * gate.at(frame)
                    };
                    into[0] += bounded(pair[0] * gain);
                    into[1] += bounded(pair[1] * gain);
                }
            }
            self.slots[slot] = Some(bus);
        }
    }
}

impl Limits for Buses {
    fn voice_limit(&self, slot: u16) -> Option<u16> {
        self.slots.get(slot as usize)?.as_ref()?.voice_limit
    }

    fn output(&self, slot: u16) -> Option<u16> {
        self.slots.get(slot as usize)?.as_ref()?.output
    }

    fn lowest_limit(&self) -> Option<u16> {
        self.lowest_voice_limit
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_new_table_holds_the_master_alone() {
        let table = BusTable::new();
        assert_eq!(table.slot(BusId::MASTER), Ok(0));
        let nowhere = BusId {
            slot: 1,
            generation: 0,
        };
        assert_eq!(table.slot(nowhere), Err(BusError::UnknownBus));
        let beyond = BusId {
            slot: MAX_BUSES as u16,
            generation: 0,
        };
        assert_eq!(table.slot(beyond), Err(BusError::UnknownBus));
    }

    #[test]
    fn an_id_names_nothing_once_its_bus_is_removed_even_with_the_slot_taken_again() {
        let mut table = BusTable::new();
        let (first, slot, output) = table.create(BusId::MASTER).unwrap();
        assert_eq!((slot, output), (1, 0));
        assert_eq!(table.remove(first), Ok(1));
        assert_eq!(table.slot(first), Err(BusError::UnknownBus));
        assert_eq!(table.remove(first), Err(BusError::UnknownBus));

        let (second, slot, _) = table.create(BusId::MASTER).unwrap();
        assert_eq!(slot, 1, "the slot is used again");
        assert_ne!(first, second);
        assert_eq!(table.slot(first), Err(BusError::UnknownBus));
        assert_eq!(table.slot(second), Ok(1));
        assert_eq!(table.create(first), Err(BusError::UnknownBus));
    }

    #[test]
    fn there_are_no_more_buses_than_the_table_holds() {
        let mut table = BusTable::new();
        let ids: Vec<BusId> = (1..MAX_BUSES)
            .map(|_| table.create(BusId::MASTER).unwrap().0)
            .collect();
        assert_eq!(table.create(BusId::MASTER), Err(BusError::TooManyBuses));
        table.remove(ids[10]).unwrap();
        assert!(table.create(BusId::MASTER).is_ok());
    }

    #[test]
    fn the_master_can_be_neither_removed_nor_given_an_output() {
        let mut table = BusTable::new();
        let (bus, ..) = table.create(BusId::MASTER).unwrap();
        assert_eq!(table.remove(BusId::MASTER), Err(BusError::Master));
        assert_eq!(table.set_output(BusId::MASTER, bus), Err(BusError::Master));
        assert_eq!(table.slot(BusId::MASTER), Ok(0));
    }

    #[test]
    fn an_output_or_a_send_that_would_close_a_loop_is_refused() {
        let mut table = BusTable::new();
        let (a, ..) = table.create(BusId::MASTER).unwrap();
        let (b, ..) = table.create(a).unwrap();
        let (c, ..) = table.create(b).unwrap();
        // c -> b -> a -> master.
        assert_eq!(table.set_output(a, a), Err(BusError::WouldLoop));
        assert_eq!(table.set_output(a, c), Err(BusError::WouldLoop));
        assert_eq!(table.add_send(a, a), Err(BusError::WouldLoop));
        assert_eq!(table.add_send(a, c), Err(BusError::WouldLoop));
        assert_eq!(table.add_send(BusId::MASTER, c), Err(BusError::WouldLoop));

        // A connection that goes downstream, or to the side, is allowed.
        assert_eq!(table.add_send(c, a), Ok((3, 1)));
        assert_eq!(table.set_output(c, BusId::MASTER), Ok((3, 0)));
        let (d, ..) = table.create(BusId::MASTER).unwrap();
        assert_eq!(table.add_send(b, d), Ok((2, 4)));
        // ...and a loop that goes through a send is still a loop.
        assert_eq!(table.set_output(d, b), Err(BusError::WouldLoop));
        assert_eq!(table.add_send(d, c), Ok((4, 3)));
        assert_eq!(table.add_send(a, b), Err(BusError::WouldLoop));
    }

    #[test]
    fn a_bus_has_only_so_many_sends_and_the_same_one_counts_once() {
        let mut table = BusTable::new();
        let (from, ..) = table.create(BusId::MASTER).unwrap();
        let targets: Vec<BusId> = (0..MAX_BUS_SENDS + 1)
            .map(|_| table.create(BusId::MASTER).unwrap().0)
            .collect();
        for &to in &targets[..MAX_BUS_SENDS] {
            table.add_send(from, to).unwrap();
            table.add_send(from, to).unwrap();
        }
        assert_eq!(
            table.add_send(from, targets[MAX_BUS_SENDS]),
            Err(BusError::TooManySends)
        );
        table.remove_send(from, targets[0]).unwrap();
        assert!(table.add_send(from, targets[MAX_BUS_SENDS]).is_ok());
    }

    #[test]
    fn removing_a_bus_hands_what_played_into_it_to_its_output() {
        let mut table = BusTable::new();
        let (top, ..) = table.create(BusId::MASTER).unwrap();
        let (middle, ..) = table.create(top).unwrap();
        let (bottom, ..) = table.create(middle).unwrap();
        let (aside, ..) = table.create(BusId::MASTER).unwrap();
        table.add_send(aside, middle).unwrap();
        table.remove(middle).unwrap();

        // Now the flow is bottom -> top, so top can no longer play into bottom...
        assert_eq!(table.set_output(top, bottom), Err(BusError::WouldLoop));
        // ...and the send to the removed bus is deleted, so nothing connects `aside` to `top` any more.
        assert!(table.set_output(top, aside).is_ok());
    }

    /// Mixes one block of `frames` stereo frames down to a stereo device, with the value `input` in both sides of the buses at `slots`.
    /// Returns the left side of the output.
    fn mix(buses: &mut Buses, slots: &[u16], input: f32, frames: usize) -> Vec<f32> {
        buses.clear(frames);
        for &slot in slots {
            for sample in buses.input(slot, frames) {
                *sample += input;
            }
        }
        let mut out = vec![0.0; frames * 2];
        buses.mix_down(&mut out, 2, frames);
        out.chunks(2).map(|frame| frame[0]).collect()
    }

    #[test]
    fn buses_are_mixed_down_after_everything_that_feeds_them() {
        // The buses are made in an order that is not the order of the flow.
        // At the end, slot 1 plays into slot 3, and slot 3 plays into slot 2.
        let mut buses = Buses::new();
        for slot in 1..=3 {
            assert!(buses.insert(slot, Bus::new(Some(0))).is_none());
        }
        buses.set_output(1, 3);
        buses.set_output(3, 2);
        buses.set_gain(1, 0.5);
        buses.set_gain(3, 0.5);
        buses.set_gain(2, 0.5);
        // Everything happens inside the same block.
        // Nothing waits for the next block.
        assert_eq!(mix(&mut buses, &[1], 1.0, 4), [0.125; 4]);
        assert_eq!(mix(&mut buses, &[3], 1.0, 4), [0.25; 4]);

        // A send counts in the same way as an output.
        buses.set_output(1, 0);
        buses.set_gain(1, 1.0);
        buses.set_send(1, 3, 1.0);
        // The result is 1 directly, plus 0.25 through bus 3 and bus 2.
        // The gain of bus 1 glides back up during the block, so only the last frame of the block has this result.
        assert_eq!(mix(&mut buses, &[1], 1.0, 4)[3], 1.25);
    }

    #[test]
    fn a_bus_that_was_removed_leaves_the_others_wired_to_its_output() {
        let mut buses = Buses::new();
        assert!(buses.insert(1, Bus::new(Some(0))).is_none());
        assert!(buses.insert(2, Bus::new(Some(1))).is_none());
        assert!(buses.insert(3, Bus::new(Some(0))).is_none());
        buses.set_send(3, 1, 1.0);
        buses.set_gain(1, 0.5);
        assert_eq!(mix(&mut buses, &[2], 1.0, 4), [0.5; 4]);
        assert_eq!(mix(&mut buses, &[3], 1.0, 4), [1.5; 4]);

        let removed = buses.remove(1).expect("there was a bus");
        assert_eq!(removed.output(), Some(0));
        assert!(buses.is_free(1));
        assert_eq!(mix(&mut buses, &[2], 1.0, 4), [1.0; 4]);
        assert_eq!(mix(&mut buses, &[3], 1.0, 4), [1.0; 4], "the send is gone");
        // A voice that is still aimed at the slot plays into the master.
        assert_eq!(mix(&mut buses, &[1], 1.0, 4), [1.0; 4]);

        assert!(buses.remove(0).is_none(), "not the master");
        assert!(buses.remove(1).is_none(), "nor what isn't there");
    }

    #[test]
    fn a_bus_gain_glides_to_its_new_value() {
        let mut buses = Buses::new();
        assert_eq!(mix(&mut buses, &[0], 1.0, 8), [1.0; 8], "no fade in");
        buses.set_gain(0, 0.0);
        assert_eq!(
            mix(&mut buses, &[0], 1.0, 8),
            [0.875, 0.75, 0.625, 0.5, 0.375, 0.25, 0.125, 0.0]
        );
        assert_eq!(mix(&mut buses, &[0], 1.0, 8), [0.0; 8]);

        // A gain that is not a number mutes the bus, in the same way as it mutes a voice.
        buses.set_gain(0, 1.0);
        mix(&mut buses, &[0], 1.0, 8);
        buses.set_gain(0, f32::NAN);
        assert_eq!(mix(&mut buses, &[0], 1.0, 8)[7], 0.0);
    }

    #[test]
    fn a_send_follows_its_bus_fader_and_has_a_gain_of_its_own() {
        let mut buses = Buses::new();
        assert!(buses.insert(1, Bus::new(Some(0))).is_none());
        assert!(buses.insert(2, Bus::new(Some(0))).is_none());
        buses.set_gain(1, 0.5);
        buses.set_send(1, 2, 0.5);
        // The result is 0.5 directly, plus half of 0.5 through bus 2.
        assert_eq!(mix(&mut buses, &[1], 1.0, 4), [0.75; 4]);

        buses.set_send(1, 2, 0.0);
        assert_eq!(mix(&mut buses, &[1], 1.0, 4), [0.6875, 0.625, 0.5625, 0.5]);
        buses.remove_send(1, 2);
        assert_eq!(mix(&mut buses, &[1], 1.0, 4), [0.5; 4]);
    }

    #[test]
    fn a_bus_that_overflows_does_not_make_nan_of_the_mix() {
        // Two buses have sums that are larger than an `f32` can hold, one positive and one negative, and a third bus has something to play.
        // Infinity minus infinity would be NaN, and the sound of the third bus would be lost with it.
        let mut buses = Buses::new();
        for slot in 1..=3 {
            assert!(buses.insert(slot, Bus::new(Some(0))).is_none());
        }
        buses.clear(4);
        for (slot, value) in [(1, f32::MAX), (1, f32::MAX), (2, -f32::MAX), (2, -f32::MAX)] {
            for sample in buses.input(slot, 4) {
                *sample += value;
            }
        }
        for sample in buses.input(3, 4) {
            *sample += 0.25;
        }
        let mut out = vec![0.0; 8];
        buses.mix_down(&mut out, 2, 4);
        assert_eq!(out, [0.25; 8]);

        // The same is true for a bus that is muted while it overflows.
        buses.set_gain(1, 0.0);
        buses.set_gain(2, 0.0);
        for _ in 0..2 {
            buses.clear(4);
            for sample in buses.input(1, 4) {
                *sample = f32::INFINITY;
            }
            for sample in buses.input(3, 4) {
                *sample += 0.25;
            }
            buses.mix_down(&mut out, 2, 4);
        }
        assert_eq!(out, [0.25; 8]);
    }

    #[test]
    fn the_master_limits_its_voices_from_the_start_and_any_bus_can() {
        let mut buses = Buses::new();
        assert_eq!(buses.voice_limit(0), Some(DEFAULT_VOICE_LIMIT as u16));
        assert_eq!(buses.lowest_limit(), Some(DEFAULT_VOICE_LIMIT as u16));
        assert_eq!(Limits::output(&buses, 0), None);

        assert!(buses.insert(1, Bus::new(Some(0))).is_none());
        assert!(buses.insert(2, Bus::new(Some(1))).is_none());
        assert_eq!(buses.voice_limit(2), None, "no limit of its own");
        assert_eq!(Limits::output(&buses, 2), Some(1));
        buses.set_voice_limit(2, Some(4));
        buses.set_voice_limit(0, None);
        assert_eq!(buses.lowest_limit(), Some(4));
        assert_eq!(
            (buses.voice_limit(0), buses.voice_limit(2)),
            (None, Some(4))
        );

        // When a bus is removed, its limit is removed with it.
        buses.remove(2);
        assert_eq!(buses.lowest_limit(), None);
        assert_eq!(buses.voice_limit(2), None);
        assert_eq!(Limits::output(&buses, 2), None);
        // A slot without a bus is not a place where a limit can be set, and not a place where a voice can play.
        buses.set_voice_limit(2, Some(1));
        buses.set_voice_limit(9000, Some(1));
        assert_eq!(buses.lowest_limit(), None);
        assert_eq!(
            (buses.resolve(1), buses.resolve(2), buses.resolve(9000)),
            (1, 0, 0)
        );
    }

    #[test]
    fn the_master_is_laid_out_for_the_device() {
        let mut buses = Buses::new();
        for (channels, expected) in [
            (1, vec![0.5]),
            (2, vec![0.75, 0.25]),
            (6, vec![0.75, 0.25, 0.5, 0.5, 0.5, 0.5]),
        ] {
            buses.clear(3);
            for pair in buses.input(0, 3).chunks_mut(2) {
                pair[0] = 0.75;
                pair[1] = 0.25;
            }
            let mut out = vec![9.0; 3 * channels];
            buses.mix_down(&mut out, channels, 3);
            for frame in out.chunks(channels) {
                assert_eq!(frame, expected, "{channels} channels");
            }
        }
    }

    #[test]
    fn a_bus_takes_one_block_to_stop_and_one_block_to_come_back() {
        let mut flow = Flow::Running;
        let mut seen = Vec::new();
        for held in [false, true, true, true, false, false, true, false, true] {
            flow = flow.next(held);
            seen.push(flow);
        }
        use Flow::{Frozen, Running, Starting, Stopping};
        let expected = [
            Running, Stopping, Frozen, Frozen, Starting, Running, Stopping, Starting, Stopping,
        ];
        assert_eq!(seen, expected);

        // A bus that stops runs for the time that the stop takes, and a frozen bus does not run.
        assert_eq!(Running.span(480, 240), 480);
        assert_eq!(Starting.span(480, 240), 480);
        assert_eq!(Stopping.span(480, 240), 240);
        assert_eq!(Stopping.span(100, 240), 100);
        assert_eq!(Frozen.span(480, 240), 0);
    }

    #[test]
    fn a_gate_lets_through_what_both_of_its_ends_let_through() {
        use Flow::{Frozen, Running, Starting, Stopping};
        let gate = |from, to| Gate {
            from,
            to,
            declick: 4,
        };
        let levels = |gate: Gate| [0, 1, 2, 3, 4, 100].map(|frame| gate.at(frame));

        assert!(gate(Running, Running).is_open());
        assert_eq!(levels(gate(Running, Running)), [1.0; 6]);
        // The sound is at silence on the last frame of a stop, and at its level on the last frame of a start.
        for closing in [gate(Stopping, Running), gate(Running, Stopping)] {
            assert!(!closing.is_open() && !closing.is_shut());
            assert_eq!(levels(closing), [0.75, 0.5, 0.25, 0.0, 0.0, 0.0]);
        }
        for opening in [gate(Starting, Running), gate(Running, Starting)] {
            assert!(!opening.is_open() && !opening.is_shut());
            assert_eq!(levels(opening), [0.25, 0.5, 0.75, 1.0, 1.0, 1.0]);
        }
        // Two ends that stop together, or that start together, also bring the sound down and up.
        assert_eq!(levels(gate(Stopping, Stopping))[3..], [0.0; 3]);
        assert_eq!(levels(gate(Starting, Starting))[3..], [1.0; 3]);
        assert!(levels(gate(Stopping, Stopping))[0] < 0.75);
        // Nothing goes into a frozen bus, and nothing comes out of one.
        for other in [Running, Stopping, Frozen, Starting] {
            for shut in [gate(Frozen, other), gate(other, Frozen)] {
                assert!(shut.is_shut() && !shut.is_open());
                assert_eq!(levels(shut), [0.0; 6]);
            }
        }
        // A stop that takes no time does not divide by zero.
        let at_once = Gate {
            from: Stopping,
            to: Running,
            declick: 0,
        };
        assert_eq!(at_once.at(0), 0.0);
    }

    /// The buses with three more buses: `outer` plays into the master, `inner` plays into `outer`, and `aside` plays into the master and gets a send from `inner`.
    fn nested() -> (Buses, [u16; 3]) {
        let mut buses = Buses::new();
        let [outer, inner, aside] = [1, 2, 3];
        // The inner bus is added first, so that the order of the slots is not the order of the graph.
        assert!(buses.insert(inner, Bus::new(Some(outer))).is_none());
        assert!(buses.insert(outer, Bus::new(Some(0))).is_none());
        assert!(buses.insert(aside, Bus::new(Some(0))).is_none());
        buses.set_send(inner, aside, 1.0);
        (buses, [outer, inner, aside])
    }

    #[test]
    fn a_pause_holds_a_bus_and_all_that_plays_into_it_and_nothing_else() {
        use Flow::{Frozen, Running, Starting, Stopping};
        let (mut buses, [outer, inner, aside]) = nested();
        let flows = |buses: &mut Buses| {
            buses.settle_flows();
            [0, outer, inner, aside].map(|slot| buses.flow(slot))
        };
        assert_eq!(flows(&mut buses), [Running; 4]);

        buses.set_paused(outer, true);
        assert!(buses.is_held(outer) && buses.is_held(inner));
        assert!(!buses.is_held(0) && !buses.is_held(aside));
        // A send does not hold the bus that gets it.
        assert_eq!(flows(&mut buses), [Running, Stopping, Stopping, Running]);
        assert_eq!(flows(&mut buses), [Running, Frozen, Frozen, Running]);

        // The inner bus is also put on pause, and then the pause of the outer bus ends.
        buses.set_paused(inner, true);
        buses.set_paused(outer, false);
        assert!(!buses.is_held(outer) && buses.is_held(inner));
        assert_eq!(flows(&mut buses), [Running, Starting, Frozen, Running]);
        assert_eq!(flows(&mut buses), [Running, Running, Frozen, Running]);
        buses.set_paused(inner, false);
        assert_eq!(flows(&mut buses), [Running, Running, Starting, Running]);

        // A pause of the master holds everything.
        buses.set_paused(0, true);
        assert!(
            [0, outer, inner, aside]
                .iter()
                .all(|&slot| buses.is_held(slot))
        );
        assert_eq!(flows(&mut buses), [Stopping; 4]);
        assert_eq!(flows(&mut buses), [Frozen; 4]);
        // A slot with no bus counts as the master, as it does for a voice.
        assert!(buses.is_held(40));
        assert_eq!(buses.flow(40), Frozen);
        buses.set_paused(0, false);
        assert_eq!(flows(&mut buses), [Starting; 4]);

        // A bus that is moved out from under a paused bus is no longer held, and a bus that takes the slot of a paused bus is not on pause.
        buses.set_paused(outer, true);
        flows(&mut buses);
        flows(&mut buses);
        buses.set_output(inner, 0);
        assert_eq!(flows(&mut buses), [Running, Frozen, Starting, Running]);
        let removed = buses.remove(outer);
        assert!(removed.is_some_and(|bus| bus.paused));
        assert!(buses.insert(outer, Bus::new(Some(0))).is_none());
        assert!(!buses.is_held(outer));
        assert_eq!(flows(&mut buses), [Running; 4]);
    }

    #[test]
    fn a_frozen_bus_is_not_mixed_down_and_keeps_its_gain_where_it_is() {
        let (mut buses, [outer, inner, aside]) = nested();
        let fill = |buses: &mut Buses| {
            buses.clear(8);
            buses.input(inner, 8).fill(0.5);
        };
        let mut out = [9.0f32; 16];
        buses.settle_flows();
        fill(&mut buses);
        buses.mix_down(&mut out, 2, 4);
        // The inner bus is heard through the outer bus, and through the bus that it sends to.
        assert_eq!(out, [1.0; 16]);

        // The gain of the outer bus changes just before the pause: the bus glides to this gain while it stops.
        buses.set_gain(outer, 0.5);
        buses.set_paused(outer, true);
        buses.settle_flows();
        fill(&mut buses);
        buses.mix_down(&mut out, 2, 4);
        let left: Vec<f32> = out.chunks(2).map(|frame| frame[0]).collect();
        assert!(
            left[..4].windows(2).all(|pair| pair[1] < pair[0]),
            "{left:?}"
        );
        assert_eq!(left[3..], [0.0; 5]);

        // While the bus is frozen, a new gain is kept, and it is not reached.
        buses.set_gain(outer, 0.25);
        for _ in 0..3 {
            buses.settle_flows();
            fill(&mut buses);
            buses.mix_down(&mut out, 2, 4);
            assert_eq!(out, [0.0; 16]);
        }
        buses.meter(true);
        buses.settle_flows();
        fill(&mut buses);
        buses.mix_down(&mut out, 2, 4);
        assert_eq!(buses.take_peak(outer as usize), (0.0, 0.0));
        assert_eq!(buses.take_peak(aside as usize), (0.0, 0.0));

        // The bus comes back, and glides from the gain that it had when it stopped to the gain that it was given since.
        buses.set_paused(outer, false);
        buses.settle_flows();
        fill(&mut buses);
        buses.mix_down(&mut out, 2, 4);
        let left: Vec<f32> = out.chunks(2).map(|frame| frame[0]).collect();
        assert!(
            left[..4].windows(2).all(|pair| pair[1] > pair[0]),
            "{left:?}"
        );
        // A quarter of the inner bus through the outer bus, and all of the inner bus through its send.
        assert_eq!(left[3..], [0.625; 5]);
        assert!(buses.take_peak(outer as usize).0 > 0.0);

        // A master that stops, and then a master that is frozen, give silence to the device, whatever the buffer of the device held.
        buses.set_paused(0, true);
        out.fill(9.0);
        buses.settle_flows();
        fill(&mut buses);
        buses.mix_down(&mut out, 2, 4);
        assert!(
            out[..6]
                .iter()
                .all(|&sample| sample > 0.0 && sample < 0.625)
        );
        assert_eq!(out[6..], [0.0; 10]);
        out.fill(9.0);
        buses.settle_flows();
        fill(&mut buses);
        buses.mix_down(&mut out, 2, 4);
        assert_eq!(out, [0.0; 16]);
    }

    #[test]
    fn a_bus_made_under_a_held_bus_is_frozen_from_the_start() {
        use Flow::{Frozen, Running, Starting};
        let (mut buses, [outer, _, _]) = nested();
        buses.set_paused(outer, true);
        // The audio thread has not mixed a block since the pause, and the new bus is already frozen.
        let [under, beside] = [4, 5];
        assert!(buses.insert(under, Bus::new(Some(outer))).is_none());
        assert!(buses.insert(beside, Bus::new(Some(0))).is_none());
        assert_eq!((buses.flow(under), buses.flow(beside)), (Frozen, Running));
        buses.settle_flows();
        assert_eq!((buses.flow(under), buses.flow(beside)), (Frozen, Running));
        buses.set_paused(outer, false);
        buses.settle_flows();
        assert_eq!((buses.flow(under), buses.flow(beside)), (Starting, Running));
    }
}
