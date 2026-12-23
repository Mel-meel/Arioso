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
    pub fn clear(&mut self, frames: usize) {
        for bus in self.slots.iter_mut().flatten() {
            bus.buffer[..frames * 2].fill(0.0);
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
    pub fn mix_down(&mut self, out: &mut [f32], channels: usize, declick: usize) {
        let frames = out.len() / channels;
        for index in 0..self.ordered {
            let slot = self.order[index] as usize;
            // The bus is taken out of the table while it is mixed down, so that the buses that it plays into can be reached.
            let Some(mut bus) = self.slots[slot].take() else {
                continue;
            };
            let gain = Glide::towards(&mut bus.settled_gain, finite_or_zero(bus.gain), declick);
            let samples = &mut bus.buffer[..frames * 2];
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
                    if let Some(target) = self.bus(output) {
                        for (into, sample) in target.buffer.iter_mut().zip(samples.iter()) {
                            *into += sample;
                        }
                    }
                }
                None => {
                    for (frame, pair) in out.chunks_exact_mut(channels).zip(samples.chunks_exact(2))
                    {
                        // Each value is halved before the addition, not after.
                        // The sum of two finite numbers can be an infinity.
                        let mean = 0.5 * pair[0] + 0.5 * pair[1];
                        if channels >= 2 {
                            frame[0] = pair[0];
                            frame[1] = pair[1];
                            frame[2..].fill(mean);
                        } else {
                            frame[0] = mean;
                        }
                    }
                }
            }

            // The sends are done after the gain, because a send follows the fader of its bus.
            for send in &mut bus.sends {
                let gain = Glide::towards(&mut send.settled, finite_or_zero(send.gain), declick);
                let Some(target) = self
                    .slots
                    .get_mut(send.to as usize)
                    .and_then(Option::as_mut)
                else {
                    continue;
                };
                let pairs = target
                    .buffer
                    .chunks_exact_mut(2)
                    .zip(samples.chunks_exact(2));
                for (frame, (into, pair)) in pairs.enumerate() {
                    let gain = gain.at(frame);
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
}
