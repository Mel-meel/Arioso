// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
// If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Effects: what a bus does to the sound that is mixed into the bus, before the bus passes the sound on.
//!
//! Each bus has a chain of effects (see `crate::bus`).
//! The chain runs the effects in order, on the sum of everything that plays into the bus, and *before* the gain of the bus.
//! So when the gain of a bus goes down, the result of its effects also goes down, and this includes the tail of a reverb.
//! A send comes after the gain, so a send carries the processed sound.
//!
//! ```text
//! voices, buses ──> sum ──> effect ──> effect ──> gain ──┬──> output
//!                                                        └──> sends
//! ```
//!
//! The built-in effects are plain values: a [`Filter`], a [`Delay`], a [`Reverb`], a [`Compressor`], a [`Limiter`].
//! Each of these values converts into an [`Effect`].
//! Any other effect is a [`Processor`]: code that the caller writes.
//!
//! Like everywhere in this crate, there are two halves (see `crate::mixer`).
//! The control makes a [`Unit`]: the effect, with all the memory that the effect will ever need, for example the delay lines of a reverb.
//! The control sends the unit to the audio thread.
//! The audio thread runs the unit, and at the end sends the unit back to be dropped.
//! A change of settings is a few numbers that are sent the same way.
//! The unit moves to the new settings over [`GLIDE_SECONDS`], and does not jump to them.
//!
//! # What a chain guarantees
//!
//! - The input of an effect is finite, and the output of the chain is finite too.
//!   The output of an effect can hold a NaN or an infinity, when a [`Processor`] has gone wrong, or when the sound is so loud that the arithmetic overflowed.
//!   In that case the chain silences that block and clears the memory of the effect, because the NaN would otherwise go round in the memory for ever.
//! - No effect keeps computing on numbers that are too small to matter.
//!   Computer processors are many times slower on the very smallest floats ("denormals"), and a tail that decays for ever ends in these floats.
//!   Here, any value under [`SILENCE`] becomes a true zero when it enters each effect.
//!   Each built-in effect does the same to the values that go round inside it.

use std::collections::HashMap;
use std::fmt;
use std::mem::discriminant;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use crate::parameter::Setting;

mod delay;
mod dynamics;
mod filter;
mod reverb;

pub use delay::Delay;
pub use dynamics::{Compressor, Limiter};
pub use filter::{Filter, FilterKind};
pub use reverb::Reverb;

/// The largest number of effects that one bus can have.
pub const MAX_BUS_EFFECTS: usize = 8;

/// The time that a setting of an effect takes to reach a new value.
/// A sudden change of the frequency of a filter, or of the level of an echo, makes a sudden change in the waveform.
/// The listener hears this as a click.
/// When a game changes the setting every frame, the listener hears a buzz ("zipper noise").
/// This time is longer than one frame at 60 frames per second, so that these steps join into one smooth movement.
const GLIDE_SECONDS: f32 = 0.02;

/// A sample smaller than this value is silence.
/// This value is 300 dB below full scale.
/// This value is far under anything that a converter can output, and still far above the floats that slow a computer processor down (around 1e-38).
const SILENCE: f32 = 1e-15;

static NEXT_EFFECT_ID: AtomicU64 = AtomicU64::new(1);

/// Identifies an effect on a bus, from the moment the effect is added until the effect is removed or its bus is removed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct EffectId(u64);

impl EffectId {
    /// One more than the last id.
    /// An effect that is added after another effect has the higher id.
    /// The effects of a bus are also ordered by their ids.
    fn new() -> Self {
        Self(NEXT_EFFECT_ID.fetch_add(1, Ordering::Relaxed))
    }

    /// The number of this id.
    /// The number is never 0.
    pub(crate) fn raw(self) -> u64 {
        self.0
    }

    /// The id that has this number.
    /// This is for a number that does not come from the table (see `crate::remote`), and that names an effect of another engine.
    pub(crate) fn from_raw(raw: u64) -> Self {
        Self(raw)
    }

    /// An id that belongs to no effect, and that is different from the other ids of this kind.
    #[cfg(test)]
    pub(crate) fn for_test(number: u64) -> Self {
        Self(u64::MAX - number)
    }
}

/// A built-in effect and its settings, for [`AudioEngine::add_effect`](crate::AudioEngine::add_effect) and [`AudioEngine::set_effect`](crate::AudioEngine::set_effect).
/// The settings of each kind convert into this type: `Filter::low_pass(800.0).into()`.
///
/// When a setting is outside the range that its field gives, the engine brings the setting inside the range.
/// When a setting is not a number, the engine replaces the setting with its default.
/// A gain (`dry`, `wet`) that is not a finite number counts as 0, like the gain of a voice.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum Effect {
    Filter(Filter),
    Delay(Delay),
    Reverb(Reverb),
    Compressor(Compressor),
    Limiter(Limiter),
}

/// What an effect is, whatever its settings are.
/// A profile says this about the effect (see [`EffectProfile`](crate::EffectProfile)).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EffectKind {
    Filter,
    Delay,
    Reverb,
    Compressor,
    Limiter,
    /// Code that the program provides (see [`Processor`]).
    Custom,
}

/// Every [`EffectKind`], used for the names of the kinds.
pub(crate) const EFFECT_KINDS: [EffectKind; 6] = [
    EffectKind::Filter,
    EffectKind::Delay,
    EffectKind::Reverb,
    EffectKind::Compressor,
    EffectKind::Limiter,
    EffectKind::Custom,
];

impl EffectKind {
    /// The kind of an effect that has the settings `effect`, or of an effect that has no settings because it is code of the program.
    pub(crate) fn of(effect: Option<&Effect>) -> Self {
        match effect {
            Some(Effect::Filter(_)) => EffectKind::Filter,
            Some(Effect::Delay(_)) => EffectKind::Delay,
            Some(Effect::Reverb(_)) => EffectKind::Reverb,
            Some(Effect::Compressor(_)) => EffectKind::Compressor,
            Some(Effect::Limiter(_)) => EffectKind::Limiter,
            None => EffectKind::Custom,
        }
    }

    /// The name of the kind: one word, in lower-case letters.
    pub(crate) fn name(self) -> &'static str {
        match self {
            EffectKind::Filter => "filter",
            EffectKind::Delay => "delay",
            EffectKind::Reverb => "reverb",
            EffectKind::Compressor => "compressor",
            EffectKind::Limiter => "limiter",
            EffectKind::Custom => "custom",
        }
    }
}

impl fmt::Display for EffectKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// The time that one effect of a chain took for the buffer that is being filled, for the code that measures (see `crate::profile`).
/// It holds which effect, as the number of its id, or 0 where there is no effect.
/// It also holds the time, in nanoseconds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) struct EffectCost {
    pub id: u64,
    pub nanos: u64,
}

impl From<Filter> for Effect {
    fn from(filter: Filter) -> Self {
        Effect::Filter(filter)
    }
}

impl From<Delay> for Effect {
    fn from(delay: Delay) -> Self {
        Effect::Delay(delay)
    }
}

impl From<Reverb> for Effect {
    fn from(reverb: Reverb) -> Self {
        Effect::Reverb(reverb)
    }
}

impl From<Compressor> for Effect {
    fn from(compressor: Compressor) -> Self {
        Effect::Compressor(compressor)
    }
}

impl From<Limiter> for Effect {
    fn from(limiter: Limiter) -> Self {
        Effect::Limiter(limiter)
    }
}

/// An effect that the caller writes, for [`AudioEngine::add_custom_effect`](crate::AudioEngine::add_custom_effect).
///
/// The effect runs on the audio thread, inside the callback of the device.
/// The effect must follow the same rules as the audio thread: no lock, no allocation, and nothing that waits for anything.
/// If the effect is late one time, the listener hears a crackle.
/// The effect manages its own settings: for example, with atomics that it shares with the code that sets them.
pub trait Processor: Send + 'static {
    /// Processes `frames` in place: stereo frames, left then right, at the sample rate of the device ([`AudioEngine::device_sample_rate`](crate::AudioEngine::device_sample_rate)).
    /// The number of frames can be any number from one call to the next, and is a few thousand at most.
    ///
    /// The input is always finite, and never holds a number that is too small to matter: such a number comes in as a true zero.
    /// If the processor returns a NaN or an infinity, the engine silences the whole block and calls [`Processor::reset`].
    fn process(&mut self, frames: &mut [f32]);

    /// Forgets the sound that the effect has heard so far: a delay line is emptied, the memory of a filter is cleared.
    /// The engine calls this after the effect has been switched off, so that no old sound is heard when the effect is switched back on.
    /// The engine also calls this after a block whose output was not finite.
    fn reset(&mut self) {}
}

/// The reason why a request about an effect was refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EffectError {
    /// The bus does not exist: the bus was removed, or the id belongs to another engine.
    UnknownBus,
    /// The effect does not exist: the effect was removed, or its bus was removed.
    UnknownEffect,
    /// The bus already has [`MAX_BUS_EFFECTS`] effects.
    TooManyEffects,
    /// The settings are for another kind of effect: the settings of a reverb for a filter, or any settings at all for a [`Processor`].
    WrongKind,
}

impl fmt::Display for EffectError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            EffectError::UnknownBus => write!(f, "no such bus"),
            EffectError::UnknownEffect => write!(f, "no such effect"),
            EffectError::TooManyEffects => {
                write!(f, "the bus has {MAX_BUS_EFFECTS} effects already")
            }
            EffectError::WrongKind => write!(f, "settings of another kind of effect"),
        }
    }
}

impl std::error::Error for EffectError {}

/// `value` brought inside `low..=high`, or `otherwise` if `value` is not a number.
fn within(value: f32, low: f32, high: f32, otherwise: f32) -> f32 {
    if value.is_nan() {
        otherwise
    } else {
        value.clamp(low, high)
    }
}

/// `value` brought inside the range that `setting` allows (see [`Setting::range`]), or `otherwise` if `value` is not a number.
fn kept(setting: Setting, value: f32, otherwise: f32) -> f32 {
    let (low, high) = setting.range();
    within(value, low, high, otherwise)
}

/// `value`, or 0 if `value` is a NaN or an infinity.
fn finite_or_zero(value: f32) -> f32 {
    if value.is_finite() { value } else { 0.0 }
}

/// The gain that is equal to `db` decibels.
fn db_to_gain(db: f32) -> f32 {
    10f32.powf(db / 20.0)
}

/// The number of frames in [`GLIDE_SECONDS`].
fn glide_frames(sample_rate: f32) -> u32 {
    ((sample_rate * GLIDE_SECONDS) as u32).max(1)
}

/// `value`, or a true zero if `value` is too small to matter (or is a NaN).
fn settle(value: f32) -> f32 {
    if value.abs() >= SILENCE { value } else { 0.0 }
}

/// Whether `samples` holds no NaN and no infinity.
/// The function looks at every sample and never stops early: the compiler can make such a loop handle several samples at a time.
fn all_finite(samples: &[f32]) -> bool {
    samples
        .iter()
        .fold(true, |finite, sample| finite & sample.is_finite())
}

/// A setting that moves to a new value in a straight line, one frame at a time.
#[derive(Clone, Copy)]
struct Ramp {
    value: f32,
    target: f32,
    step: f32,
    /// The number of frames left before the value reaches `target`.
    left: u32,
}

impl Ramp {
    /// A ramp that already rests at `value`.
    fn at(value: f32) -> Self {
        Self {
            value,
            target: value,
            step: 0.0,
            left: 0,
        }
    }

    /// Starts to move towards `target`, to reach it in `frames` frames.
    fn set(&mut self, target: f32, frames: u32) {
        if target == self.target {
            return;
        }
        self.target = target;
        self.left = frames;
        if frames == 0 {
            self.value = target;
        } else {
            self.step = (target - self.value) / frames as f32;
        }
    }

    /// The value for the next frame.
    fn advance(&mut self) -> f32 {
        if self.left > 0 {
            self.left -= 1;
            self.value = if self.left == 0 {
                self.target
            } else {
                self.value + self.step
            };
        }
        self.value
    }

    fn is_gliding(&self) -> bool {
        self.left > 0
    }

    /// Puts the value at the target at once.
    fn snap(&mut self) {
        self.value = self.target;
        self.left = 0;
    }
}

/// The part that makes the sound of an effect: one of the built-in effects with its memory, or the code of the caller.
// The large variants are not put in separate boxes, because a whole unit is always in a box.
#[allow(clippy::large_enum_variant)]
enum Dsp {
    Filter(filter::State),
    Delay(delay::State),
    Reverb(reverb::State),
    Compressor(dynamics::CompressorState),
    Limiter(dynamics::LimiterState),
    Custom(Box<dyn Processor>),
}

impl Dsp {
    fn new(effect: &Effect, sample_rate: f32) -> Self {
        match effect {
            Effect::Filter(filter) => Dsp::Filter(filter::State::new(filter, sample_rate)),
            Effect::Delay(delay) => Dsp::Delay(delay::State::new(delay, sample_rate)),
            Effect::Reverb(reverb) => Dsp::Reverb(reverb::State::new(reverb, sample_rate)),
            Effect::Compressor(compressor) => {
                Dsp::Compressor(dynamics::CompressorState::new(compressor, sample_rate))
            }
            Effect::Limiter(limiter) => {
                Dsp::Limiter(dynamics::LimiterState::new(limiter, sample_rate))
            }
        }
    }

    fn set(&mut self, effect: &Effect) {
        match (self, effect) {
            (Dsp::Filter(state), Effect::Filter(filter)) => state.set(filter),
            (Dsp::Delay(state), Effect::Delay(delay)) => state.set(delay),
            (Dsp::Reverb(state), Effect::Reverb(reverb)) => state.set(reverb),
            (Dsp::Compressor(state), Effect::Compressor(compressor)) => state.set(compressor),
            (Dsp::Limiter(state), Effect::Limiter(limiter)) => state.set(limiter),
            // These are settings of another kind.
            // The control has already refused them (see `EffectTable::check`).
            _ => {}
        }
    }

    fn process(&mut self, samples: &mut [f32]) {
        match self {
            Dsp::Filter(state) => state.process(samples),
            Dsp::Delay(state) => state.process(samples),
            Dsp::Reverb(state) => state.process(samples),
            Dsp::Compressor(state) => state.process(samples),
            Dsp::Limiter(state) => state.process(samples),
            Dsp::Custom(processor) => processor.process(samples),
        }
    }

    /// Sets every setting to the value that it was moving towards, without the glide.
    fn arrive(&mut self) {
        match self {
            Dsp::Filter(state) => state.arrive(),
            Dsp::Delay(state) => state.arrive(),
            Dsp::Reverb(state) => state.arrive(),
            Dsp::Compressor(state) => state.arrive(),
            // These two kinds have no setting that glides.
            Dsp::Limiter(_) | Dsp::Custom(_) => {}
        }
    }

    fn reset(&mut self) {
        match self {
            Dsp::Filter(state) => state.reset(),
            Dsp::Delay(state) => state.reset(),
            Dsp::Reverb(state) => state.reset(),
            Dsp::Compressor(state) => state.reset(),
            Dsp::Limiter(state) => state.reset(),
            Dsp::Custom(processor) => processor.reset(),
        }
    }
}

/// One effect as the audio thread holds it.
/// The control makes the unit, so the control allocates the memory of the unit.
/// The control also frees this memory, after the unit has been sent back.
pub(crate) struct Unit {
    id: EffectId,
    dsp: Dsp,
    /// Whether the effect is switched on.
    enabled: bool,
    /// How much of the effect was in the sound at the end of the previous block: 1 when the effect is switched on, 0 when the effect is switched off.
    /// At 0 the effect is not run at all.
    level: f32,
}

impl Unit {
    /// Makes a built-in effect, for a device at `sample_rate`.
    pub fn new(id: EffectId, effect: &Effect, sample_rate: u32) -> Self {
        Self::with(id, Dsp::new(effect, sample_rate.max(1) as f32))
    }

    /// Makes an effect from the code of the caller.
    pub fn custom(id: EffectId, processor: Box<dyn Processor>) -> Self {
        Self::with(id, Dsp::Custom(processor))
    }

    fn with(id: EffectId, dsp: Dsp) -> Self {
        Self {
            id,
            dsp,
            enabled: true,
            level: 1.0,
        }
    }

    /// Whether there is nothing to run: the effect is switched off, and has faded out.
    fn is_idle(&self) -> bool {
        !self.enabled && self.level == 0.0
    }

    /// Runs the effect on `samples`, stereo frames, in place.
    /// `spare` has the same length, and the effect uses it as working space.
    /// When the effect is switched on or off, the effect fades in or out over `declick` frames and does not start or stop at once.
    /// Do not call this for a unit that is idle: an idle unit must not be run at all.
    fn process(&mut self, samples: &mut [f32], spare: &mut [f32], declick: usize) {
        let target = if self.enabled { 1.0 } else { 0.0 };
        let fading = self.level != target;
        if fading {
            spare.copy_from_slice(samples);
        }
        self.dsp.process(samples);
        if fading {
            // A fade from the sound as it came to the sound as the effect leaves it, or the other way.
            let from = self.level;
            let frames = samples.chunks_exact_mut(2).zip(spare.chunks_exact(2));
            for (frame, (wet, dry)) in frames.enumerate() {
                let along = ((frame + 1) as f32 / declick.max(1) as f32).min(1.0);
                let level = from + (target - from) * along;
                wet[0] = dry[0] * (1.0 - level) + wet[0] * level;
                wet[1] = dry[1] * (1.0 - level) + wet[1] * level;
            }
            self.level = target;
        }
        if !all_finite(samples) {
            samples.fill(0.0);
            self.dsp.reset();
        } else if self.is_idle() {
            // No old sound of the effect stays for the time when the effect is switched back on.
            self.dsp.reset();
        }
    }
}

/// The effects of one bus, as the audio thread holds them, in the order in which they run.
/// Nothing here allocates or frees memory: a whole unit arrives from the control, and a whole unit goes back.
pub(crate) struct Chain {
    /// There is room for [`MAX_BUS_EFFECTS`] from the start.
    /// Each unit stays in the box that it came in.
    /// To take the unit out would free the box, here on the audio thread.
    #[allow(clippy::vec_box)]
    units: Vec<Box<Unit>>,
}

impl Chain {
    pub fn new() -> Self {
        Self {
            units: Vec::with_capacity(MAX_BUS_EFFECTS),
        }
    }

    /// Adds `unit` after the other units.
    /// Returns `unit` if there is no room, so that the caller can send it back.
    pub fn add(&mut self, unit: Box<Unit>) -> Option<Box<Unit>> {
        // The unit goes into the room that the chain was made with, or it does not go in at all, because growing would allocate.
        if self.units.len() < self.units.capacity() {
            self.units.push(unit);
            None
        } else {
            Some(unit)
        }
    }

    /// Takes the effect `id` out, if it is in the chain.
    pub fn remove(&mut self, id: EffectId) -> Option<Box<Unit>> {
        let index = self.units.iter().position(|unit| unit.id == id)?;
        Some(self.units.remove(index))
    }

    fn unit(&mut self, id: EffectId) -> Option<&mut Unit> {
        self.units
            .iter_mut()
            .map(|unit| &mut **unit)
            .find(|unit| unit.id == id)
    }

    /// Gives the effect `id` new settings.
    /// The effect moves to the new settings.
    /// If the effect is switched off, the effect has the new settings from the moment it is switched back on.
    /// A glide whose start nobody heard would be a sweep that nobody asked for.
    pub fn set(&mut self, id: EffectId, effect: &Effect) {
        if let Some(unit) = self.unit(id) {
            unit.dsp.set(effect);
            if unit.is_idle() {
                unit.dsp.arrive();
            }
        }
    }

    /// Switches the effect `id` on or off.
    pub fn set_enabled(&mut self, id: EffectId, enabled: bool) {
        if let Some(unit) = self.unit(id) {
            unit.enabled = enabled;
        }
    }

    /// Runs the effects in order on `samples`, stereo frames, in place.
    /// `spare` is at least as long as `samples`, and the effects use it as working space.
    /// `declick` is the number of frames that an effect takes to fade in or to fade out.
    ///
    /// With `costs`, the chain measures the time of each effect.
    /// The chain adds the time of an effect to the entry for the place that the effect has in the chain.
    /// If that entry held the time of another effect, the chain starts the entry again.
    pub fn process(
        &mut self,
        samples: &mut [f32],
        spare: &mut [f32],
        declick: usize,
        mut costs: Option<&mut [EffectCost; MAX_BUS_EFFECTS]>,
    ) {
        if let Some(costs) = costs.as_deref_mut() {
            // This says which time belongs to which effect: each effect in its place, and no effect in the places after the last one.
            // The chain says this even when it has nothing to do: such a chain takes no time, but it exists.
            for (place, cost) in costs.iter_mut().enumerate() {
                let id = self.units.get(place).map_or(0, |unit| unit.id.raw());
                if cost.id != id {
                    *cost = EffectCost { id, nanos: 0 };
                }
            }
        }
        if self.units.iter().all(|unit| unit.is_idle()) {
            return;
        }
        let spare = &mut spare[..samples.len()];
        let busy = self.units.iter_mut().enumerate();
        for (place, unit) in busy.filter(|(_, unit)| !unit.is_idle()) {
            let started = costs.is_some().then(Instant::now);
            // Everything that plays into a bus is finite, but the sum may not be finite (see `crate::bus`).
            // The sum may also hold numbers that are too small to matter, like the output that the effect before this one left as it rang down.
            for sample in samples.iter_mut() {
                *sample = settle(*sample).clamp(-f32::MAX, f32::MAX);
            }
            unit.process(samples, spare, declick);
            if let (Some(costs), Some(started)) = (costs.as_deref_mut(), started) {
                costs[place].nanos += started.elapsed().as_nanos() as u64;
            }
        }
    }
}

/// The effects that exist, as the control knows them.
/// The table holds enough to give out ids, and to refuse requests that make no sense before anything is sent to the audio thread.
pub(crate) struct EffectTable {
    entries: HashMap<EffectId, Entry>,
}

struct Entry {
    /// The slot of the bus that the effect is on.
    bus: u16,
    /// Whether the effect is switched on.
    enabled: bool,
    /// The settings that the effect was last given directly.
    /// These settings tell what kind of [`Effect`] it is.
    /// `None` for a [`Processor`].
    settings: Option<Effect>,
}

impl EffectTable {
    pub fn new() -> Self {
        Self {
            entries: HashMap::new(),
        }
    }

    /// Records an effect on the bus in slot `bus`: an effect with the settings `effect`, or a [`Processor`] for `None`.
    /// Returns the id of the effect.
    pub fn add(&mut self, bus: u16, effect: Option<&Effect>) -> Result<EffectId, EffectError> {
        let on_the_bus = self.entries.values().filter(|e| e.bus == bus).count();
        if on_the_bus >= MAX_BUS_EFFECTS {
            return Err(EffectError::TooManyEffects);
        }
        let id = EffectId::new();
        let settings = effect.copied();
        let entry = Entry {
            bus,
            enabled: true,
            settings,
        };
        self.entries.insert(id, entry);
        Ok(id)
    }

    /// The effects on the bus in `slot`, in the order in which they run, which is the order in which they were added.
    /// Each effect comes with its kind and with whether it is switched on.
    pub fn on(&self, slot: u16) -> Vec<(EffectId, EffectKind, bool)> {
        let mut on_it: Vec<(EffectId, EffectKind, bool)> = self
            .entries
            .iter()
            .filter(|(_, entry)| entry.bus == slot)
            .map(|(&id, entry)| (id, EffectKind::of(entry.settings.as_ref()), entry.enabled))
            .collect();
        on_it.sort_by_key(|&(id, ..)| id);
        on_it
    }

    /// Records that the effect `id` is switched on, or switched off.
    /// Returns the slot of the bus that the effect is on.
    pub fn set_enabled(&mut self, id: EffectId, enabled: bool) -> Result<u16, EffectError> {
        let entry = self
            .entries
            .get_mut(&id)
            .ok_or(EffectError::UnknownEffect)?;
        entry.enabled = enabled;
        Ok(entry.bus)
    }

    /// The slot of the bus that the effect `id` is on.
    pub fn bus_of(&self, id: EffectId) -> Result<u16, EffectError> {
        self.entries
            .get(&id)
            .map(|entry| entry.bus)
            .ok_or(EffectError::UnknownEffect)
    }

    /// The slot of the bus that the effect `id` is on, if `effect` holds settings for that kind of effect.
    pub fn check(&self, id: EffectId, effect: &Effect) -> Result<u16, EffectError> {
        let entry = self.entries.get(&id).ok_or(EffectError::UnknownEffect)?;
        if entry.settings.as_ref().map(discriminant) == Some(discriminant(effect)) {
            Ok(entry.bus)
        } else {
            Err(EffectError::WrongKind)
        }
    }

    /// Records `effect` as the settings of the effect `id`, under the conditions of [`EffectTable::check`].
    pub fn set(&mut self, id: EffectId, effect: Effect) -> Result<u16, EffectError> {
        let bus = self.check(id, &effect)?;
        if let Some(entry) = self.entries.get_mut(&id) {
            entry.settings = Some(effect);
        }
        Ok(bus)
    }

    /// The settings that the effect `id` was last given directly.
    /// `None` for a [`Processor`], which has no settings, and for an effect that does not exist.
    pub fn settings(&self, id: EffectId) -> Option<Effect> {
        self.entries.get(&id)?.settings
    }

    /// Forgets the effect `id`.
    /// Returns the slot of the bus that the effect was on.
    pub fn remove(&mut self, id: EffectId) -> Result<u16, EffectError> {
        self.entries
            .remove(&id)
            .map(|entry| entry.bus)
            .ok_or(EffectError::UnknownEffect)
    }

    /// Forgets every effect of the bus in slot `bus`.
    /// This bus is being removed, and its effects are removed with it.
    pub fn remove_bus(&mut self, bus: u16) {
        self.entries.retain(|_, entry| entry.bus != bus);
    }
}

#[cfg(test)]
pub(crate) mod testing {
    //! Processors that are so simple that their output is known in advance.

    use super::Processor;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// Adds a constant to every sample.
    pub struct Offset(pub f32);

    impl Processor for Offset {
        fn process(&mut self, frames: &mut [f32]) {
            for sample in frames {
                *sample += self.0;
            }
        }
    }

    /// Multiplies every sample by a constant.
    pub struct Times(pub f32);

    impl Processor for Times {
        fn process(&mut self, frames: &mut [f32]) {
            for sample in frames {
                *sample *= self.0;
            }
        }
    }

    /// Counts what is done to it, and can be told to fail.
    #[derive(Clone, Default)]
    pub struct Watch {
        /// The number of blocks that it has processed.
        pub blocks: Arc<AtomicUsize>,
        /// The number of times that it has been reset.
        pub resets: Arc<AtomicUsize>,
        /// The number of blocks that must still come out as NaN.
        pub poisoned: Arc<AtomicUsize>,
    }

    impl Processor for Watch {
        fn process(&mut self, frames: &mut [f32]) {
            self.blocks.fetch_add(1, Ordering::Relaxed);
            if self.poisoned.load(Ordering::Relaxed) > 0 {
                self.poisoned.fetch_sub(1, Ordering::Relaxed);
                frames[frames.len() / 2] = f32::NAN;
            }
        }

        fn reset(&mut self) {
            self.resets.fetch_add(1, Ordering::Relaxed);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::testing::{Offset, Times, Watch};
    use super::*;

    fn custom(processor: impl Processor) -> (EffectId, Box<Unit>) {
        let id = EffectId::new();
        (id, Box::new(Unit::custom(id, Box::new(processor))))
    }

    /// Runs `chain` on one block where every sample is `value`.
    /// Returns the left side of the output.
    fn run(chain: &mut Chain, value: f32, frames: usize) -> Vec<f32> {
        let mut samples = vec![value; frames * 2];
        let mut spare = vec![0.0; frames * 2 + 6];
        chain.process(&mut samples, &mut spare, frames, None);
        samples.chunks(2).map(|frame| frame[0]).collect()
    }

    #[test]
    fn a_ramp_reaches_its_target_exactly_and_stays_there() {
        let mut ramp = Ramp::at(1.0);
        assert_eq!(ramp.advance(), 1.0);
        ramp.set(0.0, 4);
        assert!(ramp.is_gliding());
        let values: Vec<f32> = (0..6).map(|_| ramp.advance()).collect();
        assert_eq!(values, [0.75, 0.5, 0.25, 0.0, 0.0, 0.0]);
        assert!(!ramp.is_gliding());

        // One third of the way is not an exact float, but the last step still lands exactly on the target.
        ramp.set(0.1, 3);
        ramp.advance();
        ramp.advance();
        assert_eq!(ramp.advance(), 0.1);

        ramp.set(5.0, 100);
        ramp.snap();
        assert_eq!(ramp.advance(), 5.0);
        ramp.set(7.0, 0);
        assert_eq!(ramp.advance(), 7.0);
    }

    #[test]
    fn effects_run_in_the_order_they_were_added() {
        let mut chain = Chain::new();
        assert!(chain.add(custom(Offset(1.0)).1).is_none());
        assert!(chain.add(custom(Times(2.0)).1).is_none());
        assert_eq!(run(&mut chain, 0.5, 4), [3.0; 4]);

        let mut chain = Chain::new();
        assert!(chain.add(custom(Times(2.0)).1).is_none());
        assert!(chain.add(custom(Offset(1.0)).1).is_none());
        assert_eq!(run(&mut chain, 0.5, 4), [2.0; 4]);
    }

    #[test]
    fn a_chain_holds_only_so_many_effects_and_hands_back_the_rest() {
        let mut chain = Chain::new();
        let mut ids = Vec::new();
        for _ in 0..MAX_BUS_EFFECTS {
            let (id, unit) = custom(Offset(1.0));
            assert!(chain.add(unit).is_none());
            ids.push(id);
        }
        let (extra, unit) = custom(Offset(100.0));
        let back = chain.add(unit).expect("no room for a ninth");
        assert_eq!(back.id, extra);
        assert_eq!(run(&mut chain, 0.0, 2), [MAX_BUS_EFFECTS as f32; 2]);

        // A unit that is taken out is also handed back, and the other units move up to fill its place.
        assert_eq!(chain.remove(ids[3]).map(|unit| unit.id), Some(ids[3]));
        assert!(chain.remove(ids[3]).is_none());
        assert_eq!(run(&mut chain, 0.0, 2), [MAX_BUS_EFFECTS as f32 - 1.0; 2]);
        assert!(chain.add(back).is_none());
    }

    #[test]
    fn a_chain_that_is_timed_says_how_long_each_of_its_effects_took() {
        // A processor that takes some time, so that there is a time to report.
        struct Slow;
        impl Processor for Slow {
            fn process(&mut self, _: &mut [f32]) {
                std::thread::sleep(std::time::Duration::from_millis(3));
            }
        }
        let mut chain = Chain::new();
        let (quick, unit) = custom(Offset(1.0));
        chain.add(unit);
        let (slow, unit) = custom(Slow);
        chain.add(unit);
        let (off, unit) = custom(Offset(1.0));
        chain.add(unit);
        chain.set_enabled(off, false);
        let run_timed = |chain: &mut Chain, costs: &mut [EffectCost; MAX_BUS_EFFECTS]| {
            let mut samples = [0.0; 4];
            chain.process(&mut samples, &mut [0.0; 4], 2, Some(costs));
        };

        // Each effect is in its place, by the number of its id, and there is no effect after the last one.
        let mut costs = [EffectCost::default(); MAX_BUS_EFFECTS];
        run_timed(&mut chain, &mut costs);
        let ids: Vec<u64> = costs.iter().map(|cost| cost.id).collect();
        assert_eq!(ids[..3], [quick.raw(), slow.raw(), off.raw()]);
        assert!(ids[3..].iter().all(|&id| id == 0));
        // (The time is not less than the time that the processor slept.)
        // (How much more depends on the machine, and this test says nothing about it.)
        let three_ms = 3_000_000;
        assert!(costs[0].nanos > 0, "{costs:?}");
        assert!(costs[1].nanos >= three_ms, "{costs:?}");
        // (The effect is switched off, but it fades out over this block, so it ran.)
        run_timed(&mut chain, &mut costs);
        // When the chain runs again, the times add up.
        // An effect that is no longer run, because it is off and faded out, is still in its place and takes no more time.
        let resting = costs[2].nanos;
        run_timed(&mut chain, &mut costs);
        assert!(costs[1].nanos >= 3 * three_ms, "{costs:?}");
        assert_eq!(
            costs[2],
            EffectCost {
                id: off.raw(),
                nanos: resting
            }
        );

        // An effect that rests before an effect that runs keeps its place.
        // The time of the effect that runs stays its own time.
        chain.set_enabled(quick, false);
        run_timed(&mut chain, &mut costs);
        run_timed(&mut chain, &mut costs);
        let (resting, before) = (costs[0].nanos, costs[1].nanos);
        run_timed(&mut chain, &mut costs);
        assert_eq!(costs[0].nanos, resting, "{costs:?}");
        assert!(costs[1].nanos >= before + three_ms, "{costs:?}");

        // When one effect is taken out, the other effects move up.
        // A place that now has another effect starts again from zero.
        chain.remove(quick);
        run_timed(&mut chain, &mut costs);
        let ids: Vec<u64> = costs.iter().map(|cost| cost.id).collect();
        assert_eq!(ids[..3], [slow.raw(), off.raw(), 0]);
        assert!(costs[0].nanos >= three_ms, "{costs:?}");
        assert_eq!((costs[1].nanos, costs[2].nanos), (0, 0));
        // A chain that has nothing left to run still reports that it has nothing to run.
        chain.remove(slow);
        let mut costs = [EffectCost { id: 77, nanos: 5 }; MAX_BUS_EFFECTS];
        run_timed(&mut chain, &mut costs);
        assert_eq!(
            costs[0],
            EffectCost {
                id: off.raw(),
                nanos: 0
            }
        );
        assert!(costs[1..].iter().all(|cost| *cost == EffectCost::default()));

        // The output is the same with timing and without timing.
        let mut timed = Chain::new();
        let mut plain = Chain::new();
        for chain in [&mut timed, &mut plain] {
            chain.add(custom(Offset(0.25)).1);
            chain.add(custom(Times(3.0)).1);
        }
        let (mut a, mut b) = ([1.0, -1.0, 0.5, 0.0], [1.0, -1.0, 0.5, 0.0]);
        let mut costs = [EffectCost::default(); MAX_BUS_EFFECTS];
        timed.process(&mut a, &mut [0.0; 4], 2, Some(&mut costs));
        plain.process(&mut b, &mut [0.0; 4], 2, None);
        assert_eq!(a, b);
        assert_eq!(a, [3.75, -2.25, 2.25, 0.75]);
    }

    #[test]
    fn the_table_knows_the_effects_of_a_bus_in_the_order_they_run_in() {
        let mut table = EffectTable::new();
        let reverb = table.add(3, Some(&Reverb::default().into())).unwrap();
        let elsewhere = table.add(5, Some(&Delay::default().into())).unwrap();
        let custom = table.add(3, None).unwrap();
        let filter = table.add(3, Some(&Filter::low_pass(900.0).into())).unwrap();
        assert_eq!(
            table.on(3),
            [
                (reverb, EffectKind::Reverb, true),
                (custom, EffectKind::Custom, true),
                (filter, EffectKind::Filter, true),
            ]
        );
        assert_eq!(table.on(5), [(elsewhere, EffectKind::Delay, true)]);
        assert!(table.on(4).is_empty());
        // When the effect is switched off, the table says so.
        // An effect that does not exist cannot be switched off.
        assert_eq!(table.set_enabled(custom, false), Ok(3));
        assert_eq!(table.on(3)[1], (custom, EffectKind::Custom, false));
        assert_eq!(table.set_enabled(custom, true), Ok(3));
        assert!(table.on(3).iter().all(|&(.., enabled)| enabled));
        table.remove(reverb).unwrap();
        assert_eq!(
            table.set_enabled(reverb, false),
            Err(EffectError::UnknownEffect)
        );
        assert_eq!(table.on(3).len(), 2);

        // Every kind has its own name, and no two kinds have the same name.
        let names: Vec<String> = EFFECT_KINDS.iter().map(ToString::to_string).collect();
        assert_eq!(
            names,
            [
                "filter",
                "delay",
                "reverb",
                "compressor",
                "limiter",
                "custom"
            ]
        );
        let settings: [Effect; 5] = [
            Filter::low_pass(900.0).into(),
            Delay::default().into(),
            Reverb::default().into(),
            Compressor::default().into(),
            Limiter::default().into(),
        ];
        for (effect, kind) in settings.iter().zip(EFFECT_KINDS) {
            assert_eq!(EffectKind::of(Some(effect)), kind);
        }
        assert_eq!(EffectKind::of(None), EffectKind::Custom);
    }

    #[test]
    fn what_an_effect_is_given_is_finite_and_never_too_small_to_matter() {
        // An effect that would make a NaN from an infinity, if it received one: infinity times zero.
        let mut chain = Chain::new();
        chain.add(custom(Times(0.0)).1);
        let mut samples = [f32::INFINITY, f32::NEG_INFINITY, f32::NAN, 1.0];
        chain.process(&mut samples, &mut [0.0; 4], 2, None);
        assert_eq!(samples, [0.0; 4]);

        let mut chain = Chain::new();
        chain.add(custom(Times(1.0)).1);
        let mut samples = [
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            1e-20,
            -1e-30,
            0.5,
        ];
        chain.process(&mut samples, &mut [0.0; 6], 3, None);
        assert_eq!(samples, [f32::MAX, -f32::MAX, 0.0, 0.0, 0.0, 0.5]);

        // The same is true between one effect and the next effect.
        // When the first effect leaves a value that is too small to matter, the second effect receives silence, even if the second effect would make this value large.
        let mut chain = Chain::new();
        chain.add(custom(Times(1e-20)).1);
        chain.add(custom(Times(1e20)).1);
        let mut samples = [1.0, -1.0];
        chain.process(&mut samples, &mut [0.0; 2], 1, None);
        assert_eq!(samples, [0.0; 2]);

        // A chain with no effect in it leaves all of this work to the bus.
        let mut samples = [f32::INFINITY, 1e-20];
        Chain::new().process(&mut samples, &mut [0.0; 2], 1, None);
        assert_eq!(samples, [f32::INFINITY, 1e-20]);
    }

    #[test]
    fn an_effect_that_puts_out_a_nan_is_silenced_for_the_block_and_reset() {
        let watch = Watch::default();
        let mut chain = Chain::new();
        chain.add(custom(watch.clone()).1);
        // After it in the chain, an effect that must never receive the NaN.
        chain.add(custom(Offset(0.25)).1);

        assert_eq!(run(&mut chain, 0.5, 8), [0.75; 8]);
        watch.poisoned.store(1, Ordering::Relaxed);
        assert_eq!(
            run(&mut chain, 0.5, 8),
            [0.25; 8],
            "silence, then the offset"
        );
        assert_eq!(watch.resets.load(Ordering::Relaxed), 1);
        assert_eq!(
            run(&mut chain, 0.5, 8),
            [0.75; 8],
            "and back the block after"
        );
        assert_eq!(watch.resets.load(Ordering::Relaxed), 1);
    }

    /// The largest jump from one sample to the next in `signal`, where `before` is the sample before the first one.
    fn largest_step(before: f32, signal: &[f32]) -> f32 {
        let mut previous = before;
        let mut largest = 0.0f32;
        for &sample in signal {
            largest = largest.max((sample - previous).abs());
            previous = sample;
        }
        largest
    }

    #[test]
    fn an_effect_switched_off_fades_out_is_reset_and_is_no_longer_run() {
        let watch = Watch::default();
        let mut chain = Chain::new();
        let (offset, unit) = custom(Offset(1.0));
        chain.add(unit);
        let (watched, unit) = custom(watch.clone());
        chain.add(unit);
        assert_eq!(run(&mut chain, 0.5, 100), [1.5; 100]);

        chain.set_enabled(offset, false);
        chain.set_enabled(watched, false);
        let out = run(&mut chain, 0.5, 100);
        assert!(largest_step(1.5, &out) <= 0.0101, "no jump on the way out");
        assert_eq!(out[99], 0.5);
        assert_eq!(watch.blocks.load(Ordering::Relaxed), 2);
        assert_eq!(watch.resets.load(Ordering::Relaxed), 1);

        // Off: the sound passes through unchanged, and nothing is run.
        assert_eq!(run(&mut chain, 0.5, 100), [0.5; 100]);
        assert_eq!(watch.blocks.load(Ordering::Relaxed), 2);
        // The sound is so unchanged that even the guard of the bus is not run.
        let mut samples = [1e-20; 4];
        chain.process(&mut samples, &mut [0.0; 4], 2, None);
        assert_eq!(samples, [1e-20; 4]);

        chain.set_enabled(offset, true);
        let out = run(&mut chain, 0.5, 100);
        assert!(largest_step(0.5, &out) <= 0.0101, "nor on the way back in");
        assert_eq!(out[99], 1.5);
        assert_eq!(
            watch.blocks.load(Ordering::Relaxed),
            2,
            "the other is still off"
        );
    }

    #[test]
    fn settings_reach_the_effect_they_are_for_and_no_other_kind() {
        let delay = Delay {
            time: 0.001,
            feedback: 0.0,
            dry: 0.0,
            wet: 1.0,
        };
        let id = EffectId::new();
        let mut chain = Chain::new();
        chain.add(Box::new(Unit::new(id, &delay.into(), 4000)));
        // A delay of four frames, with none of the sound as it came.
        let mut samples: Vec<f32> = (1..=16).map(|n| n as f32).collect();
        chain.process(&mut samples, &mut [0.0; 16], 8, None);
        assert_eq!(samples[..8], [0.0; 8]);
        assert_eq!(samples[8..], [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);

        // Settings of another kind change nothing, and settings for an effect that does not exist change nothing.
        chain.set(id, &Reverb::default().into());
        chain.set(EffectId::new(), &Delay { dry: 1.0, ..delay }.into());
        let mut samples = [0.0; 8];
        chain.process(&mut samples, &mut [0.0; 8], 4, None);
        assert_eq!(samples, [9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0]);

        // Settings of its own kind do change the effect: from now on the effect lets through the sound as it came, and the effect glides to this.
        chain.set(
            id,
            &Delay {
                wet: 0.0,
                dry: 1.0,
                ..delay
            }
            .into(),
        );
        let mut samples = [1.0; 400];
        chain.process(&mut samples, &mut [0.0; 400], 4, None);
        assert_eq!(samples[398..], [1.0; 2]);
    }

    #[test]
    fn settings_given_to_an_effect_that_is_off_are_the_ones_it_comes_back_on_with() {
        // A delay that lets through only its echo, and that is switched off.
        // Then the test tells the delay to let through the sound as it came and no echo.
        let echo_only = Delay {
            time: 0.001,
            feedback: 0.0,
            dry: 0.0,
            wet: 1.0,
        };
        let id = EffectId::new();
        let mut chain = Chain::new();
        chain.add(Box::new(Unit::new(id, &echo_only.into(), 48_000)));
        run(&mut chain, 0.5, 480);
        chain.set_enabled(id, false);
        run(&mut chain, 0.5, 480);
        let dry_only = Delay {
            dry: 1.0,
            wet: 0.0,
            ..echo_only
        };
        chain.set(id, &dry_only.into());

        // The effect is switched back on: the sound as it came fades into the same sound as the effect now leaves it.
        // If the effect were still moving from its old settings, the level would go down for a moment.
        chain.set_enabled(id, true);
        for sample in run(&mut chain, 0.5, 480) {
            assert!((sample - 0.5).abs() < 1e-6, "{sample}");
        }
    }

    #[test]
    fn the_table_hands_out_ids_and_refuses_what_makes_no_sense() {
        let mut table = EffectTable::new();
        let filter: Effect = Filter::low_pass(500.0).into();
        let reverb: Effect = Reverb::default().into();
        let first = table.add(3, Some(&filter)).unwrap();
        let custom = table.add(3, None).unwrap();
        assert_ne!(first, custom);
        assert_eq!(table.bus_of(first), Ok(3));
        assert_eq!(table.check(first, &Filter::high_pass(90.0).into()), Ok(3));
        assert_eq!(table.check(first, &reverb), Err(EffectError::WrongKind));
        assert_eq!(table.check(custom, &reverb), Err(EffectError::WrongKind));

        // The table remembers the settings that an effect was last given, and not the settings that were refused.
        assert_eq!(table.settings(first), Some(filter));
        assert_eq!(table.settings(custom), None);
        let moved: Effect = Filter::high_pass(90.0).into();
        assert_eq!(table.set(first, moved), Ok(3));
        assert_eq!(table.set(first, reverb), Err(EffectError::WrongKind));
        assert_eq!(table.set(custom, reverb), Err(EffectError::WrongKind));
        assert_eq!(table.settings(first), Some(moved));

        assert_eq!(table.remove(first), Ok(3));
        assert_eq!(table.settings(first), None);
        assert_eq!(table.remove(first), Err(EffectError::UnknownEffect));
        assert_eq!(table.check(first, &filter), Err(EffectError::UnknownEffect));
        assert_eq!(table.bus_of(first), Err(EffectError::UnknownEffect));
    }

    #[test]
    fn a_bus_has_only_so_many_effects_and_they_go_with_it() {
        let mut table = EffectTable::new();
        let reverb: Effect = Reverb::default().into();
        let ids: Vec<EffectId> = (0..MAX_BUS_EFFECTS)
            .map(|_| table.add(1, Some(&reverb)).unwrap())
            .collect();
        assert_eq!(table.add(1, None), Err(EffectError::TooManyEffects));
        let elsewhere = table.add(2, None).unwrap();

        table.remove(ids[0]).unwrap();
        assert!(table.add(1, None).is_ok());

        table.remove_bus(1);
        assert_eq!(table.bus_of(ids[1]), Err(EffectError::UnknownEffect));
        assert_eq!(table.bus_of(elsewhere), Ok(2));
        assert!(
            table.add(1, None).is_ok(),
            "the slot's next bus starts empty"
        );
    }
}
