// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
// If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Game parameters.
//! A game parameter is a number that the game keeps up to date.
//! Examples are a speed, a depth under water, or how tense the moment is.
//! The sound follows the parameter, and the game does not need to know how.
//!
//! A *binding* says how the sound follows the parameter.
//! A binding says that one parameter drives one [`Target`] through a [`Curve`].
//! A target is the gain of a bus, the gain of the instances of an event, or one setting of an effect.
//! The curve says what the target must be for each value of the parameter.
//! The game sets the parameter, and every target that is bound to the parameter moves.
//!
//! Several bindings can share one target.
//! On a gain, the bindings multiply with each other, and with the gain that was given directly to the target.
//! For example, a bus that is turned down by the volume setting of the player *and* by the depth under water is turned down by both.
//! On a setting of an effect, there is nothing to multiply: the value of the curve *is* the setting.
//! When several bindings drive the same setting, the binding that was made last decides the setting.
//!
//! The control does all of this work (see `crate::mixer`).
//! The audio thread never receives a parameter.
//! The audio thread receives only the gains and the settings that this module computes.
//! The gains and the settings arrive as the commands that the audio thread already knows.
//! The audio thread moves smoothly to each new value, as it does for any other command.

use std::collections::HashMap;
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::bus::BusId;
use crate::effect::{Effect, EffectId};
use crate::event::EventId;

static NEXT_ID: AtomicU64 = AtomicU64::new(1);

fn next_id() -> u64 {
    NEXT_ID.fetch_add(1, Ordering::Relaxed)
}

/// Identifies a game parameter, from the moment the parameter is created until the moment the parameter is removed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ParameterId(u64);

impl ParameterId {
    /// The number that this id holds.
    pub(crate) fn raw(self) -> u64 {
        self.0
    }

    /// Makes the id that holds this number.
    /// This function is for an id that does not come from [`Parameters`] (see `crate::remote`).
    /// Such an id names a parameter of another engine, not of this engine.
    pub(crate) fn from_raw(raw: u64) -> Self {
        Self(raw)
    }
}

/// Identifies a binding of a parameter to a target.
/// The id is valid from the moment the binding is made until the binding is undone, or until its parameter or its target is removed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BindingId(u64);

/// The value that a target must have for each value of a parameter.
/// A curve is a list of points that are joined by straight lines.
/// Before the first point, the curve keeps the value of the first point.
/// After the last point, the curve keeps the value of the last point.
///
/// ```
/// use arioso::Curve;
///
/// // Wind: the value is 0 below 10 m/s, and the value is 1 from 40 m/s.
/// let wind = Curve::linear((10.0, 0.0), (40.0, 1.0));
/// assert_eq!(wind.at(0.0), 0.0);
/// assert_eq!(wind.at(25.0), 0.5);
/// assert_eq!(wind.at(300.0), 1.0);
///
/// // A curve can have any number of points, in any order.
/// let bumpy = Curve::new([(1.0, 0.5), (0.0, 0.0), (2.0, 0.25)]);
/// assert_eq!(bumpy.at(1.5), 0.375);
/// ```
#[derive(Debug, Clone, PartialEq)]
pub struct Curve {
    /// The points are sorted by rising parameter value.
    /// Every number in the points is finite.
    points: Vec<(f32, f32)>,
}

impl Curve {
    /// Makes the curve that goes through `points`.
    /// Each point is a parameter value and the value that the target must have at that parameter value.
    /// The curve leaves out the points that hold a number that is not finite.
    /// Two points at the same parameter value make a step, from the first point that was given to the second point that was given.
    pub fn new(points: impl IntoIterator<Item = (f32, f32)>) -> Self {
        let mut points: Vec<(f32, f32)> = points
            .into_iter()
            .filter(|(x, y)| x.is_finite() && y.is_finite())
            .collect();
        // The sort is stable: points at the same value stay in the order that was given.
        points.sort_by(|a, b| a.0.total_cmp(&b.0));
        Self { points }
    }

    /// Makes the straight line from `from` to `to`.
    /// The curve is flat before `from` and after `to`.
    pub fn linear(from: (f32, f32), to: (f32, f32)) -> Self {
        Self::new([from, to])
    }

    /// Returns the value that the target must have when the parameter is `value`.
    /// Returns 0 for a curve with no points.
    pub fn at(&self, value: f32) -> f32 {
        let (Some(first), Some(last)) = (self.points.first(), self.points.last()) else {
            return 0.0;
        };
        // The number of points that are at `value` or before `value`.
        let passed = self.points.partition_point(|point| point.0 <= value);
        if passed == 0 {
            return first.1;
        }
        if passed == self.points.len() {
            return last.1;
        }
        let (before, after) = (self.points[passed - 1], self.points[passed]);
        let along = (value - before.0) / (after.0 - before.0);
        before.1 + (after.1 - before.1) * along
    }

    /// The points of the curve, sorted by rising parameter value.
    pub fn points(&self) -> &[(f32, f32)] {
        &self.points
    }

    fn is_empty(&self) -> bool {
        self.points.is_empty()
    }
}

/// One of the settings of a built-in effect, for a parameter to drive (see [`Target::Effect`]).
/// Each setting is the field of the same name, in the unit of that field.
/// The engine keeps each setting within the range of that field.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Setting {
    FilterFrequency,
    FilterQ,
    FilterGainDb,
    DelayTime,
    DelayFeedback,
    DelayDry,
    DelayWet,
    ReverbDecay,
    ReverbDamping,
    ReverbDry,
    ReverbWet,
    CompressorThresholdDb,
    CompressorRatio,
    CompressorKneeDb,
    CompressorAttack,
    CompressorRelease,
    CompressorMakeupDb,
    LimiterCeilingDb,
    LimiterRelease,
}

impl Setting {
    /// Returns the settings that an effect of the same kind as `effect` has, in the order of the fields of the effect.
    pub fn of(effect: &Effect) -> &'static [Setting] {
        match effect {
            Effect::Filter(_) => &[
                Setting::FilterFrequency,
                Setting::FilterQ,
                Setting::FilterGainDb,
            ],
            Effect::Delay(_) => &[
                Setting::DelayTime,
                Setting::DelayFeedback,
                Setting::DelayDry,
                Setting::DelayWet,
            ],
            Effect::Reverb(_) => &[
                Setting::ReverbDecay,
                Setting::ReverbDamping,
                Setting::ReverbDry,
                Setting::ReverbWet,
            ],
            Effect::Compressor(_) => &[
                Setting::CompressorThresholdDb,
                Setting::CompressorRatio,
                Setting::CompressorKneeDb,
                Setting::CompressorAttack,
                Setting::CompressorRelease,
                Setting::CompressorMakeupDb,
            ],
            Effect::Limiter(_) => &[Setting::LimiterCeilingDb, Setting::LimiterRelease],
        }
    }

    /// Returns the value of this setting in `effect`.
    /// Returns `None` if `effect` is not of the kind that has this setting.
    pub fn read(self, effect: &Effect) -> Option<f32> {
        Some(match (self, effect) {
            (Setting::FilterFrequency, Effect::Filter(filter)) => filter.frequency,
            (Setting::FilterQ, Effect::Filter(filter)) => filter.q,
            (Setting::FilterGainDb, Effect::Filter(filter)) => filter.gain_db,
            (Setting::DelayTime, Effect::Delay(delay)) => delay.time,
            (Setting::DelayFeedback, Effect::Delay(delay)) => delay.feedback,
            (Setting::DelayDry, Effect::Delay(delay)) => delay.dry,
            (Setting::DelayWet, Effect::Delay(delay)) => delay.wet,
            (Setting::ReverbDecay, Effect::Reverb(reverb)) => reverb.decay,
            (Setting::ReverbDamping, Effect::Reverb(reverb)) => reverb.damping,
            (Setting::ReverbDry, Effect::Reverb(reverb)) => reverb.dry,
            (Setting::ReverbWet, Effect::Reverb(reverb)) => reverb.wet,
            (Setting::CompressorThresholdDb, Effect::Compressor(c)) => c.threshold_db,
            (Setting::CompressorRatio, Effect::Compressor(c)) => c.ratio,
            (Setting::CompressorKneeDb, Effect::Compressor(c)) => c.knee_db,
            (Setting::CompressorAttack, Effect::Compressor(c)) => c.attack,
            (Setting::CompressorRelease, Effect::Compressor(c)) => c.release,
            (Setting::CompressorMakeupDb, Effect::Compressor(c)) => c.makeup_db,
            (Setting::LimiterCeilingDb, Effect::Limiter(limiter)) => limiter.ceiling_db,
            (Setting::LimiterRelease, Effect::Limiter(limiter)) => limiter.release,
            _ => return None,
        })
    }

    /// Returns the lowest value and the highest value that this setting can have, in the unit of its field.
    /// When an effect receives a value outside this range, the effect brings the value into this range.
    /// Two kinds of setting can go further in an effect than in this range.
    /// This range says only the values that are useful to set.
    /// The first kind is the frequency of a filter: an effect lets the frequency reach just under half of the rate that the effect runs at.
    /// The second kind is a level (`dry`, `wet`): an effect takes a level as it is given.
    pub fn range(self) -> (f32, f32) {
        match self {
            Setting::FilterFrequency => (10.0, 22_000.0),
            Setting::FilterQ => (0.1, 40.0),
            Setting::FilterGainDb => (-30.0, 30.0),
            Setting::DelayTime => (0.0, crate::effect::Delay::MAX_TIME),
            Setting::DelayFeedback => (0.0, 0.95),
            Setting::DelayDry | Setting::DelayWet | Setting::ReverbDry | Setting::ReverbWet => {
                (0.0, 4.0)
            }
            Setting::ReverbDecay => (0.2, 30.0),
            Setting::ReverbDamping => (0.0, 1.0),
            Setting::CompressorThresholdDb => (-80.0, 0.0),
            Setting::CompressorRatio => (1.0, 100.0),
            Setting::CompressorKneeDb => (0.0, 24.0),
            Setting::CompressorAttack => (0.0001, 1.0),
            Setting::CompressorRelease | Setting::LimiterRelease => (0.005, 5.0),
            Setting::CompressorMakeupDb => (-40.0, 40.0),
            Setting::LimiterCeilingDb => (-60.0, 0.0),
        }
    }

    /// Sets this setting of `effect` to `value`.
    /// Returns whether `effect` is of the kind that has this setting.
    pub(crate) fn apply(self, effect: &mut Effect, value: f32) -> bool {
        match (self, effect) {
            (Setting::FilterFrequency, Effect::Filter(filter)) => filter.frequency = value,
            (Setting::FilterQ, Effect::Filter(filter)) => filter.q = value,
            (Setting::FilterGainDb, Effect::Filter(filter)) => filter.gain_db = value,
            (Setting::DelayTime, Effect::Delay(delay)) => delay.time = value,
            (Setting::DelayFeedback, Effect::Delay(delay)) => delay.feedback = value,
            (Setting::DelayDry, Effect::Delay(delay)) => delay.dry = value,
            (Setting::DelayWet, Effect::Delay(delay)) => delay.wet = value,
            (Setting::ReverbDecay, Effect::Reverb(reverb)) => reverb.decay = value,
            (Setting::ReverbDamping, Effect::Reverb(reverb)) => reverb.damping = value,
            (Setting::ReverbDry, Effect::Reverb(reverb)) => reverb.dry = value,
            (Setting::ReverbWet, Effect::Reverb(reverb)) => reverb.wet = value,
            (Setting::CompressorThresholdDb, Effect::Compressor(c)) => c.threshold_db = value,
            (Setting::CompressorRatio, Effect::Compressor(c)) => c.ratio = value,
            (Setting::CompressorKneeDb, Effect::Compressor(c)) => c.knee_db = value,
            (Setting::CompressorAttack, Effect::Compressor(c)) => c.attack = value,
            (Setting::CompressorRelease, Effect::Compressor(c)) => c.release = value,
            (Setting::CompressorMakeupDb, Effect::Compressor(c)) => c.makeup_db = value,
            (Setting::LimiterCeilingDb, Effect::Limiter(limiter)) => limiter.ceiling_db = value,
            (Setting::LimiterRelease, Effect::Limiter(limiter)) => limiter.release = value,
            _ => return false,
        }
        true
    }
}

/// The things that a parameter can drive.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Target {
    /// The gain of a bus.
    /// The gain is multiplied by the value of the curve.
    BusGain(BusId),
    /// The gain of every instance of an event: the instances that are playing and the instances that start later.
    /// The gain is multiplied by the value of the curve.
    EventGain(EventId),
    /// The pitch of every instance of an event: the instances that are playing and the instances that start later.
    /// The pitch is multiplied by the value of the curve.
    EventPitch(EventId),
    /// One setting of a built-in effect.
    /// The value of the curve is the setting.
    Effect(EffectId, Setting),
}

/// The reason why a parameter could not be bound.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParameterError {
    /// There is no such parameter.
    /// The parameter was removed, or the id belongs to another engine.
    UnknownParameter,
    /// There is no such bus.
    UnknownBus,
    /// There is no such event.
    UnknownEvent,
    /// There is no such effect.
    UnknownEffect,
    /// The effect is not of the kind that has this setting.
    /// For example, a reverb has no frequency, and a [`Processor`](crate::Processor) has no setting at all.
    WrongKind,
    /// The curve has no points, so there is nothing to drive the target with.
    EmptyCurve,
}

impl fmt::Display for ParameterError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let what = match self {
            ParameterError::UnknownParameter => "no such parameter",
            ParameterError::UnknownBus => "no such bus",
            ParameterError::UnknownEvent => "no such event",
            ParameterError::UnknownEffect => "no such effect",
            ParameterError::WrongKind => "the effect has no such setting",
            ParameterError::EmptyCurve => "a curve with no points",
        };
        write!(f, "{what}")
    }
}

impl std::error::Error for ParameterError {}

struct Binding {
    id: BindingId,
    parameter: ParameterId,
    target: Target,
    curve: Curve,
}

/// The parameters and the targets that they are bound to, as the control keeps them.
/// This structure knows only the ids of buses, events and effects, and nothing more about them.
/// The control must check whether a target exists.
/// The control must also decide what to tell the audio thread when a target must move.
pub(crate) struct Parameters {
    values: HashMap<ParameterId, f32>,
    /// The bindings, in the order in which they were made.
    bindings: Vec<Binding>,
}

impl Parameters {
    pub fn new() -> Self {
        Self {
            values: HashMap::new(),
            bindings: Vec::new(),
        }
    }

    /// Creates a new parameter with the value `value`.
    /// If `value` is not a finite number, the new parameter has the value 0.
    pub fn create(&mut self, value: f32) -> ParameterId {
        let id = ParameterId(next_id());
        self.values
            .insert(id, if value.is_finite() { value } else { 0.0 });
        id
    }

    pub fn value(&self, id: ParameterId) -> Option<f32> {
        self.values.get(&id).copied()
    }

    /// Returns every parameter that exists with its value, in the order in which the parameters were made.
    pub fn all(&self) -> Vec<(ParameterId, f32)> {
        let mut all: Vec<(ParameterId, f32)> = self
            .values
            .iter()
            .map(|(&id, &value)| (id, value))
            .collect();
        all.sort_by_key(|&(id, _)| id);
        all
    }

    /// Sets the parameter `id`.
    /// Returns whether anything changed.
    /// Nothing changes when the parameter does not exist, or when the parameter already has this value.
    /// Nothing changes when the value is not a finite number: such a value is ignored.
    pub fn set(&mut self, id: ParameterId, value: f32) -> bool {
        match self.values.get_mut(&id) {
            Some(held) if value.is_finite() && *held != value => {
                *held = value;
                true
            }
            _ => false,
        }
    }

    /// Returns the targets that the parameter `id` is bound to.
    /// Each target is in the result once.
    pub fn targets_of(&self, id: ParameterId) -> Vec<Target> {
        let mut targets = Vec::new();
        for binding in self.bindings.iter().filter(|b| b.parameter == id) {
            if !targets.contains(&binding.target) {
                targets.push(binding.target);
            }
        }
        targets
    }

    /// Removes the parameter `id` and its bindings.
    /// Returns the targets of these bindings, each target once.
    /// The parameter no longer drives these targets.
    pub fn remove(&mut self, id: ParameterId) -> Vec<Target> {
        let targets = self.targets_of(id);
        self.values.remove(&id);
        self.bindings.retain(|binding| binding.parameter != id);
        targets
    }

    /// Makes `parameter` drive `target` through `curve`.
    pub fn bind(
        &mut self,
        parameter: ParameterId,
        target: Target,
        curve: Curve,
    ) -> Result<BindingId, ParameterError> {
        if !self.values.contains_key(&parameter) {
            return Err(ParameterError::UnknownParameter);
        }
        if curve.is_empty() {
            return Err(ParameterError::EmptyCurve);
        }
        let id = BindingId(next_id());
        self.bindings.push(Binding {
            id,
            parameter,
            target,
            curve,
        });
        Ok(id)
    }

    /// Undoes the binding `id`.
    /// Returns the target of the binding, if there was such a binding.
    pub fn unbind(&mut self, id: BindingId) -> Option<Target> {
        let index = self.bindings.iter().position(|binding| binding.id == id)?;
        Some(self.bindings.remove(index).target)
    }

    /// Removes every binding to a target that no longer exists.
    /// The function `gone` says whether a target no longer exists.
    pub fn forget(&mut self, gone: impl Fn(&Target) -> bool) {
        self.bindings.retain(|binding| !gone(&binding.target));
    }

    /// Returns the factor that multiplies the gain or the pitch that `target` stands for.
    /// The factor is the combined result of all the parameters that are bound to `target`.
    /// The factor is 1 if no parameter is bound to `target`.
    pub fn factor(&self, target: Target) -> f32 {
        self.factor_with(target, &HashMap::new())
    }

    /// The same as [`Parameters::factor`], for a thing that has its own values for some parameters.
    /// These values are in `own`, and they replace the values that everybody shares.
    /// Such a thing is an instance of an event on an emitter (see `crate::emitter`).
    pub fn factor_with(&self, target: Target, own: &HashMap<ParameterId, f32>) -> f32 {
        self.bindings
            .iter()
            .filter(|binding| binding.target == target)
            .filter_map(|binding| {
                let parameter = &binding.parameter;
                let value = own.get(parameter).or_else(|| self.values.get(parameter))?;
                Some(binding.curve.at(*value))
            })
            .product()
    }

    /// `effect` holds the settings of the effect `id` as they were set directly.
    /// This function writes into `effect` every setting that a parameter drives.
    pub fn settle(&self, id: EffectId, effect: &mut Effect) {
        for binding in &self.bindings {
            let Target::Effect(bound, setting) = binding.target else {
                continue;
            };
            if bound != id {
                continue;
            }
            if let Some(&value) = self.values.get(&binding.parameter) {
                setting.apply(effect, binding.curve.at(value));
            }
        }
    }

    #[cfg(test)]
    pub fn binding_count(&self) -> usize {
        self.bindings.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_kind_of_effect_has_its_settings_read_and_kept_within_what_they_can_be() {
        use crate::effect::{Compressor, Delay, Filter, Limiter, Reverb};
        let effects: [Effect; 5] = [
            Filter::low_pass(900.0).into(),
            Delay::default().into(),
            Reverb::default().into(),
            Compressor::default().into(),
            Limiter::default().into(),
        ];
        let mut seen = Vec::new();
        for effect in effects {
            for &setting in Setting::of(&effect) {
                // The value that is given to a setting is the value that is read back, for this effect and for no other kind of effect.
                let mut given = effect;
                assert!(setting.apply(&mut given, 0.375), "{setting:?}");
                assert_eq!(setting.read(&given), Some(0.375), "{setting:?}");
                assert_ne!(given, effect, "{setting:?}");
                for other in effects {
                    let same = std::mem::discriminant(&other) == std::mem::discriminant(&effect);
                    assert_eq!(setting.read(&other).is_some(), same, "{setting:?}");
                }
                let (low, high) = setting.range();
                assert!(low < high && low.is_finite() && high.is_finite());
                // In a new effect, each setting has a value that is inside the range of the setting.
                let default = setting.read(&effect).unwrap();
                assert!((low..=high).contains(&default), "{setting:?}: {default}");
                seen.push(setting);
            }
        }
        // This is every setting that exists, each for one kind of effect, in the order that the settings have in a file.
        assert_eq!(seen, crate::bank::SETTINGS);
        assert_eq!(Setting::FilterFrequency.range(), (10.0, 22_000.0));
        assert_eq!(Setting::DelayTime.range(), (0.0, 2.0));
        assert_eq!(Setting::DelayFeedback.range(), (0.0, 0.95));
        assert_eq!(Setting::ReverbWet.range(), (0.0, 4.0));
        assert_eq!(Setting::CompressorRatio.range(), (1.0, 100.0));
        assert_eq!(Setting::LimiterCeilingDb.range(), (-60.0, 0.0));
    }
    use crate::effect::{Filter, Reverb};

    #[test]
    fn a_curve_joins_its_points_and_is_flat_beyond_them() {
        let curve = Curve::new([(10.0, 1.0), (0.0, 0.0), (20.0, 0.5), (40.0, 4.5)]);
        for (value, expected) in [
            (-5.0, 0.0),
            (0.0, 0.0),
            (2.5, 0.25),
            (10.0, 1.0),
            (15.0, 0.75),
            (20.0, 0.5),
            (30.0, 2.5),
            (40.0, 4.5),
            (1e9, 4.5),
            (f32::INFINITY, 4.5),
            (f32::NEG_INFINITY, 0.0),
        ] {
            assert_eq!(curve.at(value), expected, "at {value}");
        }
        assert_eq!(Curve::linear((1.0, 3.0), (0.0, 1.0)).at(0.5), 2.0);
        // A curve with one point is a constant.
        assert_eq!(Curve::new([(7.0, 0.3)]).at(-100.0), 0.3);
        assert_eq!(Curve::new([(7.0, 0.3)]).at(100.0), 0.3);
    }

    #[test]
    fn two_points_at_the_same_value_make_a_step() {
        let step = Curve::new([(0.0, 1.0), (5.0, 1.0), (5.0, 0.25), (10.0, 0.25)]);
        assert_eq!(step.at(4.999), 1.0);
        assert_eq!(step.at(5.0), 0.25);
        assert_eq!(step.at(7.0), 0.25);
        // The two points at the same value keep their order, whatever the order of the other points is.
        let step = Curve::new([(10.0, 0.25), (5.0, 1.0), (0.0, 1.0), (5.0, 0.25)]);
        assert_eq!((step.at(4.0), step.at(5.0)), (1.0, 0.25));
    }

    #[test]
    fn a_curve_holds_only_finite_points_and_none_is_no_curve() {
        let curve = Curve::new([
            (f32::NAN, 1.0),
            (0.0, 0.5),
            (1.0, f32::INFINITY),
            (f32::NEG_INFINITY, 9.0),
            (2.0, 1.5),
        ]);
        assert_eq!(curve, Curve::linear((0.0, 0.5), (2.0, 1.5)));
        assert_eq!(curve.at(f32::NAN), 0.5, "like a value before the start");
        let empty = Curve::new([(f32::NAN, 1.0)]);
        assert!(empty.is_empty());
        assert_eq!(empty.at(3.0), 0.0);
    }

    fn some_bus() -> Target {
        Target::BusGain(BusId::MASTER)
    }

    #[test]
    fn a_parameter_holds_the_last_finite_value_it_was_given() {
        let mut parameters = Parameters::new();
        let speed = parameters.create(3.0);
        assert_eq!(parameters.value(speed), Some(3.0));
        assert!(parameters.set(speed, 4.5));
        assert!(!parameters.set(speed, 4.5), "nothing new");
        assert!(!parameters.set(speed, f32::NAN));
        assert!(!parameters.set(speed, f32::INFINITY));
        assert_eq!(parameters.value(speed), Some(4.5));
        let unset = parameters.create(f32::NAN);
        assert_eq!(parameters.value(unset), Some(0.0));

        assert!(parameters.remove(speed).is_empty());
        assert_eq!(parameters.value(speed), None);
        assert!(!parameters.set(speed, 1.0));
    }

    #[test]
    fn gains_driven_by_several_parameters_multiply() {
        let mut parameters = Parameters::new();
        let depth = parameters.create(0.0);
        let menu = parameters.create(0.0);
        assert_eq!(parameters.factor(some_bus()), 1.0, "nothing bound");

        let halve = Curve::linear((0.0, 1.0), (1.0, 0.5));
        let first = parameters.bind(depth, some_bus(), halve.clone()).unwrap();
        parameters.bind(menu, some_bus(), halve.clone()).unwrap();
        assert_eq!(parameters.factor(some_bus()), 1.0);
        parameters.set(depth, 1.0);
        assert_eq!(parameters.factor(some_bus()), 0.5);
        parameters.set(menu, 0.5);
        assert_eq!(parameters.factor(some_bus()), 0.375);
        // These bindings do not change another target.
        let elsewhere = Target::Effect(EffectId::for_test(1), Setting::FilterQ);
        assert_eq!(parameters.factor(elsewhere), 1.0);

        // A thing that has its own value for one of the two parameters uses its own value for that parameter.
        // For the other parameter, the thing uses the value that everybody shares.
        let own = HashMap::from([(depth, 0.0)]);
        assert_eq!(parameters.factor_with(some_bus(), &own), 0.75);
        let own = HashMap::from([(depth, 0.5), (menu, 1.0)]);
        assert_eq!(parameters.factor_with(some_bus(), &own), 0.375);
        // A value for a parameter that drives nothing here changes nothing.
        let unrelated = parameters.create(9.0);
        let own = HashMap::from([(unrelated, 0.0)]);
        assert_eq!(parameters.factor_with(some_bus(), &own), 0.375);

        assert_eq!(parameters.targets_of(depth), [some_bus()]);
        assert_eq!(parameters.unbind(first), Some(some_bus()));
        assert_eq!(parameters.unbind(first), None);
        assert_eq!(parameters.factor(some_bus()), 0.75);
        assert_eq!(parameters.remove(menu), [some_bus()]);
        assert_eq!(parameters.factor(some_bus()), 1.0);
        assert_eq!(parameters.binding_count(), 0);
    }

    #[test]
    fn a_binding_needs_a_parameter_and_a_curve() {
        let mut parameters = Parameters::new();
        let gone = parameters.create(0.0);
        parameters.remove(gone);
        let line = Curve::linear((0.0, 0.0), (1.0, 1.0));
        assert_eq!(
            parameters.bind(gone, some_bus(), line),
            Err(ParameterError::UnknownParameter)
        );
        let kept = parameters.create(0.0);
        assert_eq!(
            parameters.bind(kept, some_bus(), Curve::new([])),
            Err(ParameterError::EmptyCurve)
        );
        assert_eq!(parameters.binding_count(), 0);
    }

    #[test]
    fn a_setting_driven_by_a_parameter_is_the_curves_value() {
        let mut parameters = Parameters::new();
        let depth = parameters.create(0.5);
        let filter = EffectId::for_test(7);
        let frequency = Target::Effect(filter, Setting::FilterFrequency);
        let muffle = Curve::linear((0.0, 20_000.0), (1.0, 400.0));
        parameters.bind(depth, frequency, muffle).unwrap();
        parameters
            .bind(
                depth,
                Target::Effect(filter, Setting::FilterQ),
                Curve::new([(0.0, 2.0)]),
            )
            .unwrap();
        // A binding to another effect changes nothing here.
        // A binding to a setting that this kind of effect does not have also changes nothing here.
        let reverb = EffectId::for_test(8);
        let wet = Target::Effect(reverb, Setting::ReverbWet);
        parameters
            .bind(depth, wet, Curve::new([(0.0, 0.9)]))
            .unwrap();
        let stray = Target::Effect(filter, Setting::ReverbDecay);
        parameters
            .bind(depth, stray, Curve::new([(0.0, 9.0)]))
            .unwrap();

        let mut effect: Effect = Filter::low_pass(1000.0).into();
        parameters.settle(filter, &mut effect);
        let expected = Filter {
            frequency: 10_200.0,
            q: 2.0,
            ..Filter::low_pass(1000.0)
        };
        assert_eq!(effect, expected.into());

        // When two bindings drive the same setting, the binding that was made last decides the setting.
        let later = parameters
            .bind(depth, frequency, Curve::new([(0.0, 123.0)]))
            .unwrap();
        parameters.settle(filter, &mut effect);
        assert_eq!(
            effect,
            Filter {
                frequency: 123.0,
                ..expected
            }
            .into()
        );
        parameters.unbind(later);
        parameters.settle(filter, &mut effect);
        assert_eq!(effect, expected.into());

        let mut other: Effect = Reverb::default().into();
        parameters.settle(reverb, &mut other);
        let expected = Reverb {
            wet: 0.9,
            ..Reverb::default()
        };
        assert_eq!(other, expected.into());

        // When the caller says that a target is gone, the bindings to that target are removed.
        parameters.forget(|target| matches!(target, Target::Effect(id, _) if *id == filter));
        assert_eq!(parameters.targets_of(depth), [wet]);
    }

    #[test]
    fn every_setting_is_the_field_of_its_name_on_its_own_kind_of_effect() {
        use crate::effect::{Compressor, Delay, Limiter};
        let kinds: [Effect; 5] = [
            Filter::low_pass(1000.0).into(),
            Delay::default().into(),
            Reverb::default().into(),
            Compressor::default().into(),
            Limiter::default().into(),
        ];
        let settings = [
            (Setting::FilterFrequency, 0),
            (Setting::FilterQ, 0),
            (Setting::FilterGainDb, 0),
            (Setting::DelayTime, 1),
            (Setting::DelayFeedback, 1),
            (Setting::DelayDry, 1),
            (Setting::DelayWet, 1),
            (Setting::ReverbDecay, 2),
            (Setting::ReverbDamping, 2),
            (Setting::ReverbDry, 2),
            (Setting::ReverbWet, 2),
            (Setting::CompressorThresholdDb, 3),
            (Setting::CompressorRatio, 3),
            (Setting::CompressorKneeDb, 3),
            (Setting::CompressorAttack, 3),
            (Setting::CompressorRelease, 3),
            (Setting::CompressorMakeupDb, 3),
            (Setting::LimiterCeilingDb, 4),
            (Setting::LimiterRelease, 4),
        ];
        // Each setting changes an effect of its own kind.
        // No two settings change the effect in the same way, because each setting has its own field.
        let mut seen: Vec<Effect> = Vec::new();
        for (setting, kind) in settings {
            for (index, original) in kinds.iter().enumerate() {
                let mut effect = *original;
                let applied = setting.apply(&mut effect, 0.123);
                assert_eq!(applied, index == kind, "{setting:?}");
                if applied {
                    assert_ne!(effect, *original, "{setting:?}");
                    assert!(!seen.contains(&effect), "{setting:?}");
                    seen.push(effect);
                } else {
                    assert_eq!(effect, *original);
                }
            }
        }
        assert_eq!(seen.len(), settings.len());
    }
}
