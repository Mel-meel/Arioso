// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
// If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Pure spatial math for a listener and a source: distance attenuation and stereo panning.
//! This module does no I/O.
//! This module has no idea of a camera or of a scene.
//! The program says where the listener is and how the listener is turned (see [`Listener`]).
//! The program says this with the two vector types of this crate (see `crate::space`).

use crate::space::{Direction, Position, Velocity};

/// The pose of the audio listener in the world: where the ears are and how the head is turned.
/// Usually this is the pose of the camera, and the program sends it once per rendered frame with [`crate::AudioEngine::set_listener`].
///
/// The program chooses the frame of the world, but this frame must be right-handed.
/// `up` says which axis is up.
/// The engine takes `right` to be `forward` cross `up`.
/// In a left-handed world, this vector is the left of the listener.
/// Then left and right are heard swapped, unless the program gives one of the two vectors negated.
#[derive(Debug, Clone, Copy)]
pub struct Listener {
    pub position: Position,
    /// The direction that the listener faces: a vector of length one.
    pub forward: Direction,
    /// The direction of the top of the head of the listener: a vector of length one, at right angles to `forward`.
    pub up: Direction,
    /// The speed of the listener and the direction of its movement, for the Doppler effect (see [`crate::AudioEngine::set_speed_of_sound`]).
    /// Every sound that has a position is heard higher when the listener moves towards the sound, and lower when the listener moves away from the sound.
    /// The default is [`Velocity::ZERO`].
    ///
    /// This velocity is in the same frame as the velocities of the things that are heard, and this can be any frame.
    /// Only the movement of the two relative to each other counts (see [`doppler`]).
    pub velocity: Velocity,
}

impl Default for Listener {
    fn default() -> Self {
        Self {
            position: Position::ZERO,
            forward: Direction::X,
            up: Direction::Z,
            velocity: Velocity::ZERO,
        }
    }
}

/// The default speed of sound, in units of the world per second.
/// This is the speed of sound in air, for a world whose unit is the metre.
pub const DEFAULT_SPEED_OF_SOUND: f32 = 343.0;

/// The largest speed at which the engine takes a source to move towards the thing that hears it, or away from that thing, as a part of the speed of sound.
/// At the speed of sound itself, the Doppler effect has no pitch to give.
/// Well below the speed of sound, the effect already gives no pitch that is useful.
/// A source that comes closer at half the speed of sound is heard one octave higher.
/// A source that moves faster is heard the same as a source at half the speed of sound.
const FASTEST: f32 = 0.5;

/// The Doppler effect: the number of times higher than its real pitch that `listener` hears a sound at `position` that moves at `velocity`.
/// The sound is heard higher (more than 1) when the two come closer to each other, and lower when the two move apart.
/// The amount depends on how fast the two do this, compared with `speed_of_sound`.
///
/// Only the movement of the source *relative to the listener* counts: one velocity minus the other velocity, in any frame that the two velocities are given in.
/// A ship and the things that the ship carries go round a sun at thirty kilometres per second, and they hear each other as if they stood still.
/// The same is true for a train and its passengers.
/// (This means that the air is taken to move with the listener: there is no wind in this model.)
/// Of that movement, only the part along the line between the two counts.
/// A sound that goes past at right angles is heard at its real pitch.
///
/// The result is always a finite number above zero, because the result multiplies a pitch.
/// The result goes from two thirds, for a source that moves away at half the speed of sound or more, to 2, for a source that comes closer at half the speed of sound or more.
/// The result is exactly 1 when the two move in the same way, when the two are at the same position, when one of the two positions is not a real position, or when the speed of sound is not a speed: zero, less than zero, or not a finite number.
/// A velocity that is not a number counts as no movement.
pub fn doppler(
    listener: &Listener,
    position: Position,
    velocity: Velocity,
    speed_of_sound: f32,
) -> f32 {
    // The two move in the same way, at rest or not, so there is nothing to compute.
    if velocity == listener.velocity {
        return 1.0;
    }
    // The speed of sound is zero, less than zero, or not a number.
    // (Compared with an infinite speed of sound, nothing moves, so this case needs no special code.)
    if speed_of_sound.is_nan() || speed_of_sound <= 0.0 {
        return 1.0;
    }
    // The direction from the listener to the source.
    // If there is no such direction, the result is the zero direction, and then nothing moves along it.
    let away = (position - listener.position).normalize_or_zero();
    // The speed of the source in that direction, as the listener sees it, as a part of the speed of sound.
    // Because the code computes a part, no speed is too large or too small for the computation: not the speed of sound, and not any other speed.
    // The code subtracts one velocity from the other before it does anything else with either velocity.
    // The difference between two fast things is small, and this order keeps the difference exact.
    let apart = velocity.against(listener.velocity).along(away) / speed_of_sound;
    if apart.is_nan() {
        return 1.0;
    }
    // When the source goes in that direction, the source moves away from the listener.
    1.0 / (1.0 + apart.clamp(-FASTEST, FASTEST))
}

/// The default distance at which the volume of a spatial source fades to zero, in the unit of the world.
/// This value was tuned by ear for sources that are heard across a landscape.
/// This value does not come from a physical model of how sound gets quieter.
/// A real inverse-square attenuation would make everything that is more than a few metres away impossible to hear, and this is not useful as feedback in a game.
/// See [`Attenuation`] for sounds that must fade in another way.
pub const DEFAULT_MAX_DISTANCE: f32 = 20_000.0;

/// The way a sound gets quieter between the distance at which the sound starts to get quieter and the distance at which the sound is silent (see [`Attenuation`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Rolloff {
    /// The sound loses the same amount of gain for every unit of distance: at half of the way, the sound has half of the gain.
    /// This rolloff is easy to reason about, but it is not like anything that people really hear.
    /// A sound in the distance stays loud, then disappears suddenly.
    #[default]
    Linear,
    /// The square of [`Rolloff::Linear`]: at half of the way, the sound has a quarter of the gain.
    /// The sound gets quieter fast when it is near, and then fades slowly, as real sounds do.
    /// This rolloff does not need a distance to measure from.
    Squared,
    /// The sound gets quieter as real sound does in open air: the gain is halved each time the distance doubles, counted from the minimum distance.
    /// The minimum distance must be more than zero, because there must be a distance to double.
    /// The gain is also lowered evenly, so that the sound reaches silence at the maximum distance.
    /// When the maximum distance is many times the minimum distance, this changes the gain only a little.
    Inverse,
}

/// The cutoff above which there is nothing to dull: the highest frequency that is heard.
/// An [`Attenuation::far_cutoff`] of this value or more dulls nothing.
pub const OPEN_CUTOFF: f32 = 20_000.0;

/// The lowest value that a cutoff can have: the lowest frequency that is heard.
const LOWEST_CUTOFF: f32 = 20.0;

/// Every [`Rolloff`], in the order of the numbers that stand for each rolloff in a bank.
pub(crate) const ROLLOFFS: [Rolloff; 3] = [Rolloff::Linear, Rolloff::Squared, Rolloff::Inverse];

/// How a sound that has a position gets quieter with its distance from the listener.
/// The sound is at its own gain up to `min_distance`.
/// The sound is silent from `max_distance` on.
/// Between the two distances, `rolloff` says how the sound gets quieter.
///
/// The engine has one attenuation for every sound (see [`AudioEngine::set_attenuation`](crate::AudioEngine::set_attenuation)).
/// An event can give its instances another attenuation in place of this one ([`Event::attenuation`](crate::Event::attenuation)).
/// A sound that is played on its own can also be given an attenuation ([`Playback::attenuation`](crate::Playback::attenuation)).
/// The reason is that a whisper and an explosion are not heard from the same distance.
///
/// ```
/// use arioso::Attenuation;
///
/// // A voice: at its own gain within two metres, silent at forty metres.
/// let voice = Attenuation::inverse(2.0, 40.0);
/// assert_eq!(voice.gain_at(1.0), 1.0);
/// assert!((voice.gain_at(4.0) - 0.47).abs() < 0.01);
/// assert_eq!(voice.gain_at(40.0), 0.0);
/// ```
///
/// A sound that is beyond its maximum distance is not heard.
/// So this sound does not take the place of a sound that is heard (see [`AudioEngine::set_bus_voice_limit`](crate::AudioEngine::set_bus_voice_limit)).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Attenuation {
    /// Up to this distance, the sound is at its own gain.
    /// The default is 0: the sound gets quieter from the first step away.
    /// A value that is less than zero, or that is not a number, counts as 0.
    ///
    /// This distance is also the size of the thing that makes the sound, unless `size` gives another size.
    pub min_distance: f32,
    /// From this distance on, the sound is silent.
    /// The default is [`DEFAULT_MAX_DISTANCE`].
    /// Use `f32::INFINITY` for a sound that is never silent, at any distance.
    /// A value that is not beyond `min_distance`, or that is not a number, gives a sound that is cut off at `min_distance`.
    pub max_distance: f32,
    /// How the sound gets quieter from one distance to the other.
    /// The default is [`Rolloff::Linear`].
    pub rolloff: Rolloff,
    /// What distance does to the high frequencies of the sound, as air does.
    /// This value is the frequency, in hertz, above which the sound is dulled when the sound is at `max_distance`.
    /// At `min_distance`, nothing is dulled.
    /// From there, the cutoff comes down to this value by the same number of octaves for every unit of distance.
    /// Above the cutoff, the sound falls away gently, by half for each octave.
    ///
    /// The default is `f32::INFINITY`: nothing is dulled, and a voice costs the same as without this setting.
    /// A value of [`OPEN_CUTOFF`] or more, or a value that is not a number, does the same.
    /// A value below 20 Hz counts as 20 Hz.
    /// The cutoff needs a `max_distance` to come down to: with an infinite `max_distance`, nothing is dulled either.
    pub far_cutoff: f32,
    /// The size of the thing that makes the sound: the distance from its middle within which the listener is inside the thing.
    /// Inside the thing, the listener hears the sound less and less to one side as the listener gets nearer to the middle (see [`Attenuation::side_at`]).
    /// So a thing that goes through the listener moves from one side to the other side over that width, and not all at once.
    ///
    /// The default is `None`: the thing is as large as `min_distance`, the distance within which the sound is at its own gain.
    /// A size that is given separately does not change how loud the sound is.
    /// A sound with no minimum distance can have a size, and a sound with a minimum distance can have a size that is smaller or larger than the minimum distance.
    /// With no size at all (0, less than 0, or not a number), the sound is a point: the sound is all on one side, then all on the other side.
    pub size: Option<f32>,
}

impl Default for Attenuation {
    /// The sound gets quieter evenly, from the position of the listener out to [`DEFAULT_MAX_DISTANCE`].
    fn default() -> Self {
        Self::linear(DEFAULT_MAX_DISTANCE)
    }
}

impl Attenuation {
    /// The sound gets quieter evenly, from the position of the listener to silence at `max_distance`.
    pub const fn linear(max_distance: f32) -> Self {
        Self {
            min_distance: 0.0,
            max_distance,
            rolloff: Rolloff::Linear,
            far_cutoff: f32::INFINITY,
            size: None,
        }
    }

    /// The sound gets quieter fast and then slowly, from the position of the listener to silence at `max_distance` (see [`Rolloff::Squared`]).
    pub const fn squared(max_distance: f32) -> Self {
        Self {
            min_distance: 0.0,
            max_distance,
            rolloff: Rolloff::Squared,
            far_cutoff: f32::INFINITY,
            size: None,
        }
    }

    /// The sound is at its own gain within `min_distance`.
    /// Then the gain is halved each time the distance doubles, down to silence at `max_distance` (see [`Rolloff::Inverse`]).
    pub const fn inverse(min_distance: f32, max_distance: f32) -> Self {
        Self {
            min_distance,
            max_distance,
            rolloff: Rolloff::Inverse,
            far_cutoff: f32::INFINITY,
            size: None,
        }
    }

    /// The same attenuation, but distance also dulls the sound.
    /// Nothing is dulled at the minimum distance, and the cutoff comes down to `hertz` at the maximum distance (see [`Attenuation::far_cutoff`]).
    ///
    /// ```
    /// use arioso::Attenuation;
    ///
    /// // Silent at eighty metres, and muffled before that distance.
    /// let outdoors = Attenuation::inverse(1.0, 80.0).with_far_cutoff(1500.0);
    /// assert_eq!(outdoors.cutoff_at(0.5), None);
    /// assert_eq!(outdoors.cutoff_at(80.0), Some(1500.0));
    /// ```
    pub const fn with_far_cutoff(self, hertz: f32) -> Self {
        Self {
            far_cutoff: hertz,
            ..self
        }
    }

    /// Says whether distance dulls anything at all.
    pub(crate) fn dulls(&self) -> bool {
        self.far_cutoff < OPEN_CUTOFF
    }

    /// Returns the frequency above which a sound is dulled at `distance`, in hertz, from 20 to [`OPEN_CUTOFF`].
    /// This frequency never gets higher when the distance grows.
    /// Returns `None` where the sound is not dulled at all: within the minimum distance, or at any distance if there is no [`Attenuation::far_cutoff`] to come down to.
    pub fn cutoff_at(&self, distance: f32) -> Option<f32> {
        if !self.dulls() {
            return None;
        }
        let far = self.far_cutoff.max(LOWEST_CUTOFF);
        let min = self.min_distance.max(0.0);
        let max = self.max_distance.max(min);
        if distance <= min || distance.is_nan() {
            return None;
        }
        // The part of the way from the minimum distance to the maximum distance that the sound has covered.
        // From the maximum distance on, this part is the whole way.
        // When the maximum distance is never reached, this part is still nothing.
        let along = ((distance - min) / (max - min)).min(1.0);
        if along <= 0.0 {
            return None;
        }
        // The cutoff goes down by the same number of octaves for each step.
        // The cutoff is at that part of the way from the top to `far`, measured as a ratio.
        Some(OPEN_CUTOFF * (far / OPEN_CUTOFF).powf(along))
    }

    /// The same attenuation, for a thing that is as large as `size`.
    /// The listener is inside the thing when the listener is within that distance from its middle, whatever the minimum distance is (see [`Attenuation::size`]).
    ///
    /// ```
    /// use arioso::Attenuation;
    ///
    /// // A waterfall that is heard from two hundred metres, and that gets quieter evenly from the first step.
    /// // The waterfall is thirty metres across.
    /// let waterfall = Attenuation::linear(200.0).with_size(15.0);
    /// assert_eq!(waterfall.side_at(15.0), 1.0);
    /// assert_eq!(waterfall.side_at(7.5), 0.5);
    /// assert_eq!(waterfall.side_at(0.0), 0.0);
    /// assert!(waterfall.gain_at(7.5) < 1.0);
    /// ```
    pub const fn with_size(self, size: f32) -> Self {
        Self {
            size: Some(size),
            ..self
        }
    }

    /// Returns how much a sound at `distance` is heard to one side, as a part of what the direction to the sound says.
    /// The result is wholly to the side (1) when the distance is at least the size of the thing that makes the sound.
    /// Within that size, the result gets smaller in proportion to the distance, down to not at all (0) at the position of the listener.
    /// The thing is as large as its `size`, or as large as its minimum distance if it has no size of its own.
    ///
    /// The result is always from 0 to 1, whatever the distances are.
    /// The result is wholly to the side for a sound of no size, and for a distance that is not a number.
    pub fn side_at(&self, distance: f32) -> f32 {
        // (`max` returns the other of its two values when one value is not a number.)
        let size = self.size.unwrap_or(self.min_distance).max(0.0);
        if distance >= size || distance.is_nan() {
            return 1.0;
        }
        // Here the distance is less than the size, so the size is more than zero.
        (distance / size).max(0.0)
    }

    /// Returns the number that multiplies the gain of a sound at `distance`.
    /// The result goes from 1, within the minimum distance, down to 0, from the maximum distance on.
    /// The result never gets larger when the distance grows.
    /// The result is always a number, whatever distances are given.
    /// A distance that is not a number counts as too far to be heard.
    pub fn gain_at(&self, distance: f32) -> f32 {
        // `max` returns the other of its two values when one value is not a number.
        // So a minimum distance that is not a number counts as no minimum distance.
        // A maximum distance that is not a number, or that is less than the minimum distance, counts as the minimum distance.
        let min = self.min_distance.max(0.0);
        let max = self.max_distance.max(min);
        if distance <= min {
            return 1.0;
        }
        if distance >= max || distance.is_nan() {
            return 0.0;
        }
        // Here the distance is strictly between the minimum distance and the maximum distance, so these two distances are different.
        // (An infinite maximum distance leaves each of these rolloffs as it is without a maximum distance: the first two never get quieter, and the last is halved each time the distance doubles, for ever.)
        // Between the two distances, each rolloff stays between 0 and 1 by itself.
        match self.rolloff {
            Rolloff::Linear => 1.0 - (distance - min) / (max - min),
            Rolloff::Squared => {
                let left = 1.0 - (distance - min) / (max - min);
                left * left
            }
            Rolloff::Inverse => {
                // The code subtracts the value that the gain would have at the maximum distance, and scales the rest so that the gain is 1 again at the minimum distance.
                let floor = min / max;
                (min / distance - floor) / (1.0 - floor)
            }
        }
    }
}

/// What a thing in the way does to a sound: how much of the sound is left, and which part of the sound is left, when the way is wholly closed.
///
/// The engine does not know which thing is in the way of which sound.
/// The program says, for each sound, the amount of two things, each from 0 (nothing) to 1 (wholly):
///
/// - How *occluded* the sound is: the sound is in another room, behind a wall or a closed door.
///   No part of the sound reaches the listener except through that wall or door ([`AudioEngine::set_voice_occlusion`](crate::AudioEngine::set_voice_occlusion), [`AudioEngine::set_emitter_occlusion`](crate::AudioEngine::set_emitter_occlusion)).
/// - How *obstructed* the sound is: the sound is in the same room, behind a pillar or a crate.
///   The part of the sound that comes straight to the listener is cut off, but the part that goes round, by the room, is not cut off ([`AudioEngine::set_voice_obstruction`](crate::AudioEngine::set_voice_obstruction), [`AudioEngine::set_emitter_obstruction`](crate::AudioEngine::set_emitter_obstruction)).
///
/// The engine has one of these settings for each of the two things ([`AudioEngine::set_occlusion`](crate::AudioEngine::set_occlusion), [`AudioEngine::set_obstruction`](crate::AudioEngine::set_obstruction)).
/// Each setting says what that thing does to the sound.
/// When a sound is only partly hidden, the setting is only partly applied: the gain changes evenly, and the cutoff changes by the same number of octaves for each step.
///
/// ```
/// use arioso::Muffling;
///
/// // A thick wall: one fifth of the sound is left, and nothing of the sound above 400 Hz.
/// let wall = Muffling { gain: 0.2, cutoff: 400.0 };
/// assert_eq!(wall.gain_at(0.0), 1.0);
/// assert_eq!(wall.gain_at(0.5), 0.6);
/// assert_eq!(wall.cutoff_at(1.0), Some(400.0));
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Muffling {
    /// The number that multiplies the gain of a wholly hidden sound, from 0 to 1.
    /// The default is 0.3, which is about ten decibels lower.
    /// A value of more than 1 counts as 1, and a value of less than 0 counts as 0.
    /// A value that is not a number changes nothing.
    pub gain: f32,
    /// The frequency, in hertz, above which a wholly hidden sound is dulled.
    /// The default is 800.
    /// Above this frequency, the sound falls away by half for each octave, as with distance (see [`Attenuation::far_cutoff`]).
    /// A sound that is both far and hidden is dulled by both: the octaves of one are added to the octaves of the other.
    /// A value of [`OPEN_CUTOFF`] or more, or a value that is not a number, dulls nothing.
    /// A value below 20 Hz counts as 20 Hz.
    pub cutoff: f32,
}

impl Default for Muffling {
    /// The default is what a wall does: [`Muffling::OCCLUSION`].
    fn default() -> Self {
        Self::OCCLUSION
    }
}

impl Muffling {
    /// What occlusion does to a sound until the program sets another value: a third of the sound is left, and only the part that is under 800 Hz.
    pub const OCCLUSION: Muffling = Muffling {
        gain: 0.3,
        cutoff: 800.0,
    };

    /// What obstruction does to a sound until the program sets another value: half of the sound that comes straight is left, and only the part that is under 1500 Hz.
    pub const OBSTRUCTION: Muffling = Muffling {
        gain: 0.5,
        cutoff: 1500.0,
    };

    /// Returns the number that multiplies the gain of a sound that is hidden by `amount`.
    /// The amount goes from 0 (not hidden at all) to 1 (wholly hidden).
    pub fn gain_at(&self, amount: f32) -> f32 {
        let hidden = if self.gain.is_nan() {
            1.0
        } else {
            self.gain.clamp(0.0, 1.0)
        };
        1.0 - hidden_by(amount) * (1.0 - hidden)
    }

    /// Returns the frequency, in hertz, above which a sound that is hidden by `amount` is dulled.
    /// Returns `None` if the sound is not dulled: the sound is not hidden at all, or there is no [`Muffling::cutoff`] to come down to.
    pub fn cutoff_at(&self, amount: f32) -> Option<f32> {
        let amount = hidden_by(amount);
        if amount <= 0.0 || self.cutoff.is_nan() || self.cutoff >= OPEN_CUTOFF {
            return None;
        }
        let hidden = self.cutoff.max(LOWEST_CUTOFF);
        Some(OPEN_CUTOFF * (hidden / OPEN_CUTOFF).powf(amount))
    }

    /// Returns the cutoff of a sound that is hidden by `amount`, when distance has already brought the cutoff down to `by_distance`.
    /// The result is as far below `by_distance` as the cutoff of a hidden sound would be below the top.
    pub(crate) fn cutoff_with(&self, by_distance: Option<f32>, amount: f32) -> Option<f32> {
        match (by_distance, self.cutoff_at(amount)) {
            (Some(far), Some(hidden)) => Some((far * hidden / OPEN_CUTOFF).max(LOWEST_CUTOFF)),
            (far, None) => far,
            (None, hidden) => hidden,
        }
    }
}

/// Returns how hidden a sound is according to `amount`, from 0 to 1.
/// A value below 0 counts as 0, and a value above 1 counts as 1.
/// A value that is not a number counts as not hidden at all.
pub(crate) fn hidden_by(amount: f32) -> f32 {
    if amount.is_nan() {
        0.0
    } else {
        amount.clamp(0.0, 1.0)
    }
}

/// Returns the distance from `listener` to `position`, in units of the world.
/// The result is not a finite number if one of the two positions is not finite.
pub(crate) fn distance(listener: &Listener, position: Position) -> f32 {
    (position - listener.position).length()
}

/// Computes separate left and right gain multipliers for a sound at `source_position` as `listener` hears it.
/// Each multiplier is the gain that `attenuation` gives for the distance of the sound (see [`Attenuation`]), times a constant-power stereo pan.
/// The pan comes from the azimuth of the source relative to the right axis of the listener (`forward.cross(up)`).
///
/// The gains are finite for every pose.
/// These numbers scale every sample of the voice, and a gain that is a NaN would silence the voice completely (the mixer leaves out what is not a number).
/// A listener can have no right axis: when `forward` is along `up`, for example when a camera that is given the up of the world looks at the zenith, or when one of the two vectors is zero.
/// Such a listener hears the source centered, and still attenuated.
/// A source whose distance is not a finite number is silent.
///
/// A source at the position of the listener is to neither side of the listener.
/// This source is centred, like a source that is straight ahead: it is as loud as it is one step away, whichever side it comes from or goes to.
/// A source that has a size is heard less to its side as it gets nearer, within that size (see [`Attenuation::side_at`]): it is as loud, and nearer to the middle.
pub fn spatialize(
    listener: &Listener,
    source_position: Position,
    attenuation: &Attenuation,
) -> (f32, f32) {
    let offset = source_position - listener.position;
    let distance = offset.length();

    if !distance.is_finite() {
        // The position is infinite or not a number.
        // There is no place to pan the sound to, and `offset / distance` below would be NaN.
        return (0.0, 0.0);
    }

    let (gain, side) = (attenuation.gain_at(distance), attenuation.side_at(distance));
    // The code uses `normalize_or_zero`, not `normalize`.
    // The cross product is zero when `forward` and `up` are parallel, and to normalize zero is to compute 0/0.
    // A zero right axis gives a pan of 0, which is the exact center.
    let right = listener.forward.cross(listener.up).normalize_or_zero();
    let pan = if distance < 1e-6 {
        // A source at the position of the listener is to neither side.
        // The source is centred, like a source that is straight ahead, and the source is not louder because of this.
        // (Also, there is no direction to the source that the code could divide by its length.)
        0.0
    } else {
        // The source is to the side that the direction to the source says, and less to that side when the listener is inside the thing that makes the sound.
        offset.divided_by(distance).dot(right).clamp(-1.0, 1.0) * side
    };

    // Constant-power pan law: the angle goes over 0..=PI/2 while `pan` goes over -1..=1.
    // So the left and right gains follow a quarter of a sine wave and of a cosine wave, and not a simple linear crossfade.
    // This keeps the perceived loudness about constant when a source moves across the stereo field.
    let angle = (pan + 1.0) * std::f32::consts::FRAC_PI_4;
    (gain * angle.cos(), gain * angle.sin())
}

/// A position very near the listener that an engine has when the engine starts, at the left ear of this listener.
/// A sound at this position is heard on the left at exactly the gain at which it is played, to the last bit, and it is not heard at all on the right.
/// A test that listens on the left can rely on this.
#[cfg(test)]
pub(crate) const AT_THE_LEFT_EAR: Position = Position::new(0.0, 1e-5, 0.0);

#[cfg(test)]
mod tests {
    use super::*;

    fn listener_at_origin_facing_x() -> Listener {
        Listener {
            position: Position::ZERO,
            forward: Direction::X,
            up: Direction::Z,
            ..Listener::default()
        }
    }

    #[test]
    fn a_source_where_the_listener_is_is_centred_and_no_louder_than_next_to_it() {
        let listener = listener_at_origin_facing_x();
        let centred = std::f32::consts::FRAC_1_SQRT_2;
        let near = |heard: f32, expected: f32| (heard - expected).abs() < 1e-6;
        // The source is to neither side, at the same gains as a source that is straight ahead.
        // The source is not at its whole gain on both sides, because that would be one and a half times as loud as the source is anywhere else.
        let (l, r) = spatialize(&listener, Position::ZERO, &Attenuation::default());
        assert!(near(l, centred) && near(r, centred), "{l} {r}");

        // However near the source comes, and from whichever side, the source is as loud one step away as it is at the position of the listener.
        // On the way through the listener, the only thing that changes is the side of the source.
        for attenuation in [
            Attenuation::default(),
            Attenuation::linear(100.0),
            Attenuation::inverse(2.0, 60.0),
        ] {
            let there = spatialize(&listener, Position::ZERO, &attenuation);
            let loudness = |(l, r): (f32, f32)| l * l + r * r;
            for step in [1e-9, 1e-7, 1e-6, 1e-5, 1e-3, 1e-2] {
                let around = [
                    Position::new(step, 0.0, 0.0),
                    Position::new(-step, 0.0, 0.0),
                    Position::new(0.0, step, 0.0),
                    Position::new(0.0, -step, 0.0),
                    Position::new(0.0, 0.0, step),
                    Position::new(step, step, -step),
                ];
                for at in around {
                    let heard = spatialize(&listener, at, &attenuation);
                    assert!(
                        (loudness(heard) - loudness(there)).abs() < 1e-3,
                        "{heard:?} at {at:?}, {there:?} at the listener"
                    );
                }
            }
            // A source that is straight ahead of the listener, or straight above the listener, gives the same result as the source that is there, on the left side and on the right side.
            for at in [Position::new(1e-5, 0.0, 0.0), Position::new(0.0, 0.0, 1e-5)] {
                let (l, r) = spatialize(&listener, at, &attenuation);
                assert!(near(l, there.0) && near(r, there.1), "{l} {r} at {at:?}");
            }
        }

        // This is true for any position of the listener and for any direction that the listener faces.
        let elsewhere = Listener {
            position: Position::new(1e9, -3.0, 12.5),
            forward: Direction::new(0.0, 1.0, 0.0),
            up: Direction::Z,
            ..Listener::default()
        };
        let (l, r) = spatialize(&elsewhere, elsewhere.position, &Attenuation::default());
        assert!(near(l, centred) && near(r, centred), "{l} {r}");

        // A voice at the left ear is all on the left side, and its gain is exact to the last bit.
        // The tests that listen on the left side rely on this.
        let ear = spatialize(&listener, AT_THE_LEFT_EAR, &Attenuation::default());
        assert_eq!(ear.0, 1.0);
        assert!(ear.1.abs() < 1e-7, "{}", ear.1);
    }

    #[test]
    fn a_sound_is_less_to_one_side_the_nearer_it_is_within_its_minimum_distance() {
        let voice = Attenuation::inverse(2.0, 60.0);
        assert_eq!(voice.side_at(0.0), 0.0);
        assert_eq!(voice.side_at(0.5), 0.25);
        assert_eq!(voice.side_at(1.0), 0.5);
        assert_eq!(voice.side_at(2.0), 1.0);
        assert_eq!(voice.side_at(2.5), 1.0);
        assert_eq!(voice.side_at(1e30), 1.0);
        // A voice with no minimum distance is a point, and the whole voice is at its position.
        for point in [
            Attenuation::default(),
            Attenuation::linear(100.0),
            Attenuation {
                min_distance: -3.0,
                ..voice
            },
            Attenuation {
                min_distance: f32::NAN,
                ..voice
            },
        ] {
            for distance in [0.0, 1e-9, 0.5, 2.0, 1e30] {
                assert_eq!(point.side_at(distance), 1.0, "{point:?} at {distance}");
            }
        }
        // A voice that keeps its full gain at any distance is around the listener, wherever the voice is.
        let everywhere = Attenuation {
            min_distance: f32::INFINITY,
            ..voice
        };
        assert_eq!(everywhere.side_at(1e30), 0.0);
        // The result is always from 0 to 1, for any distance that is asked.
        for distance in [f32::NAN, f32::INFINITY, -1.0, f32::NEG_INFINITY] {
            for attenuation in [voice, everywhere, Attenuation::default()] {
                let side = attenuation.side_at(distance);
                assert!((0.0..=1.0).contains(&side), "{side} at {distance}");
            }
        }
        assert_eq!(voice.side_at(f32::NAN), 1.0);
        assert_eq!(voice.side_at(-1.0), 0.0);
    }

    #[test]
    fn a_sound_is_as_large_as_it_says_whatever_its_minimum_distance() {
        // A voice has no size unless the caller sets one.
        // With no size, the voice is as large as its minimum distance.
        for attenuation in [
            Attenuation::default(),
            Attenuation::linear(100.0),
            Attenuation::squared(100.0),
            Attenuation::inverse(2.0, 60.0),
            Attenuation::inverse(2.0, 60.0).with_far_cutoff(1500.0),
        ] {
            assert_eq!(attenuation.size, None, "{attenuation:?}");
        }
        let sized = Attenuation::inverse(2.0, 60.0)
            .with_far_cutoff(1500.0)
            .with_size(8.0);
        assert_eq!(sized.size, Some(8.0));
        assert_eq!(
            sized,
            Attenuation {
                min_distance: 2.0,
                max_distance: 60.0,
                rolloff: Rolloff::Inverse,
                far_cutoff: 1500.0,
                size: Some(8.0),
            }
        );
        assert_eq!(sized.with_far_cutoff(900.0).size, Some(8.0));

        // A voice that is larger than its minimum distance is around the listener from a larger distance.
        // The larger size does not make the voice louder.
        let voice = Attenuation::inverse(2.0, 60.0);
        for distance in [0.0, 1.0, 2.0, 4.0, 8.0, 30.0, 60.0] {
            assert_eq!(
                sized.with_far_cutoff(f32::INFINITY).gain_at(distance),
                voice.gain_at(distance)
            );
        }
        assert_eq!(sized.side_at(0.0), 0.0);
        assert_eq!(sized.side_at(2.0), 0.25);
        assert_eq!(sized.side_at(4.0), 0.5);
        assert_eq!(sized.side_at(8.0), 1.0);
        assert_eq!(sized.side_at(30.0), 1.0);
        // A voice can be smaller than its minimum distance.
        // A voice with no size at all is a point, even if the voice has a minimum distance.
        let small = voice.with_size(0.5);
        assert_eq!(small.side_at(0.25), 0.5);
        assert_eq!(small.side_at(0.5), 1.0);
        assert_eq!(small.side_at(1.0), 1.0);
        for none in [0.0, -4.0, f32::NAN, f32::NEG_INFINITY] {
            let point = voice.with_size(none);
            for distance in [0.0, 1e-9, 1.0, 2.0] {
                assert_eq!(point.side_at(distance), 1.0, "{none} at {distance}");
            }
        }
        // A voice with no minimum distance is as large as its size says in the same way.
        let waterfall = Attenuation::linear(200.0).with_size(15.0);
        assert_eq!(waterfall.side_at(7.5), 0.5);
        assert_eq!(waterfall.gain_at(7.5), 1.0 - 7.5 / 200.0);
        assert_eq!(
            Attenuation::linear(200.0)
                .with_size(f32::INFINITY)
                .side_at(1e30),
            0.0
        );

        // The listener hears the voice in this way.
        // At half of the way out, the voice is half-way to its side, and its gain is the gain that its distance gives.
        // When the voice passes through the listener, no step is a sudden jump.
        let listener = listener_at_origin_facing_x();
        let heard = |right: f64| spatialize(&listener, Position::new(0.0, -right, 0.0), &waterfall);
        let (l, r) = heard(7.5);
        let angle = 1.5 * std::f32::consts::FRAC_PI_4;
        let gain = waterfall.gain_at(7.5);
        assert!((l - gain * angle.cos()).abs() < 1e-5, "{l}");
        assert!((r - gain * angle.sin()).abs() < 1e-5, "{r}");
        let mut before = heard(-20.0);
        for step in -1999..=2000 {
            let now = heard(f64::from(step) / 100.0);
            assert!(
                (now.0 - before.0).abs() < 0.01 && (now.1 - before.1).abs() < 0.01,
                "{before:?} then {now:?} at {step}"
            );
            before = now;
        }
        assert!(heard(-15.0).1.abs() < 1e-6 && heard(15.0).0.abs() < 1e-6);
    }

    #[test]
    fn what_goes_through_the_listener_changes_sides_over_its_width() {
        let listener = listener_at_origin_facing_x();
        let voice = Attenuation::inverse(2.0, 60.0);
        // The voice is this far to the right of the listener, and this far ahead of the listener.
        // A value below zero means that the voice is to the left of the listener.
        let heard = |right: f64, ahead: f64| {
            spatialize(&listener, Position::new(ahead, -right, 0.0), &voice)
        };
        let near = |heard: f32, expected: f32| (heard - expected).abs() < 1e-5;
        // The place that the pan gives: all on the left side at -1, all on the right side at 1.
        let panned = |pan: f32| {
            let angle = (pan + 1.0) * std::f32::consts::FRAC_PI_4;
            (angle.cos(), angle.sin())
        };

        // Outside its minimum distance, the voice is fully on its side, as before.
        for right in [2.0, 2.5, 10.0] {
            let (l, r) = heard(right, 0.0);
            assert!(near(l, 0.0) && r > 0.0, "{l} {r} at {right}");
            let (l, r) = heard(-right, 0.0);
            assert!(near(r, 0.0) && l > 0.0, "{l} {r} at -{right}");
        }
        // Inside its minimum distance, the voice has its whole gain.
        // The voice goes to its side by the same part of the minimum distance as the voice is far to that side.
        // At half of the way out, the voice is half-way to the side.
        for right in [-1.9, -1.0, -0.5, 0.0, 0.25, 1.0, 1.5] {
            let (l, r) = heard(right, 0.0);
            let (left, rightmost) = panned(right as f32 / 2.0);
            assert!(near(l, left) && near(r, rightmost), "{l} {r} at {right}");
            assert!(near(l * l + r * r, 1.0), "{l} {r} at {right}");
        }
        // This is true at any place inside the minimum distance: ahead of the listener, behind the listener, or above the listener.
        for (right, ahead) in [(1.0, 1.0), (-0.5, 1.5), (1.2, -1.0), (0.3, 0.0)] {
            let (l, r) = heard(right, ahead);
            let (left, rightmost) = panned(right as f32 / 2.0);
            assert!(
                near(l, left) && near(r, rightmost),
                "{l} {r} at {right}, {ahead}"
            );
        }
        let above = spatialize(&listener, Position::new(0.0, -1.0, 1.0), &voice);
        assert!(near(above.0, panned(0.5).0) && near(above.1, panned(0.5).1));

        // So the voice goes from one side to the other side a little at a time.
        // The voice never goes back the other way, and no step is a sudden jump.
        let mut before = heard(-3.0, 0.0);
        for step in -299..=300 {
            let right = f64::from(step) / 100.0;
            let now = heard(right, 0.0);
            assert!(
                (now.0 - before.0).abs() < 0.02 && (now.1 - before.1).abs() < 0.02,
                "{before:?} then {now:?} at {right}"
            );
            // (The test checks this only from the edge of the minimum distance, because the voice gets louder when it comes near that edge.)
            if right > -2.0 && right <= 2.0 {
                assert!(
                    now.0 <= before.0 + 1e-6,
                    "{before:?} then {now:?} at {right}"
                );
                assert!(
                    now.1 >= before.1 - 1e-6,
                    "{before:?} then {now:?} at {right}"
                );
            }
            before = now;
        }

        // A point has no width over which it can change sides.
        // A point is all on one side, then all on the other side.
        let point = Attenuation::linear(60.0);
        let (l, r) = spatialize(&listener, Position::new(0.0, 1e-3, 0.0), &point);
        assert!(l > 0.99 && near(r, 0.0), "{l} {r}");
        let (l, r) = spatialize(&listener, Position::new(0.0, -1e-3, 0.0), &point);
        assert!(r > 0.99 && near(l, 0.0), "{l} {r}");
    }

    #[test]
    fn a_source_directly_ahead_is_centered() {
        let listener = listener_at_origin_facing_x();
        let (l, r) = spatialize(
            &listener,
            Position::new(100.0, 0.0, 0.0),
            &Attenuation::default(),
        );
        assert!(
            (l - r).abs() < 1e-5,
            "expected centered pan, got l={l} r={r}"
        );
    }

    #[test]
    fn a_source_to_the_right_is_louder_in_the_right_channel() {
        let listener = listener_at_origin_facing_x();
        // right = forward(X).cross(up(Z)) = X.cross(Z) = -Y, so a source at -Y is to the right of the listener.
        let (l, r) = spatialize(
            &listener,
            Position::new(0.0, -100.0, 0.0),
            &Attenuation::default(),
        );
        assert!(r > l, "expected right channel louder, got l={l} r={r}");
    }

    #[test]
    fn a_source_to_the_left_is_louder_in_the_left_channel() {
        let listener = listener_at_origin_facing_x();
        let (l, r) = spatialize(
            &listener,
            Position::new(0.0, 100.0, 0.0),
            &Attenuation::default(),
        );
        assert!(l > r, "expected left channel louder, got l={l} r={r}");
    }

    #[test]
    fn attenuation_fades_linearly_with_distance() {
        let listener = listener_at_origin_facing_x();
        let (near_l, _) = spatialize(
            &listener,
            Position::new(0.0, 100.0, 0.0),
            &Attenuation::linear(1000.0),
        );
        let (far_l, _) = spatialize(
            &listener,
            Position::new(0.0, 900.0, 0.0),
            &Attenuation::linear(1000.0),
        );
        assert!(far_l < near_l, "expected a farther source to be quieter");
    }

    /// The gain on each side for a centered source that is `distance` away, when the sound fades to nothing at 1000.
    fn centered_gain_at(distance: f32) -> f32 {
        (1.0 - distance / 1000.0) * std::f32::consts::FRAC_1_SQRT_2
    }

    #[test]
    fn a_listener_looking_along_its_own_up_axis_hears_the_source_centered() {
        // `forward` x `up` is zero here, so there is no right axis to pan against.
        // In the past, the result was (NaN, NaN).
        let listener = Listener {
            position: Position::ZERO,
            forward: Direction::Z,
            up: Direction::Z,
            ..Listener::default()
        };
        let (l, r) = spatialize(
            &listener,
            Position::new(100.0, 0.0, 0.0),
            &Attenuation::linear(1000.0),
        );
        assert_eq!(l, r);
        assert!((l - centered_gain_at(100.0)).abs() < 1e-6, "l = {l}");
    }

    #[test]
    fn a_listener_with_an_unusable_orientation_hears_the_source_centered() {
        for (forward, up) in [
            (Direction::ZERO, Direction::Z),
            (Direction::X, Direction::ZERO),
            (Direction::X, Direction::new(-1.0, 0.0, 0.0)),
            (Direction::new(f32::NAN, f32::NAN, f32::NAN), Direction::Z),
            (
                Direction::X,
                Direction::new(f32::INFINITY, f32::INFINITY, f32::INFINITY),
            ),
        ] {
            let listener = Listener {
                position: Position::ZERO,
                forward,
                up,
                ..Listener::default()
            };
            let (l, r) = spatialize(
                &listener,
                Position::new(0.0, 100.0, 0.0),
                &Attenuation::linear(1000.0),
            );
            assert_eq!(l, r, "forward {forward:?}, up {up:?}");
            assert!(
                (l - centered_gain_at(100.0)).abs() < 1e-6,
                "forward {forward:?}, up {up:?}: {l}"
            );
        }
    }

    #[test]
    fn a_source_with_no_finite_distance_is_silent_not_nan() {
        let listener = listener_at_origin_facing_x();
        for position in [
            Position::new(f64::NAN, 0.0, 0.0),
            Position::new(0.0, f64::INFINITY, 0.0),
            // This value is finite, but it is larger than what the `f32` offset can hold.
            Position::new(0.0, 0.0, 1e300),
        ] {
            assert_eq!(
                spatialize(&listener, position, &Attenuation::linear(1000.0)),
                (0.0, 0.0),
                "{position:?}"
            );
        }
    }

    #[test]
    fn a_source_beyond_max_distance_is_silent_not_negative() {
        let listener = listener_at_origin_facing_x();
        let (l, r) = spatialize(
            &listener,
            Position::new(0.0, 5000.0, 0.0),
            &Attenuation::linear(1000.0),
        );
        assert_eq!((l, r), (0.0, 0.0));
    }
    /// A listener at the origin that moves at `velocity`.
    fn moving(velocity: Velocity) -> Listener {
        Listener {
            velocity,
            ..Listener::default()
        }
    }

    const SOUND: f32 = DEFAULT_SPEED_OF_SOUND;
    const AHEAD: Position = Position::new(100.0, 0.0, 0.0);
    /// One tenth of the speed of sound, along X.
    const TENTH: Velocity = Velocity::new(34.3, 0.0, 0.0);
    const BACK: Velocity = Velocity::new(-34.3, 0.0, 0.0);

    #[test]
    fn what_closes_in_is_heard_higher_and_what_draws_apart_lower() {
        let still = Listener::default();
        let near = |heard: f32, expected: f32| (heard - expected).abs() < 1e-5;
        // The source moves towards the listener, and then away from the listener.
        // The wave is squeezed in the first case, and stretched in the second case, on its way.
        assert!(near(doppler(&still, AHEAD, BACK, SOUND), 1.0 / 0.9));
        assert!(near(doppler(&still, AHEAD, TENTH, SOUND), 1.0 / 1.1));
        // The listener moves towards the source, and then away from the source.
        // The result is the same, because the movement is the same for the listener.
        assert!(near(
            doppler(&moving(TENTH), AHEAD, Velocity::ZERO, SOUND),
            1.0 / 0.9
        ));
        assert!(near(
            doppler(&moving(BACK), AHEAD, Velocity::ZERO, SOUND),
            1.0 / 1.1
        ));
        // Both move at the same time: they come closer at two tenths of the speed of sound.
        assert!(near(doppler(&moving(TENTH), AHEAD, BACK, SOUND), 1.0 / 0.8));
        // The position of the source, seen from the listener, decides which movement is towards and which movement is away.
        // When the source is behind the listener, the same movements have the opposite effect.
        let behind = Position::new(-100.0, 0.0, 0.0);
        assert!(near(doppler(&still, behind, BACK, SOUND), 1.0 / 1.1));
        assert!(near(
            doppler(&moving(TENTH), behind, Velocity::ZERO, SOUND),
            1.0 / 1.1
        ));
        // This is true wherever the listener and the source are in the world.
        let far = Position::new(1e9, 2e9, -3e9);
        let from_far = Listener {
            position: far,
            ..moving(TENTH)
        };
        let ahead_of_far = Position::new(1e9 + 50.0, 2e9, -3e9);
        assert!(near(
            doppler(&from_far, ahead_of_far, BACK, SOUND),
            1.0 / 0.8
        ));

        // The speeds are compared with the speed of sound.
        // A world can use other units, or a world can want a stronger effect.
        let slower = Velocity::new(-3.43, 0.0, 0.0);
        assert!(near(
            doppler(&still, AHEAD, slower, SOUND / 10.0),
            1.0 / 0.9
        ));
        assert!(near(doppler(&still, AHEAD, slower, SOUND), 1.0 / 0.99));
    }

    #[test]
    fn it_is_how_the_two_move_against_each_other_that_counts() {
        let near = |heard: f32, expected: f32| (heard - expected).abs() < 1e-5;
        // A source comes closer, at one tenth of the speed of sound, to a listener at rest.
        // Then the same source and the same listener are carried along together: at the speed of a train, around a sun at thirty kilometres per second, and faster than anything can go.
        let at_rest = doppler(&Listener::default(), AHEAD, BACK, SOUND);
        assert!(near(at_rest, 1.0 / 0.9));
        for carried in [
            Velocity::new(60.0, 0.0, 0.0),
            Velocity::new(-60.0, 25.0, 3.0),
            Velocity::new(29_780.0, 0.0, 0.0),
            Velocity::new(-21_000.0, 21_000.0, 500.0),
            Velocity::new(1e6, -1e6, 1e6),
        ] {
            let source = Velocity::new(carried.x - 34.3, carried.y, carried.z);
            let heard = doppler(&moving(carried), AHEAD, source, SOUND);
            assert!((heard - at_rest).abs() < 2e-4, "{carried:?}: {heard}");
            // When there is no movement between the listener and the source, the Doppler changes nothing, exact to the bit.
            assert_eq!(doppler(&moving(carried), AHEAD, carried, SOUND), 1.0);
            // This is true wherever the source is, seen from the listener: to one side, below, or neither of these.
            // In each case the two come closer along the line between them.
            for (place, towards) in [
                (Position::new(0.0, 100.0, 0.0), (0.0, -1.0, 0.0)),
                (Position::new(0.0, 0.0, -100.0), (0.0, 0.0, 1.0)),
                (
                    Position::new(30.0, -40.0, 120.0),
                    (-3.0 / 13.0, 4.0 / 13.0, -12.0 / 13.0),
                ),
            ] {
                let source = Velocity::new(
                    carried.x + 34.3 * towards.0,
                    carried.y + 34.3 * towards.1,
                    carried.z + 34.3 * towards.2,
                );
                let heard = doppler(&moving(carried), place, source, SOUND);
                assert!(
                    (heard - at_rest).abs() < 3e-4,
                    "{carried:?}, {place:?}: {heard}"
                );
            }
        }
        // It makes no difference which of the two is said to move.
        for (listener, source) in [
            (TENTH, Velocity::ZERO),
            (Velocity::ZERO, BACK),
            (
                Velocity::new(17.15, 0.0, 0.0),
                Velocity::new(-17.15, 0.0, 0.0),
            ),
            (
                Velocity::new(343.0, 9.0, 0.0),
                Velocity::new(308.7, 9.0, 0.0),
            ),
        ] {
            let heard = doppler(&moving(listener), AHEAD, source, SOUND);
            assert!(near(heard, 1.0 / 0.9), "{listener:?}, {source:?}: {heard}");
        }
    }

    #[test]
    fn only_movement_along_the_line_between_the_two_counts() {
        // A movement that goes past at a right angle leaves the sound as it is.
        for across in [
            Velocity::new(0.0, 34.3, 0.0),
            Velocity::new(0.0, 0.0, -90.0),
        ] {
            assert_eq!(doppler(&Listener::default(), AHEAD, across, SOUND), 1.0);
            assert_eq!(doppler(&moving(across), AHEAD, Velocity::ZERO, SOUND), 1.0);
        }
        // For a movement at a slant, only the part of the movement that is along the line counts.
        let slant = Velocity::new(-34.3, 500.0, 0.0);
        let heard = doppler(&Listener::default(), AHEAD, slant, SOUND);
        assert!((heard - 1.0 / 0.9).abs() < 1e-5, "{heard}");
        // When the two move side by side at the same speed, or when nothing moves, the sound stays as it is, exact to the bit.
        assert_eq!(doppler(&moving(TENTH), AHEAD, TENTH, SOUND), 1.0);
        assert_eq!(
            doppler(&Listener::default(), AHEAD, Velocity::ZERO, SOUND),
            1.0
        );
    }

    #[test]
    fn nothing_is_heard_as_moving_faster_than_half_the_speed_of_sound() {
        let still = Listener::default();
        // At half the speed of sound, the pitch is one octave higher.
        // The pitch is never more than one octave higher at any speed, and this includes the speed of sound and the speeds above it.
        for speed in [171.5, 343.0, 1e6, f32::INFINITY] {
            let closing = Velocity::new(-speed, 0.0, 0.0);
            let parting = Velocity::new(speed, 0.0, 0.0);
            assert_eq!(doppler(&still, AHEAD, closing, SOUND), 2.0, "{speed}");
            assert_eq!(doppler(&still, AHEAD, parting, SOUND), 1.0 / 1.5, "{speed}");
            // This is true whichever of the two moves.
            assert_eq!(doppler(&moving(parting), AHEAD, Velocity::ZERO, SOUND), 2.0);
            assert_eq!(
                doppler(&moving(closing), AHEAD, Velocity::ZERO, SOUND),
                1.0 / 1.5
            );
            // Both can also move, each one towards the other or each one away from the other.
            // The change is not larger in that case.
            if speed.is_finite() {
                assert_eq!(doppler(&moving(parting), AHEAD, closing, SOUND), 2.0);
                assert_eq!(doppler(&moving(closing), AHEAD, parting, SOUND), 1.0 / 1.5);
            }
        }
    }

    #[test]
    fn where_there_is_nothing_to_go_by_nothing_is_shifted() {
        let still = Listener::default();
        // A speed of sound that is not a valid speed.
        for sound in [0.0, -343.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert_eq!(doppler(&still, AHEAD, BACK, sound), 1.0, "{sound}");
            assert_eq!(doppler(&moving(TENTH), AHEAD, BACK, sound), 1.0, "{sound}");
        }
        // The listener and the source are at the same place, so there is no line between them to move along.
        assert_eq!(doppler(&still, Position::ZERO, BACK, SOUND), 1.0);
        // A position that is not a valid position.
        for nowhere in [f64::NAN, f64::INFINITY] {
            let position = Position::new(nowhere, 0.0, 0.0);
            assert_eq!(doppler(&moving(TENTH), position, BACK, SOUND), 1.0);
            let lost = Listener {
                position,
                ..moving(TENTH)
            };
            assert_eq!(doppler(&lost, AHEAD, BACK, SOUND), 1.0);
        }
        // A velocity that is not a number counts as no movement.
        // This applies only to the one that has this velocity.
        // The velocity of the other one still counts.
        let unknown = Velocity::new(f32::NAN, 0.0, 0.0);
        assert_eq!(doppler(&still, AHEAD, unknown, SOUND), 1.0);
        assert_eq!(doppler(&moving(unknown), AHEAD, Velocity::ZERO, SOUND), 1.0);
        let heard = doppler(&moving(TENTH), AHEAD, unknown, SOUND);
        assert!((heard - 1.0 / 0.9).abs() < 1e-5, "{heard}");
        let heard = doppler(&moving(unknown), AHEAD, BACK, SOUND);
        assert!((heard - 1.0 / 0.9).abs() < 1e-5, "{heard}");
        // This is true whichever part of the velocity is not a number.
        for unknown in [
            Velocity::new(0.0, f32::NAN, 0.0),
            Velocity::new(0.0, 0.0, f32::NAN),
        ] {
            let heard = doppler(&moving(unknown), AHEAD, BACK, SOUND);
            assert!((heard - 1.0 / 0.9).abs() < 1e-5, "{heard}");
            assert_eq!(doppler(&still, AHEAD, unknown, SOUND), 1.0);
        }
        // One of the two moves faster than any number across the line between the two, or both move faster than any number along the line.
        // Then nothing can tell how the two move against each other.
        let across = Velocity::new(0.0, f32::INFINITY, 0.0);
        assert_eq!(doppler(&still, AHEAD, across, SOUND), 1.0);
        let headlong = Velocity::new(f32::INFINITY, 0.0, 0.0);
        let headlong_too = Velocity::new(f32::INFINITY, 1.0, 0.0);
        assert_eq!(doppler(&moving(headlong), AHEAD, headlong_too, SOUND), 1.0);
        // For any numbers, the result is a value that can multiply a pitch.
        let wild = [
            0.0,
            -1e30,
            1e30,
            f32::MAX,
            f32::MIN,
            f32::MIN_POSITIVE,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
        ];
        for &a in &wild {
            for &b in &wild {
                for sound in [f32::MIN_POSITIVE, 1.0, 343.0, f32::MAX] {
                    let heard = doppler(
                        &moving(Velocity::new(a, b, a)),
                        AHEAD,
                        Velocity::new(b, a, b),
                        sound,
                    );
                    assert!(heard.is_finite() && heard > 0.0, "{a} {b} {sound}: {heard}");
                }
            }
        }
    }
    #[test]
    fn each_rolloff_goes_from_the_gain_to_silence_its_own_way() {
        let near = |heard: f32, expected: f32| {
            assert!((heard - expected).abs() < 1e-6, "{heard}, not {expected}");
        };
        // The gain goes down evenly: by the same amount for every unit.
        let linear = Attenuation::linear(1000.0);
        for (distance, gain) in [(0.0, 1.0), (250.0, 0.75), (500.0, 0.5), (1000.0, 0.0)] {
            near(linear.gain_at(distance), gain);
        }
        near(linear.gain_at(5000.0), 0.0);
        // The square of the gain above.
        let squared = Attenuation::squared(1000.0);
        for (distance, gain) in [(0.0, 1.0), (250.0, 0.5625), (500.0, 0.25), (1000.0, 0.0)] {
            near(squared.gain_at(distance), gain);
        }
        // The gain is halved each time the distance doubles, starting from the minimum distance.
        // The gain that this would leave at the maximum distance is subtracted.
        let inverse = Attenuation::inverse(10.0, 1000.0);
        near(inverse.gain_at(5.0), 1.0);
        near(inverse.gain_at(10.0), 1.0);
        near(inverse.gain_at(20.0), (0.5 - 0.01) / 0.99);
        near(inverse.gain_at(100.0), (0.1 - 0.01) / 0.99);
        near(inverse.gain_at(1000.0), 0.0);
        // With no maximum distance, the gain is halved each time the distance doubles and nothing else is done, for ever.
        let open = Attenuation::inverse(10.0, f32::INFINITY);
        for (distance, gain) in [(20.0, 0.5), (40.0, 0.25), (1e6, 1e-5)] {
            near(open.gain_at(distance), gain);
        }

        // Each rolloff starts from the minimum distance.
        let from_a_hundred = |rolloff| Attenuation {
            min_distance: 100.0,
            max_distance: 500.0,
            rolloff,
            far_cutoff: f32::INFINITY,
            size: None,
        };
        for rolloff in ROLLOFFS {
            let attenuation = from_a_hundred(rolloff);
            near(attenuation.gain_at(0.0), 1.0);
            near(attenuation.gain_at(100.0), 1.0);
            assert!(attenuation.gain_at(101.0) < 1.0, "{rolloff:?}");
            assert!(attenuation.gain_at(499.0) > 0.0, "{rolloff:?}");
            near(attenuation.gain_at(500.0), 0.0);
        }
        near(from_a_hundred(Rolloff::Linear).gain_at(300.0), 0.5);
        near(from_a_hundred(Rolloff::Squared).gain_at(300.0), 0.25);
        near(
            from_a_hundred(Rolloff::Inverse).gain_at(300.0),
            (1.0 / 3.0 - 0.2) / 0.8,
        );

        // The default attenuation is the same as it always was.
        assert_eq!(
            Attenuation::default(),
            Attenuation::linear(DEFAULT_MAX_DISTANCE)
        );
        assert_eq!(Rolloff::default(), Rolloff::Linear);
        for distance in [0.0f32, 1.0, 333.0, 19_999.0, 20_000.0, 1e9] {
            let before = (1.0 - distance / DEFAULT_MAX_DISTANCE).clamp(0.0, 1.0);
            assert_eq!(Attenuation::default().gain_at(distance), before);
        }
        // Each rolloff keeps its own number, which is the number that represents the rolloff in a bank.
        assert_eq!(
            ROLLOFFS,
            [Rolloff::Linear, Rolloff::Squared, Rolloff::Inverse]
        );
    }

    #[test]
    fn a_sound_is_never_louder_for_being_further_and_never_jumps() {
        let ranges = [
            (0.0, 100.0),
            (1.0, 80.0),
            (10.0, 11.0),
            (50.0, 20_000.0),
            (0.001, 1e6),
            // A world with a large unit: the whole world is within one unit.
            (0.01, 0.5),
        ];
        for rolloff in ROLLOFFS {
            for (min_distance, max_distance) in ranges {
                if rolloff == Rolloff::Inverse && min_distance == 0.0 {
                    // This case has nothing to halve from: see below.
                    continue;
                }
                let attenuation = Attenuation {
                    min_distance,
                    max_distance,
                    rolloff,
                    far_cutoff: f32::INFINITY,
                    size: None,
                };
                // The test goes from zero to twice the maximum distance, with steps that grow with the distance.
                let mut distance = 0.0f32;
                let mut before = 1.0f32;
                while distance < 2.0 * max_distance {
                    let gain = attenuation.gain_at(distance);
                    assert!(
                        (0.0..=1.0).contains(&gain) && gain <= before,
                        "{attenuation:?} at {distance}: {gain} after {before}"
                    );
                    assert!(
                        before - gain < 0.01,
                        "{attenuation:?} at {distance}: from {before} to {gain}"
                    );
                    before = gain;
                    let step = (distance - min_distance).abs().max(min_distance) / 500.0;
                    distance += step.clamp(1e-6, (max_distance - min_distance) / 500.0);
                }
                assert_eq!(before, 0.0, "{attenuation:?}");
            }
        }
    }

    #[test]
    fn distances_that_make_no_sense_still_make_a_gain() {
        for rolloff in ROLLOFFS {
            let with = |min_distance: f32, max_distance: f32| Attenuation {
                min_distance,
                max_distance,
                rolloff,
                far_cutoff: f32::INFINITY,
                size: None,
            };
            // A minimum distance that is below zero, or that is not a number, counts as no minimum distance.
            for none in [-5.0, f32::NEG_INFINITY, f32::NAN] {
                for distance in [0.0, 30.0, 70.0, 100.0] {
                    assert_eq!(
                        with(none, 100.0).gain_at(distance),
                        with(0.0, 100.0).gain_at(distance),
                        "{rolloff:?}, {none}, {distance}"
                    );
                }
            }
            // A maximum distance that is not larger than the minimum distance, or that is not a number, gives all or nothing.
            // The change from all to nothing is at the minimum distance.
            for cut in [50.0, 10.0, 0.0, -1.0, f32::NAN, f32::NEG_INFINITY] {
                let attenuation = with(50.0, cut);
                assert_eq!(attenuation.gain_at(50.0), 1.0, "{rolloff:?}, {cut}");
                assert_eq!(attenuation.gain_at(50.001), 0.0, "{rolloff:?}, {cut}");
            }
            // A minimum distance that is beyond every distance: the sound is never quieter.
            assert_eq!(with(f32::INFINITY, 10.0).gain_at(1e30), 1.0);
            // A distance that is not a valid distance is too far to hear.
            assert_eq!(with(1.0, 100.0).gain_at(f32::NAN), 0.0);
            assert_eq!(with(1.0, f32::INFINITY).gain_at(f32::INFINITY), 0.0);
            // For any three numbers, the result is a value that can scale a sound.
            let wild = [
                0.0,
                -1.0,
                1e-30,
                1.0,
                1e30,
                f32::MAX,
                f32::INFINITY,
                f32::NEG_INFINITY,
                f32::NAN,
            ];
            for min_distance in wild {
                for max_distance in wild {
                    for distance in wild {
                        let gain = with(min_distance, max_distance).gain_at(distance);
                        assert!(
                            (0.0..=1.0).contains(&gain),
                            "{rolloff:?} {min_distance} {max_distance} at {distance}: {gain}"
                        );
                    }
                }
            }
        }
        // With no maximum distance, the two rolloffs that count from the maximum distance have nothing to count from.
        // The sound is never quieter, except at an infinite distance.
        for rolloff in [Rolloff::Linear, Rolloff::Squared] {
            let open = Attenuation {
                min_distance: 0.0,
                max_distance: f32::INFINITY,
                rolloff,
                far_cutoff: f32::INFINITY,
                size: None,
            };
            assert_eq!(open.gain_at(1e30), 1.0);
        }
        // The rolloff that halves the gain needs a distance to double.
        // With a minimum distance of zero, the sound is silent one step away.
        let from_nothing = Attenuation::inverse(0.0, 100.0);
        assert_eq!(from_nothing.gain_at(0.0), 1.0);
        assert_eq!(from_nothing.gain_at(1.0), 0.0);
    }

    #[test]
    fn a_source_is_heard_at_what_its_attenuation_makes_of_its_distance() {
        let listener = listener_at_origin_facing_x();
        let centred = std::f32::consts::FRAC_1_SQRT_2;
        let ahead = |distance: f64| Position::new(distance, 0.0, 0.0);
        let attenuation = Attenuation::inverse(10.0, 1000.0);
        for (distance, gain) in [(5.0, 1.0), (20.0, 0.49 / 0.99), (2000.0, 0.0)] {
            let (l, r) = spatialize(&listener, ahead(distance), &attenuation);
            assert!((l - gain * centred).abs() < 1e-6, "{l} at {distance}");
            assert!((r - gain * centred).abs() < 1e-6, "{r} at {distance}");
        }
        // This is true from any position of the listener.
        let elsewhere = Listener {
            position: Position::new(1e9, 0.0, 0.0),
            ..listener
        };
        let (l, _) = spatialize(
            &elsewhere,
            Position::new(1e9 + 20.0, 0.0, 0.0),
            &attenuation,
        );
        assert!((l - 0.49 / 0.99 * centred).abs() < 1e-6, "{l}");
    }
    #[test]
    fn distance_brings_the_cutoff_down_by_as_many_octaves_for_each_step() {
        let near = |heard: Option<f32>, expected: f32| {
            let heard = heard.expect("dulled there");
            assert!(
                (heard / expected - 1.0).abs() < 1e-5,
                "{heard}, not {expected}"
            );
        };
        // The cutoff is four octaves below the top at one thousand units.
        // So the cutoff goes down by one octave every two hundred and fifty units.
        let dulled = Attenuation::linear(1000.0).with_far_cutoff(1250.0);
        assert_eq!(dulled.cutoff_at(0.0), None);
        near(dulled.cutoff_at(250.0), 10_000.0);
        near(dulled.cutoff_at(500.0), 5000.0);
        near(dulled.cutoff_at(750.0), 2500.0);
        assert_eq!(dulled.cutoff_at(1000.0), Some(1250.0));
        // The cutoff does not go lower than that, at any distance.
        assert_eq!(dulled.cutoff_at(5000.0), Some(1250.0));
        assert_eq!(dulled.cutoff_at(f32::INFINITY), Some(1250.0));
        // The cutoff goes down from the minimum distance, not from the listener.
        // The cutoff is the same for every way that the gain goes down.
        for rolloff in ROLLOFFS {
            let from_a_hundred = Attenuation {
                min_distance: 100.0,
                max_distance: 500.0,
                rolloff,
                far_cutoff: 1250.0,
                size: None,
            };
            assert_eq!(from_a_hundred.cutoff_at(50.0), None);
            assert_eq!(from_a_hundred.cutoff_at(100.0), None);
            near(from_a_hundred.cutoff_at(300.0), 5000.0);
            assert_eq!(from_a_hundred.cutoff_at(500.0), Some(1250.0));
        }
        // The cutoff is never higher when the distance is larger.
        let mut before = OPEN_CUTOFF;
        for step in 1..=2200 {
            let cutoff = dulled.cutoff_at(step as f32 * 0.5).unwrap();
            assert!(
                cutoff <= before && cutoff >= 1250.0,
                "{cutoff} after {before}"
            );
            before = cutoff;
        }

        // The builder changes the far cutoff and nothing else.
        assert_eq!(
            dulled,
            Attenuation {
                far_cutoff: 1250.0,
                ..Attenuation::linear(1000.0)
            }
        );
        assert_eq!(
            dulled.gain_at(250.0),
            Attenuation::linear(1000.0).gain_at(250.0)
        );
    }

    #[test]
    fn where_there_is_nothing_to_dull_nothing_is() {
        // By default, nothing is dulled at any distance.
        for attenuation in [
            Attenuation::default(),
            Attenuation::linear(100.0),
            Attenuation::squared(100.0),
            Attenuation::inverse(1.0, 100.0),
        ] {
            assert_eq!(attenuation.far_cutoff, f32::INFINITY);
            assert!(!attenuation.dulls());
            for distance in [0.0, 50.0, 100.0, 1e9] {
                assert_eq!(attenuation.cutoff_at(distance), None);
            }
        }
        // A far cutoff that is at the top of the range that people hear, or above it, or not a number, counts as no far cutoff.
        for open in [OPEN_CUTOFF, 30_000.0, f32::INFINITY, f32::NAN] {
            let attenuation = Attenuation::linear(100.0).with_far_cutoff(open);
            assert!(!attenuation.dulls(), "{open}");
            assert_eq!(attenuation.cutoff_at(100.0), None, "{open}");
        }
        // A far cutoff that is just below the top of that range counts as a far cutoff.
        let barely = Attenuation::linear(100.0).with_far_cutoff(19_999.0);
        assert!(barely.dulls());
        assert_eq!(barely.cutoff_at(100.0), Some(19_999.0));
        // A far cutoff that is below the bottom of the range that people hear becomes the bottom of that range.
        for low in [5.0, 0.0, -100.0, f32::NEG_INFINITY] {
            let attenuation = Attenuation::linear(100.0).with_far_cutoff(low);
            assert_eq!(attenuation.cutoff_at(100.0), Some(20.0), "{low}");
        }
        // With no maximum distance, the cutoff has no end point to go down to.
        let open_ended = Attenuation::inverse(1.0, f32::INFINITY).with_far_cutoff(500.0);
        assert!(open_ended.dulls());
        assert_eq!(open_ended.cutoff_at(1e9), None);
        // When the minimum distance and the maximum distance are the same, the result is all or nothing.
        let cut = Attenuation {
            min_distance: 50.0,
            ..Attenuation::linear(50.0).with_far_cutoff(500.0)
        };
        assert_eq!(cut.cutoff_at(50.0), None);
        assert_eq!(cut.cutoff_at(50.01), Some(500.0));
        // A distance that is not a valid distance is too far to hear, and too far for the cutoff.
        assert_eq!(barely.cutoff_at(f32::NAN), None);
        // For any numbers, the result is no cutoff, or a frequency that people can hear.
        let wild = [
            0.0,
            -1.0,
            1e-30,
            1.0,
            1e30,
            f32::MAX,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
        ];
        for min_distance in wild {
            for max_distance in wild {
                for far_cutoff in wild {
                    for distance in wild {
                        let attenuation = Attenuation {
                            min_distance,
                            max_distance,
                            rolloff: Rolloff::Linear,
                            far_cutoff,
                            size: None,
                        };
                        if let Some(cutoff) = attenuation.cutoff_at(distance) {
                            assert!(
                                (20.0..=OPEN_CUTOFF).contains(&cutoff),
                                "{attenuation:?} at {distance}: {cutoff}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn how_far_a_place_is_from_the_listener() {
        let listener = Listener {
            position: Position::new(1e9, 0.0, 0.0),
            ..Listener::default()
        };
        assert_eq!(distance(&listener, Position::new(1e9 + 3.0, 4.0, 0.0)), 5.0);
        assert_eq!(distance(&listener, listener.position), 0.0);
        assert!(!distance(&listener, Position::new(f64::NAN, 0.0, 0.0)).is_finite());
    }
    #[test]
    fn being_hidden_takes_of_a_sound_what_the_occlusion_says() {
        let wall = Muffling {
            gain: 0.2,
            cutoff: 1250.0,
        };
        let near = |heard: f32, expected: f32| {
            assert!(
                (heard / expected - 1.0).abs() < 1e-5,
                "{heard}, not {expected}"
            );
        };
        // The gain goes down evenly, from the whole gain to the gain that is left.
        for (amount, gain) in [(0.0, 1.0), (0.25, 0.8), (0.5, 0.6), (1.0, 0.2)] {
            near(wall.gain_at(amount), gain);
        }
        // The cutoff goes down by the same number of octaves for each step: four octaves in total.
        assert_eq!(wall.cutoff_at(0.0), None);
        near(wall.cutoff_at(0.25).unwrap(), 10_000.0);
        near(wall.cutoff_at(0.5).unwrap(), 5000.0);
        assert_eq!(wall.cutoff_at(1.0), Some(1250.0));
        // A sound cannot be more hidden than fully hidden, and cannot be less hidden than not hidden at all.
        for (said, is) in [
            (-3.0, 0.0),
            (1.5, 1.0),
            (f32::INFINITY, 1.0),
            (f32::NAN, 0.0),
        ] {
            assert_eq!(hidden_by(said), is, "{said}");
            assert_eq!(wall.gain_at(said), wall.gain_at(is), "{said}");
            assert_eq!(wall.cutoff_at(said), wall.cutoff_at(is), "{said}");
        }
        assert_eq!(hidden_by(0.375), 0.375);

        // By default, a hidden sound keeps a third of its gain, and keeps what is under 800 Hz.
        // This is the effect of being hidden, until the caller sets other values.
        // An obstructed sound keeps half of the sound that comes straight, and keeps what is under 1500 Hz.
        let usual = Muffling::default();
        near(usual.gain_at(1.0), 0.3);
        assert_eq!(usual.cutoff_at(1.0), Some(800.0));
        assert_eq!(usual, Muffling::OCCLUSION);
        assert_eq!(Muffling::OBSTRUCTION.gain_at(1.0), 0.5);
        assert_eq!(Muffling::OBSTRUCTION.cutoff_at(1.0), Some(1500.0));
    }

    #[test]
    fn an_occlusion_that_makes_no_sense_still_makes_a_sound() {
        let with = |gain: f32, cutoff: f32| Muffling { gain, cutoff };
        // A gain that is more than the whole gain counts as the whole gain, and a gain that is less than zero counts as zero.
        // A gain that is not a number changes nothing.
        assert_eq!(with(3.0, 800.0).gain_at(1.0), 1.0);
        assert_eq!(with(f32::INFINITY, 800.0).gain_at(0.5), 1.0);
        assert_eq!(with(-1.0, 800.0).gain_at(1.0), 0.0);
        assert_eq!(with(-1.0, 800.0).gain_at(0.5), 0.5);
        assert_eq!(with(f32::NAN, 800.0).gain_at(1.0), 1.0);
        // A cutoff that is at the top of the range that people hear, or above it, or not a number, dulls nothing.
        // A cutoff that is below the bottom of that range becomes the bottom of that range.
        for open in [OPEN_CUTOFF, 48_000.0, f32::INFINITY, f32::NAN] {
            assert_eq!(with(0.5, open).cutoff_at(1.0), None, "{open}");
        }
        assert_eq!(with(0.5, 19_999.0).cutoff_at(1.0), Some(19_999.0));
        for low in [5.0, 0.0, -80.0, f32::NEG_INFINITY] {
            assert_eq!(with(0.5, low).cutoff_at(1.0), Some(20.0), "{low}");
        }
        // This is true for any three numbers.
        let wild = [
            0.0,
            -1.0,
            1e-30,
            0.5,
            1.0,
            1e30,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
        ];
        for gain in wild {
            for cutoff in wild {
                for amount in wild {
                    let occlusion = with(gain, cutoff);
                    let heard = occlusion.gain_at(amount);
                    assert!((0.0..=1.0).contains(&heard), "{occlusion:?} at {amount}");
                    for by_distance in [None, Some(20.0), Some(700.0), Some(19_000.0)] {
                        if let Some(cutoff) = occlusion.cutoff_with(by_distance, amount) {
                            assert!(
                                (20.0..=OPEN_CUTOFF).contains(&cutoff),
                                "{occlusion:?} at {amount}: {cutoff}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn far_and_hidden_a_sound_is_dulled_by_both() {
        let wall = Muffling {
            gain: 0.2,
            cutoff: 1250.0,
        };
        // With neither of the two, the sound is not dulled at all.
        // With one of the two, the sound is dulled by that one.
        assert_eq!(wall.cutoff_with(None, 0.0), None);
        assert_eq!(wall.cutoff_with(Some(5000.0), 0.0), Some(5000.0));
        assert_eq!(wall.cutoff_with(None, 1.0), Some(1250.0));
        // With both, the octaves of one go below the octaves of the other.
        // Here that is two octaves and four octaves, which gives 312.5 Hz.
        let both = wall.cutoff_with(Some(5000.0), 1.0).unwrap();
        assert!((both - 312.5).abs() < 0.01, "{both}");
        let both = wall.cutoff_with(Some(5000.0), 0.5).unwrap();
        assert!((both - 1250.0).abs() < 0.01, "{both}");
        // The result is never lower than the bottom of the range that people hear.
        assert_eq!(wall.cutoff_with(Some(100.0), 1.0), Some(20.0));
    }
}
