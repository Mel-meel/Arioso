// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
// If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! The two kinds of vector that the program gives to the engine: the position of things, and the direction in which the listener is turned.
//! These are plain structs that belong to this crate.
//! So a program that uses this crate does not have to use one particular maths library.
//! Every maths library converts its vectors to and from an array of three numbers, and these structs do the same.

use std::ops::Sub;

/// A point in the world, in the unit that the program uses to measure its world.
/// The distances over which sounds fade are given in the same unit.
///
/// The coordinates are `f64`, because a world can be much larger than what an `f32` can show with enough detail.
/// At the scale of a planet, two neighbouring `f32` positions are metres apart.
/// Only the offset between a sound and the listener is narrowed to `f32`, because this offset is small again.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Position {
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

impl Position {
    /// The origin.
    pub const ZERO: Self = Self::new(0.0, 0.0, 0.0);

    pub const fn new(x: f64, y: f64, z: f64) -> Self {
        Self { x, y, z }
    }
}

impl From<[f64; 3]> for Position {
    fn from([x, y, z]: [f64; 3]) -> Self {
        Self { x, y, z }
    }
}

impl From<Position> for [f64; 3] {
    fn from(position: Position) -> Self {
        [position.x, position.y, position.z]
    }
}

/// The vector from one point to another point: `to - from`.
/// The result is narrowed to `f32` only after the subtraction, when the large coordinates have cancelled each other.
impl Sub for Position {
    type Output = Direction;

    fn sub(self, from: Position) -> Direction {
        Direction {
            x: (self.x - from.x) as f32,
            y: (self.y - from.y) as f32,
            z: (self.z - from.z) as f32,
        }
    }
}

/// A direction in the world, for example the direction that a listener faces.
/// Only the direction of the vector matters, not the length of the vector.
/// But the two directions of the listener are expected to have a length of one (see [`crate::Listener`]).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Direction {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

impl Direction {
    /// No direction at all.
    pub const ZERO: Self = Self::new(0.0, 0.0, 0.0);
    /// One direction along each axis.
    pub const X: Self = Self::new(1.0, 0.0, 0.0);
    pub const Y: Self = Self::new(0.0, 1.0, 0.0);
    pub const Z: Self = Self::new(0.0, 0.0, 1.0);

    pub const fn new(x: f32, y: f32, z: f32) -> Self {
        Self { x, y, z }
    }

    pub(crate) fn dot(self, other: Self) -> f32 {
        self.x * other.x + self.y * other.y + self.z * other.z
    }

    pub(crate) fn length(self) -> f32 {
        self.dot(self).sqrt()
    }

    /// Returns the vector that is at right angles to both `self` and `other`.
    /// In a right-handed frame, when `other` points up, this vector points to the right of `self`.
    pub(crate) fn cross(self, other: Self) -> Self {
        Self {
            x: self.y * other.z - other.y * self.z,
            y: self.z * other.x - other.z * self.x,
            z: self.x * other.y - other.x * self.y,
        }
    }

    pub(crate) fn scaled(self, factor: f32) -> Self {
        Self::new(self.x * factor, self.y * factor, self.z * factor)
    }

    pub(crate) fn divided_by(self, divisor: f32) -> Self {
        Self::new(self.x / divisor, self.y / divisor, self.z / divisor)
    }

    /// Returns the same direction with a length of one.
    /// Returns [`Direction::ZERO`] for a vector that has no direction to keep: a vector of length zero, or a vector whose length is not a finite number.
    pub(crate) fn normalize_or_zero(self) -> Self {
        let reciprocal = self.length().recip();
        if reciprocal.is_finite() && reciprocal > 0.0 {
            self.scaled(reciprocal)
        } else {
            Self::ZERO
        }
    }
}

/// The speed of something and the direction of its movement: a number of units of the world per second along each axis.
///
/// The engine uses the velocity for the Doppler effect (see [`crate::AudioEngine::set_speed_of_sound`]), and for nothing else.
/// The engine does not move anything with the velocity.
/// The position of a thing stays what the program says, each time the program says it.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Velocity {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

impl Velocity {
    /// No movement.
    pub const ZERO: Self = Self::new(0.0, 0.0, 0.0);

    pub const fn new(x: f32, y: f32, z: f32) -> Self {
        Self { x, y, z }
    }

    /// Returns how this velocity looks from something that moves at `other`: this velocity minus `other`.
    /// A velocity that is not a number counts as no movement.
    pub(crate) fn against(self, other: Velocity) -> Velocity {
        let moving = |velocity: Velocity| {
            if velocity.x.is_nan() || velocity.y.is_nan() || velocity.z.is_nan() {
                Velocity::ZERO
            } else {
                velocity
            }
        };
        let (this, other) = (moving(self), moving(other));
        Velocity::new(this.x - other.x, this.y - other.y, this.z - other.z)
    }

    /// Returns the speed of the movement in the direction of `direction`.
    /// `direction` is a vector of length one.
    /// The result is less than zero if the movement goes the opposite way.
    pub(crate) fn along(self, direction: Direction) -> f32 {
        Direction::new(self.x, self.y, self.z).dot(direction)
    }
}

impl From<[f32; 3]> for Velocity {
    fn from([x, y, z]: [f32; 3]) -> Self {
        Self { x, y, z }
    }
}

impl From<Velocity> for [f32; 3] {
    fn from(velocity: Velocity) -> Self {
        [velocity.x, velocity.y, velocity.z]
    }
}

impl From<[f32; 3]> for Direction {
    fn from([x, y, z]: [f32; 3]) -> Self {
        Self { x, y, z }
    }
}

impl From<Direction> for [f32; 3] {
    fn from(direction: Direction) -> Self {
        [direction.x, direction.y, direction.z]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn both_convert_to_and_from_arrays() {
        let position = Position::from([1.0, 2.0, 3.0]);
        assert_eq!(position, Position::new(1.0, 2.0, 3.0));
        assert_eq!(<[f64; 3]>::from(position), [1.0, 2.0, 3.0]);

        let direction = Direction::from([1.0, 2.0, 3.0]);
        assert_eq!(direction, Direction::new(1.0, 2.0, 3.0));
        assert_eq!(<[f32; 3]>::from(direction), [1.0, 2.0, 3.0]);
    }

    #[test]
    fn an_offset_keeps_what_an_f32_position_would_have_lost() {
        // The two points are one millimetre apart, at one astronomical unit from the origin.
        // As `f32` positions, the two points would be the same point.
        let far = 149_597_870_700.0;
        let offset = Position::new(far + 0.001, far, -far) - Position::new(far, far, -far);
        assert!((offset.x - 0.001).abs() < 1e-4, "offset {}", offset.x);
        assert_eq!((offset.y, offset.z), (0.0, 0.0));
        assert_eq!(far as f32, (far + 0.001) as f32);
    }

    #[test]
    fn the_cross_product_of_forward_and_up_points_right() {
        // For something that faces +X with +Z up, in a right-handed frame, +Y is to the left.
        assert_eq!(
            Direction::X.cross(Direction::Z),
            Direction::new(0.0, -1.0, 0.0)
        );
        assert_eq!(Direction::X.cross(Direction::X), Direction::ZERO);
    }

    #[test]
    fn a_vector_with_no_direction_normalizes_to_zero() {
        let unit = Direction::new(3.0, 0.0, 4.0).normalize_or_zero();
        assert!((unit.length() - 1.0).abs() < 1e-6);
        assert!((unit.x - 0.6).abs() < 1e-6 && (unit.z - 0.8).abs() < 1e-6);

        for none in [
            Direction::ZERO,
            Direction::new(f32::NAN, 0.0, 0.0),
            Direction::new(f32::INFINITY, 0.0, 0.0),
            Direction::new(f32::MAX, f32::MAX, 0.0),
        ] {
            assert_eq!(none.normalize_or_zero(), Direction::ZERO, "{none:?}");
        }
    }
    #[test]
    fn a_velocity_is_three_numbers_and_how_fast_it_goes_any_way() {
        let velocity = Velocity::from([3.0, -4.0, 12.0]);
        assert_eq!(velocity, Velocity::new(3.0, -4.0, 12.0));
        assert_eq!(<[f32; 3]>::from(velocity), [3.0, -4.0, 12.0]);
        assert_eq!(Velocity::default(), Velocity::ZERO);
        // Along each axis, the result is the part of the velocity on that axis.
        // In the opposite direction, the result is the same amount, but less than zero.
        // Along its own direction, the result is the whole speed of the velocity.
        assert_eq!(velocity.along(Direction::X), 3.0);
        assert_eq!(velocity.along(Direction::Y), -4.0);
        assert_eq!(velocity.along(Direction::new(0.0, 0.0, -1.0)), -12.0);
        let itself = Direction::new(3.0 / 13.0, -4.0 / 13.0, 12.0 / 13.0);
        assert!((velocity.along(itself) - 13.0).abs() < 1e-5);
    }
}
