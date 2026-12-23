// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
// If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Emitters: the things in the world of the game that make sound, for example a vehicle, a creature or a door.
//!
//! An emitter is at a position.
//! The events posted on the emitter are heard from that position, and they follow the emitter when the emitter moves.
//! So the game keeps only one position up to date, for any number of sounds that the thing makes.
//! An emitter can also have its own values for the parameters of the game (see `crate::parameter`).
//! For example, two vehicles each have their own engine speed, but a parameter alone has the same value for everybody.
//!
//! Like events and parameters, emitters are the work of the control.
//! The audio thread sees only voices that are moved and made louder or quieter.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::mixer::VoiceSend;
use crate::parameter::ParameterId;
use crate::space::{Position, Velocity};

static NEXT_EMITTER_ID: AtomicU64 = AtomicU64::new(1);

/// Identifies an emitter, from the moment when the emitter is created until the emitter is removed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct EmitterId(u64);

/// An emitter, in the form that the control keeps.
pub(crate) struct Emitter {
    pub position: Position,
    pub velocity: Velocity,
    /// How occluded the emitter is, from 0 to 1.
    /// This value says how much of the sound of the emitter must pass through something to be heard at all.
    pub occlusion: f32,
    /// How obstructed the emitter is, from 0 to 1.
    /// This value says how much of the sound that comes straight from the emitter is cut off.
    pub obstruction: f32,
    /// The bus that the voices of the emitter send to, in addition to the bus that they play into, and how much they send.
    /// This bus is the room that the emitter is in.
    pub send: Option<VoiceSend>,
    /// The parameters for which the emitter has its own value, and these values.
    pub own: HashMap<ParameterId, f32>,
}

/// The emitters that exist.
pub(crate) struct Emitters {
    table: HashMap<EmitterId, Emitter>,
    /// The values that a voice on no emitter has of its own.
    nothing: HashMap<ParameterId, f32>,
}

impl Emitters {
    pub fn new() -> Self {
        Self {
            table: HashMap::new(),
            nothing: HashMap::new(),
        }
    }

    /// Creates a new emitter at `position`.
    /// The new emitter does not move, and nothing hides the new emitter.
    pub fn create(&mut self, position: Position) -> EmitterId {
        let id = EmitterId(NEXT_EMITTER_ID.fetch_add(1, Ordering::Relaxed));
        let emitter = Emitter {
            position,
            velocity: Velocity::ZERO,
            occlusion: 0.0,
            obstruction: 0.0,
            send: None,
            own: HashMap::new(),
        };
        self.table.insert(id, emitter);
        id
    }

    pub fn get(&self, id: EmitterId) -> Option<&Emitter> {
        self.table.get(&id)
    }

    pub fn get_mut(&mut self, id: EmitterId) -> Option<&mut Emitter> {
        self.table.get_mut(&id)
    }

    /// Forgets the emitter `id`.
    /// Returns whether this emitter existed.
    pub fn remove(&mut self, id: EmitterId) -> bool {
        self.table.remove(&id).is_some()
    }

    /// The parameter values that a voice on the emitter `id` has of its own.
    /// There are none for a voice on no emitter, or for a voice on an emitter that is gone.
    pub fn own(&self, id: Option<EmitterId>) -> &HashMap<ParameterId, f32> {
        match id.and_then(|id| self.table.get(&id)) {
            Some(emitter) => &emitter.own,
            None => &self.nothing,
        }
    }

    /// Makes every emitter forget its own value for `parameter`, because `parameter` is being removed.
    pub fn forget_parameter(&mut self, parameter: ParameterId) {
        for emitter in self.table.values_mut() {
            emitter.own.remove(&parameter);
        }
    }
}
