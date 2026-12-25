// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
// If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! A sound bank written by hand.
//! The description is a text file, in RON, that says what a bank holds.
//! The bank is made from this text file (see [`Bank::from_description`]).
//!
//! ```text
//! // game.ron
//! Bank(
//!     sounds: [
//!         Sound(name: "step_1", file: "audio/step_1.wav"),
//!         Sound(name: "step_2", file: "audio/step_2.wav"),
//!         Sound(name: "theme", file: "audio/theme.ogg", streamed: true),
//!     ],
//!     buses: [
//!         Bus(
//!             name: "world",
//!             gain: 0.8,
//!             effects: [Filter(kind: LowPass, frequency: 20000.0)],
//!             sends: [Send(to: "room", gain: 0.3)],
//!         ),
//!         Bus(name: "footsteps", output: "world", voice_limit: 4),
//!         Bus(name: "room", effects: [Reverb(decay: 2.5, dry: 0.0, wet: 1.0)]),
//!     ],
//!     parameters: [Parameter(name: "depth", value: 0.0)],
//!     events: [
//!         Event(
//!             name: "footstep",
//!             sounds: ["step_1", "step_2"],
//!             bus: "footsteps",
//!             gain_variation: 0.3,
//!             pitch_variation: 1.5,
//!             priority: Low,
//!             limit: 4,
//!         ),
//!         Event(name: "music", sounds: ["theme"], looping: true, fade_in: 2.0, fade_out: 4.0),
//!     ],
//!     bindings: [
//!         Binding(
//!             parameter: "depth",
//!             target: EffectSetting(bus: "world", effect: 0, setting: FilterFrequency),
//!             curve: [(0.0, 20000.0), (0.1, 2000.0), (1.0, 300.0)],
//!         ),
//!         Binding(parameter: "depth", target: BusGain("world"), curve: [(0.0, 1.0), (1.0, 0.6)]),
//!     ],
//! )
//! ```
//!
//! A description has the same content as a [`Bank`], field for field, with the differences below.
//! A sound names the *file* that holds it, and the file name is relative to the description.
//! Anything that is left out has the default value that it has in the program (see [`BankBus::new`], [`BankEvent::new`], and the defaults of the effects).
//! A limit is written `4`, `Some(4)` or `None`.
//! A priority is `Lowest`, `Low`, `Normal`, `High`, `Highest` or a number from 0 to 255.
//! The effects are `Filter`, `Delay`, `Reverb`, `Compressor` and `Limiter`, and each effect has the fields of the type of the same name.
//! The target of a binding is `BusGain("bus")`, `EventGain("event")`, `EventPitch("event")` or `EffectSetting(bus: .., effect: .., setting: ..)`.
//! The effect is given by its place among the effects of its bus, counted from 0.
//! An event that has its own distance settings says so with `attenuation: Attenuation(min_distance: 2.0, max_distance: 60.0, rolloff: Inverse, far_cutoff: 1500.0, size: 5.0)`.
//! The rolloff is `Linear`, `Squared` or `Inverse`.
//! The far cutoff is what the distance leaves of the high frequencies of the sound.
//! The size is how large the thing that makes the sound is, if this thing is not as large as its minimum distance (see [`crate::Attenuation`]).
//! An event that loops and has an introduction says which part repeats with `loop_start: 12.5` and `loop_end: 60.0`, in seconds (see [`crate::LoopRegion`]).
//! Without `loop_start`, the part starts at the start of the sound, and without `loop_end`, it ends at the end of the sound.
//! An event whose instances send to a bus in addition to their own bus says so with `send: Send(to: "room", gain: 0.3)`, in the same way as a bus says where it sends (see [`crate::VoiceSend`]).
//!
//! A mistake in a description is reported with its line and its column (see [`DescriptionError`]).
//! Examples of mistakes are a field that does not exist, a number where a name was expected, and a file that cannot be read.
//! Two things are checked when the bank is loaded, as for any bank: whether the names lead to something, and whether the sounds can be decoded.

use std::fmt;
use std::path::Path;

use crate::bank::{
    Bank, BankBinding, BankBus, BankEvent, BankParameter, BankSound, BankTarget, FILTER_KINDS,
    SETTINGS,
};
use crate::cue::LoopRegion;
use crate::effect::{Compressor, Delay, Effect, Filter, FilterKind, Limiter, Reverb};
use crate::parameter::Curve;
use crate::ron::{self, Kind, Mistake, Position, Value};
use crate::spatial::{Attenuation, ROLLOFFS};
use crate::voices::Priority;

/// A mistake in the description of a bank, and the place of the mistake.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DescriptionError {
    /// The line of the mistake, counted from 1.
    /// The line is 0 if the mistake is not about a place in the description, because the file could not be read at all.
    pub line: u32,
    /// The column, counted from 1, in characters.
    pub column: u32,
    pub message: String,
}

impl fmt::Display for DescriptionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.line == 0 {
            write!(f, "{}", self.message)
        } else {
            write!(
                f,
                "line {}, column {}: {}",
                self.line, self.column, self.message
            )
        }
    }
}

impl std::error::Error for DescriptionError {}

impl From<Mistake> for DescriptionError {
    fn from(mistake: Mistake) -> Self {
        Self {
            line: mistake.at.line,
            column: mistake.at.column,
            message: mistake.message,
        }
    }
}

type Read<T> = Result<T, Mistake>;

/// Reports that `value` is not the `expected` thing.
fn not<T>(value: &Value, expected: &str) -> Read<T> {
    Err(Mistake::new(
        value.at,
        format!("expected {expected}, found {value}"),
    ))
}

fn text(value: &Value) -> Read<String> {
    match &value.kind {
        Kind::Text(text) => Ok(text.clone()),
        _ => not(value, "a string"),
    }
}

fn number(value: &Value) -> Read<f32> {
    match value.kind {
        Kind::Number(number) => Ok(number as f32),
        _ => not(value, "a number"),
    }
}

/// Reads a time in seconds, with all the precision that the text has.
/// A loop point is a place in a recording, and an `f32` cannot name each frame of a long recording.
fn time(value: &Value) -> Read<f64> {
    match value.kind {
        Kind::Number(number) if number >= 0.0 => Ok(number),
        _ => not(value, "a time in seconds"),
    }
}

/// Reads a whole number from 0 to `most`.
fn whole(value: &Value, most: u32) -> Read<u32> {
    match value.kind {
        Kind::Number(number) if number.fract() == 0.0 && (0.0..=most as f64).contains(&number) => {
            Ok(number as u32)
        }
        _ => not(value, &format!("a whole number from 0 to {most}")),
    }
}

fn boolean(value: &Value) -> Read<bool> {
    match value.kind {
        Kind::Bool(boolean) => Ok(boolean),
        _ => not(value, "`true` or `false`"),
    }
}

fn list(value: &Value) -> Read<&[Value]> {
    match &value.kind {
        Kind::List(items) => Ok(items),
        _ => not(value, "a list"),
    }
}

/// Returns the content of a name with one thing in brackets, or with no brackets: `Name(x)` or `Name`.
fn variant(value: &Value) -> Option<(&str, &[Value])> {
    match &value.kind {
        Kind::Tuple {
            name: Some(name),
            items,
        } => Some((name, items)),
        _ => None,
    }
}

/// Reads a limit: `None`, `Some(4)`, or only `4`.
fn limit(value: &Value) -> Read<Option<u32>> {
    match variant(value) {
        Some(("None", [])) => Ok(None),
        Some(("Some", [limit])) => whole(limit, u32::MAX - 1).map(Some),
        _ => whole(value, u32::MAX - 1).map(Some),
    }
}

fn priority(value: &Value) -> Read<Priority> {
    match variant(value) {
        Some(("Lowest", [])) => Ok(Priority::LOWEST),
        Some(("Low", [])) => Ok(Priority::LOW),
        Some(("Normal", [])) => Ok(Priority::NORMAL),
        Some(("High", [])) => Ok(Priority::HIGH),
        Some(("Highest", [])) => Ok(Priority::HIGHEST),
        Some(_) => not(
            value,
            "`Lowest`, `Low`, `Normal`, `High`, `Highest` or a number",
        ),
        None => Ok(Priority(whole(value, 255)? as u8)),
    }
}

/// Reads one of the entries of `table`, by the name that the entry has in the program.
fn one_of<T: Copy + fmt::Debug>(value: &Value, table: &[T], what: &str) -> Read<T> {
    let named = |name: &str| table.iter().find(|entry| format!("{entry:?}") == name);
    match variant(value) {
        Some((name, [])) if named(name).is_some() => Ok(*named(name).expect("just found")),
        _ => {
            let names: Vec<String> = table.iter().map(|entry| format!("`{entry:?}`")).collect();
            not(value, &format!("{what}: one of {}", names.join(", ")))
        }
    }
}

/// The fields of a struct.
/// The code that knows what the fields should be takes them one by one.
/// At the end, a field that no code took is a mistake to report.
/// Such a field does not exist, and most often its name has a spelling mistake.
struct Fields<'a> {
    /// The name of the struct, as it is written: `Bus`, `Event`.
    what: &'static str,
    at: Position,
    fields: Vec<(&'a str, Position, &'a Value, bool)>,
    /// The fields that the code has asked for so far.
    /// These are the fields that exist.
    known: Vec<&'static str>,
}

impl<'a> Fields<'a> {
    /// Returns the fields of `value`, which must be a `what(...)`.
    /// RON allows the name to be left out, so `value` can be written with its name or without its name.
    fn of(value: &'a Value, what: &'static str) -> Read<Self> {
        let (name, fields) = match &value.kind {
            Kind::Fields { name, fields } => (name, fields.as_slice()),
            // A struct with no fields at all is written as a tuple with nothing in it.
            Kind::Tuple { name, items } if items.is_empty() => (name, &[][..]),
            _ => return not(value, &format!("`{what}(...)`")),
        };
        if name.as_deref().is_some_and(|name| name != what) {
            return not(value, &format!("`{what}(...)`"));
        }
        Ok(Self {
            what,
            at: value.at,
            fields: fields
                .iter()
                .map(|(name, at, value)| (name.as_str(), *at, value, false))
                .collect(),
            known: Vec::new(),
        })
    }

    /// Returns the field with this name, if the field is given.
    fn get(&mut self, name: &'static str) -> Option<&'a Value> {
        self.known.push(name);
        let field = self.fields.iter_mut().find(|field| field.0 == name)?;
        field.3 = true;
        Some(field.2)
    }

    /// Returns the field with this name.
    /// The description must give this field.
    fn need(&mut self, name: &'static str) -> Read<&'a Value> {
        let (what, at) = (self.what, self.at);
        self.get(name)
            .ok_or_else(|| Mistake::new(at, format!("this `{what}` has no `{name}`")))
    }

    /// Returns the field with this name, read by `read`.
    /// Returns `otherwise` if the field is not given.
    fn or<T>(&mut self, name: &'static str, read: fn(&Value) -> Read<T>, otherwise: T) -> Read<T> {
        match self.get(name) {
            Some(value) => read(value),
            None => Ok(otherwise),
        }
    }

    /// Every field has been asked for.
    /// A field that was given and that the code did not take is a field that does not exist.
    fn done(self) -> Read<()> {
        match self.fields.iter().find(|field| !field.3) {
            Some((name, at, ..)) => {
                let known: Vec<String> = self.known.iter().map(|k| format!("`{k}`")).collect();
                let message = format!(
                    "`{name}` is not a field of `{}`, which has {}",
                    self.what,
                    known.join(", ")
                );
                Err(Mistake::new(*at, message))
            }
            None => Ok(()),
        }
    }
}

fn effect(value: &Value) -> Read<Effect> {
    let name = match &value.kind {
        Kind::Fields {
            name: Some(name), ..
        }
        | Kind::Tuple {
            name: Some(name), ..
        } => name.as_str(),
        _ => "",
    };
    Ok(match name {
        "Filter" => {
            let mut fields = Fields::of(value, "Filter")?;
            let kind = match fields.get("kind") {
                Some(kind) => one_of(kind, &FILTER_KINDS, "a kind of filter")?,
                None => FilterKind::LowPass,
            };
            let defaults = Filter::new(kind, 1000.0);
            let filter = Filter {
                kind,
                frequency: fields.or("frequency", number, defaults.frequency)?,
                q: fields.or("q", number, defaults.q)?,
                gain_db: fields.or("gain_db", number, defaults.gain_db)?,
            };
            fields.done()?;
            filter.into()
        }
        "Delay" => {
            let mut fields = Fields::of(value, "Delay")?;
            let defaults = Delay::default();
            let delay = Delay {
                time: fields.or("time", number, defaults.time)?,
                feedback: fields.or("feedback", number, defaults.feedback)?,
                dry: fields.or("dry", number, defaults.dry)?,
                wet: fields.or("wet", number, defaults.wet)?,
            };
            fields.done()?;
            delay.into()
        }
        "Reverb" => {
            let mut fields = Fields::of(value, "Reverb")?;
            let defaults = Reverb::default();
            let reverb = Reverb {
                decay: fields.or("decay", number, defaults.decay)?,
                damping: fields.or("damping", number, defaults.damping)?,
                dry: fields.or("dry", number, defaults.dry)?,
                wet: fields.or("wet", number, defaults.wet)?,
            };
            fields.done()?;
            reverb.into()
        }
        "Compressor" => {
            let mut fields = Fields::of(value, "Compressor")?;
            let defaults = Compressor::default();
            let compressor = Compressor {
                threshold_db: fields.or("threshold_db", number, defaults.threshold_db)?,
                ratio: fields.or("ratio", number, defaults.ratio)?,
                knee_db: fields.or("knee_db", number, defaults.knee_db)?,
                attack: fields.or("attack", number, defaults.attack)?,
                release: fields.or("release", number, defaults.release)?,
                makeup_db: fields.or("makeup_db", number, defaults.makeup_db)?,
            };
            fields.done()?;
            compressor.into()
        }
        "Limiter" => {
            let mut fields = Fields::of(value, "Limiter")?;
            let defaults = Limiter::default();
            let limiter = Limiter {
                ceiling_db: fields.or("ceiling_db", number, defaults.ceiling_db)?,
                release: fields.or("release", number, defaults.release)?,
            };
            fields.done()?;
            limiter.into()
        }
        _ => {
            return not(
                value,
                "an effect: `Filter`, `Delay`, `Reverb`, `Compressor` or `Limiter`",
            );
        }
    })
}

fn bus(value: &Value) -> Read<BankBus> {
    let mut fields = Fields::of(value, "Bus")?;
    let defaults = BankBus::new(text(fields.need("name")?)?);
    let mut bus = BankBus {
        output: fields.or("output", text, defaults.output)?,
        gain: fields.or("gain", number, defaults.gain)?,
        voice_limit: fields.or("voice_limit", limit, None)?,
        ..defaults
    };
    if let Some(effects) = fields.get("effects") {
        for value in list(effects)? {
            bus.effects.push(effect(value)?);
        }
    }
    if let Some(sends) = fields.get("sends") {
        for value in list(sends)? {
            bus.sends.push(send(value)?);
        }
    }
    fields.done()?;
    Ok(bus)
}

/// Reads a send: the name of the bus that the send goes to, and how much is sent.
/// The send sends all of the signal, unless the description says another amount.
fn send(value: &Value) -> Read<(String, f32)> {
    let mut fields = Fields::of(value, "Send")?;
    let to = text(fields.need("to")?)?;
    let gain = fields.or("gain", number, 1.0)?;
    fields.done()?;
    Ok((to, gain))
}

fn attenuation(value: &Value) -> Read<Attenuation> {
    let mut fields = Fields::of(value, "Attenuation")?;
    let defaults = Attenuation::default();
    let attenuation = Attenuation {
        min_distance: fields.or("min_distance", number, defaults.min_distance)?,
        max_distance: fields.or("max_distance", number, defaults.max_distance)?,
        rolloff: match fields.get("rolloff") {
            Some(rolloff) => one_of(rolloff, &ROLLOFFS, "a rolloff")?,
            None => defaults.rolloff,
        },
        far_cutoff: fields.or("far_cutoff", number, defaults.far_cutoff)?,
        size: fields.get("size").map(number).transpose()?,
    };
    fields.done()?;
    Ok(attenuation)
}

/// Reads `loop_start` and `loop_end`, which are fields of the event itself.
/// Without either of them, the event has no loop region.
fn loop_region(fields: &mut Fields) -> Read<Option<LoopRegion>> {
    let (start, end) = (fields.get("loop_start"), fields.get("loop_end"));
    if start.is_none() && end.is_none() {
        return Ok(None);
    }
    let region = LoopRegion {
        start: start.map_or(Ok(0.0), time)?,
        end: end.map(time).transpose()?,
    };
    match end {
        Some(value) if region.end.is_some_and(|end| end <= region.start) => {
            not(value, "a time after `loop_start`")
        }
        _ => Ok(Some(region)),
    }
}

fn event(value: &Value) -> Read<BankEvent> {
    let mut fields = Fields::of(value, "Event")?;
    let name = text(fields.need("name")?)?;
    let mut sounds = Vec::new();
    for sound in list(fields.need("sounds")?)? {
        sounds.push(text(sound)?);
    }
    let defaults = BankEvent::new(name, sounds);
    let event = BankEvent {
        bus: fields.or("bus", text, defaults.bus)?,
        gain: fields.or("gain", number, defaults.gain)?,
        gain_variation: fields.or("gain_variation", number, defaults.gain_variation)?,
        pitch: fields.or("pitch", number, defaults.pitch)?,
        pitch_variation: fields.or("pitch_variation", number, defaults.pitch_variation)?,
        looping: fields.or("looping", boolean, defaults.looping)?,
        loop_region: loop_region(&mut fields)?,
        priority: fields.or("priority", priority, defaults.priority)?,
        limit: fields.or("limit", limit, None)?,
        fade_in: fields.or("fade_in", number, defaults.fade_in)?,
        fade_out: fields.or("fade_out", number, defaults.fade_out)?,
        attenuation: fields.get("attenuation").map(attenuation).transpose()?,
        send: fields.get("send").map(send).transpose()?,
        ..defaults
    };
    fields.done()?;
    Ok(event)
}

fn target(value: &Value) -> Read<BankTarget> {
    let expected = "a target: `BusGain(\"bus\")`, `EventGain(\"event\")`, \
                    `EventPitch(\"event\")` or `EffectSetting(bus: .., effect: .., setting: ..)`";
    match variant(value) {
        Some(("BusGain", [bus])) => Ok(BankTarget::BusGain(text(bus)?)),
        Some(("EventGain", [event])) => Ok(BankTarget::EventGain(text(event)?)),
        Some(("EventPitch", [event])) => Ok(BankTarget::EventPitch(text(event)?)),
        Some(_) => not(value, expected),
        None => {
            let named = matches!(&value.kind, Kind::Fields { name: Some(name), .. } if name == "EffectSetting");
            if !named {
                return not(value, expected);
            }
            let mut fields = Fields::of(value, "EffectSetting")?;
            let target = BankTarget::Effect {
                bus: text(fields.need("bus")?)?,
                index: whole(fields.need("effect")?, 255)? as u8,
                setting: one_of(fields.need("setting")?, &SETTINGS, "a setting")?,
            };
            fields.done()?;
            Ok(target)
        }
    }
}

fn binding(value: &Value) -> Read<BankBinding> {
    let mut fields = Fields::of(value, "Binding")?;
    let parameter = text(fields.need("parameter")?)?;
    let target = target(fields.need("target")?)?;
    let curve = fields.need("curve")?;
    let mut points = Vec::new();
    for point in list(curve)? {
        match &point.kind {
            Kind::Tuple { name: None, items } if items.len() == 2 => {
                points.push((number(&items[0])?, number(&items[1])?));
            }
            _ => return not(point, "a point: `(value, result)`"),
        }
    }
    if points.is_empty() {
        return Err(Mistake::new(curve.at, "a curve needs at least one point"));
    }
    fields.done()?;
    Ok(BankBinding {
        parameter,
        target,
        curve: Curve::new(points),
    })
}

/// Returns the entries of the list field `name` of the bank, each read by `read`.
/// Returns no entries if the field is not given.
fn entries<T>(
    fields: &mut Fields<'_>,
    name: &'static str,
    mut read: impl FnMut(&Value) -> Read<T>,
) -> Read<Vec<T>> {
    let mut entries = Vec::new();
    if let Some(value) = fields.get(name) {
        for entry in list(value)? {
            entries.push(read(entry)?);
        }
    }
    Ok(entries)
}

impl Bank {
    /// Makes a bank from its description.
    /// The description is a text in RON that says what the bank holds.
    /// The description gives the sounds as the names of the files that hold them (see the documentation of the module for the full format).
    ///
    /// The function asks `read_file` for the bytes of each of these files, with the name that the description gives to the file.
    /// In this way, the caller says what these names are relative to.
    /// The caller can also say that the names are not files on a disk at all.
    ///
    /// ```
    /// use arioso::Bank;
    ///
    /// let description = r#"Bank(
    ///     sounds: [Sound(name: "thud", file: "thud.wav")],
    ///     events: [Event(name: "impact", sounds: ["thud"], gain_variation: 0.2)],
    /// )"#;
    /// # let thud_wav = vec![0u8; 4];
    /// let bank = Bank::from_description(description, |file| {
    ///     assert_eq!(file, "thud.wav");
    ///     Ok(thud_wav.clone())
    /// })?;
    /// assert_eq!(bank.events[0].name, "impact");
    /// assert_eq!(bank.events[0].gain_variation, 0.2);
    /// # Ok::<(), arioso::DescriptionError>(())
    /// ```
    pub fn from_description(
        description: &str,
        mut read_file: impl FnMut(&str) -> std::io::Result<Vec<u8>>,
    ) -> Result<Bank, DescriptionError> {
        let value = ron::read(description)?;
        let mut fields = Fields::of(&value, "Bank")?;
        let sounds = entries(&mut fields, "sounds", |value| {
            let mut sound = Fields::of(value, "Sound")?;
            let name = text(sound.need("name")?)?;
            let file = sound.need("file")?;
            let path = text(file)?;
            let streamed = sound.or("streamed", boolean, false)?;
            sound.done()?;
            match read_file(&path) {
                Ok(data) => Ok(BankSound {
                    name,
                    data,
                    streamed,
                }),
                Err(error) => Err(Mistake::new(
                    file.at,
                    format!("cannot read \"{path}\": {error}"),
                )),
            }
        })?;
        let buses = entries(&mut fields, "buses", bus)?;
        let parameters = entries(&mut fields, "parameters", |value| {
            let mut parameter = Fields::of(value, "Parameter")?;
            let name = text(parameter.need("name")?)?;
            let value = parameter.or("value", number, 0.0)?;
            parameter.done()?;
            Ok(BankParameter { name, value })
        })?;
        let events = entries(&mut fields, "events", event)?;
        let bindings = entries(&mut fields, "bindings", binding)?;
        fields.done()?;
        Ok(Bank {
            sounds,
            buses,
            parameters,
            events,
            bindings,
        })
    }

    /// Does the same as [`Bank::from_description`], for a description that is in a file.
    /// The names of the sound files are relative to the place of the description file.
    pub fn from_description_file(path: impl AsRef<Path>) -> Result<Bank, DescriptionError> {
        let path = path.as_ref();
        let description = std::fs::read_to_string(path).map_err(|error| DescriptionError {
            line: 0,
            column: 0,
            message: format!("cannot read \"{}\": {error}", path.display()),
        })?;
        let folder = path.parent().unwrap_or(Path::new(""));
        Bank::from_description(&description, |file| std::fs::read(folder.join(file)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parameter::Setting;

    /// Reads `description`.
    /// Each sound file holds its own name as its content.
    fn bank(description: &str) -> Result<Bank, DescriptionError> {
        Bank::from_description(description, |file| Ok(file.as_bytes().to_vec()))
    }

    fn error(description: &str) -> (u32, u32, String) {
        let error = bank(description).expect_err(description);
        (error.line, error.column, error.message)
    }

    #[test]
    fn a_whole_description_is_the_bank_it_describes() {
        let description = r#"
// Everything a bank can hold.
Bank(
    sounds: [
        Sound(name: "step_1", file: "audio/step_1.wav"),
        Sound(name: "theme", file: "audio/theme.ogg", streamed: true),
    ],
    buses: [
        Bus(
            name: "world",
            gain: 0.8,
            effects: [
                Filter(kind: HighShelf, frequency: 4000.0, q: 1.5, gain_db: -6.0),
                Delay(time: 0.3, feedback: 0.5, dry: 1.0, wet: 0.25),
                Reverb(decay: 2.5, damping: 0.25, dry: 0.0, wet: 1.0),
                Compressor(threshold_db: -12.0, ratio: 2.0, knee_db: 3.0, attack: 0.02, release: 0.3, makeup_db: 1.5),
                Limiter(ceiling_db: -0.5, release: 0.05),
            ],
            sends: [Send(to: "room", gain: 0.3), Send(to: "other")],
        ),
        Bus(name: "footsteps", output: "world", voice_limit: 4),
        Bus(name: "room", voice_limit: Some(2)),
        Bus(name: "other", voice_limit: None),
    ],
    parameters: [Parameter(name: "depth", value: 0.5), Parameter(name: "revs")],
    events: [
        Event(
            name: "footstep",
            sounds: ["step_1", "step_1"],
            bus: "footsteps",
            gain: 0.75,
            gain_variation: 0.25,
            pitch: 1.5,
            pitch_variation: 2.0,
            looping: true,
            priority: Low,
            limit: 4,
        ),
        Event(
            name: "plain",
            sounds: [],
            priority: 200,
            limit: Some(1),
            fade_in: 0.5,
            fade_out: 2,
            attenuation: Attenuation(min_distance: 2, max_distance: 40.5, rolloff: Inverse, far_cutoff: 900),
            send: Send(to: "room", gain: 0.25),
        ),
    ],
    bindings: [
        Binding(
            parameter: "depth",
            target: EffectSetting(bus: "world", effect: 0, setting: FilterFrequency),
            curve: [(0.0, 20000.0), (0.125, 2000.0), (1.0, 300.0)],
        ),
        Binding(parameter: "depth", target: BusGain("world"), curve: [(0, 1), (1, 0.5)]),
        Binding(parameter: "revs", target: EventGain("footstep"), curve: [(0.0, 1.0)]),
        Binding(parameter: "revs", target: EventPitch("footstep"), curve: [(1.0, 2.0), (0.0, 0.5)]),
    ],
)
"#;
        let expected = Bank {
            sounds: vec![
                BankSound::new("step_1", b"audio/step_1.wav".to_vec()),
                BankSound::streamed("theme", b"audio/theme.ogg".to_vec()),
            ],
            buses: vec![
                BankBus {
                    gain: 0.8,
                    effects: vec![
                        Filter {
                            kind: FilterKind::HighShelf,
                            frequency: 4000.0,
                            q: 1.5,
                            gain_db: -6.0,
                        }
                        .into(),
                        Delay {
                            time: 0.3,
                            feedback: 0.5,
                            dry: 1.0,
                            wet: 0.25,
                        }
                        .into(),
                        Reverb {
                            decay: 2.5,
                            damping: 0.25,
                            dry: 0.0,
                            wet: 1.0,
                        }
                        .into(),
                        Compressor {
                            threshold_db: -12.0,
                            ratio: 2.0,
                            knee_db: 3.0,
                            attack: 0.02,
                            release: 0.3,
                            makeup_db: 1.5,
                        }
                        .into(),
                        Limiter {
                            ceiling_db: -0.5,
                            release: 0.05,
                        }
                        .into(),
                    ],
                    sends: vec![("room".into(), 0.3), ("other".into(), 1.0)],
                    ..BankBus::new("world")
                },
                BankBus {
                    output: "world".into(),
                    voice_limit: Some(4),
                    ..BankBus::new("footsteps")
                },
                BankBus {
                    voice_limit: Some(2),
                    ..BankBus::new("room")
                },
                BankBus::new("other"),
            ],
            parameters: vec![
                BankParameter::new("depth", 0.5),
                BankParameter::new("revs", 0.0),
            ],
            events: vec![
                BankEvent {
                    bus: "footsteps".into(),
                    gain: 0.75,
                    gain_variation: 0.25,
                    pitch: 1.5,
                    pitch_variation: 2.0,
                    looping: true,
                    priority: Priority::LOW,
                    limit: Some(4),
                    ..BankEvent::new("footstep", ["step_1", "step_1"])
                },
                BankEvent {
                    priority: Priority(200),
                    limit: Some(1),
                    fade_in: 0.5,
                    fade_out: 2.0,
                    attenuation: Some(Attenuation::inverse(2.0, 40.5).with_far_cutoff(900.0)),
                    send: Some(("room".into(), 0.25)),
                    ..BankEvent::new("plain", [""; 0])
                },
            ],
            bindings: vec![
                BankBinding {
                    parameter: "depth".into(),
                    target: BankTarget::Effect {
                        bus: "world".into(),
                        index: 0,
                        setting: Setting::FilterFrequency,
                    },
                    curve: Curve::new([(0.0, 20000.0), (0.125, 2000.0), (1.0, 300.0)]),
                },
                BankBinding {
                    parameter: "depth".into(),
                    target: BankTarget::BusGain("world".into()),
                    curve: Curve::linear((0.0, 1.0), (1.0, 0.5)),
                },
                BankBinding {
                    parameter: "revs".into(),
                    target: BankTarget::EventGain("footstep".into()),
                    curve: Curve::new([(0.0, 1.0)]),
                },
                BankBinding {
                    parameter: "revs".into(),
                    target: BankTarget::EventPitch("footstep".into()),
                    curve: Curve::linear((0.0, 0.5), (1.0, 2.0)),
                },
            ],
        };
        assert_eq!(bank(description), Ok(expected));
    }

    #[test]
    fn what_is_left_out_has_its_default() {
        assert_eq!(bank("Bank()"), Ok(Bank::default()));
        assert_eq!(bank("()"), Ok(Bank::default()));
        assert_eq!(bank("(sounds: [], events: [])"), Ok(Bank::default()));

        // Struct names can be left out, as RON allows.
        // An effect without a field has the default values of the program.
        let described = bank(
            r#"(buses: [(name: "b", effects: [Filter(), Filter(kind: Notch), Delay(), Reverb(),
                Compressor(), Limiter(), Filter(frequency: 80.0)])],
                events: [(name: "e", sounds: [])])"#,
        )
        .unwrap();
        let expected: Vec<Effect> = vec![
            Filter::low_pass(1000.0).into(),
            Filter::notch(1000.0).into(),
            Delay::default().into(),
            Reverb::default().into(),
            Compressor::default().into(),
            Limiter::default().into(),
            Filter::low_pass(80.0).into(),
        ];
        assert_eq!(described.buses[0].effects, expected);
        assert_eq!(
            described.buses[0],
            BankBus {
                effects: expected,
                ..BankBus::new("b")
            }
        );
        assert_eq!(described.events[0], BankEvent::new("e", [""; 0]));
    }

    #[test]
    fn every_kind_of_filter_every_setting_and_every_priority_has_its_name() {
        for kind in FILTER_KINDS {
            let description =
                format!("(buses: [(name: \"b\", effects: [Filter(kind: {kind:?})])])");
            let described = bank(&description).unwrap();
            assert_eq!(
                described.buses[0].effects,
                [Filter::new(kind, 1000.0).into()]
            );
        }
        for setting in SETTINGS {
            let description = format!(
                "(bindings: [(parameter: \"p\", curve: [(0, 0)], \
                 target: EffectSetting(bus: \"b\", effect: 7, setting: {setting:?}))])"
            );
            let expected = BankTarget::Effect {
                bus: "b".into(),
                index: 7,
                setting,
            };
            assert_eq!(bank(&description).unwrap().bindings[0].target, expected);
        }
        for (written, expected) in [
            ("Lowest", Priority::LOWEST),
            ("Low", Priority::LOW),
            ("Normal", Priority::NORMAL),
            ("High", Priority::HIGH),
            ("Highest", Priority::HIGHEST),
            ("0", Priority(0)),
            ("255", Priority(255)),
        ] {
            let description = format!("(events: [(name: \"e\", sounds: [], priority: {written})])");
            assert_eq!(bank(&description).unwrap().events[0].priority, expected);
        }
    }

    #[test]
    fn a_mistake_is_said_with_its_line_and_its_column() {
        // The reported place is the place of the mistake, not the place where reading stopped.
        let (line, column, message) = error(
            "Bank(\n    events: [\n        Event(name: \"e\", sounds: [], gian: 0.5),\n    ],\n)",
        );
        assert_eq!((line, column), (3, 38));
        assert_eq!(
            message,
            "`gian` is not a field of `Event`, which has `name`, `sounds`, `bus`, `gain`, \
             `gain_variation`, `pitch`, `pitch_variation`, `looping`, `loop_start`, \
             `loop_end`, `priority`, `limit`, `fade_in`, `fade_out`, `attenuation`, `send`"
        );

        let mut wrong = Vec::new();
        for (description, line, column, said) in [
            // This text is not RON at all.
            ("Bank(sounds: [)", 1, 15, "expected a value"),
            // This text is not a bank.
            ("[]", 1, 1, "expected `Bank(...)`, found a list"),
            ("Bnak()", 1, 1, "expected `Bank(...)`, found `Bnak`"),
            (
                "Bank(sounds: 3)",
                1,
                14,
                "expected a list, found the number 3",
            ),
            ("Bank(sound: [])", 1, 6, "`sound` is not a field of `Bank`"),
            // A send that is not a valid send.
            (
                "(events: [(name: \"e\", sounds: [], send: (gain: 0.5))])",
                1,
                41,
                "this `Send` has no `to`",
            ),
            (
                "(events: [(name: \"e\", sounds: [], send: (to: \"b\", into: 1))])",
                1,
                51,
                "`into` is not a field of `Send`, which has `to`, `gain`",
            ),
            // An attenuation that is not a valid attenuation.
            (
                "(events: [(name: \"e\", sounds: [], attenuation: (rolloff: Cubic))])",
                1,
                58,
                "expected a rolloff: one of `Linear`, `Squared`, `Inverse`",
            ),
            (
                "(events: [(name: \"e\", sounds: [], attenuation: (max: 5))])",
                1,
                49,
                "`max` is not a field of `Attenuation`, which has `min_distance`, \
                 `max_distance`, `rolloff`, `far_cutoff`, `size`",
            ),
            (
                "(events: [(name: \"e\", sounds: [], attenuation: 80)])",
                1,
                48,
                "expected",
            ),
            // A thing that does not have a field that it needs.
            (
                "(sounds: [Sound(name: \"a\")])",
                1,
                11,
                "this `Sound` has no `file`",
            ),
            (
                "(buses: [Bus(gain: 1.0)])",
                1,
                10,
                "this `Bus` has no `name`",
            ),
            (
                "(events: [Event(name: \"e\")])",
                1,
                11,
                "this `Event` has no `sounds`",
            ),
            (
                "(bindings: [(parameter: \"p\", target: BusGain(\"b\"))])",
                1,
                13,
                "has no `curve`",
            ),
            (
                "(buses: [(name: \"b\", sends: [Send(gain: 1.0)])])",
                1,
                30,
                "this `Send` has no `to`",
            ),
            // One kind of thing where another kind of thing was expected.
            (
                "(sounds: [Bus(name: \"a\")])",
                1,
                11,
                "expected `Sound(...)`, found `Bus(...)`",
            ),
            (
                "(sounds: [(name: 3, file: \"f\")])",
                1,
                18,
                "expected a string, found the number 3",
            ),
            (
                "(parameters: [(name: \"p\", value: \"x\")])",
                1,
                34,
                "expected a number, found a string",
            ),
            (
                "(sounds: [(name: \"a\", file: \"f\", streamed: 1)])",
                1,
                44,
                "expected `true` or `false`",
            ),
            (
                "(events: [(name: \"e\", sounds: \"a\")])",
                1,
                31,
                "expected a list, found a string",
            ),
            (
                "(events: [(name: \"e\", sounds: [], limit: -1)])",
                1,
                42,
                "a whole number from 0 to",
            ),
            (
                "(events: [(name: \"e\", sounds: [], limit: 1.5)])",
                1,
                42,
                "a whole number from 0 to",
            ),
            (
                "(events: [(name: \"e\", sounds: [], priority: 256)])",
                1,
                45,
                "from 0 to 255",
            ),
            (
                "(events: [(name: \"e\", sounds: [], priority: Urgent)])",
                1,
                45,
                "`Lowest`, `Low`",
            ),
            (
                "(buses: [(name: \"b\", effects: [Chorus()])])",
                1,
                32,
                "expected an effect",
            ),
            (
                "(buses: [(name: \"b\", effects: [Reverb(frequency: 1.0)])])",
                1,
                39,
                "not a field of `Reverb`",
            ),
            (
                "(buses: [(name: \"b\", effects: [Filter(kind: Low)])])",
                1,
                45,
                "a kind of filter: one of `LowPass`",
            ),
            (
                "(buses: [(name: \"b\", effects: [3])])",
                1,
                32,
                "expected an effect",
            ),
            // Targets and curves.
            (
                "(bindings: [(parameter: \"p\", target: Gain(\"b\"), curve: [(0, 1)])])",
                1,
                38,
                "expected a target",
            ),
            (
                "(bindings: [(parameter: \"p\", target: BusGain(3), curve: [(0, 1)])])",
                1,
                46,
                "expected a string",
            ),
            (
                "(bindings: [(parameter: \"p\", target: BusGain(\"a\", \"b\"), curve: [(0, 1)])])",
                1,
                38,
                "expected a target",
            ),
            (
                "(bindings: [(parameter: \"p\", target: EffectSetting(bus: \"b\", effect: 0, setting: Wetness), curve: [(0, 1)])])",
                1,
                82,
                "a setting: one of `FilterFrequency`",
            ),
            (
                "(bindings: [(parameter: \"p\", target: EffectSetting(bus: \"b\", effect: 300, setting: DelayWet), curve: [(0, 1)])])",
                1,
                70,
                "from 0 to 255",
            ),
            (
                "(bindings: [(parameter: \"p\", target: BusGain(\"b\"), curve: [])])",
                1,
                59,
                "a curve needs at least one point",
            ),
            (
                "(bindings: [(parameter: \"p\", target: BusGain(\"b\"), curve: [(0, 1, 2)])])",
                1,
                60,
                "expected a point",
            ),
            (
                "(bindings: [(parameter: \"p\", target: BusGain(\"b\"), curve: [0.5])])",
                1,
                60,
                "expected a point",
            ),
        ] {
            let (found_line, found_column, message) = error(description);
            if !message.contains(said) || (found_line, found_column) != (line, column) {
                wrong.push(format!(
                    "{description}\n  at {found_line}:{found_column}, not {line}:{column}: {message}"
                ));
            }
        }
        assert!(wrong.is_empty(), "{}", wrong.join("\n"));
    }

    #[test]
    fn a_damaged_description_is_a_mistake_never_a_panic() {
        // This test takes the example description and damages it at every place in turn: one character is taken out, or doubled, or replaced by a character that has a meaning.
        // Each result is a bank, or a mistake with a place in the text.
        // No result is a panic.
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/examples/demo.ron");
        let text = std::fs::read_to_string(path).expect("the example is part of the crate");
        assert!(bank(&text).is_ok());
        let lines = text.lines().count() as u32;
        let places: Vec<(usize, char)> = text.char_indices().collect();
        let (mut banks, mut mistakes) = (0, 0);
        for (round, &(at, c)) in places.iter().enumerate() {
            let after = at + c.len_utf8();
            let replacement = ['(', ')', '[', ']', '"', ':', ',', '0', 'x', '-'][round % 10];
            for damaged in [
                format!("{}{}", &text[..at], &text[after..]),
                format!("{}{c}{}", &text[..after], &text[after..]),
                format!("{}{replacement}{}", &text[..at], &text[after..]),
            ] {
                match bank(&damaged) {
                    Ok(_) => banks += 1,
                    Err(error) => {
                        mistakes += 1;
                        assert!((1..=lines + 1).contains(&error.line), "{error}");
                        assert!(error.column >= 1 && !error.message.is_empty(), "{error}");
                    }
                }
            }
        }
        // Damage inside a comment does no harm.
        // Damage in any other place is a mistake in most cases.
        assert!(
            banks > 200 && mistakes > 2000,
            "{banks} banks, {mistakes} mistakes"
        );
    }

    #[test]
    fn an_event_says_where_it_sends_as_a_bus_does() {
        let of = |written: &str| {
            let description = format!("(events: [(name: \"e\", sounds: []{written})])");
            bank(&description).unwrap().events[0].send.clone()
        };
        assert_eq!(of(""), None);
        assert_eq!(
            of(", send: Send(to: \"room\", gain: 0.3)"),
            Some(("room".into(), 0.3))
        );
        // The send sends all of the signal, unless the send says how much.
        assert_eq!(of(", send: (to: \"hall\")"), Some(("hall".into(), 1.0)));
    }

    #[test]
    fn an_event_says_which_part_of_its_sounds_repeats() {
        let region = |fields: &str| {
            let text = format!(r#"Bank(events: [Event(name: "m", sounds: []{fields})])"#);
            Bank::from_description(&text, |_| Ok(Vec::new())).map(|bank| bank.events[0].loop_region)
        };
        let from = |start, end| Ok(Some(LoopRegion { start, end }));
        assert_eq!(region(""), Ok(None));
        assert_eq!(region(", looping: true"), Ok(None));
        assert_eq!(region(", loop_start: 12.5"), from(12.5, None));
        assert_eq!(region(", loop_end: 60"), from(0.0, Some(60.0)));
        // With more digits than an `f32` keeps.
        let exact = region(", loop_start: 123.456789012, loop_end: 234.567890123");
        assert_eq!(exact, from(123.456_789_012, Some(234.567_890_123)));
        for (wrong, message) in [
            (", loop_start: -1", "a time in seconds"),
            (", loop_start: true", "a time in seconds"),
            (", loop_start: 2, loop_end: 2", "a time after `loop_start`"),
            (", loop_end: 0", "a time after `loop_start`"),
        ] {
            let error = region(wrong).unwrap_err().to_string();
            assert!(error.contains(message), "{wrong}: {error}");
        }
    }

    #[test]
    fn an_attenuation_is_said_in_part_or_not_at_all() {
        let of = |written: &str| {
            let description = format!("(events: [(name: \"e\", sounds: []{written})])");
            bank(&description).unwrap().events[0].attenuation
        };
        // No attenuation is written, so the event has no attenuation of its own.
        assert_eq!(of(""), None);
        // The attenuation is written in part, so the rest has the default values.
        assert_eq!(of(", attenuation: ()"), Some(Attenuation::default()));
        assert_eq!(
            of(", attenuation: (max_distance: 50)"),
            Some(Attenuation::linear(50.0))
        );
        assert_eq!(
            of(", attenuation: (max_distance: 50, far_cutoff: 1500.5)"),
            Some(Attenuation::linear(50.0).with_far_cutoff(1500.5))
        );
        assert_eq!(
            of(", attenuation: Attenuation(min_distance: 3, rolloff: Inverse)"),
            Some(Attenuation {
                min_distance: 3.0,
                ..Attenuation::inverse(0.0, crate::DEFAULT_MAX_DISTANCE)
            })
        );
        // The attenuation has a size of its own, if the description gives a size.
        // If the description gives no size, the size is as large as the minimum distance.
        assert_eq!(
            of(", attenuation: (max_distance: 50, size: 3)"),
            Some(Attenuation::linear(50.0).with_size(3.0))
        );
        assert_eq!(
            of(", attenuation: Attenuation(min_distance: 3, size: 0.0, rolloff: Inverse)"),
            Some(Attenuation::inverse(3.0, crate::DEFAULT_MAX_DISTANCE).with_size(0.0))
        );
        assert_eq!(
            of(", attenuation: (min_distance: 3)").and_then(|read| read.size),
            None
        );
        for rolloff in ROLLOFFS {
            let written = format!(", attenuation: (rolloff: {rolloff:?}, max_distance: inf)");
            let expected = Attenuation {
                min_distance: 0.0,
                max_distance: f32::INFINITY,
                rolloff,
                far_cutoff: f32::INFINITY,
                size: None,
            };
            assert_eq!(of(&written), Some(expected));
        }
    }

    #[test]
    fn a_sound_file_that_cannot_be_read_is_a_mistake_where_it_is_named() {
        let description = "Bank(sounds: [\n  Sound(name: \"a\", file: \"here.wav\"),\n  Sound(name: \"b\", file: \"missing.wav\"),\n])";
        let mut asked = Vec::new();
        let result = Bank::from_description(description, |file| {
            asked.push(file.to_owned());
            if file == "missing.wav" {
                Err(std::io::Error::other("no such file"))
            } else {
                Ok(vec![1, 2, 3])
            }
        });
        let error = result.expect_err("a file is missing");
        assert_eq!((error.line, error.column), (3, 26));
        assert_eq!(error.message, "cannot read \"missing.wav\": no such file");
        assert_eq!(
            error.to_string(),
            "line 3, column 26: cannot read \"missing.wav\": no such file"
        );
        assert_eq!(asked, ["here.wav", "missing.wav"]);

        // When the description itself cannot be read, the mistake is about no line.
        let missing = Bank::from_description_file("no/such/description.ron").unwrap_err();
        assert_eq!(missing.line, 0);
        assert!(
            missing
                .to_string()
                .starts_with("cannot read \"no/such/description.ron\"")
        );
    }
}
