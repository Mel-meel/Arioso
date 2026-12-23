// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
// If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! Changes a description in place.
//! One value is replaced, or one field or one item of a list is added or taken out, or the items of one list are put in another order.
//! The rest of the text stays exactly as it was written: its comments, its layout, and the order of its content.
//!
//! A tool needs this when the tool changes a description that a person wrote and will continue to write.
//! A bank that is read into a [`Bank`](crate::Bank) and written out again would say the same thing, but the text would no longer be the file of this person.
//!
//! A [`Description`] knows the text as RON, not as a bank.
//! A [`Description`] finds values by their place ([`Step`]), and it accepts as a value any text that reads as a value.
//! Whether the result still describes a bank is checked in the usual way, with [`Bank::from_description`](crate::Bank::from_description).

use crate::description::DescriptionError;
use crate::ron::{self, Kind, Value};

#[cfg(test)]
use crate::Bank;

/// One step of the path to a value, starting from the value that holds it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Step<'a> {
    /// The field with this name, in a struct: `gain`, in `Bus(gain: 1.0)`.
    Field(&'a str),
    /// The item of a list whose own `name` field has this value: `Bus(name: "world")`, among the buses.
    Named(&'a str),
    /// The item at this place, counted from 0, in a list or in a tuple.
    Index(usize),
}

/// The text of a description, which can be changed one value at a time.
///
/// ```
/// use arioso::{Description, Step};
///
/// let mut description = Description::new(
///     r#"Bank(
///     buses: [
///         // Everything that is outdoors.
///         Bus(name: "world", gain: 0.8),
///     ],
/// )"#,
/// )?;
/// let world = [Step::Field("buses"), Step::Named("world")];
/// let gain = [world[0], world[1], Step::Field("gain")];
/// assert_eq!(description.get(&gain), Some("0.8"));
///
/// // A value is replaced in place.
/// // A field that was not written is added after the other fields.
/// description.set(&gain, "0.5")?;
/// description.set(&[world[0], world[1], Step::Field("voice_limit")], "8")?;
/// assert_eq!(
///     description.text(),
///     r#"Bank(
///     buses: [
///         // Everything that is outdoors.
///         Bus(name: "world", gain: 0.5, voice_limit: 8),
///     ],
/// )"#
/// );
/// # Ok::<(), arioso::DescriptionError>(())
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Description {
    text: String,
}

/// The thing that a path leads to in a text.
enum Found<'a> {
    /// A value that exists in the text.
    Value(&'a Value),
    /// A field that does not exist, in a struct that exists.
    /// This holds the fields of the struct, which are the place where the field would be added.
    Absent(&'a [(String, ron::Position, Value)]),
    /// A field of a struct that has nothing written in it: `Limiter()`, or `Limiter` alone.
    /// This holds the struct, and the name of the struct if it has one.
    Unwritten(&'a Value, Option<&'a str>),
}

fn nowhere(message: impl Into<String>) -> DescriptionError {
    DescriptionError {
        line: 0,
        column: 0,
        message: message.into(),
    }
}

/// The words that name a step in a message, when the step leads to nothing.
fn said(step: &Step) -> String {
    match step {
        Step::Field(name) => format!("field `{name}`"),
        Step::Named(name) => format!("item named \"{name}\""),
        Step::Index(index) => format!("item {index}"),
    }
}

/// Follows `path`, starting from `root`.
fn find<'a>(root: &'a Value, path: &[Step]) -> Result<Found<'a>, DescriptionError> {
    let mut value = root;
    for (taken, step) in path.iter().enumerate() {
        let last = taken + 1 == path.len();
        let next = match (step, &value.kind) {
            (Step::Field(name), Kind::Fields { fields, .. }) => {
                match fields.iter().find(|(given, ..)| given == name) {
                    Some((_, _, value)) => Some(value),
                    None if last => return Ok(Found::Absent(fields)),
                    None => None,
                }
            }
            (Step::Named(name), Kind::List(items)) => items.iter().find(|item| {
                let Kind::Fields { fields, .. } = &item.kind else {
                    return false;
                };
                fields.iter().any(|(field, _, value)| {
                    field == "name" && matches!(&value.kind, Kind::Text(text) if text == name)
                })
            }),
            (Step::Field(_), Kind::Tuple { name, items }) if last && items.is_empty() => {
                return Ok(Found::Unwritten(value, name.as_deref()));
            }
            (Step::Index(index), Kind::List(items) | Kind::Tuple { items, .. }) => {
                items.get(*index)
            }
            _ => None,
        };
        value = next.ok_or_else(|| DescriptionError {
            line: value.at.line,
            column: value.at.column,
            message: format!("there is no {} in {value}", said(step)),
        })?;
    }
    Ok(Found::Value(value))
}

/// The lines that belong only to one item of a list, when the item has such lines.
struct Lines {
    /// The place where these lines start, including the comments written just above the item, and the place where the last of these lines ends.
    from: usize,
    to: usize,
    /// The place where the item ends, and the place where the rest of its last line starts.
    /// The rest starts after the comma of the item, if the item has a comma.
    end: usize,
    rest: usize,
    comma: bool,
}

/// Returns the place where the line that holds the byte `at` of `text` starts, and the place where this line ends.
/// The line ends at its line end, or at the end of the text.
fn line_of(text: &str, at: usize) -> (usize, usize) {
    let start = text[..at].rfind('\n').map_or(0, |end| end + 1);
    let end = text[at..].find('\n').map_or(text.len(), |end| at + end);
    (start, end)
}

/// Returns whether the rest of a line says nothing more.
/// This is true when the rest is blank, or when the rest is a comment up to the end of the line.
fn says_nothing(rest_of_line: &str) -> bool {
    let rest = rest_of_line.trim();
    rest.is_empty() || rest.starts_with("//")
}

impl Description {
    /// Makes the description from `text`, if `text` reads as a description.
    /// This means only that `text` reads as RON.
    /// What the text describes is not checked here.
    pub fn new(text: impl Into<String>) -> Result<Self, DescriptionError> {
        let text = text.into();
        ron::read(&text)?;
        Ok(Self { text })
    }

    /// Returns the text, as it is now.
    pub fn text(&self) -> &str {
        &self.text
    }

    /// Returns the text, as it is now.
    pub fn into_text(self) -> String {
        self.text
    }

    fn root(&self) -> Value {
        ron::read(&self.text)
            .expect("a text that was read when it was taken, and after each change")
    }

    /// Returns the value at the end of `path`, as it is written.
    /// Returns `None` if there is no value there.
    pub fn get(&self, path: &[Step]) -> Option<&str> {
        match find(&self.root(), path) {
            Ok(Found::Value(value)) => Some(&self.text[value.span.0..value.span.1]),
            _ => None,
        }
    }

    /// Returns the number of items in the list or the tuple at the end of `path`.
    /// Returns `None` if there is no list or tuple there.
    pub fn count(&self, path: &[Step]) -> Option<usize> {
        match find(&self.root(), path) {
            Ok(Found::Value(Value {
                kind: Kind::List(items) | Kind::Tuple { items, .. },
                ..
            })) => Some(items.len()),
            _ => None,
        }
    }

    /// Returns the string at the end of `path`, as it reads, and not as it is written between its quotes.
    /// Returns `None` if the thing there is not a string, or if nothing is there.
    pub fn string_at(&self, path: &[Step]) -> Option<String> {
        match find(&self.root(), path) {
            Ok(Found::Value(Value {
                kind: Kind::Text(text),
                ..
            })) => Some(text.clone()),
            _ => None,
        }
    }

    /// Returns the number at the end of `path`.
    /// Returns `None` if the thing there is not a number, or if nothing is there.
    pub fn number_at(&self, path: &[Step]) -> Option<f64> {
        match find(&self.root(), path) {
            Ok(Found::Value(Value {
                kind: Kind::Number(number),
                ..
            })) => Some(*number),
            _ => None,
        }
    }

    /// Writes `value` at the end of `path`.
    /// If there is already a value at the end of `path`, the new value replaces the old value.
    /// If `path` ends with a field that the struct does not have, the function adds `value` as a new field, after the other fields.
    /// A struct with nothing written in it, `Limiter()` or `Limiter` alone, is a struct with no fields yet.
    ///
    /// `value` is RON text, written as a person writes it by hand: `0.5`, `true`, `"room"`, `LowPass`, `Send(to: "room", gain: 0.3)`.
    /// See [`Description::number`] and [`Description::string`] to write a number and to write a string.
    /// `value` must be exactly one value.
    /// A text that cannot be read as one value is an error.
    /// A path that leads nowhere is also an error.
    /// In both cases, the text stays as it was.
    pub fn set(&mut self, path: &[Step], value: &str) -> Result<(), DescriptionError> {
        let value = value.trim();
        // The text must hold one value and nothing else.
        // The text must not close the place where the value is written, and must not add anything to that place.
        ron::read(value).map_err(|mistake| nowhere(format!("not a value: {}", mistake.message)))?;
        let root = self.root();
        let text = match find(&root, path)? {
            Found::Value(found) => {
                let (start, end) = found.span;
                format!("{}{value}{}", &self.text[..start], &self.text[end..])
            }
            Found::Absent(fields) => {
                let Some(Step::Field(name)) = path.last() else {
                    unreachable!("only a field is found absent");
                };
                self.with_field(fields, name, value)
            }
            Found::Unwritten(holder, of) => {
                let Some(Step::Field(name)) = path.last() else {
                    unreachable!("only a field is found unwritten");
                };
                let (start, end) = holder.span;
                format!(
                    "{}{}({name}: {value}){}",
                    &self.text[..start],
                    of.unwrap_or(""),
                    &self.text[end..]
                )
            }
        };
        self.take(text, path, Some(value))
    }

    /// Adds `value` to the list at the end of `path`, after the items that the list already has.
    /// If the last item has a line of its own, the new item goes on a line of its own.
    /// If the last item has no line of its own, the new item goes next to the last item.
    /// If the list is not written at all, because the struct does not have this field, the function writes the list with this one item in it.
    ///
    /// ```
    /// use arioso::{Description, Step};
    ///
    /// let mut description = Description::new(
    ///     r#"Bank(
    ///     buses: [
    ///         Bus(name: "world", sends: [Send(to: "room")]),
    ///     ],
    /// )"#,
    /// )?;
    /// let buses = [Step::Field("buses")];
    /// description.add(&buses, r#"Bus(name: "room")"#)?;
    /// description.add(
    ///     &[buses[0], Step::Named("world"), Step::Field("sends")],
    ///     r#"Send(to: "hall")"#,
    /// )?;
    /// description.add(&[buses[0], Step::Named("room"), Step::Field("effects")], "Reverb()")?;
    /// assert_eq!(
    ///     description.text(),
    ///     r#"Bank(
    ///     buses: [
    ///         Bus(name: "world", sends: [Send(to: "room"), Send(to: "hall")]),
    ///         Bus(name: "room", effects: [Reverb()]),
    ///     ],
    /// )"#
    /// );
    /// # Ok::<(), arioso::DescriptionError>(())
    /// ```
    ///
    /// As for [`Description::set`], `value` must be one value.
    /// The path must lead somewhere: to a list, or to a place where a list can be written.
    pub fn add(&mut self, path: &[Step], value: &str) -> Result<(), DescriptionError> {
        let value = value.trim();
        ron::read(value).map_err(|mistake| nowhere(format!("not a value: {}", mistake.message)))?;
        let root = self.root();
        let (text, place) = match find(&root, path)? {
            Found::Value(list) => {
                let Kind::List(items) = &list.kind else {
                    return Err(DescriptionError {
                        line: list.at.line,
                        column: list.at.column,
                        message: format!("{list} is not a list to add to"),
                    });
                };
                let text = match items.last() {
                    Some(last) => self.after(last.span.0, last.span.1, value),
                    None => self.in_empty(list.span, value),
                };
                (text, items.len())
            }
            Found::Absent(_) | Found::Unwritten(..) => {
                return self.set(path, &format!("[{value}]"));
            }
        };
        let mut to = path.to_vec();
        to.push(Step::Index(place));
        self.take(text, &to, Some(value))
    }

    /// Takes out the field at the end of `path`, or the item of a list at the end of `path`.
    /// The function takes it out with its comma, with its line if it has a line to itself, and with the comments written just above it.
    /// Returns whether there was a field or an item to take out.
    /// A path that leads nowhere before its end is an error.
    pub fn remove(&mut self, path: &[Step]) -> Result<bool, DescriptionError> {
        let Some((last, holder)) = path.split_last() else {
            return Err(nowhere("the whole description cannot be taken out"));
        };
        let root = self.root();
        let Found::Value(holder) = find(&root, holder)? else {
            return Ok(false);
        };
        let found = match find(holder, &[*last]) {
            Ok(Found::Value(found)) => found,
            _ => return Ok(false),
        };
        // The part to take out goes from the start of the field or item to its end.
        // For a field, the start is the name of the field.
        let start = match (&holder.kind, last) {
            (Kind::Fields { fields, .. }, Step::Field(name)) => fields
                .iter()
                .find(|(given, ..)| given == name)
                .map_or(found.span.0, |(_, at, _)| ron::offset_of(&self.text, *at)),
            (Kind::Tuple { .. }, _) => {
                return Err(DescriptionError {
                    line: found.at.line,
                    column: found.at.column,
                    message: format!("an item of {holder} cannot be taken out"),
                });
            }
            _ => found.span.0,
        };
        let text = self.without(start, found.span.1);
        self.take(text, path, None).map(|()| true)
    }

    /// Puts the items of the list at the end of `path` in another order.
    /// The item that was at the place `order[0]` becomes the first item, the item that was at `order[1]` becomes the second item, and so on.
    /// `order` must name each place of the list exactly once.
    ///
    /// An item that has lines of its own moves with these lines, and with the comments written just above the item.
    /// The commas stay where they were, so the last item has a comma after the change if the last item had a comma before the change.
    /// When one of the items that move shares a line with something else, each of the items that move is written where another item was, and the text between the items stays in its place.
    ///
    /// ```
    /// use arioso::{Description, Step};
    ///
    /// let mut description = Description::new(
    ///     r#"Bank(
    ///     buses: [
    ///         // Everything out of doors.
    ///         Bus(name: "world", effects: [Filter(), Reverb(), Limiter()]),
    ///         Bus(name: "room"),
    ///     ],
    /// )"#,
    /// )?;
    /// let buses = [Step::Field("buses")];
    /// description.reorder(&[buses[0], Step::Named("world"), Step::Field("effects")], &[2, 0, 1])?;
    /// description.reorder(&buses, &[1, 0])?;
    /// assert_eq!(
    ///     description.text(),
    ///     r#"Bank(
    ///     buses: [
    ///         Bus(name: "room"),
    ///         // Everything out of doors.
    ///         Bus(name: "world", effects: [Limiter(), Filter(), Reverb()]),
    ///     ],
    /// )"#
    /// );
    /// # Ok::<(), arioso::DescriptionError>(())
    /// ```
    ///
    /// A path that does not lead to a list is an error.
    /// An `order` that does not name each place of the list once is also an error.
    /// In both cases, the text stays as it was.
    pub fn reorder(&mut self, path: &[Step], order: &[usize]) -> Result<(), DescriptionError> {
        let root = self.root();
        let Found::Value(list) = find(&root, path)? else {
            return Err(nowhere("there is no list there to put in order"));
        };
        let Kind::List(items) = &list.kind else {
            return Err(DescriptionError {
                line: list.at.line,
                column: list.at.column,
                message: format!("{list} is not a list to put in order"),
            });
        };
        let mut named = vec![false; items.len()];
        let each_once = order.len() == items.len()
            && order
                .iter()
                .all(|&place| place < items.len() && !std::mem::replace(&mut named[place], true));
        if !each_once {
            return Err(nowhere(format!(
                "not an order for a list of {}: each of its places, once",
                items.len()
            )));
        }
        // These are the places where another item comes.
        // The function writes again the text of these places, and writes nothing else again.
        let moved: Vec<usize> = (0..items.len())
            .filter(|&place| order[place] != place)
            .collect();
        let text = &self.text;
        let lines: Option<Vec<(usize, Lines)>> = moved
            .iter()
            .map(|&place| Some((place, self.lines_of(items[place].span)?)))
            .collect();
        let mut ordered = String::with_capacity(text.len() + moved.len());
        let mut copied = 0;
        match lines {
            // Each item moves with its lines.
            Some(lines) => {
                let of = |place: usize| {
                    let found = lines.iter().find(|(of, _)| *of == place);
                    &found
                        .expect("what comes from a place leaves it to another")
                        .1
                };
                for (place, there) in &lines {
                    let coming = of(order[*place]);
                    ordered.push_str(&text[copied..there.from]);
                    ordered.push_str(&text[coming.from..coming.end]);
                    if there.comma {
                        ordered.push(',');
                    }
                    ordered.push_str(&text[coming.rest..coming.to]);
                    copied = there.to;
                }
            }
            // Each item is written where another item was.
            None => {
                for &place in &moved {
                    let (there, coming) = (items[place].span, items[order[place]].span);
                    ordered.push_str(&text[copied..there.0]);
                    ordered.push_str(&text[coming.0..coming.1]);
                    copied = there.1;
                }
            }
        }
        ordered.push_str(&text[copied..]);

        // The new text can be read, and the new text holds the same items, in the order that was asked for.
        let as_asked = ron::read(&ordered).is_ok_and(|root| match find(&root, path) {
            Ok(Found::Value(Value {
                kind: Kind::List(now),
                ..
            })) => {
                now.len() == items.len()
                    && now.iter().zip(order).all(|(now, &was)| {
                        let was = items[was].span;
                        ordered[now.span.0..now.span.1] == text[was.0..was.1]
                    })
            }
            _ => false,
        });
        if !as_asked {
            return Err(nowhere("it cannot be put in that order"));
        }
        self.text = ordered;
        Ok(())
    }

    /// Returns the lines that the list item written at `span` has to itself, if the item has such lines.
    /// The item has lines to itself when nothing comes before the item on its first line.
    /// Also, on its last line, only the comma of the item and text that says nothing can come after the item.
    fn lines_of(&self, span: (usize, usize)) -> Option<Lines> {
        let text = &self.text;
        let (start, end) = span;
        let next = ron::past_blanks(text, end);
        let comma = text[next..]
            .starts_with(',')
            // (A comma on a later line is not part of this item, and a comma after a comment is not part of this item.)
            .then_some(next)
            .filter(|&comma| {
                text[end..comma].trim().is_empty() && !text[end..comma].contains('\n')
            });
        let (line_start, _) = line_of(text, start);
        let rest = comma.map_or(end, |comma| comma + 1);
        let (_, line_end) = line_of(text, rest);
        if !text[line_start..start].trim().is_empty() || !says_nothing(&text[rest..line_end]) {
            return None;
        }
        // The lines include the comments on the lines just above the item.
        let mut from = line_start;
        while from > 0 {
            let (above, _) = line_of(text, from - 1);
            if !text[above..from].trim_start().starts_with("//") {
                break;
            }
            from = above;
        }
        Some(Lines {
            from,
            to: line_end,
            end,
            rest,
            comma: comma.is_some(),
        })
    }

    /// Returns the text with a field `name: value` added after `fields`.
    /// `fields` are the fields of a struct.
    fn with_field(
        &self,
        fields: &[(String, ron::Position, Value)],
        name: &str,
        value: &str,
    ) -> String {
        let (_, last_at, last) = fields.last().expect("a struct read as fields has one");
        let named = ron::offset_of(&self.text, *last_at);
        self.after(named, last.span.1, &format!("{name}: {value}"))
    }

    /// Returns the text with `written` added after the last field or item that is there.
    /// `written` is a field or an item of a list.
    /// The last field or item is written from `start` to `end`.
    fn after(&self, start: usize, end: usize, written: &str) -> String {
        let text = &self.text;
        // The new text goes on a line of its own, like the last field or item, if the last field or item has a line of its own.
        // The last field or item has a line of its own when only its indentation comes before it, and only its comma and text that says nothing come after it.
        let (line_start, _) = line_of(text, start);
        let indentation = &text[line_start..start];
        let next = ron::past_blanks(text, end);
        let comma = text[next..].starts_with(',').then_some(next);
        let (_, line_end) = line_of(text, comma.unwrap_or(end));
        let rest_of_line = &text[comma.map_or(end, |comma| comma + 1)..line_end];
        let own_line = indentation.trim().is_empty()
            && says_nothing(rest_of_line)
            // (A comma on a later line is not part of this field or item.)
            && comma.is_none_or(|comma| !text[end..comma].contains('\n'));
        if own_line {
            let comma_if_none = if comma.is_some() { "" } else { "," };
            // The new line ends in the same way as the line before it.
            let (line_end, line_ending) = match text[..line_end].strip_suffix('\r') {
                Some(line) => (line.len(), "\r\n"),
                None => (line_end, "\n"),
            };
            format!(
                "{}{comma_if_none}{}{line_ending}{indentation}{written},{}",
                &text[..end],
                &text[end..line_end],
                &text[line_end..]
            )
        } else {
            format!("{}, {written}{}", &text[..end], &text[end..])
        }
    }

    /// Returns the text with `value` in the list written at `span`.
    /// This list has nothing in it.
    fn in_empty(&self, span: (usize, usize), value: &str) -> String {
        let text = &self.text;
        // The part between the brackets of the list.
        let (open, close) = (span.0 + 1, span.1 - 1);
        let (line_start, _) = line_of(text, close);
        let indentation = &text[line_start..close];
        if indentation.trim().is_empty() {
            // The list is closed on a line of its own: nothing comes before the closing bracket on that line, not even the opening bracket.
            // In this case, the item gets a line just above the closing bracket, with one more step of indentation.
            let step = if indentation.contains('\t') {
                "\t"
            } else {
                "    "
            };
            let line_ending = if text[..line_start].ends_with("\r\n") {
                "\r\n"
            } else {
                "\n"
            };
            format!(
                "{}{indentation}{step}{value},{line_ending}{}",
                &text[..line_start],
                &text[line_start..]
            )
        } else {
            // The value goes next to the text that is already there.
            // That text is not an item.
            let said = text[open..close].trim();
            let apart = if said.is_empty() { "" } else { " " };
            format!("{}{said}{apart}{value}{}", &text[..open], &text[close..])
        }
    }

    /// Returns the text without the field or the list item that is written from `start` to `end`.
    /// The function also takes out the text that was there only for this field or item.
    fn without(&self, start: usize, end: usize) -> String {
        let text = &self.text;
        let next = ron::past_blanks(text, end);
        let comma = text[next..].starts_with(',').then_some(next);
        let (line_start, _) = line_of(text, start);
        let (_, line_end) = line_of(text, comma.unwrap_or(end));
        let before = &text[line_start..start];
        let after = &text[comma.map_or(end, |comma| comma + 1)..line_end];
        let own_lines = before.trim().is_empty()
            && says_nothing(after)
            && comma.is_none_or(|comma| !text[end..comma].contains('\n'));
        if own_lines {
            // Take out the lines of the field or item, and the comments on the lines just above.
            // The comma of the field or item before it stays, because a comma is allowed after the last field or item.
            let mut from = line_start;
            while from > 0 {
                let (above, _) = line_of(text, from - 1);
                if !text[above..from].trim_start().starts_with("//") {
                    break;
                }
                from = above;
            }
            return format!("{}{}", &text[..from], &text[line_end + 1..]);
        }
        match comma {
            // Take out the field or item with its comma, and with the space that separated it from the next field or item.
            Some(comma) => {
                let rest = text[comma + 1..].trim_start_matches([' ', '\t']);
                let mut kept = &text[..start];
                // ...and with the space that separated it from the field or item before it, when there is no next field or item.
                if rest.starts_with([')', ']', '\n', '\r']) {
                    kept = kept.trim_end_matches([' ', '\t']);
                }
                format!("{kept}{rest}")
            }
            // This is the last field or item, and it has no comma after it.
            // The comma that separated it from the field or item before it is taken out with it.
            None => {
                let kept = &text[..start];
                let kept = kept.trim_end().strip_suffix(',').unwrap_or(kept);
                format!("{kept}{}", &text[end..])
            }
        }
    }

    /// Makes `text` the text of the description, if `text` can be read.
    /// When a value was written, the value at the end of `path` must also be that value.
    fn take(
        &mut self,
        text: String,
        path: &[Step],
        written: Option<&str>,
    ) -> Result<(), DescriptionError> {
        // (A value that can be read alone cannot always be read at the place where it is put.
        // A comment that goes to the end of the line takes the text that follows with it.)
        let root = ron::read(&text).map_err(|_| match written {
            Some(_) => nowhere("not one value"),
            None => nowhere("it cannot be taken out"),
        })?;
        if let Some(written) = written {
            let there = match find(&root, path) {
                Ok(Found::Value(value)) => &text[value.span.0..value.span.1],
                _ => "",
            };
            if there != written {
                return Err(nowhere("not one value"));
            }
        }
        self.text = text;
        Ok(())
    }

    /// Returns a number as it is written in a description.
    /// The number has a decimal point, and only the digits that are needed to write it.
    pub fn number(value: f32) -> String {
        if value.is_nan() {
            "NaN".to_owned()
        } else if value.is_infinite() {
            if value > 0.0 { "inf" } else { "-inf" }.to_owned()
        } else {
            format!("{value:?}")
        }
    }

    /// Returns a string as it is written in a description.
    /// The string is between quotes.
    /// A character that would end the string is written so that it does not end the string.
    /// A character that would not show is written so that it shows.
    pub fn string(value: &str) -> String {
        let mut written = String::with_capacity(value.len() + 2);
        written.push('"');
        for c in value.chars() {
            match c {
                '"' => written.push_str("\\\""),
                '\\' => written.push_str("\\\\"),
                '\n' => written.push_str("\\n"),
                '\r' => written.push_str("\\r"),
                '\t' => written.push_str("\\t"),
                c if c.is_control() => written.push_str(&format!("\\u{{{:x}}}", c as u32)),
                c => written.push(c),
            }
        }
        written.push('"');
        written
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use Step::{Field, Index, Named};

    /// A description written in the usual way: on several lines, with comments, with some things on one line and some things on several lines.
    const TEXT: &str = r#"// A bank.
Bank(
    sounds: [Sound(name: "a", file: "a.wav"), Sound(name: "b", file: "b.ogg", streamed: true)],
    buses: [
        // Everything out of doors.
        Bus(
            name: "world",
            gain: 0.8, // not too loud
            effects: [Filter(kind: LowPass, frequency: 20000.0), Limiter()],
            sends: [Send(to: "room", gain: 0.3)],
        ),
        Bus(name: "room", output: "world", voice_limit: Some(2)),
    ],
    events: [
        Event(
            name: "call",
            sounds: ["a", "b"],
            // Semitones either way.
            pitch_variation: 2.0,
            limit: 3
        ),
    ],
    bindings: [
        Binding(parameter: "depth", target: BusGain("world"), curve: [(0.0, 1.0), (1.0, 0.6)]),
    ],
)
"#;

    fn description() -> Description {
        Description::new(TEXT).unwrap()
    }

    /// Returns `TEXT` with `old` written as `new`.
    /// `old` must be in `TEXT` exactly once.
    fn with(old: &str, new: &str) -> String {
        assert_eq!(TEXT.matches(old).count(), 1, "{old}");
        TEXT.replace(old, new)
    }

    const WORLD: [Step; 2] = [Field("buses"), Named("world")];
    const ROOM: [Step; 2] = [Field("buses"), Named("room")];
    const CALL: [Step; 2] = [Field("events"), Named("call")];

    fn of<'a>(item: [Step<'a>; 2], rest: &[Step<'a>]) -> Vec<Step<'a>> {
        item.iter().chain(rest).copied().collect()
    }

    #[test]
    fn a_value_is_found_by_the_way_to_it() {
        let description = description();
        assert_eq!(description.text(), TEXT);
        assert_eq!(description.clone().into_text(), TEXT);
        assert_eq!(description.get(&of(WORLD, &[Field("gain")])), Some("0.8"));
        assert_eq!(
            description.get(&of(ROOM, &[Field("output")])),
            Some("\"world\"")
        );
        assert_eq!(
            description.get(&of(ROOM, &[Field("voice_limit")])),
            Some("Some(2)")
        );
        assert_eq!(
            description.get(&of(WORLD, &[Field("effects"), Index(0), Field("kind")])),
            Some("LowPass")
        );
        assert_eq!(
            description.get(&of(WORLD, &[Field("effects"), Index(1)])),
            Some("Limiter()")
        );
        assert_eq!(
            description.get(&of(WORLD, &[Field("sends"), Index(0)])),
            Some("Send(to: \"room\", gain: 0.3)")
        );
        // A path goes into a tuple in the same way as into a list.
        let point = [
            Field("bindings"),
            Index(0),
            Field("curve"),
            Index(1),
            Index(1),
        ];
        assert_eq!(description.get(&point), Some("0.6"));
        assert_eq!(
            description.get(&[Field("bindings"), Index(0), Field("target"), Index(0)]),
            Some("\"world\"")
        );
        assert_eq!(
            description.get(&of(CALL, &[Field("sounds"), Index(1)])),
            Some("\"b\"")
        );
        assert!(description.get(&[]).unwrap().starts_with("Bank("));
        assert!(description.get(&[]).unwrap().ends_with(")"));

        // A path to something that is not there finds nothing.
        for nowhere in [
            &of(WORLD, &[Field("voice_limit")])[..],
            &[Field("busses")],
            &[Field("buses"), Named("moon")],
            &[Field("buses"), Named("moon"), Field("gain")],
            &[Field("buses"), Index(2)],
            &[Field("buses"), Field("gain")],
            &[Named("world")],
            &of(WORLD, &[Index(0)]),
            &of(WORLD, &[Field("gain"), Field("more")]),
            &of(WORLD, &[Field("gain"), Index(0)]),
            // A sound is not an item of the buses, even if the sound has a name.
            // An item is found by its name, and not by any other thing that the item says.
            &[Field("buses"), Named("a")],
            &[Field("sounds"), Named("a.wav")],
        ] {
            assert_eq!(description.get(nowhere), None, "{nowhere:?}");
        }

        assert_eq!(description.count(&[Field("buses")]), Some(2));
        assert_eq!(description.count(&of(CALL, &[Field("sounds")])), Some(2));
        assert_eq!(
            description.count(&[Field("bindings"), Index(0), Field("curve")]),
            Some(2)
        );
        assert_eq!(
            description.count(&[Field("bindings"), Index(0), Field("curve"), Index(0)]),
            Some(2)
        );
        assert_eq!(
            description.count(&of(WORLD, &[Field("effects"), Index(1)])),
            Some(0)
        );
        assert_eq!(description.count(&of(WORLD, &[Field("gain")])), None);
        assert_eq!(description.count(&[]), None);
        assert_eq!(description.count(&[Field("nothing")]), None);

        // A string and a number, as they are read.
        assert_eq!(
            description.string_at(&of(ROOM, &[Field("output")])),
            Some("world".to_owned())
        );
        assert_eq!(
            description.string_at(&[Field("sounds"), Index(1), Field("file")]),
            Some("b.ogg".to_owned())
        );
        assert_eq!(
            description.number_at(&of(WORLD, &[Field("gain")])),
            Some(0.8)
        );
        assert_eq!(description.number_at(&point), Some(0.6));
        assert_eq!(
            description.number_at(&of(CALL, &[Field("limit")])),
            Some(3.0)
        );
        for neither in [
            &of(WORLD, &[Field("effects")])[..],
            &of(WORLD, &[Field("voice_limit")]),
            &of(ROOM, &[Field("voice_limit")]),
            &[Field("buses"), Named("moon"), Field("gain")],
            &[],
        ] {
            assert_eq!(description.string_at(neither), None, "{neither:?}");
            assert_eq!(description.number_at(neither), None, "{neither:?}");
        }
        assert_eq!(description.string_at(&of(WORLD, &[Field("gain")])), None);
        assert_eq!(description.number_at(&of(ROOM, &[Field("output")])), None);
        let escaped = Description::new(r#"(name: "a \"b\"\n", size: 1_0e1)"#).unwrap();
        assert_eq!(
            escaped.string_at(&[Field("name")]),
            Some("a \"b\"\n".to_owned())
        );
    }

    #[test]
    fn a_value_is_replaced_where_it_stands() {
        let mut description = description();
        description
            .set(&of(WORLD, &[Field("gain")]), "0.25")
            .unwrap();
        assert_eq!(
            description.text(),
            with("gain: 0.8, // not", "gain: 0.25, // not")
        );

        let mut description = self::description();
        description
            .set(
                &of(WORLD, &[Field("effects"), Index(0), Field("frequency")]),
                " 800.0\n",
            )
            .unwrap();
        assert_eq!(description.text(), with("20000.0", "800.0"));

        let mut description = self::description();
        let curve = [Field("bindings"), Index(0), Field("curve")];
        description
            .set(&[curve[0], curve[1], curve[2], Index(1), Index(0)], "4.0")
            .unwrap();
        assert_eq!(description.text(), with("(1.0, 0.6)", "(4.0, 0.6)"));
        // Replace a whole value by another whole value: a struct, a list.
        description.set(&curve, "[(0.0, 0.0)]").unwrap();
        description
            .set(&of(ROOM, &[Field("voice_limit")]), "None")
            .unwrap();
        description
            .set(
                &of(WORLD, &[Field("sends"), Index(0)]),
                "Send(to: \"moon\")",
            )
            .unwrap();
        assert_eq!(
            description.text(),
            TEXT.replace("[(0.0, 1.0), (1.0, 0.6)]", "[(0.0, 0.0)]")
                .replace("Some(2)", "None")
                .replace("Send(to: \"room\", gain: 0.3)", "Send(to: \"moon\")")
        );
        // The values that were changed are read back with their new values.
        assert_eq!(description.get(&curve), Some("[(0.0, 0.0)]"));
        assert_eq!(description.count(&curve), Some(1));
    }

    #[test]
    fn a_field_that_was_not_written_is_added_after_the_others() {
        // The new field goes on the same line, when the struct is on one line.
        let mut description = description();
        description.set(&of(ROOM, &[Field("gain")]), "0.5").unwrap();
        assert_eq!(
            description.text(),
            with("voice_limit: Some(2))", "voice_limit: Some(2), gain: 0.5)")
        );
        // The new field goes on a line of its own, when the last field has a line of its own.
        // The new field comes after the comma of the last field.
        let mut description = self::description();
        description
            .set(&of(WORLD, &[Field("voice_limit")]), "8")
            .unwrap();
        assert_eq!(
            description.text(),
            with(
                "            sends: [Send(to: \"room\", gain: 0.3)],\n",
                "            sends: [Send(to: \"room\", gain: 0.3)],\n            voice_limit: 8,\n"
            )
        );
        // The last field had no comma, so the function gives a comma to the last field.
        let mut description = self::description();
        description
            .set(&of(CALL, &[Field("looping")]), "true")
            .unwrap();
        assert_eq!(
            description.text(),
            with(
                "            limit: 3\n",
                "            limit: 3,\n            looping: true,\n"
            )
        );
        // Write into a struct with nothing written in it, which is a struct with no fields yet.
        // This works when the struct has its brackets and when the struct has no brackets.
        description
            .set(
                &of(WORLD, &[Field("effects"), Index(1), Field("ceiling_db")]),
                "-3.0",
            )
            .unwrap();
        assert!(
            description
                .text()
                .contains("20000.0), Limiter(ceiling_db: -3.0)],")
        );
        description
            .set(
                &of(WORLD, &[Field("effects"), Index(1), Field("release")]),
                "0.2",
            )
            .unwrap();
        assert!(
            description
                .text()
                .contains("Limiter(ceiling_db: -3.0, release: 0.2)],")
        );
        for (written, added) in [
            ("(a: Limiter)", "(a: Limiter(gain: 1.0))"),
            ("(a: Limiter ( /* none */ ) )", "(a: Limiter(gain: 1.0) )"),
            ("(a: ())", "(a: (gain: 1.0))"),
            ("(a: Limiter, b: 2)", "(a: Limiter(gain: 1.0), b: 2)"),
        ] {
            let mut description = Description::new(written).unwrap();
            description
                .set(&[Field("a"), Field("gain")], "1.0")
                .unwrap();
            assert_eq!(description.text(), added);
            assert_eq!(description.get(&[Field("a"), Field("gain")]), Some("1.0"));
        }
        // A struct that holds things without names has no fields.
        let mut description = Description::new("(a: Limiter(1.0))").unwrap();
        description
            .set(&[Field("a"), Field("gain")], "1.0")
            .unwrap_err();
        // A new field can be added only at the end of the path.
        let mut description = Description::new("(a: Limiter)").unwrap();
        description
            .set(&[Field("a"), Field("b"), Field("c")], "1.0")
            .unwrap_err();
        assert_eq!(description.text(), "(a: Limiter)");
        assert_eq!(description.remove(&[Field("a"), Field("b")]), Ok(false));

        let mut description = self::description();
        description
            .set(&of(CALL, &[Field("looping")]), "true")
            .unwrap();
        // Write into a struct that is inside another struct, and into the whole description.
        description
            .set(&of(WORLD, &[Field("sends"), Index(0), Field("more")]), "1")
            .unwrap();
        description.set(&[Field("parameters")], "[]").unwrap();
        assert!(
            description
                .text()
                .contains("Send(to: \"room\", gain: 0.3, more: 1)")
        );
        assert!(
            description
                .text()
                .ends_with("    ],\n    parameters: [],\n)\n")
        );
        Bank::from_description(&description.text().replace(", more: 1", ""), |_| {
            Ok(Vec::new())
        })
        .unwrap();

        for (written, added) in [
            // A comment after the last field stays with the last field.
            (
                "Bus(\n    name: \"x\", // its name\n)",
                "Bus(\n    name: \"x\", // its name\n    gain: 1.0,\n)",
            ),
            (
                "Bus(\n    name: \"x\" // its name\n)",
                "Bus(\n    name: \"x\", // its name\n    gain: 1.0,\n)",
            ),
            // A last field that takes several lines is still one field.
            (
                "Bus(\n  name: \"x\",\n  sends: [\n    Send(to: \"y\"),\n  ],\n)",
                "Bus(\n  name: \"x\",\n  sends: [\n    Send(to: \"y\"),\n  ],\n  gain: 1.0,\n)",
            ),
            // Tabs are indentation like any other indentation, and the lines end in the same way as before.
            (
                "Bus(\n\tname: \"x\",\n)",
                "Bus(\n\tname: \"x\",\n\tgain: 1.0,\n)",
            ),
            (
                "Bus(\r\n    name: \"x\",\r\n)",
                "Bus(\r\n    name: \"x\",\r\n    gain: 1.0,\r\n)",
            ),
            (
                "Bus(\r\n    name: \"x\"\r\n)",
                "Bus(\r\n    name: \"x\",\r\n    gain: 1.0,\r\n)",
            ),
            // When the last field has no line of its own, the new field goes after the last field on the same line.
            // The result can be read, whatever the layout of the rest is.
            ("Bus(name: \"x\",)", "Bus(name: \"x\", gain: 1.0,)"),
            ("Bus(name: \"x\" , )", "Bus(name: \"x\", gain: 1.0 , )"),
            (
                "Bus(\n    name: \"x\")",
                "Bus(\n    name: \"x\", gain: 1.0)",
            ),
            (
                "Bus(\n    name: \"x\",)",
                "Bus(\n    name: \"x\", gain: 1.0,)",
            ),
            (
                "Bus(a: 1,\n    name: \"x\",\n)",
                "Bus(a: 1,\n    name: \"x\",\n    gain: 1.0,\n)",
            ),
            (
                "Bus(\n    a: 1, name: \"x\",\n)",
                "Bus(\n    a: 1, name: \"x\", gain: 1.0,\n)",
            ),
            (
                "Bus(\n    name: \"x\"\n    ,\n)",
                "Bus(\n    name: \"x\", gain: 1.0\n    ,\n)",
            ),
            (
                "Bus(\n    name: \"x\", /* its\n    name */\n)",
                "Bus(\n    name: \"x\", gain: 1.0, /* its\n    name */\n)",
            ),
            (
                "Bus(\n    name: \"x\" /* its name */,\n)",
                "Bus(\n    name: \"x\" /* its name */,\n    gain: 1.0,\n)",
            ),
        ] {
            let mut description = Description::new(written).unwrap();
            description.set(&[Field("gain")], "1.0").unwrap();
            assert_eq!(description.text(), added, "{written:?}");
            assert_eq!(description.get(&[Field("gain")]), Some("1.0"));
            assert_eq!(description.get(&[Field("name")]), Some("\"x\""));
        }
    }

    #[test]
    fn what_is_not_one_value_or_leads_nowhere_changes_nothing() {
        let mut description = description();
        let gain = of(WORLD, &[Field("gain")]);
        for not_a_value in [
            "",
            "  ",
            "1.0, voice_limit: 2",
            "1.0)",
            "1.0), Bus(name: \"more\"",
            "(",
            "\"never closed",
            "// nothing",
            "1.0 2.0",
        ] {
            let error = description.set(&gain, not_a_value).unwrap_err();
            assert!(
                error.message.starts_with("not a value: "),
                "{not_a_value:?}: {error}"
            );
            assert_eq!(error.line, 0);
            assert_eq!(description.text(), TEXT);
            // This is also an error when the field was not there before.
            description
                .set(&of(ROOM, &[Field("gain")]), not_a_value)
                .unwrap_err();
            assert_eq!(description.text(), TEXT);
        }
        // A value with something written after it is not the value alone.
        // The thing written after the value would then be about the text that comes next.
        for with_more in ["1.0 // loud", "1.0 /* loud */", "/* loud */ 1.0"] {
            let error = description.set(&gain, with_more).unwrap_err();
            assert_eq!(error.message, "not one value", "{with_more:?}");
            description
                .set(&of(ROOM, &[Field("gain")]), with_more)
                .unwrap_err();
            assert_eq!(description.text(), TEXT);
        }

        // A path that leads nowhere: the error says where the path stops.
        let error = description
            .set(&[Field("buses"), Named("moon"), Field("gain")], "1.0")
            .unwrap_err();
        assert_eq!(
            error.to_string(),
            "line 4, column 12: there is no item named \"moon\" in a list"
        );
        let error = description
            .set(&of(WORLD, &[Field("sends"), Index(3)]), "1")
            .unwrap_err();
        assert_eq!(
            error.to_string(),
            "line 10, column 20: there is no item 3 in a list"
        );
        let error = description
            .set(&of(WORLD, &[Field("limits"), Field("voices")]), "1")
            .unwrap_err();
        assert_eq!(
            error.to_string(),
            "line 6, column 9: there is no field `limits` in `Bus(...)`"
        );
        let error = description
            .set(&of(WORLD, &[Field("gain"), Field("db")]), "1")
            .unwrap_err();
        assert_eq!(
            error.to_string(),
            "line 8, column 19: there is no field `db` in the number 0.8"
        );
        // Only a field can be added in this way.
        // A list has only the items that it already has.
        description
            .set(&[Field("buses"), Named("moon")], "Bus(name: \"moon\")")
            .unwrap_err();
        description
            .set(&[Field("buses"), Index(2)], "Bus(name: \"moon\")")
            .unwrap_err();
        assert_eq!(description.text(), TEXT);

        // A text that is not RON is not a description.
        let error = Description::new("Bank(\n  buses: [,\n)").unwrap_err();
        assert_eq!((error.line, error.column), (2, 11));
    }

    #[test]
    fn a_field_is_taken_out_with_what_was_there_for_it() {
        // The field is taken out with its line, and with the comment above it.
        let mut description = description();
        assert_eq!(
            description.remove(&of(CALL, &[Field("pitch_variation")])),
            Ok(true)
        );
        assert_eq!(
            description.text(),
            with(
                "            // Semitones either way.\n            pitch_variation: 2.0,\n",
                ""
            )
        );
        // The field is taken out with the comment after it.
        // When the last field is taken out, the comma of the field before it stays.
        let mut description = self::description();
        assert_eq!(description.remove(&of(WORLD, &[Field("gain")])), Ok(true));
        assert_eq!(description.remove(&of(CALL, &[Field("limit")])), Ok(true));
        assert_eq!(
            description.text(),
            TEXT.replace("            gain: 0.8, // not too loud\n", "")
                .replace("            limit: 3\n", "")
        );
        Bank::from_description(description.text(), |_| Ok(Vec::new())).unwrap();

        // For a field on a line with other fields, only the field and its comma are taken out.
        let mut description = self::description();
        assert_eq!(description.remove(&of(ROOM, &[Field("output")])), Ok(true));
        assert_eq!(
            description.text(),
            with(
                "Bus(name: \"room\", output: \"world\", voice",
                "Bus(name: \"room\", voice"
            )
        );
        assert_eq!(
            description.remove(&of(ROOM, &[Field("voice_limit")])),
            Ok(true)
        );
        assert!(
            description
                .text()
                .contains("        Bus(name: \"room\"),\n")
        );
        assert_eq!(description.remove(&of(ROOM, &[Field("name")])), Ok(true));
        assert!(description.text().contains("        Bus(),\n"));

        // When the field is not there, there is nothing to take out.
        // A path that leads nowhere before its end is an error.
        let mut description = self::description();
        assert_eq!(description.remove(&of(ROOM, &[Field("gain")])), Ok(false));
        assert_eq!(
            description.remove(&[Field("buses"), Named("moon")]),
            Ok(false)
        );
        assert_eq!(description.remove(&[Field("buses"), Index(9)]), Ok(false));
        description
            .remove(&[Field("buses"), Named("moon"), Field("gain")])
            .unwrap_err();
        description.remove(&[]).unwrap_err();
        // A tuple is defined by the number of things that it holds.
        let point = [
            Field("bindings"),
            Index(0),
            Field("curve"),
            Index(0),
            Index(1),
        ];
        let error = description.remove(&point).unwrap_err();
        assert_eq!(error.message, "an item of a tuple cannot be taken out");
        assert_eq!(description.text(), TEXT);

        for (written, left) in [
            ("Bus(gain: 1.0, name: \"x\")", "Bus(name: \"x\")"),
            ("Bus(name: \"x\", gain: 1.0)", "Bus(name: \"x\")"),
            ("Bus(name: \"x\", gain: 1.0,)", "Bus(name: \"x\",)"),
            ("Bus(name: \"x\" , gain: 1.0 )", "Bus(name: \"x\"  )"),
            (
                "Bus(name: \"x\",gain:1.0,more:2)",
                "Bus(name: \"x\",more:2)",
            ),
            ("Bus(gain: 1.0)", "Bus()"),
            (
                "Bus(\n    gain: 1.0,\n    name: \"x\",\n)",
                "Bus(\n    name: \"x\",\n)",
            ),
            (
                "Bus(\n    name: \"x\",\n    gain: 1.0\n)",
                "Bus(\n    name: \"x\",\n)",
            ),
            (
                "Bus(\r\n    name: \"x\",\r\n    gain: 1.0,\r\n)",
                "Bus(\r\n    name: \"x\",\r\n)",
            ),
            // The comments just above the field are taken out, but not the comments further up.
            (
                "Bus(\n    // The bus.\n\n    // How loud,\n    // really.\n    gain: 1.0,\n    name: \"x\",\n)",
                "Bus(\n    // The bus.\n\n    name: \"x\",\n)",
            ),
            // The comment on the line above, which comes after another field, is not taken out.
            (
                "Bus(\n    name: \"x\", // its name\n    gain: 1.0,\n)",
                "Bus(\n    name: \"x\", // its name\n)",
            ),
            // A field that takes several lines is taken out whole.
            (
                "Bus(\n    name: \"x\",\n    gain: /* how\n    loud */ 1.0, // that\n    more: 2,\n)",
                "Bus(\n    name: \"x\",\n    more: 2,\n)",
            ),
            // A field that shares its line is taken out of the line, and the line stays.
            (
                "Bus(\n    gain: 1.0, name: \"x\",\n)",
                "Bus(\n    name: \"x\",\n)",
            ),
            (
                "Bus(\n    name: \"x\", gain: 1.0,\n)",
                "Bus(\n    name: \"x\",\n)",
            ),
            (
                "Bus(\n    name: \"x\", gain: 1.0\n)",
                "Bus(\n    name: \"x\"\n)",
            ),
            ("Bus(name: \"x\",\n    gain: 1.0)", "Bus(name: \"x\")"),
            (
                "Bus(\n    gain: 1.0\n    ,\n    name: \"x\"\n)",
                "Bus(\n\n    name: \"x\"\n)",
            ),
        ] {
            let mut description = Description::new(written).unwrap();
            assert_eq!(
                description.remove(&[Field("gain")]),
                Ok(true),
                "{written:?}"
            );
            assert_eq!(description.text(), left, "{written:?}");
            assert_eq!(description.get(&[Field("gain")]), None);
        }
    }

    #[test]
    fn an_item_of_a_list_is_taken_out_like_a_field() {
        let mut description = description();
        assert_eq!(description.remove(&ROOM), Ok(true));
        assert_eq!(
            description.text(),
            with(
                "        Bus(name: \"room\", output: \"world\", voice_limit: Some(2)),\n",
                ""
            )
        );
        // An item that takes several lines is taken out with the comment above it.
        assert_eq!(description.remove(&WORLD), Ok(true));
        assert!(
            description
                .text()
                .contains("    buses: [\n    ],\n    events: [")
        );
        assert_eq!(description.count(&[Field("buses")]), Some(0));

        let mut description = self::description();
        let sounds = of(CALL, &[Field("sounds")]);
        assert_eq!(
            description.remove(&of(CALL, &[Field("sounds"), Index(0)])),
            Ok(true)
        );
        assert_eq!(description.get(&sounds), Some("[\"b\"]"));
        assert_eq!(
            description.remove(&of(CALL, &[Field("sounds"), Index(0)])),
            Ok(true)
        );
        assert_eq!(description.get(&sounds), Some("[]"));
        assert_eq!(
            description.remove(&of(CALL, &[Field("sounds"), Index(0)])),
            Ok(false)
        );
        let effects = of(WORLD, &[Field("effects")]);
        assert_eq!(
            description.remove(&of(WORLD, &[Field("effects"), Index(1)])),
            Ok(true)
        );
        assert_eq!(
            description.get(&effects),
            Some("[Filter(kind: LowPass, frequency: 20000.0)]")
        );
        let curve = [Field("bindings"), Index(0), Field("curve")];
        assert_eq!(
            description.remove(&[curve[0], curve[1], curve[2], Index(0)]),
            Ok(true)
        );
        assert_eq!(description.get(&curve), Some("[(1.0, 0.6)]"));
        assert_eq!(description.remove(&[Field("sounds"), Named("a")]), Ok(true));
        assert_eq!(
            description.get(&[Field("sounds")]),
            Some("[Sound(name: \"b\", file: \"b.ogg\", streamed: true)]")
        );
    }

    #[test]
    fn an_item_is_added_after_the_others_of_its_list() {
        // The new item goes next to the last item, when the last item has no line of its own.
        let mut description = description();
        description
            .add(&[Field("sounds")], "Sound(name: \"c\", file: \"c.wav\")")
            .unwrap();
        assert_eq!(
            description.text(),
            with(
                "streamed: true)],",
                "streamed: true), Sound(name: \"c\", file: \"c.wav\")],"
            )
        );
        assert_eq!(
            description.get(&[Field("sounds"), Index(2), Field("file")]),
            Some("\"c.wav\"")
        );
        let mut description = self::description();
        description
            .add(&of(CALL, &[Field("sounds")]), " \"c\"\n")
            .unwrap();
        description
            .add(&[Field("bindings"), Index(0), Field("curve")], "(2.0, 0.1)")
            .unwrap();
        assert_eq!(
            description.text(),
            TEXT.replace("[\"a\", \"b\"]", "[\"a\", \"b\", \"c\"]")
                .replace("(1.0, 0.6)]", "(1.0, 0.6), (2.0, 0.1)]")
        );

        // The new item goes on a line of its own, when the last item has a line of its own or has several lines.
        let mut description = self::description();
        description
            .add(&[Field("buses")], "Bus(name: \"hall\")")
            .unwrap();
        description
            .add(&[Field("events")], "Event(name: \"cry\", sounds: [])")
            .unwrap();
        description.add(&[Field("bindings")], "Binding()").unwrap();
        assert_eq!(
            description.text(),
            TEXT.replace(
                "voice_limit: Some(2)),\n",
                "voice_limit: Some(2)),\n        Bus(name: \"hall\"),\n"
            )
            .replace(
                "            limit: 3\n        ),\n",
                "            limit: 3\n        ),\n        Event(name: \"cry\", sounds: []),\n"
            )
            .replace("(1.0, 0.6)]),\n", "(1.0, 0.6)]),\n        Binding(),\n")
        );
        assert_eq!(description.count(&[Field("buses")]), Some(3));
        assert_eq!(
            description.get(&[Field("buses"), Index(2)]),
            Some("Bus(name: \"hall\")")
        );

        // The new item goes after the other text on the line of the last item, and the last item gets the comma that it did not have.
        // The new lines end in the same way as the line of the last item.
        for (written, added) in [
            ("[\n  1\n]", "[\n  1,\n  2,\n]"),
            ("[\n  1 // one\n]", "[\n  1, // one\n  2,\n]"),
            ("[\n  1, // one\n]", "[\n  1, // one\n  2,\n]"),
            ("[\n\t1,\n]", "[\n\t1,\n\t2,\n]"),
            ("[\r\n  1,\r\n]", "[\r\n  1,\r\n  2,\r\n]"),
            ("[\n  0, 1,\n]", "[\n  0, 1, 2,\n]"),
            ("[\n  0, 1\n]", "[\n  0, 1, 2\n]"),
            ("[\n  1\n  ,\n]", "[\n  1, 2\n  ,\n]"),
            ("[1,]", "[1, 2,]"),
            ("[ 1 ]", "[ 1, 2 ]"),
            ("[1 /* one */]", "[1, 2 /* one */]"),
            // Add into a list with nothing in it.
            // The item goes between the brackets of the list, or on a line above the line that closes the list, with one more step of indentation.
            ("[]", "[2]"),
            ("[  ]", "[2]"),
            ("[/* none */]", "[/* none */ 2]"),
            ("[\n]", "[\n    2,\n]"),
            ("[\n  // None yet.\n  ]", "[\n  // None yet.\n      2,\n  ]"),
            ("[\r\n\t]", "[\r\n\t\t2,\r\n\t]"),
            ("[\n  /* none */ ]", "[/* none */ 2]"),
        ] {
            let mut description = Description::new(format!("(list: {written})")).unwrap();
            description.add(&[Field("list")], "2").unwrap();
            assert_eq!(
                description.text(),
                format!("(list: {added})"),
                "{written:?}"
            );
            let last = description.count(&[Field("list")]).unwrap() - 1;
            assert_eq!(description.get(&[Field("list"), Index(last)]), Some("2"));
        }

        // When the list is not written, the function writes the list for the new item.
        let mut description = self::description();
        description
            .add(&of(ROOM, &[Field("effects")]), "Reverb()")
            .unwrap();
        assert_eq!(
            description.text(),
            with("Some(2)),", "Some(2), effects: [Reverb()]),")
        );
        let mut description = self::description();
        description.add(&of(CALL, &[Field("more")]), "1").unwrap();
        assert_eq!(
            description.text(),
            with("limit: 3\n", "limit: 3,\n            more: [1],\n")
        );
        let mut description = Description::new("Bank()").unwrap();
        description
            .add(&[Field("buses")], "Bus(name: \"a\")")
            .unwrap();
        description
            .add(&[Field("buses")], "Bus(name: \"b\")")
            .unwrap();
        assert_eq!(
            description.text(),
            "Bank(buses: [Bus(name: \"a\"), Bus(name: \"b\")])"
        );

        // Nothing is added to a thing that is not a list.
        // Nothing is added when the path leads nowhere, or when the text is not one value.
        // In all these cases, nothing changes.
        let mut description = self::description();
        for (way, value, line, message) in [
            (
                &of(WORLD, &[Field("gain")])[..],
                "1",
                4,
                "the number 0.8 is not a list to add to",
            ),
            (&WORLD, "1", 2, "`Bus(...)` is not a list to add to"),
            (
                &[Field("bindings"), Index(0), Field("curve"), Index(0)],
                "1",
                24,
                "a tuple is not a list to add to",
            ),
            (
                &[Field("buses"), Named("moon"), Field("effects")],
                "Reverb()",
                4,
                "there is no item named \"moon\" in a list",
            ),
            (&[Field("buses")], "Bus(", 0, "not a value: "),
            (&[Field("buses")], "1, 2", 0, "not a value: "),
            (&[Field("buses")], "", 0, "not a value: "),
            (&[Field("buses")], "1 // one", 0, "not one value"),
            (&of(CALL, &[Field("sounds")]), "1] //", 0, "not a value: "),
            (
                &of(ROOM, &[Field("effects")]),
                "1], more: [2",
                0,
                "not a value: ",
            ),
        ] {
            let error = description.add(way, value).unwrap_err();
            assert!(
                error.message.starts_with(message),
                "{way:?} {value:?}: {}",
                error.message
            );
            if line > 0 {
                assert!(error.line > 0, "{way:?}: {error}");
            } else {
                assert_eq!(error.line, 0, "{way:?}: {error}");
            }
            assert_eq!(description.text(), TEXT, "{way:?} {value:?}");
        }
    }

    #[test]
    fn the_items_of_a_list_are_put_in_another_order() {
        // Each item moves with its lines, and with the comment above it.
        let mut description = description();
        description.reorder(&[Field("buses")], &[1, 0]).unwrap();
        let room = "        Bus(name: \"room\", output: \"world\", voice_limit: Some(2)),\n";
        let world = TEXT
            .split_once("    buses: [\n")
            .and_then(|(_, rest)| rest.split_once(room))
            .unwrap()
            .0;
        assert!(world.starts_with("        // Everything out of doors.\n"));
        assert!(world.ends_with("        ),\n"));
        assert_eq!(
            description.text(),
            TEXT.replace(&format!("{world}{room}"), &format!("{room}{world}"))
        );
        // Then put the items back in the first order.
        description.reorder(&[Field("buses")], &[1, 0]).unwrap();
        assert_eq!(description.text(), TEXT);

        // When two items are side by side, each item is written where the other item was.
        let effects = of(WORLD, &[Field("effects")]);
        description.reorder(&effects, &[1, 0]).unwrap();
        assert_eq!(
            description.text(),
            with(
                "[Filter(kind: LowPass, frequency: 20000.0), Limiter()]",
                "[Limiter(), Filter(kind: LowPass, frequency: 20000.0)]"
            )
        );
        let mut description = self::description();
        let curve = [Field("bindings"), Index(0), Field("curve")];
        description.reorder(&curve, &[1, 0]).unwrap();
        assert_eq!(
            description.text(),
            with("[(0.0, 1.0), (1.0, 0.6)]", "[(1.0, 0.6), (0.0, 1.0)]")
        );
        // The order that the list already has is also an order, and it changes nothing.
        // There is also nothing to change in a list of one item, or in a list of no items.
        description.reorder(&curve, &[0, 1]).unwrap();
        description.reorder(&[Field("bindings")], &[0]).unwrap();
        description.reorder(&of(ROOM, &[]), &[]).unwrap_err();
        let unchanged = description.text().to_owned();
        let mut empty = Description::new("Bank(buses: [])").unwrap();
        empty.reorder(&[Field("buses")], &[]).unwrap();
        assert_eq!(empty.text(), "Bank(buses: [])");
        assert_eq!(description.text(), unchanged);

        // For any layout, the order is the order that was asked for, and each item is written as it was before.
        let cases = [
            // The commas stay where they were, so the last item has no comma.
            (
                "[\n    A(),  // first\n    // About b.\n    B()\n]",
                &[1, 0][..],
                "[\n    // About b.\n    B(),\n    A()  // first\n]",
            ),
            (
                "[\n    A(),\n    B() // last\n]",
                &[1, 0],
                "[\n    B(), // last\n    A()\n]",
            ),
            // The things between the items that move stay in their place: an empty line, a comment that stands apart, an item that does not move.
            (
                "[\n    A(),\n\n    // Then the others.\n\n    B(\n        b: 1,\n    ),\n    C(),\n]",
                &[2, 1, 0],
                "[\n    C(),\n\n    // Then the others.\n\n    B(\n        b: 1,\n    ),\n    A(),\n]",
            ),
            (
                "[\n    A(),\n    // b\n    B(),\n    // c\n    C(),\n    D(),\n]",
                &[1, 2, 3, 0],
                "[\n    // b\n    B(),\n    // c\n    C(),\n    D(),\n    A(),\n]",
            ),
            (
                "[\n    A(),\n    // b\n    B(),\n    // c\n    C(),\n    D(),\n]",
                &[3, 0, 1, 2],
                "[\n    D(),\n    A(),\n    // b\n    B(),\n    // c\n    C(),\n]",
            ),
            (
                "[\r\n\tA(),\r\n\t// b\r\n\tB()\r\n]",
                &[1, 0],
                "[\r\n\t// b\r\n\tB(),\r\n\tA()\r\n]",
            ),
            // When an item shares a line, each item is written where another item was, and the comments stay where they were.
            (
                "[\n    A(), B(),\n    // c\n    C(),\n]",
                &[2, 1, 0],
                "[\n    C(), B(),\n    // c\n    A(),\n]",
            ),
            // (The items that have lines of their own still move with their lines, when these items are the items that move.)
            (
                "[\n    A(), B(),\n    // c\n    C(),\n    D(),\n]",
                &[0, 1, 3, 2],
                "[\n    A(), B(),\n    D(),\n    // c\n    C(),\n]",
            ),
            (
                "[A(), /* b */ B(), C()]",
                &[2, 0, 1],
                "[C(), /* b */ A(), B()]",
            ),
            ("[A(),B()  ,\n C()]", &[1, 2, 0], "[B(),C()  ,\n A()]"),
            (
                "[\n    A() /* a */,\n    B(),\n]",
                &[1, 0],
                "[\n    B() /* a */,\n    A(),\n]",
            ),
            (
                "[\n    A(), B(),\n    // c\n    C(),\n]",
                &[0, 2, 1],
                "[\n    A(), C(),\n    // c\n    B(),\n]",
            ),
            (
                "[A(),\n    // b\n    B(),\n]",
                &[1, 0],
                "[B(),\n    // b\n    A(),\n]",
            ),
            (
                "[\n    // a\n    A()\n    ,\n    B()\n]",
                &[1, 0],
                "[\n    B()\n    ,\n    // a\n    A()\n]",
            ),
            (
                "[\n    A()\n    ,\n    B()\n]",
                &[1, 0],
                "[\n    B()\n    ,\n    A()\n]",
            ),
            (
                "[\n    A(), // a\n    B()]",
                &[1, 0],
                "[\n    B(), // a\n    A()]",
            ),
            (
                "[ // The two.\n    A(),\n    B(),\n]",
                &[1, 0],
                "[ // The two.\n    B(),\n    A(),\n]",
            ),
            (
                "[1, -2.5, \"three\", Four]",
                &[3, 2, 1, 0],
                "[Four, \"three\", -2.5, 1]",
            ),
        ];
        for (text, order, ordered) in cases {
            let mut description = Description::new(text).unwrap();
            description
                .reorder(&[], order)
                .unwrap_or_else(|error| panic!("{error} in {text:?}"));
            assert_eq!(description.text(), ordered, "{text:?}");
            // When the order is put back as it was, the text is as it was.
            let mut back = vec![0; order.len()];
            for (place, &was) in order.iter().enumerate() {
                back[was] = place;
            }
            description.reorder(&[], &back).unwrap();
            assert_eq!(description.text(), text);
        }

        // An order that is not an order of the list changes nothing.
        // A path that does not lead to a list changes nothing.
        let mut description = self::description();
        let not_an_order = |of: usize| {
            nowhere(format!(
                "not an order for a list of {of}: each of its places, once"
            ))
        };
        for order in [&[][..], &[0], &[0, 0], &[0, 2], &[1, 0, 2], &[2, 1]] {
            assert_eq!(
                description.reorder(&effects, order),
                Err(not_an_order(2)),
                "{order:?}"
            );
        }
        for (way, why) in [
            (of(WORLD, &[]), "`Bus(...)` is not a list to put in order"),
            (
                of(WORLD, &[Field("gain")]),
                "the number 0.8 is not a list to put in order",
            ),
            (
                vec![curve[0], curve[1], curve[2], Index(0)],
                "a tuple is not a list to put in order",
            ),
            (
                of(ROOM, &[Field("effects")]),
                "there is no list there to put in order",
            ),
            (
                of(ROOM, &[Field("sends"), Index(0)]),
                "there is no field `sends` in `Bus(...)`",
            ),
        ] {
            let error = description.reorder(&way, &[0]).unwrap_err();
            assert_eq!(error.message, why, "{way:?}");
        }
        assert_eq!(description.text(), TEXT);
    }

    #[test]
    fn numbers_and_strings_are_written_as_they_are_read() {
        for (number, written) in [
            (0.8, "0.8"),
            (20000.0, "20000.0"),
            (-1.0, "-1.0"),
            (0.0, "0.0"),
            (1.0e-7, "1e-7"),
            (3.0e20, "3e20"),
            (f32::INFINITY, "inf"),
            (f32::NEG_INFINITY, "-inf"),
            (f32::MAX, "3.4028235e38"),
        ] {
            assert_eq!(Description::number(number), written);
            // The written text is read back as the same number.
            let mut description = Description::new("(value: 0)").unwrap();
            description.set(&[Field("value")], written).unwrap();
            let read = ron::read(description.text()).unwrap();
            let Kind::Fields { fields, .. } = read.kind else {
                panic!("not fields");
            };
            let Kind::Number(read) = fields[0].2.kind else {
                panic!("not a number");
            };
            assert_eq!(read as f32, number, "{written}");
        }
        assert_eq!(Description::number(f32::NAN), "NaN");

        for (string, written) in [
            ("room", "\"room\""),
            ("", "\"\""),
            ("a \"b\" c", "\"a \\\"b\\\" c\""),
            ("back\\slash", "\"back\\\\slash\""),
            ("two\nlines\tand\ra tab", "\"two\\nlines\\tand\\ra tab\""),
            ("\u{e9}t\u{e9} \u{1f3b5}", "\"\u{e9}t\u{e9} \u{1f3b5}\""),
            ("bell\u{7}", "\"bell\\u{7}\""),
            ("), more: (", "\"), more: (\""),
        ] {
            assert_eq!(Description::string(string), written);
            let mut description = Description::new("(value: 0)").unwrap();
            description.set(&[Field("value")], written).unwrap();
            let read = ron::read(description.text()).unwrap();
            let Kind::Fields { fields, .. } = read.kind else {
                panic!("not fields");
            };
            assert_eq!(fields[0].2.kind, Kind::Text(string.to_owned()), "{written}");
        }
    }

    #[test]
    fn whatever_is_set_or_taken_out_what_is_left_reads() {
        // Every value of the description is replaced, then added to, then taken out, one after the other.
        // After each change, the text can be read, and nothing else in the text has changed.
        fn ways<'a>(value: &'a Value, to: &mut Vec<Step<'a>>, all: &mut Vec<Vec<Step<'a>>>) {
            all.push(to.clone());
            match &value.kind {
                Kind::Fields { fields, .. } => {
                    for (name, _, value) in fields {
                        to.push(Field(name));
                        ways(value, to, all);
                        to.pop();
                    }
                }
                Kind::List(items) | Kind::Tuple { items, .. } => {
                    for (index, value) in items.iter().enumerate() {
                        to.push(Index(index));
                        ways(value, to, all);
                        to.pop();
                    }
                }
                _ => {}
            }
        }
        let root = ron::read(TEXT).unwrap();
        let mut all = Vec::new();
        ways(&root, &mut Vec::new(), &mut all);
        assert!(all.len() > 40, "{}", all.len());
        let (mut set, mut added, mut removed, mut listed) = (0, 0, 0, 0);
        for way in &all {
            let mut description = description();
            let was = description.get(way).unwrap().to_owned();
            description.set(way, "Marker(7)").unwrap();
            assert_eq!(description.get(way), Some("Marker(7)"));
            // When the value is put back, the text is the same text as before.
            description.set(way, &was).unwrap();
            assert_eq!(description.text(), TEXT, "{way:?}");
            set += 1;

            let mut longer = way.clone();
            longer.push(Field("added_here"));
            let mut description = self::description();
            if description.set(&longer, "7").is_ok() {
                assert_eq!(description.get(&longer), Some("7"));
                assert_eq!(description.remove(&longer), Ok(true));
                ron::read(description.text()).unwrap();
                assert_eq!(description.get(&longer), None);
                added += 1;
            }

            let mut description = self::description();
            if let Ok(true) = description.remove(way) {
                ron::read(description.text()).unwrap();
                assert!(description.text().len() < TEXT.len());
                removed += 1;
            }

            // One more item is added to each list, and this item is then the last item of the list.
            // When this item is taken out, the list has the items that it had before.
            let mut description = self::description();
            let items = description.count(way);
            if description.add(way, "Marker(7)").is_ok() {
                let items = items.expect("a list, to be added to");
                assert_eq!(description.count(way), Some(items + 1), "{way:?}");
                let mut last = way.clone();
                last.push(Index(items));
                assert_eq!(description.get(&last), Some("Marker(7)"), "{way:?}");
                assert_eq!(description.remove(&last), Ok(true));
                assert_eq!(description.count(way), Some(items), "{way:?}");
                // (When the item had a line of its own, with its comma, the text is the same as before, except for a comma that the last item did not have.)
                assert_eq!(
                    description.text().replace(',', ""),
                    TEXT.replace(',', ""),
                    "{way:?}"
                );
                listed += 1;

                // Each list in the reverse order holds the same things, in the reverse order.
                // When the list is reversed again, the text is the same text as before.
                let mut description = self::description();
                let item = |place: usize| {
                    let mut item = way.clone();
                    item.push(Index(place));
                    item
                };
                let were: Vec<String> = (0..items)
                    .map(|place| description.get(&item(place)).unwrap().to_owned())
                    .collect();
                let round: Vec<usize> = (0..items).rev().collect();
                description.reorder(way, &round).unwrap();
                for (place, was) in were.iter().rev().enumerate() {
                    assert_eq!(description.get(&item(place)), Some(was.as_str()), "{way:?}");
                }
                assert_eq!(description.text().len(), TEXT.len(), "{way:?}");
                description.reorder(way, &round).unwrap();
                assert_eq!(description.text(), TEXT, "{way:?}");
            } else {
                let mut description = self::description();
                description.reorder(way, &[]).unwrap_err();
                assert_eq!(description.text(), TEXT, "{way:?}");
            }
        }
        assert!(
            set > 40 && added > 8 && removed > 30 && listed == 8,
            "{set} {added} {removed} {listed}"
        );
    }
}
