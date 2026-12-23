// This Source Code Form is subject to the terms of the Mozilla Public License, v. 2.0.
// If a copy of the MPL was not distributed with this file, You can obtain one at https://mozilla.org/MPL/2.0/.

//! A reader of RON (Rusty Object Notation).
//! RON is the text format that a sound bank is described in (see `crate::description`).
//!
//! This reader is written here and not taken from another crate.
//! A description needs only the syntax of RON: structs with named fields, tuples, lists, maps, strings, numbers, and comments.
//! The reader reads this syntax into a tree of [`Value`]s.
//! Each value remembers its place in the text.
//! The code that asked for the values decides what the values *mean*.
//! Because the reader knows the place of each value, a mistake can be reported as "line 12, column 5".
//! For a file written by hand, this is a large part of the purpose.
//!
//! As with every file that this crate reads, text that makes no sense is an error, never a panic, however deep the text nests.

use std::fmt;

/// The place of something in a text.
/// The line and the column are both counted from 1.
/// The column is counted in characters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Position {
    pub line: u32,
    pub column: u32,
}

/// The mistake in a text, and the place of the mistake.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Mistake {
    pub at: Position,
    pub message: String,
}

impl Mistake {
    pub fn new(at: Position, message: impl Into<String>) -> Self {
        Self {
            at,
            message: message.into(),
        }
    }
}

/// A value written in RON, and the place of the value.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Value {
    pub at: Position,
    /// The bytes of the text in which the value is written: from the first byte of the value to the byte after the last byte of the value.
    /// The span holds nothing of what is around the value.
    /// With the span, a program can replace a value in a text and leave the rest of the text as it was written (see `crate::edit`).
    pub span: (usize, usize),
    pub kind: Kind,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Kind {
    Bool(bool),
    Number(f64),
    /// A string, or a character.
    Text(String),
    /// `[a, b]`
    List(Vec<Value>),
    /// `{key: value}`, in the order in which the entries are written.
    Map(Vec<(Value, Value)>),
    /// `Name(field: value)` or `(field: value)`.
    /// Each field is kept with the place of its name.
    Fields {
        name: Option<String>,
        fields: Vec<(String, Position, Value)>,
    },
    /// `Name(a, b)`, `(a, b)`, `()`, or a `Name` that stands alone.
    Tuple {
        name: Option<String>,
        items: Vec<Value>,
    },
}

impl fmt::Display for Value {
    /// Says what kind of thing the value is.
    /// An error message uses this text to say what the reader found where the reader expected something else.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.kind {
            Kind::Bool(value) => write!(f, "`{value}`"),
            Kind::Number(value) => write!(f, "the number {value}"),
            Kind::Text(_) => write!(f, "a string"),
            Kind::List(_) => write!(f, "a list"),
            Kind::Map(_) => write!(f, "a map"),
            Kind::Fields {
                name: Some(name), ..
            } => write!(f, "`{name}(...)`"),
            Kind::Fields { name: None, .. } => write!(f, "a struct"),
            Kind::Tuple {
                name: Some(name),
                items,
            } if items.is_empty() => write!(f, "`{name}`"),
            Kind::Tuple {
                name: Some(name), ..
            } => write!(f, "`{name}(...)`"),
            Kind::Tuple { name: None, .. } => write!(f, "a tuple"),
        }
    }
}

/// The largest depth at which values can be inside other values.
/// This limit is much deeper than any text that a person writes by hand.
/// This limit is small enough that the reader cannot use all of the stack when it reads such a text.
const MAX_DEPTH: usize = 64;

/// Reads `text`.
/// `text` must hold one value and nothing else.
pub(crate) fn read(text: &str) -> Result<Value, Mistake> {
    let mut reader = Reader {
        rest: text,
        whole: text.len(),
        at: Position { line: 1, column: 1 },
    };
    reader.skip_blanks()?;
    // RON files use `#![enable(...)]` to turn on extensions.
    // The reader moves past these lines, because this reader already allows what the extensions allow.
    while reader.rest.starts_with('#') {
        let at = reader.at;
        while reader.peek().is_some_and(|c| c != ']') {
            reader.bump();
        }
        if reader.bump().is_none() {
            return Err(Mistake::new(at, "an attribute that is never closed"));
        }
        reader.skip_blanks()?;
    }
    let value = reader.value(0)?;
    reader.skip_blanks()?;
    match reader.peek() {
        None => Ok(value),
        Some(c) => Err(reader.mistake(format!("`{c}` after the end of the description"))),
    }
}

struct Reader<'a> {
    rest: &'a str,
    /// The length of the whole text, in bytes.
    /// `rest` is the end of this whole text.
    whole: usize,
    at: Position,
}

/// Returns the place in `text`, at the byte `from` or after it, of the next thing that is not a space, a line end or a comment.
/// If a comment there is never closed, the function returns the end of the text.
pub(crate) fn past_blanks(text: &str, from: usize) -> usize {
    let mut reader = Reader {
        rest: &text[from..],
        whole: text.len(),
        at: Position { line: 1, column: 1 },
    };
    match reader.skip_blanks() {
        Ok(()) => reader.offset(),
        Err(_) => text.len(),
    }
}

/// Returns the byte of `text` that is at the place `at`.
pub(crate) fn offset_of(text: &str, at: Position) -> usize {
    let mut line_start = 0;
    for _ in 1..at.line {
        match text[line_start..].find('\n') {
            Some(end) => line_start += end + 1,
            None => return text.len(),
        }
    }
    text[line_start..]
        .char_indices()
        .nth(at.column.saturating_sub(1) as usize)
        .map_or(text.len(), |(offset, _)| line_start + offset)
}

fn starts_a_name(c: char) -> bool {
    c.is_alphabetic() || c == '_'
}

impl<'a> Reader<'a> {
    /// The number of bytes of the text that the reader has read.
    fn offset(&self) -> usize {
        self.whole - self.rest.len()
    }

    fn peek(&self) -> Option<char> {
        self.rest.chars().next()
    }

    fn bump(&mut self) -> Option<char> {
        let c = self.peek()?;
        self.rest = &self.rest[c.len_utf8()..];
        if c == '\n' {
            self.at.line += 1;
            self.at.column = 1;
        } else {
            self.at.column += 1;
        }
        Some(c)
    }

    /// Moves past `expected` if `expected` is the next character.
    fn eat(&mut self, expected: char) -> bool {
        let found = self.peek() == Some(expected);
        if found {
            self.bump();
        }
        found
    }

    fn mistake(&self, message: impl Into<String>) -> Mistake {
        Mistake::new(self.at, message)
    }

    /// Returns a text that names what comes next.
    /// An error message uses this text to say that the reader did not expect it.
    fn found(&self) -> String {
        match self.peek() {
            Some(c) => format!("`{c}`"),
            None => "the end of the text".to_owned(),
        }
    }

    /// Moves past spaces, line ends and comments.
    fn skip_blanks(&mut self) -> Result<(), Mistake> {
        loop {
            if self.peek().is_some_and(char::is_whitespace) {
                self.bump();
            } else if self.rest.starts_with("//") {
                while self.peek().is_some_and(|c| c != '\n') {
                    self.bump();
                }
            } else if self.rest.starts_with("/*") {
                // A block comment can be inside another block comment.
                let at = self.at;
                let mut open = 0usize;
                loop {
                    if self.rest.starts_with("/*") {
                        open += 1;
                        self.bump();
                        self.bump();
                    } else if self.rest.starts_with("*/") {
                        open -= 1;
                        self.bump();
                        self.bump();
                        if open == 0 {
                            break;
                        }
                    } else if self.bump().is_none() {
                        return Err(Mistake::new(at, "a comment that is never closed"));
                    }
                }
            } else {
                return Ok(());
            }
        }
    }

    fn name(&mut self) -> String {
        let mut name = String::new();
        while let Some(c) = self.peek().filter(|&c| c.is_alphanumeric() || c == '_') {
            name.push(c);
            self.bump();
        }
        name
    }

    fn value(&mut self, depth: usize) -> Result<Value, Mistake> {
        self.skip_blanks()?;
        let at = self.at;
        let start = self.offset();
        // The place where the value ends, when this place is not the place where the reader stops reading the value.
        let mut end = None;
        if depth > MAX_DEPTH {
            return Err(Mistake::new(at, "values nested too deep"));
        }
        let kind = match self.peek() {
            Some('[') => {
                self.bump();
                Kind::List(self.sequence(']', depth)?)
            }
            Some('{') => {
                self.bump();
                self.map(depth)?
            }
            Some('(') => self.parenthesized(None, depth)?,
            Some('"') => Kind::Text(self.string()?),
            Some('\'') => Kind::Text(self.character()?),
            Some('r') if self.rest.starts_with("r\"") || self.rest.starts_with("r#") => {
                Kind::Text(self.raw_string()?)
            }
            Some(c) if c.is_ascii_digit() || matches!(c, '+' | '-' | '.') => {
                Kind::Number(self.number()?)
            }
            Some(c) if starts_a_name(c) => {
                let name = self.name();
                match name.as_str() {
                    "true" => Kind::Bool(true),
                    "false" => Kind::Bool(false),
                    "inf" => Kind::Number(f64::INFINITY),
                    "NaN" => Kind::Number(f64::NAN),
                    _ => {
                        // A name that stands alone ends where the name ends, whatever the reader looks at after the name.
                        let named = self.offset();
                        self.skip_blanks()?;
                        if self.peek() == Some('(') {
                            self.parenthesized(Some(name), depth)?
                        } else {
                            end = Some(named);
                            let items = Vec::new();
                            Kind::Tuple {
                                name: Some(name),
                                items,
                            }
                        }
                    }
                }
            }
            _ => return Err(self.mistake(format!("expected a value, found {}", self.found()))),
        };
        let span = (start, end.unwrap_or(self.offset()));
        Ok(Value { at, span, kind })
    }

    /// Reads values separated by commas, up to `close`.
    /// A comma can follow the last value.
    /// The reader has already read the opening bracket.
    fn sequence(&mut self, close: char, depth: usize) -> Result<Vec<Value>, Mistake> {
        let mut items = Vec::new();
        loop {
            self.skip_blanks()?;
            if self.eat(close) {
                return Ok(items);
            }
            items.push(self.value(depth + 1)?);
            self.separator(close)?;
        }
    }

    /// After an item, the reader expects a comma, or `close` as the next character.
    fn separator(&mut self, close: char) -> Result<(), Mistake> {
        self.skip_blanks()?;
        if self.eat(',') || self.peek() == Some(close) {
            Ok(())
        } else {
            let found = self.found();
            Err(self.mistake(format!("expected `,` or `{close}`, found {found}")))
        }
    }

    fn map(&mut self, depth: usize) -> Result<Kind, Mistake> {
        let mut entries = Vec::new();
        loop {
            self.skip_blanks()?;
            if self.eat('}') {
                return Ok(Kind::Map(entries));
            }
            let key = self.value(depth + 1)?;
            self.skip_blanks()?;
            if !self.eat(':') {
                let found = self.found();
                return Err(self.mistake(format!("expected `:` after a key, found {found}")));
            }
            entries.push((key, self.value(depth + 1)?));
            self.separator('}')?;
        }
    }

    /// Reads `(...)`.
    /// The brackets hold fields if the content starts with a name and a colon.
    /// Otherwise the brackets hold values.
    fn parenthesized(&mut self, name: Option<String>, depth: usize) -> Result<Kind, Mistake> {
        self.bump();
        self.skip_blanks()?;
        // The reader looks ahead without reading: is there a name, then a colon?
        let mut ahead = Reader {
            rest: self.rest,
            whole: self.whole,
            at: self.at,
        };
        let named = ahead.peek().is_some_and(starts_a_name) && {
            ahead.name();
            ahead.skip_blanks().is_ok() && ahead.peek() == Some(':')
        };
        if !named {
            let items = self.sequence(')', depth)?;
            return Ok(Kind::Tuple { name, items });
        }

        let mut fields: Vec<(String, Position, Value)> = Vec::new();
        loop {
            self.skip_blanks()?;
            if self.eat(')') {
                return Ok(Kind::Fields { name, fields });
            }
            let at = self.at;
            if !self.peek().is_some_and(starts_a_name) {
                let found = self.found();
                return Err(self.mistake(format!("expected the name of a field, found {found}")));
            }
            let field = self.name();
            if fields.iter().any(|(given, ..)| *given == field) {
                return Err(Mistake::new(at, format!("`{field}` is given twice")));
            }
            self.skip_blanks()?;
            if !self.eat(':') {
                let found = self.found();
                return Err(self.mistake(format!("expected `:` after `{field}`, found {found}")));
            }
            let value = self.value(depth + 1)?;
            fields.push((field, at, value));
            self.separator(')')?;
        }
    }

    fn number(&mut self) -> Result<f64, Mistake> {
        let at = self.at;
        let negative = match self.peek() {
            Some('-') => {
                self.bump();
                true
            }
            Some('+') => {
                self.bump();
                false
            }
            _ => false,
        };
        let sign = if negative { -1.0 } else { 1.0 };
        for (word, value) in [("inf", f64::INFINITY), ("NaN", f64::NAN)] {
            if self.rest.starts_with(word) {
                self.name();
                return Ok(sign * value);
            }
        }
        let radix = match self.rest.get(..2) {
            Some("0x") => Some(16),
            Some("0b") => Some(2),
            Some("0o") => Some(8),
            _ => None,
        };
        let mut digits = String::new();
        if let Some(radix) = radix {
            self.bump();
            self.bump();
            while let Some(c) = self.peek().filter(|&c| c.is_alphanumeric() || c == '_') {
                if c != '_' {
                    digits.push(c);
                }
                self.bump();
            }
            return match u64::from_str_radix(&digits, radix) {
                Ok(value) => Ok(sign * value as f64),
                Err(_) => Err(Mistake::new(at, "not a number")),
            };
        }
        // Digits, a point, and an exponent that has its own sign.
        while let Some(c) = self.peek() {
            let after_exponent = digits.ends_with(['e', 'E']);
            let part_of_it = c.is_ascii_digit()
                || matches!(c, '.' | 'e' | 'E' | '_')
                || (after_exponent && matches!(c, '+' | '-'));
            if !part_of_it {
                break;
            }
            if c != '_' {
                digits.push(c);
            }
            self.bump();
        }
        match digits.parse::<f64>() {
            // The character after a number must not be one more part of the number.
            Ok(value) if !self.peek().is_some_and(starts_a_name) => Ok(sign * value),
            _ => Err(Mistake::new(at, "not a number")),
        }
    }

    /// Returns the character that a backslash and the text after it stand for.
    /// The reader has already read the backslash.
    fn escape(&mut self) -> Result<char, Mistake> {
        let at = self.at;
        let unknown = |what: &str| Mistake::new(at, format!("{what} after a backslash"));
        Ok(match self.bump() {
            Some('n') => '\n',
            Some('r') => '\r',
            Some('t') => '\t',
            Some('0') => '\0',
            Some(c @ ('"' | '\'' | '\\')) => c,
            Some('x') => {
                let code = self
                    .rest
                    .get(..2)
                    .and_then(|hex| u8::from_str_radix(hex, 16).ok());
                let code = code
                    .filter(u8::is_ascii)
                    .ok_or_else(|| unknown("not two hex digits"))?;
                self.bump();
                self.bump();
                code as char
            }
            Some('u') => {
                let code = self.rest.strip_prefix('{').and_then(|rest| {
                    let hex = &rest[..rest.find('}')?];
                    char::from_u32(u32::from_str_radix(hex, 16).ok()?).map(|c| (c, hex.len()))
                });
                let (c, length) = code.ok_or_else(|| unknown("not a character's code"))?;
                // The two braces, and the characters between the braces.
                for _ in 0..length + 2 {
                    self.bump();
                }
                c
            }
            Some(c) => return Err(unknown(&format!("`{c}` means nothing"))),
            None => return Err(unknown("the end of the text")),
        })
    }

    fn string(&mut self) -> Result<String, Mistake> {
        let at = self.at;
        self.bump();
        let mut string = String::new();
        loop {
            match self.bump() {
                Some('"') => return Ok(string),
                Some('\\') => string.push(self.escape()?),
                Some(c) => string.push(c),
                None => return Err(Mistake::new(at, "a string that is never closed")),
            }
        }
    }

    fn character(&mut self) -> Result<String, Mistake> {
        let at = self.at;
        self.bump();
        let c = match self.bump() {
            Some('\\') => self.escape()?,
            Some(c) if c != '\'' => c,
            _ => return Err(Mistake::new(at, "not a character")),
        };
        if self.eat('\'') {
            Ok(c.to_string())
        } else {
            Err(Mistake::new(at, "a character that is never closed"))
        }
    }

    /// Reads `r"..."`, `r#"..."#` and the same forms with more `#`.
    /// The reader takes every character as it is written.
    /// The string ends at a quote followed by the same number of `#` as at the opening of the string.
    fn raw_string(&mut self) -> Result<String, Mistake> {
        let at = self.at;
        self.bump();
        let mut hashes = 0;
        while self.eat('#') {
            hashes += 1;
        }
        if !self.eat('"') {
            return Err(Mistake::new(at, "not a raw string"));
        }
        let close = format!("\"{}", "#".repeat(hashes));
        let Some(length) = self.rest.find(&close) else {
            return Err(Mistake::new(at, "a string that is never closed"));
        };
        let string = self.rest[..length].to_owned();
        for _ in 0..string.chars().count() + close.len() {
            self.bump();
        }
        Ok(string)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The value of `text`, without the positions.
    /// The value is written as RON again, in one single standard form.
    fn shape(value: &Value) -> String {
        let list = |items: &[Value]| items.iter().map(shape).collect::<Vec<_>>().join(", ");
        match &value.kind {
            Kind::Bool(b) => b.to_string(),
            Kind::Number(n) => format!("{n:?}"),
            Kind::Text(t) => format!("{t:?}"),
            Kind::List(items) => format!("[{}]", list(items)),
            Kind::Map(entries) => {
                let entries: Vec<String> = entries
                    .iter()
                    .map(|(key, value)| format!("{}: {}", shape(key), shape(value)))
                    .collect();
                format!("{{{}}}", entries.join(", "))
            }
            Kind::Fields { name, fields } => {
                let fields: Vec<String> = fields
                    .iter()
                    .map(|(field, _, value)| format!("{field}: {}", shape(value)))
                    .collect();
                format!("{}({})", name.as_deref().unwrap_or(""), fields.join(", "))
            }
            Kind::Tuple { name, items } => {
                format!("{}({})", name.as_deref().unwrap_or(""), list(items))
            }
        }
    }

    fn read_shape(text: &str) -> String {
        shape(&read(text).unwrap_or_else(|mistake| panic!("{text:?}: {mistake:?}")))
    }

    fn mistake(text: &str) -> (u32, u32, String) {
        let mistake = read(text).expect_err(text);
        (mistake.at.line, mistake.at.column, mistake.message)
    }

    #[test]
    fn every_kind_of_value_is_read() {
        for (text, expected) in [
            ("true", "true"),
            ("false", "false"),
            ("42", "42.0"),
            ("-1.5e3", "-1500.0"),
            ("+7", "7.0"),
            (".5", "0.5"),
            ("1_000_000", "1000000.0"),
            ("0xff", "255.0"),
            ("-0b101", "-5.0"),
            ("0o17", "15.0"),
            ("1E-2", "0.01"),
            ("inf", "inf"),
            ("-inf", "-inf"),
            ("\"a b\"", "\"a b\""),
            ("'x'", "\"x\""),
            ("[]", "[]"),
            ("[1, 2, 3,]", "[1.0, 2.0, 3.0]"),
            ("{\"a\": 1, 2: [3]}", "{\"a\": 1.0, 2.0: [3.0]}"),
            ("()", "()"),
            ("(1, \"two\")", "(1.0, \"two\")"),
            ("Low", "Low()"),
            ("None", "None()"),
            ("Some(4)", "Some(4.0)"),
            (
                "Bus ( name : \"world\" , gain : 0.5 , )",
                "Bus(name: \"world\", gain: 0.5)",
            ),
            ("(x: 1, y: (2, 3))", "(x: 1.0, y: (2.0, 3.0))"),
            (
                "Outer(inner: Inner(deep: [Leaf, Leaf(1)]))",
                "Outer(inner: Inner(deep: [Leaf(), Leaf(1.0)]))",
            ),
        ] {
            assert_eq!(read_shape(text), expected, "{text}");
        }
        assert!(matches!(read("NaN").unwrap().kind, Kind::Number(n) if n.is_nan()));
    }

    #[test]
    fn strings_are_read_with_their_escapes_or_raw() {
        for (text, expected) in [
            (r#""plain""#, "plain"),
            (r#""a \"quoted\" \\ word""#, "a \"quoted\" \\ word"),
            (r#""line\nnext\ttab\r\0""#, "line\nnext\ttab\r\0"),
            (r#""\x41\u{e9}\u{1F600}""#, "A\u{e9}\u{1F600}"),
            (
                "\"caf\u{e9} \u{2014} na\u{ef}ve\"",
                "caf\u{e9} \u{2014} na\u{ef}ve",
            ),
            (r#"r"C:\sounds\step.wav""#, r"C:\sounds\step.wav"),
            (r###"r#"with "quotes" inside"#"###, "with \"quotes\" inside"),
            (
                r####"r##"a "# is not the end"##"####,
                "a \"# is not the end",
            ),
            (r#"'\n'"#, "\n"),
            (r#"'\''"#, "'"),
        ] {
            let value = read(text).unwrap_or_else(|mistake| panic!("{text}: {mistake:?}"));
            assert_eq!(value.kind, Kind::Text(expected.to_owned()), "{text}");
        }
    }

    #[test]
    fn comments_and_attributes_are_read_past() {
        let text = "#![enable(implicit_some)]\n\
                    // A bank.\n\
                    Bank( /* with /* nested */ comments */\n\
                    \x20   sounds: [ // none yet\n\
                    \x20   ],\n\
                    ) // the end\n";
        assert_eq!(read_shape(text), "Bank(sounds: [])");
        assert_eq!(read_shape("/**/1/**/"), "1.0");
    }

    #[test]
    fn each_value_knows_where_it_stood() {
        let text = "Bank(\n    sounds: [\n        \"\u{e9}t\u{e9}\", 12,\n    ],\n)";
        let value = read(text).unwrap();
        assert_eq!(value.at, Position { line: 1, column: 1 });
        let Kind::Fields { fields, .. } = &value.kind else {
            panic!("not fields");
        };
        let (name, name_at, list) = &fields[0];
        assert_eq!(
            (name.as_str(), *name_at),
            ("sounds", Position { line: 2, column: 5 })
        );
        assert_eq!(
            list.at,
            Position {
                line: 2,
                column: 13
            }
        );
        let Kind::List(items) = &list.kind else {
            panic!("not a list");
        };
        assert_eq!(items[0].at, Position { line: 3, column: 9 });
        // This place is after three letters, and two of these letters take two bytes each.
        // Columns count characters.
        assert_eq!(
            items[1].at,
            Position {
                line: 3,
                column: 16
            }
        );
    }

    #[test]
    fn each_value_knows_the_text_it_is() {
        let text = "  Bank( // one\n  sounds : [ \"\u{e9}t\u{e9}\" , -12.5e1 , Low /* low */ ],\n  \
                    first: Send ( to: 'x' ) , // two\n  none: None\n  ,pair:(1,[ ]),raw : r#\"a\"b\"# ) // end\n";
        let value = read(text).unwrap();
        let written = |value: &Value| &text[value.span.0..value.span.1];
        // The span holds the whole value, without what is around the value.
        assert!(written(&value).starts_with("Bank("));
        assert!(written(&value).ends_with("r#\"a\"b\"# )"));
        let Kind::Fields { fields, .. } = &value.kind else {
            panic!("not fields");
        };
        let field = |name: &str| {
            let (_, _, value) = fields.iter().find(|(given, ..)| given == name).unwrap();
            value
        };
        assert_eq!(
            written(field("sounds")),
            "[ \"\u{e9}t\u{e9}\" , -12.5e1 , Low /* low */ ]"
        );
        let Kind::List(items) = &field("sounds").kind else {
            panic!("not a list");
        };
        let items: Vec<&str> = items.iter().map(written).collect();
        // A name that stands alone ends where the name ends, not at the end of what the reader looked at after the name.
        assert_eq!(items, ["\"\u{e9}t\u{e9}\"", "-12.5e1", "Low"]);
        assert_eq!(written(field("first")), "Send ( to: 'x' )");
        assert_eq!(written(field("none")), "None");
        assert_eq!(written(field("pair")), "(1,[ ])");
        assert_eq!(written(field("raw")), "r#\"a\"b\"#");
        let Kind::Tuple { items, .. } = &field("pair").kind else {
            panic!("not a tuple");
        };
        assert_eq!(written(&items[0]), "1");
        assert_eq!(written(&items[1]), "[ ]");

        // Also check where a place is, in bytes.
        for (name, at, _) in fields {
            let offset = offset_of(text, *at);
            assert!(text[offset..].starts_with(name.as_str()), "{name}");
        }
        assert_eq!(offset_of(text, value.at), 2);
        assert_eq!(offset_of("ab\ncd", Position { line: 2, column: 2 }), 4);
        // A place that does not exist in the text gives the end of the text.
        assert_eq!(offset_of("ab\ncd", Position { line: 2, column: 9 }), 5);
        assert_eq!(offset_of("ab\ncd", Position { line: 7, column: 1 }), 5);

        // The next thing that is not a blank.
        assert_eq!(past_blanks("a  // b\n /* c */ d", 1), 17);
        assert_eq!(past_blanks("a  ", 1), 3);
        assert_eq!(past_blanks("abc", 1), 1);
        assert_eq!(past_blanks("a /* never", 1), 10);
    }

    #[test]
    fn what_makes_no_sense_is_said_with_its_place() {
        for (text, line, column, said) in [
            ("", 1, 1, "expected a value"),
            ("   \n  ", 2, 3, "expected a value"),
            ("[1, 2", 1, 6, "expected `,` or `]`"),
            ("[1 2]", 1, 4, "expected `,` or `]`"),
            ("(a: 1 b: 2)", 1, 7, "expected `,` or `)`"),
            ("(a: 1, a: 2)", 1, 8, "`a` is given twice"),
            ("(a: 1, 2)", 1, 8, "expected the name of a field"),
            ("(a: )", 1, 5, "expected a value"),
            ("{1 2}", 1, 4, "expected `:` after a key"),
            ("\"open", 1, 1, "a string that is never closed"),
            ("r#\"open\"", 1, 1, "a string that is never closed"),
            ("\"bad \\q\"", 1, 7, "`q` means nothing"),
            ("\"\\x4\"", 1, 3, "not two hex digits"),
            ("\"\\u{110000}\"", 1, 3, "not a character's code"),
            ("'ab'", 1, 1, "a character that is never closed"),
            ("1.2.3", 1, 1, "not a number"),
            ("12abc", 1, 1, "not a number"),
            ("0xzz", 1, 1, "not a number"),
            ("-", 1, 1, "not a number"),
            ("1 2", 1, 3, "`2` after the end"),
            ("Bank()\n)", 2, 1, "`)` after the end"),
            ("/* open", 1, 1, "a comment that is never closed"),
            ("#![enable(", 1, 1, "an attribute that is never closed"),
            ("@", 1, 1, "expected a value, found `@`"),
        ] {
            let (found_line, found_column, message) = mistake(text);
            assert!(message.contains(said), "{text:?}: {message}");
            assert_eq!(
                (found_line, found_column),
                (line, column),
                "{text:?}: {message}"
            );
        }
    }

    #[test]
    fn nesting_has_an_end() {
        let deep = |depth: usize| "[".repeat(depth) + &"]".repeat(depth);
        assert!(read(&deep(MAX_DEPTH)).is_ok());
        let (_, _, message) = mistake(&deep(MAX_DEPTH + 2));
        assert_eq!(message, "values nested too deep");
        // The reader refuses one million brackets at the same early point, and the stack does not have to hold the brackets.
        let (line, column, _) = mistake(&"(".repeat(1_000_000));
        assert_eq!((line, column), (1, MAX_DEPTH as u32 + 2));
        assert!(read(&"Some(".repeat(100_000)).is_err());
    }

    #[test]
    fn damaged_text_is_a_mistake_never_a_panic() {
        // The test cuts a description at every place.
        // The test also replaces each single character of the description by each of a few characters that have a meaning.
        // The reader must read every such text without a panic, whatever the result is.
        let text = "#![enable(x)]\nBank(\n  sounds: [Sound(name: \"a\\n\u{e9}\", file: r#\"b\"#)],\n  \
                    limit: Some(-0x1f), curve: [(0.5e-3, 'c'), {1: [true, None]}], // end\n) /* */";
        let boundaries: Vec<usize> = text.char_indices().map(|(at, _)| at).collect();
        for &cut in &boundaries {
            let _ = read(&text[..cut]);
            let _ = read(&text[cut..]);
            for replacement in [
                '(', ')', '[', '"', '\\', '\'', '#', 'r', '/', '*', ':', ',', '-', '\n',
            ] {
                let after = cut + text[cut..].chars().next().map_or(0, char::len_utf8);
                let damaged = format!("{}{}{}", &text[..cut], replacement, &text[after..]);
                let _ = read(&damaged);
            }
        }
        assert!(read(text).is_ok());
    }
}
