use std::borrow::Cow;
use std::collections::HashMap;

use memchr::memchr2;
use serde::ser::SerializeMap;
use serde::{Serialize, Serializer};
use serde_json::value::RawValue;

use crate::{Error, Json, JsonNumber, JsonObject};

#[derive(Serialize)]
#[serde(untagged)]
pub(crate) enum Input<'a> {
    Null,
    Bool(bool),
    Number(&'a RawValue),
    String(Cow<'a, str>),
    Array(Vec<Input<'a>>),
    Object(Object<'a>),
}

pub(crate) struct Object<'a>(Vec<(Cow<'a, str>, Input<'a>)>);

impl Serialize for Object<'_> {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut map = serializer.serialize_map(Some(self.0.len()))?;
        for (key, value) in self.iter() {
            map.serialize_entry(key, value)?;
        }
        map.end()
    }
}

impl<'a> Input<'a> {
    pub(crate) fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(text) => Some(text),
            _ => None,
        }
    }

    pub(crate) fn as_array(&self) -> Option<&[Self]> {
        match self {
            Self::Array(values) => Some(values),
            _ => None,
        }
    }

    pub(crate) fn as_object(&self) -> Option<&Object<'a>> {
        match self {
            Self::Object(object) => Some(object),
            _ => None,
        }
    }

    pub(crate) fn owned(&self) -> Json {
        match self {
            Self::Null => Json::Null,
            Self::Bool(value) => Json::Bool(*value),
            Self::Number(value) => Json::Number(JsonNumber((*value).to_owned())),
            Self::String(value) => Json::String(value.to_string()),
            Self::Array(values) => Json::Array(values.iter().map(Self::owned).collect()),
            Self::Object(value) => Json::Object(value.owned()),
        }
    }

    pub(crate) fn compact(&self) -> String {
        serde_json::to_string(self).expect("parsed JSON values serialize to JSON")
    }
}

impl<'a> From<&'a Json> for Input<'a> {
    fn from(value: &'a Json) -> Self {
        match value {
            Json::Null => Self::Null,
            Json::Bool(value) => Self::Bool(*value),
            Json::Number(value) => Self::Number(&value.0),
            Json::String(value) => Self::String(Cow::Borrowed(value)),
            Json::Array(values) => Self::Array(values.iter().map(Self::from).collect()),
            Json::Object(value) => Self::Object(Object::from(value)),
        }
    }
}

impl<'a> From<&'a JsonObject> for Object<'a> {
    fn from(object: &'a JsonObject) -> Self {
        Self(
            object
                .iter()
                .map(|(key, value)| (Cow::Borrowed(key), Input::from(value)))
                .collect(),
        )
    }
}

impl<'a> Object<'a> {
    pub(crate) fn get(&self, key: &str) -> Option<&Input<'a>> {
        self.0
            .iter()
            .find(|(name, _)| name == key)
            .map(|(_, value)| value)
    }

    pub(crate) fn iter(&self) -> impl Iterator<Item = (&str, &Input<'a>)> {
        self.0.iter().map(|(key, value)| (key.as_ref(), value))
    }

    pub(crate) fn array(&self, key: &str) -> &[Input<'a>] {
        self.get(key).and_then(Input::as_array).unwrap_or_default()
    }

    pub(crate) fn object(&self, key: &str) -> Option<&Self> {
        self.get(key).and_then(Input::as_object)
    }

    pub(crate) fn string(&self, key: &str) -> Option<&str> {
        self.get(key).and_then(Input::as_str)
    }

    pub(crate) fn text(&self, key: &str) -> Option<String> {
        self.string(key).map(str::to_owned)
    }

    pub(crate) fn owned(&self) -> JsonObject {
        JsonObject(
            self.iter()
                .map(|(key, value)| (key.to_owned(), value.owned()))
                .collect(),
        )
    }
}

/// Parse once so unescaped strings can point directly into the request body.
pub(crate) fn parse(body: &[u8]) -> Result<Input<'_>, Error> {
    let text = std::str::from_utf8(body).map_err(|error| Error::InvalidJson {
        offset: error.valid_up_to(),
        reason: "invalid UTF-8",
    })?;
    let pos = if text.starts_with('\u{FEFF}') { 3 } else { 0 };
    let mut parser = Parser {
        text,
        pos,
        remaining: 1 << 20,
    };
    let value = parser.value(0)?;
    parser.space();
    if parser.pos != text.len() {
        return Err(parser.error("trailing content"));
    }
    Ok(value)
}

struct Parser<'a> {
    text: &'a str,
    pos: usize,
    remaining: usize,
}

impl<'a> Parser<'a> {
    fn error(&self, reason: &'static str) -> Error {
        Error::InvalidJson {
            offset: self.pos,
            reason,
        }
    }

    fn peek(&self) -> Option<u8> {
        self.text.as_bytes().get(self.pos).copied()
    }

    fn space(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t' | b'\r' | b'\n')) {
            self.pos += 1;
        }
    }

    fn consume(&mut self, byte: u8) -> bool {
        self.space();
        if self.peek() != Some(byte) {
            return false;
        }
        self.pos += 1;
        true
    }

    fn value(&mut self, depth: usize) -> Result<Input<'a>, Error> {
        // The transport byte limit alone allows millions of tiny array members.
        self.remaining = self
            .remaining
            .checked_sub(1)
            .ok_or(Error::TooLarge("JSON value count"))?;
        self.space();
        if depth >= 128 {
            return Err(self.error("JSON nesting limit exceeded"));
        }
        match self.peek() {
            Some(b'"') => self.string().map(Input::String),
            Some(b'{') => self.object(depth + 1).map(Input::Object),
            Some(b'[') => self.array(depth + 1).map(Input::Array),
            Some(b't') => self.literal("true", Input::Bool(true)),
            Some(b'f') => self.literal("false", Input::Bool(false)),
            Some(b'n') => self.literal("null", Input::Null),
            Some(b'-' | b'0'..=b'9') => self.number(),
            _ => Err(self.error("expected a JSON value")),
        }
    }

    fn literal(&mut self, spelling: &str, value: Input<'a>) -> Result<Input<'a>, Error> {
        if !self.text[self.pos..].starts_with(spelling) {
            return Err(self.error("invalid JSON literal"));
        }
        self.pos += spelling.len();
        Ok(value)
    }

    fn number(&mut self) -> Result<Input<'a>, Error> {
        let start = self.pos;
        while matches!(
            self.peek(),
            Some(b'0'..=b'9' | b'-' | b'+' | b'.' | b'e' | b'E')
        ) {
            self.pos += 1;
        }
        serde_json::from_str::<&RawValue>(&self.text[start..self.pos])
            .map(Input::Number)
            .map_err(|_| Error::InvalidJson {
                offset: start,
                reason: "invalid JSON number",
            })
    }

    fn string(&mut self) -> Result<Cow<'a, str>, Error> {
        let start = self.pos;
        self.pos += 1;
        let mut escaped = false;
        let bytes = self.text.as_bytes();
        while let Some(relative) = bytes
            .get(self.pos..)
            .and_then(|rest| memchr2(b'"', b'\\', rest))
        {
            self.pos += relative + 1;
            if bytes[self.pos - 1] == b'\\' {
                escaped = true;
                self.pos += 1;
                continue;
            }
            if escaped {
                return serde_json::from_str::<String>(&self.text[start..self.pos])
                    .map(Cow::Owned)
                    .map_err(|error| Error::InvalidJson {
                        offset: start
                            + if error.line() == 1 {
                                error.column().saturating_sub(1)
                            } else {
                                0
                            },
                        reason: "invalid JSON string",
                    });
            }
            let text = &self.text[start + 1..self.pos - 1];
            if text.as_bytes().iter().copied().fold(u8::MAX, u8::min) < 0x20 {
                return Err(Error::InvalidJson {
                    offset: start + 1 + text.bytes().take_while(|byte| *byte >= 0x20).count(),
                    reason: "unescaped control character in JSON string",
                });
            }
            return Ok(Cow::Borrowed(text));
        }
        Err(Error::InvalidJson {
            offset: bytes.len(),
            reason: "unterminated JSON string",
        })
    }

    fn array(&mut self, depth: usize) -> Result<Vec<Input<'a>>, Error> {
        self.pos += 1;
        let mut values = Vec::new();
        if self.consume(b']') {
            return Ok(values);
        }
        loop {
            values.push(self.value(depth)?);
            if self.consume(b']') {
                return Ok(values);
            }
            if !self.consume(b',') {
                return Err(self.error("expected ',' or ']'"));
            }
        }
    }

    fn object(&mut self, depth: usize) -> Result<Object<'a>, Error> {
        self.pos += 1;
        let mut fields = Vec::<(Cow<str>, Input)>::new();
        if self.consume(b'}') {
            return Ok(Object(fields));
        }
        let mut positions = HashMap::new();
        loop {
            self.space();
            if self.peek() != Some(b'"') {
                return Err(self.error("expected a JSON object key"));
            }
            let key = self.string()?;
            if !self.consume(b':') {
                return Err(self.error("expected ':'"));
            }
            let value = self.value(depth)?;
            // Most content blocks have just a type and a payload. Build an index
            // only for larger objects while preserving first position and last value.
            let index = if fields.len() < 8 {
                fields
                    .iter()
                    .position(|(name, _)| *name == key)
                    .unwrap_or(fields.len())
            } else {
                if positions.is_empty() {
                    positions.extend(
                        fields
                            .iter()
                            .enumerate()
                            .map(|(i, (name, _))| (name.clone(), i)),
                    );
                }
                *positions.entry(key.clone()).or_insert(fields.len())
            };
            if index == fields.len() {
                fields.push((key, value));
            } else {
                fields[index].1 = value;
            }
            if self.consume(b'}') {
                return Ok(Object(fields));
            }
            if !self.consume(b',') {
                return Err(self.error("expected ',' or '}'"));
            }
        }
    }
}
