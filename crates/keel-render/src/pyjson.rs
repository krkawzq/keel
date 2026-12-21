//! Ordered JSON with Python's load and dump rules for model prompts.

use std::fmt::{self, Write};

use indexmap::IndexMap;
use keel_protocol::Json;

pub type PyMap = IndexMap<String, PyValue>;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BigIntText(String);

impl BigIntText {
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum PyValue {
    Null,
    Bool(bool),
    Int(BigIntText),
    Float(f64),
    Str(String),
    Array(Vec<PyValue>),
    Object(PyMap),
}

#[derive(Clone, Copy, Debug)]
pub struct PyJson {
    pub item_sep: &'static str,
    pub key_sep: &'static str,
}

impl PyJson {
    pub const DEFAULT: Self = Self {
        item_sep: ", ",
        key_sep: ": ",
    };
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error("{message} at byte {offset}")]
pub struct PyJsonError {
    pub offset: usize,
    pub message: &'static str,
}

pub fn loads(text: &str) -> Result<PyValue, PyJsonError> {
    parse(text, true)
}

/// Parse JSON emitted by the model, where nonstandard numeric constants are invalid.
pub fn loads_strict(text: &str) -> Result<PyValue, PyJsonError> {
    parse(text, false)
}

fn parse(text: &str, constants: bool) -> Result<PyValue, PyJsonError> {
    let mut parser = Parser {
        text,
        offset: 0,
        constants,
    };
    let value = parser.value(0)?;
    parser.whitespace();
    if parser.offset == text.len() {
        Ok(value)
    } else {
        Err(parser.error("trailing data"))
    }
}

pub fn from_protocol(value: &Json) -> PyValue {
    match value {
        Json::Null => PyValue::Null,
        Json::Bool(value) => PyValue::Bool(*value),
        Json::Number(value) => number(value.as_str()),
        Json::String(value) => PyValue::Str(value.clone()),
        Json::Array(values) => PyValue::Array(values.iter().map(from_protocol).collect()),
        Json::Object(fields) => PyValue::Object(
            fields
                .iter()
                .map(|(k, v)| (k.to_owned(), from_protocol(v)))
                .collect(),
        ),
    }
}

fn number(text: &str) -> PyValue {
    if text.contains(['.', 'e', 'E']) {
        PyValue::Float(text.parse().expect("validated JSON number"))
    } else {
        PyValue::Int(BigIntText(if text == "-0" { "0" } else { text }.to_owned()))
    }
}

struct Parser<'a> {
    text: &'a str,
    offset: usize,
    constants: bool,
}

impl Parser<'_> {
    fn peek(&self) -> Option<u8> {
        self.text.as_bytes().get(self.offset).copied()
    }

    fn error(&self, message: &'static str) -> PyJsonError {
        PyJsonError {
            offset: self.offset,
            message,
        }
    }

    fn whitespace(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\n' | b'\r' | b'\t')) {
            self.offset += 1;
        }
    }

    fn take(&mut self, byte: u8) -> bool {
        if self.peek() == Some(byte) {
            self.offset += 1;
            true
        } else {
            false
        }
    }

    fn expect(&mut self, byte: u8) -> Result<(), PyJsonError> {
        if self.take(byte) {
            Ok(())
        } else {
            Err(self.error("unexpected character"))
        }
    }

    fn value(&mut self, depth: usize) -> Result<PyValue, PyJsonError> {
        if depth >= 256 {
            return Err(self.error("JSON nesting limit exceeded"));
        }
        self.whitespace();
        match self.peek() {
            Some(b'"') => self.string().map(PyValue::Str),
            Some(b'[') => self.array(depth),
            Some(b'{') => self.object(depth),
            Some(b'n') => self.keyword("null", PyValue::Null),
            Some(b'f') => self.keyword("false", PyValue::Bool(false)),
            Some(b't') => self.keyword("true", PyValue::Bool(true)),
            Some(b'N') if self.constants => self.keyword("NaN", PyValue::Float(f64::NAN)),
            Some(b'I') if self.constants => self.keyword("Infinity", PyValue::Float(f64::INFINITY)),
            Some(b'-') if self.constants && self.text[self.offset..].starts_with("-I") => {
                self.keyword("-Infinity", PyValue::Float(f64::NEG_INFINITY))
            }
            Some(b'-' | b'0'..=b'9') => self.number(),
            _ => Err(self.error("expected a value")),
        }
    }

    fn keyword(&mut self, keyword: &str, value: PyValue) -> Result<PyValue, PyJsonError> {
        if !self.text[self.offset..].starts_with(keyword) {
            return Err(self.error("expected a value"));
        }
        self.offset += keyword.len();
        Ok(value)
    }

    fn string(&mut self) -> Result<String, PyJsonError> {
        let start = self.offset;
        self.expect(b'"')?;
        while let Some(byte) = self.peek() {
            self.offset += 1;
            match byte {
                b'"' => {
                    let raw = &self.text[start..self.offset];
                    return serde_json::from_str(raw).map_err(|err| PyJsonError {
                        offset: start + err.column().saturating_sub(1),
                        message: "invalid JSON string",
                    });
                }
                b'\\' => {
                    if self.peek().is_none() {
                        break;
                    }
                    self.offset += 1;
                }
                _ => {}
            }
        }
        Err(self.error("unterminated string"))
    }

    fn digits(&mut self) -> Result<(), PyJsonError> {
        let start = self.offset;
        while matches!(self.peek(), Some(b'0'..=b'9')) {
            self.offset += 1;
        }
        if start == self.offset {
            Err(self.error("expected digits"))
        } else {
            Ok(())
        }
    }

    fn number(&mut self) -> Result<PyValue, PyJsonError> {
        let start = self.offset;
        self.take(b'-');
        if !self.take(b'0') {
            self.digits()?;
        }
        if self.take(b'.') {
            self.digits()?;
        }
        if self.take(b'e') || self.take(b'E') {
            if !self.take(b'+') {
                self.take(b'-');
            }
            self.digits()?;
        }
        Ok(number(&self.text[start..self.offset]))
    }

    fn array(&mut self, depth: usize) -> Result<PyValue, PyJsonError> {
        self.offset += 1;
        self.whitespace();
        let mut values = Vec::new();
        if !self.take(b']') {
            loop {
                values.push(self.value(depth + 1)?);
                self.whitespace();
                if self.take(b']') {
                    break;
                }
                self.expect(b',')?;
            }
        }
        Ok(PyValue::Array(values))
    }

    fn object(&mut self, depth: usize) -> Result<PyValue, PyJsonError> {
        self.offset += 1;
        self.whitespace();
        let mut fields = PyMap::new();
        if !self.take(b'}') {
            loop {
                let key = self.string()?;
                self.whitespace();
                self.expect(b':')?;
                fields.insert(key, self.value(depth + 1)?);
                self.whitespace();
                if self.take(b'}') {
                    break;
                }
                self.expect(b',')?;
                self.whitespace();
            }
        }
        Ok(PyValue::Object(fields))
    }
}

pub fn dumps(value: &PyValue, style: &PyJson, out: &mut String) {
    write(value, style, out);
}

pub(crate) trait Sink: Write {
    fn string_content(&mut self, value: &str);
}

impl Sink for String {
    fn string_content(&mut self, value: &str) {
        self.push_str(value);
    }
}

pub(crate) fn write(value: &PyValue, style: &PyJson, out: &mut impl Sink) {
    write_value(value, style, out).expect("in-memory JSON write");
}

fn write_value(value: &PyValue, style: &PyJson, out: &mut impl Sink) -> fmt::Result {
    match value {
        PyValue::Null => out.write_str("null"),
        PyValue::Bool(value) => out.write_str(if *value { "true" } else { "false" }),
        PyValue::Int(value) => out.write_str(value.as_str()),
        PyValue::Float(value) => write_float(*value, out),
        PyValue::Str(value) => write_string(value, out),
        PyValue::Array(values) => {
            out.write_char('[')?;
            for (i, value) in values.iter().enumerate() {
                if i > 0 {
                    out.write_str(style.item_sep)?;
                }
                write_value(value, style, out)?;
            }
            out.write_char(']')
        }
        PyValue::Object(fields) => {
            out.write_char('{')?;
            for (i, (key, value)) in fields.iter().enumerate() {
                if i > 0 {
                    out.write_str(style.item_sep)?;
                }
                write_string(key, out)?;
                out.write_str(style.key_sep)?;
                write_value(value, style, out)?;
            }
            out.write_char('}')
        }
    }
}

fn write_string(value: &str, out: &mut impl Sink) -> fmt::Result {
    out.write_char('"')?;
    write_string_content(value, out)?;
    out.write_char('"')
}

/// Append the escaped contents of a JSON string without its surrounding quotes.
pub fn dump_string_content(value: &str, out: &mut String) {
    write_string_content(value, out).expect("in-memory JSON write");
}

fn write_string_content(value: &str, out: &mut impl Sink) -> fmt::Result {
    let mut start = 0;
    for (offset, byte) in value.bytes().enumerate() {
        let escape = match byte {
            b'"' => "\\\"",
            b'\\' => "\\\\",
            8 => "\\b",
            9 => "\\t",
            10 => "\\n",
            12 => "\\f",
            13 => "\\r",
            0..=31 => {
                out.string_content(&value[start..offset]);
                write!(out, "\\u{byte:04x}")?;
                start = offset + 1;
                continue;
            }
            _ => continue,
        };
        out.string_content(&value[start..offset]);
        out.write_str(escape)?;
        start = offset + 1;
    }
    out.string_content(&value[start..]);
    Ok(())
}

fn write_float(value: f64, out: &mut impl Write) -> fmt::Result {
    if !value.is_finite() {
        return out.write_str(if value.is_nan() {
            "NaN"
        } else if value.is_sign_negative() {
            "-Infinity"
        } else {
            "Infinity"
        });
    }
    if value.is_sign_negative() {
        out.write_char('-')?;
    }
    if value == 0.0 {
        return out.write_str("0.0");
    }

    let mut buffer = ryu::Buffer::new();
    let repr = buffer.format_finite(value.abs());
    let (mantissa, exponent) = repr.split_once('e').map_or((repr, 0), |(m, e)| {
        (m, e.parse::<i32>().expect("Ryu exponent"))
    });
    let point = mantissa.find('.').unwrap_or(mantissa.len()) as i32;
    let mut digits = [b'0'; 24];
    let mut size = 0;
    for byte in mantissa.bytes().filter(|&b| b != b'.') {
        digits[size] = byte;
        size += 1;
    }
    let start = digits[..size]
        .iter()
        .position(|&b| b != b'0')
        .expect("nonzero float");
    let end = digits[..size].iter().rposition(|&b| b != b'0').unwrap() + 1;
    let digits = std::str::from_utf8(&digits[start..end]).expect("ASCII digits");
    let exponent = exponent + point - start as i32 - 1;
    if !(-4..16).contains(&exponent) {
        out.write_str(&digits[..1])?;
        if digits.len() > 1 {
            out.write_char('.')?;
            out.write_str(&digits[1..])?;
        }
        write!(out, "e{exponent:+03}")
    } else if exponent < 0 {
        out.write_str("0.")?;
        for _ in 0..(-exponent - 1) {
            out.write_char('0')?;
        }
        out.write_str(digits)
    } else {
        let point = exponent as usize + 1;
        if point < digits.len() {
            write!(out, "{}.{}", &digits[..point], &digits[point..])
        } else {
            out.write_str(digits)?;
            for _ in digits.len()..point {
                out.write_char('0')?;
            }
            out.write_str(".0")
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn python_numbers_and_order() {
        let value = loads(r#"{"x":0,"zero":-0,"neg":-0.0,"array":[1e-5,1e-4,1e15,1e16,1E2,1e400,-Infinity,NaN,18446744073709551617],"x":"\uD83D\uDE80"}"#).unwrap();
        let mut out = String::new();
        dumps(&value, &PyJson::DEFAULT, &mut out);
        assert_eq!(
            out,
            r#"{"x": "🚀", "zero": 0, "neg": -0.0, "array": [1e-05, 0.0001, 1000000000000000.0, 1e+16, 100.0, Infinity, -Infinity, NaN, 18446744073709551617]}"#
        );
        assert!(loads_strict("NaN").is_err());
        assert!(loads(r#""\uDFFF""#).is_err());
        assert!(loads("[01]").is_err());
    }
}

#[cfg(test)]
mod differential {
    use std::io::{BufRead, BufReader};

    use super::*;

    #[test]
    fn matches_python_dumps() {
        let Some(path) = std::env::var_os("KEEL_PYJSON_CASES") else {
            return;
        };
        let reader = BufReader::new(std::fs::File::open(path).unwrap());
        let mut count = 0;
        let mut mismatches = 0;
        for (i, line) in reader.lines().enumerate() {
            let [source, expected]: [String; 2] = serde_json::from_str(&line.unwrap()).unwrap();
            let value = loads(&source).unwrap();
            let mut actual = String::new();
            dumps(&value, &PyJson::DEFAULT, &mut actual);
            if actual != expected {
                mismatches += 1;
                if mismatches <= 5 {
                    eprintln!(
                        "JSON case {}: {source:?} -> {actual:?}, expected {expected:?}",
                        i + 1
                    );
                }
            }
            count += 1;
        }
        assert!(count > 0);
        eprintln!("Python JSON cases: {count}; mismatches: {mismatches}");
        assert_eq!(mismatches, 0);
    }
}
