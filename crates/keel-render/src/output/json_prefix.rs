//! Incremental syntax rejection for streamed JSON. A valid prefix can be
//! incomplete, so check for completion at the value boundary.

const MAX_CONTAINERS: usize = 256;

#[derive(serde::Serialize, serde::Deserialize, Clone, Default)]
#[serde(try_from = "PrefixCursor")]
pub struct JsonPrefix {
    containers: Vec<Container>,
    object_member: bool,
    expect: Expect,
    lex: Lex,
    rejected: bool,
}

#[derive(serde::Deserialize)]
struct PrefixCursor {
    containers: Vec<Container>,
    object_member: bool,
    expect: Expect,
    lex: Lex,
    rejected: bool,
}

impl TryFrom<PrefixCursor> for JsonPrefix {
    type Error = &'static str;

    fn try_from(c: PrefixCursor) -> Result<Self, Self::Error> {
        if c.containers.len() + usize::from(c.object_member) > MAX_CONTAINERS
            || matches!(c.lex, Lex::String(StringState::Hex { digits, value, .. })
                if digits > 3 || value >> (4 * digits) != 0)
            || !match c.expect {
                Expect::FirstItem => matches!(c.containers.last(), Some(Container::Array)),
                Expect::FirstKey | Expect::Key | Expect::Colon => {
                    matches!(c.containers.last(), Some(Container::Object))
                }
                _ => true,
            }
        {
            return Err("invalid JSON prefix cursor");
        }
        Ok(Self {
            containers: c.containers,
            object_member: c.object_member,
            expect: c.expect,
            lex: c.lex,
            rejected: c.rejected,
        })
    }
}

#[derive(serde::Serialize, serde::Deserialize, Clone, Copy)]
enum Container {
    Array,
    Object,
}

#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, Default)]
enum Expect {
    #[default]
    Value,
    FirstItem,
    FirstKey,
    Key,
    Colon,
    AfterValue,
}

type KeywordSuffix = &'static [u8];

#[derive(serde::Serialize, serde::Deserialize, Clone, Copy, Default)]
enum Lex {
    #[default]
    Syntax,
    String(StringState),
    Keyword(#[serde(deserialize_with = "keyword")] KeywordSuffix),
    Number(Number),
}

#[derive(serde::Serialize, serde::Deserialize, Clone, Copy)]
enum StringState {
    Text,
    Escape,
    Hex { digits: u8, value: u16, low: bool },
    LowBackslash,
    LowU,
}

#[derive(serde::Serialize, serde::Deserialize, Clone, Copy)]
enum Number {
    Minus,
    Zero,
    Integer,
    Dot,
    Fraction,
    Exponent,
    Sign,
    ExponentDigits,
}

fn keyword<'de, D: serde::Deserializer<'de>>(d: D) -> Result<&'static [u8], D::Error> {
    let suffix: Vec<u8> = serde::Deserialize::deserialize(d)?;
    for word in [b"rue".as_slice(), b"alse", b"ull"] {
        if !suffix.is_empty() && word.ends_with(&suffix) {
            return Ok(&word[word.len() - suffix.len()..]);
        }
    }
    Err(serde::de::Error::custom("invalid JSON keyword cursor"))
}

impl JsonPrefix {
    /// Reserve one enclosing object when publishing a field at a time.
    pub fn object_member() -> Self {
        Self {
            object_member: true,
            ..Self::default()
        }
    }

    /// Decode a complete output value using the same nesting budget as the
    /// streaming parser. Keep the ordinary serde path for shallow values.
    pub fn decode(text: &str) -> Option<serde_json::Value> {
        use serde::Deserialize;

        if let Ok(value) = serde_json::from_str(text) {
            return Some(value);
        }
        // Only relax serde's recursion guard after an iterative check has
        // bounded the full input, including every nested container.
        let mut prefix = Self::default();
        if !prefix.feed(text) || !prefix.is_complete() {
            return None;
        }
        let mut de = serde_json::Deserializer::from_str(text);
        de.disable_recursion_limit();
        let value = serde_json::Value::deserialize(&mut de).ok()?;
        de.end().ok()?;
        Some(value)
    }

    /// Whether the accepted prefix could end here as one complete JSON value.
    pub fn is_complete(&self) -> bool {
        !self.rejected
            && self.containers.is_empty()
            && matches!(self.expect, Expect::AfterValue)
            && match self.lex {
                Lex::Syntax => true,
                Lex::Number(n) => n.can_end(),
                _ => false,
            }
    }

    /// Rejection is final. Start another value with a fresh parser.
    pub fn feed(&mut self, text: &str) -> bool {
        if self.rejected || !text.bytes().all(|byte| self.byte(byte)) {
            self.rejected = true;
            return false;
        }
        true
    }

    fn byte(&mut self, byte: u8) -> bool {
        match self.lex {
            Lex::Syntax => self.syntax(byte),
            Lex::String(state) => {
                let Some(lex) = state.next(byte) else {
                    return false;
                };
                self.lex = lex;
                true
            }
            Lex::Keyword(remaining) => {
                let Some((&first, rest)) = remaining.split_first() else {
                    unreachable!("only unfinished keywords are tracked");
                };
                if byte != first {
                    return false;
                }
                self.lex = if rest.is_empty() {
                    Lex::Syntax
                } else {
                    Lex::Keyword(rest)
                };
                true
            }
            Lex::Number(number) => {
                if let Some(next) = number.next(byte) {
                    self.lex = Lex::Number(next);
                    true
                } else if number.can_end() {
                    self.lex = Lex::Syntax;
                    self.syntax(byte)
                } else {
                    false
                }
            }
        }
    }

    fn syntax(&mut self, byte: u8) -> bool {
        if matches!(byte, b' ' | b'\n' | b'\r' | b'\t') {
            return true;
        }
        match (self.expect, byte) {
            (Expect::FirstItem, b']') | (Expect::FirstKey, b'}') => self.close(),
            (Expect::Value | Expect::FirstItem, _) => return self.begin_value(byte),
            (Expect::FirstKey | Expect::Key, b'"') => {
                self.lex = Lex::String(StringState::Text);
                self.expect = Expect::Colon;
            }
            (Expect::Colon, b':') => self.expect = Expect::Value,
            (Expect::AfterValue, _) => match (self.containers.last(), byte) {
                (Some(Container::Array), b']') | (Some(Container::Object), b'}') => self.close(),
                (Some(Container::Array), b',') => self.expect = Expect::Value,
                (Some(Container::Object), b',') => self.expect = Expect::Key,
                _ => return false,
            },
            _ => return false,
        }
        true
    }

    fn begin_value(&mut self, byte: u8) -> bool {
        if matches!(byte, b'[' | b'{')
            && self.containers.len() + usize::from(self.object_member) >= MAX_CONTAINERS
        {
            return false;
        }
        self.expect = Expect::AfterValue;
        self.lex = match byte {
            b'[' => {
                self.containers.push(Container::Array);
                self.expect = Expect::FirstItem;
                Lex::Syntax
            }
            b'{' => {
                self.containers.push(Container::Object);
                self.expect = Expect::FirstKey;
                Lex::Syntax
            }
            b'"' => Lex::String(StringState::Text),
            b't' => Lex::Keyword(b"rue"),
            b'f' => Lex::Keyword(b"alse"),
            b'n' => Lex::Keyword(b"ull"),
            b'-' => Lex::Number(Number::Minus),
            b'0' => Lex::Number(Number::Zero),
            b'1'..=b'9' => Lex::Number(Number::Integer),
            _ => return false,
        };
        true
    }

    fn close(&mut self) {
        self.containers.pop();
        self.expect = Expect::AfterValue;
    }
}

impl StringState {
    fn next(self, byte: u8) -> Option<Lex> {
        use StringState::*;
        let state = match (self, byte) {
            (Text, b'"') => return Some(Lex::Syntax),
            (Text, b'\\') => Escape,
            (Text, 0..=31) => return None,
            (Text, _) | (Escape, b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't') => Text,
            (Escape, b'u') => Hex {
                digits: 0,
                value: 0,
                low: false,
            },
            (LowBackslash, b'\\') => LowU,
            (LowU, b'u') => Hex {
                digits: 0,
                value: 0,
                low: true,
            },
            (Hex { digits, value, low }, _) => {
                let digit = (byte as char).to_digit(16)? as u16;
                let value = (value << 4) | digit;
                let digits = digits + 1;
                // A low surrogate is only valid as the second half of a pair.
                if low
                    && (digits == 1 && value != 0xd
                        || digits == 2 && !(0xdc..=0xdf).contains(&value))
                    || !low && digits == 2 && (0xdc..=0xdf).contains(&value)
                {
                    return None;
                }
                if digits < 4 {
                    Hex { digits, value, low }
                } else if (0xd800..=0xdbff).contains(&value) {
                    LowBackslash
                } else {
                    Text
                }
            }
            _ => return None,
        };
        Some(Lex::String(state))
    }
}

impl Number {
    fn next(self, byte: u8) -> Option<Self> {
        use Number::*;
        Some(match (self, byte) {
            (Minus, b'0') => Zero,
            (Minus, b'1'..=b'9') | (Integer, b'0'..=b'9') => Integer,
            (Zero | Integer, b'.') => Dot,
            (Dot | Fraction, b'0'..=b'9') => Fraction,
            (Zero | Integer | Fraction, b'e' | b'E') => Exponent,
            (Exponent, b'+' | b'-') => Sign,
            (Exponent | Sign | ExponentDigits, b'0'..=b'9') => ExponentDigits,
            _ => return None,
        })
    }

    fn can_end(self) -> bool {
        matches!(
            self,
            Self::Zero | Self::Integer | Self::Fraction | Self::ExponentDigits
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn output_nesting_counts_containers_only() {
        for (depth, expected, member_expected) in [
            (255, true, true),
            (256, true, false),
            (257, false, false),
            (65536, false, false),
        ] {
            let raw = format!("{}\"[[[\"{}", "[".repeat(depth), "]".repeat(depth));
            assert_eq!(JsonPrefix::decode(&raw).is_some(), expected);
            assert_eq!(JsonPrefix::object_member().feed(&raw), member_expected);
        }
    }

    #[test]
    fn invalid_input_cannot_be_completed_by_another_chunk() {
        for invalid in ["?", "true!", "1x", "[1,]", "null false"] {
            let mut prefix = JsonPrefix::default();
            assert!(!prefix.feed(invalid));
            assert!(!prefix.is_complete(), "{invalid}");
            assert!(!prefix.feed(" "));
        }
    }

    #[test]
    fn completion_requires_a_closed_top_level_value() {
        for (start, rest) in [
            ("tru", "e"),
            ("-1e+", "2"),
            ("[0", "]"),
            (r#"{"x":"</tool_call>" "#, "}"),
            ("\"a", "\""),
        ] {
            let mut prefix = JsonPrefix::default();
            assert!(prefix.feed(start));
            assert!(!prefix.is_complete());
            assert!(prefix.feed(rest));
            assert!(prefix.is_complete());
            assert!(prefix.feed(" "));
            assert!(prefix.is_complete());
        }
    }
}
