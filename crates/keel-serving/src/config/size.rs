use serde::{Deserialize, Deserializer, Serialize, Serializer, de};
use std::{fmt, str::FromStr};
/// Byte quantity deserializable from either an integer byte count or a human-readable string
/// such as `"64GiB"`, `"256MiB"`, `"128G"`, `"512M"`, or `"0"`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ByteSize(pub u64);

impl ByteSize {
    pub const fn as_u64(self) -> u64 {
        self.0
    }

    pub fn as_usize(self) -> Result<usize, String> {
        usize::try_from(self.0).map_err(|_| format!("byte size {} exceeds usize range", self.0))
    }

    pub fn parse(raw: &str) -> Result<Self, String> {
        let s = raw.trim();
        if s.is_empty() {
            return Err("empty byte size".into());
        }
        let split_idx = s.find(|c: char| !c.is_ascii_digit()).unwrap_or(s.len());
        let (num_str, suffix) = s.split_at(split_idx);
        if num_str.is_empty() {
            return Err(format!("invalid byte size '{raw}'"));
        }
        let num = num_str
            .parse::<u64>()
            .map_err(|e| format!("invalid byte size '{raw}': {e}"))?;
        let unit = suffix.trim().to_ascii_lowercase();
        let mult: u64 = match unit.as_str() {
            "" | "b" => 1,
            "k" | "kb" | "kib" => 1 << 10,
            "m" | "mb" | "mib" => 1 << 20,
            "g" | "gb" | "gib" => 1 << 30,
            "t" | "tb" | "tib" => 1 << 40,
            other => {
                return Err(format!(
                    "unknown byte size suffix '{other}' in '{raw}' (expected B, K/KiB, M/MiB, G/GiB, or T/TiB)"
                ));
            }
        };
        let bytes = num
            .checked_mul(mult)
            .ok_or_else(|| format!("byte size overflow in '{raw}'"))?;
        Ok(Self(bytes))
    }
}

impl fmt::Display for ByteSize {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl FromStr for ByteSize {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s)
    }
}

impl From<u64> for ByteSize {
    fn from(value: u64) -> Self {
        Self(value)
    }
}

impl Serialize for ByteSize {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        // TOML integers are signed 64-bit; values beyond i64::MAX serialize cleanly as strings.
        if self.0 <= i64::MAX as u64 {
            serializer.serialize_u64(self.0)
        } else {
            serializer.serialize_str(&format!("{}B", self.0))
        }
    }
}

impl<'de> Deserialize<'de> for ByteSize {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct ByteSizeVisitor;

        impl de::Visitor<'_> for ByteSizeVisitor {
            type Value = ByteSize;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("a non-negative integer byte count or size string like \"64GiB\"")
            }

            fn visit_u64<E: de::Error>(self, v: u64) -> Result<Self::Value, E> {
                Ok(ByteSize(v))
            }

            fn visit_i64<E: de::Error>(self, v: i64) -> Result<Self::Value, E> {
                if v < 0 {
                    return Err(E::custom(format!("negative byte size: {v}")));
                }
                Ok(ByteSize(v as u64))
            }

            fn visit_str<E: de::Error>(self, v: &str) -> Result<Self::Value, E> {
                ByteSize::parse(v).map_err(E::custom)
            }
        }

        deserializer.deserialize_any(ByteSizeVisitor)
    }
}
