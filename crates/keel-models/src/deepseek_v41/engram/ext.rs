//! Step-level references to Engram staging buffers in Engine IPC.

pub const STEP_ENGRAM_REF_BYTES: usize = 64;

/// Element format of gathered Engram rows written into a shared `engram-staging` buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u16)]
pub enum EngramRowFormat {
    /// Raw FP8 E4M3 weights (`head_dim` B) followed by UE8M0 scales (`head_dim / 32` B) per head.
    PackedFp8E8m0 = 0,
    /// Dequantized BF16 (`head_dim * 2` B) per head.
    Bf16 = 1,
}

impl EngramRowFormat {
    pub fn from_wire(v: u16) -> Result<Self, &'static str> {
        match v {
            0 => Ok(Self::PackedFp8E8m0),
            1 => Ok(Self::Bf16),
            _ => Err("unknown EngramRowFormat wire value"),
        }
    }

    pub fn bytes_per_head(self, head_dim: usize) -> usize {
        match self {
            Self::PackedFp8E8m0 => head_dim + head_dim / 32,
            Self::Bf16 => head_dim * 2,
        }
    }
}

/// Step-level reference to gathered rows in a shared `engram-staging` buffer.
///
/// Tensor layout inside `buf_id[rows_offset .. rows_offset + rows_byte_len]`:
/// `[num_layers, num_tokens, n_hash_cols, bytes_per_head]`. Layer-major storage
/// lets the engine copy each layer asynchronously in one contiguous transfer.
///
/// Boolean token mask inside `buf_id[mask_offset .. mask_offset + mask_byte_len]`:
/// `[num_tokens]` bytes (`1` = active text token, `0` = masked/image token).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StepEngramRef {
    pub format: EngramRowFormat,
    pub buf_id: u32,
    pub num_layers: u16,
    pub n_hash_cols: u16,
    pub head_dim: u16,
    pub num_tokens: u32,
    pub rows_offset: u64,
    pub rows_byte_len: u64,
    pub mask_offset: u64,
    pub mask_byte_len: u64,
}

impl StepEngramRef {
    pub(super) fn validate(&self) -> Result<(), &'static str> {
        let tokens = u64::from(self.num_tokens);
        let head = self.format.bytes_per_head(usize::from(self.head_dim)) as u64;
        let rows =
            (u64::from(self.num_layers) * u64::from(self.n_hash_cols) * tokens).checked_mul(head);
        if rows != Some(self.rows_byte_len)
            || self.rows_byte_len == 0
            || !self.head_dim.is_multiple_of(32)
            || self.mask_byte_len != tokens
        {
            return Err("invalid Engram row or mask extent");
        }
        let rows_end = self
            .rows_offset
            .checked_add(self.rows_byte_len)
            .ok_or("Engram rows overflow")?;
        let mask_end = self
            .mask_offset
            .checked_add(tokens)
            .ok_or("Engram mask overflow")?;
        if self.rows_offset < mask_end && self.mask_offset < rows_end {
            return Err("overlapping Engram rows and mask");
        }
        Ok(())
    }

    pub fn encode(&self) -> [u8; STEP_ENGRAM_REF_BYTES] {
        let mut out = [0u8; STEP_ENGRAM_REF_BYTES];
        for (dst, value) in out[..32].chunks_exact_mut(4).zip([
            self.format as u32,
            self.buf_id,
            1,
            self.num_layers.into(),
            self.n_hash_cols.into(),
            self.head_dim.into(),
            self.num_tokens,
            0,
        ]) {
            dst.copy_from_slice(&value.to_le_bytes());
        }
        for (dst, value) in out[32..].chunks_exact_mut(8).zip([
            self.rows_offset,
            self.rows_byte_len,
            self.mask_offset,
            self.mask_byte_len,
        ]) {
            dst.copy_from_slice(&value.to_le_bytes());
        }
        out
    }

    pub fn decode_payload(payload: &[u8]) -> Result<Self, &'static str> {
        if payload.len() != STEP_ENGRAM_REF_BYTES {
            return Err("invalid Engram size");
        }
        let word = |i: usize| u32::from_le_bytes(payload[i..i + 4].try_into().unwrap());
        let narrow = |i| u16::try_from(word(i)).map_err(|_| "Engram field overflow");
        let wide = |i: usize| u64::from_le_bytes(payload[i..i + 8].try_into().unwrap());
        if word(8) != 1 || word(28) != 0 {
            return Err("invalid generation or reserved bytes");
        }
        let reference = Self {
            format: EngramRowFormat::from_wire(narrow(0)?)?,
            buf_id: word(4),
            num_layers: narrow(12)?,
            n_hash_cols: narrow(16)?,
            head_dim: narrow(20)?,
            num_tokens: word(24),
            rows_offset: wide(32),
            rows_byte_len: wide(40),
            mask_offset: wide(48),
            mask_byte_len: wide(56),
        };
        reference.validate()?;
        Ok(reference)
    }

    pub fn decode_tlv(ext: &[u8], id: u16) -> Result<Option<Self>, &'static str> {
        let mut found = None;
        for rec in keel_engine_protocol::ExtReader::new(ext) {
            let rec = rec.map_err(|_| "malformed step extension")?;
            if rec.schema_id == id {
                if found.is_some() {
                    return Err("duplicate Engram reference");
                }
                found = Some(Self::decode_payload(rec.payload)?);
            }
        }
        Ok(found)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use keel_engine_protocol::{ExtWriter, hex_decode};

    fn reference(format: EngramRowFormat) -> StepEngramRef {
        let rows_offset = 0x1122_3344_0000_0000;
        let rows_byte_len = 2 * 65_537 * 16 * format.bytes_per_head(128) as u64;
        StepEngramRef {
            format,
            buf_id: 0x1234_5678,
            num_layers: 2,
            n_hash_cols: 16,
            head_dim: 128,
            num_tokens: 65_537,
            rows_offset,
            rows_byte_len,
            mask_offset: rows_offset + rows_byte_len,
            mask_byte_len: 65_537,
        }
    }

    #[test]
    fn row_formats_match_python_wire_layout() {
        // Python struct "<8I4Q".
        for (format, hex) in [
            (
                EngramRowFormat::PackedFp8E8m0,
                "00000000785634120100000002000000100000008000000001000100000000000000000044332211801080100000000080108010443322110100010000000000",
            ),
            (
                EngramRowFormat::Bf16,
                "01000000785634120100000002000000100000008000000001000100000000000000000044332211002000200000000000200020443322110100010000000000",
            ),
        ] {
            let expected = reference(format);
            let payload = hex_decode(hex).unwrap();
            assert_eq!(expected.encode().as_slice(), payload);
            assert_eq!(StepEngramRef::decode_payload(&payload).unwrap(), expected);
        }
    }

    #[test]
    fn reject_invalid_payload_fields_and_length() {
        let payload = reference(EngramRowFormat::Bf16).encode();
        for (offset, value) in [(0, 2), (8, 2), (28, 2)] {
            let mut invalid = payload;
            invalid[offset] = value;
            assert!(StepEngramRef::decode_payload(&invalid).is_err());
        }
        assert!(StepEngramRef::decode_payload(&payload[..63]).is_err());
        let mut extra = payload.to_vec();
        extra.push(0);
        assert!(StepEngramRef::decode_payload(&extra).is_err());
    }

    #[test]
    fn rejects_inconsistent_or_overflowing_staging_extents() {
        let r = reference(EngramRowFormat::PackedFp8E8m0);
        for bad in [
            StepEngramRef {
                rows_byte_len: r.rows_byte_len - 1,
                ..r
            },
            StepEngramRef {
                mask_byte_len: 0,
                ..r
            },
            StepEngramRef {
                mask_offset: r.mask_offset - 1,
                ..r
            },
            StepEngramRef {
                mask_offset: u64::MAX,
                ..r
            },
            StepEngramRef {
                rows_offset: u64::MAX,
                ..r
            },
            StepEngramRef {
                num_tokens: u32::MAX,
                num_layers: u16::MAX,
                n_hash_cols: u16::MAX,
                ..r
            },
        ] {
            assert!(StepEngramRef::decode_payload(&bad.encode()).is_err());
        }
    }

    #[test]
    fn scan_entire_step_including_unknown_records() {
        let mut writer = ExtWriter::new(usize::MAX);
        writer.push(1, false, &[0]).unwrap();
        assert_eq!(
            StepEngramRef::decode_tlv(writer.as_bytes(), 3).unwrap(),
            None
        );

        let expected = reference(EngramRowFormat::PackedFp8E8m0);
        let start = writer.push(3, true, &expected.encode()).unwrap();
        let next = writer.push(2, false, &[1, 2]).unwrap();
        assert_eq!(next - start, 72);
        let mut ext = writer.into_bytes();
        assert_eq!(StepEngramRef::decode_tlv(&ext, 3).unwrap(), Some(expected));
        *ext.last_mut().unwrap() = 1;
        assert!(StepEngramRef::decode_tlv(&ext, 3).is_err());
    }
}
