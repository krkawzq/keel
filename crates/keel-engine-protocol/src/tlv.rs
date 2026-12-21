//! Unified 8-byte aligned extension record envelope (`schema_id:u16, flags:u16, payload_bytes:u32`)
//! and `Select`-negotiated `ExtensionRegistry`.

use std::collections::{HashMap, HashSet};

use thiserror::Error;

use crate::protocol::{
    ExtensionBinding, ExtensionCardinality, ExtensionDescriptor, ExtensionDirection,
    ExtensionScope, OpenError,
};
use crate::schema_constants::{EXT_ALIGN, EXT_FLAG_REQUIRED, EXT_HDR_BYTES};

const MAX_RECORDS: usize = u16::MAX as usize;
const WIRE_MAX_BYTES: usize = u32::MAX as usize;

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ExtError {
    #[error(
        "ext record at offset {offset}: truncated header ({available} bytes, need {EXT_HDR_BYTES})"
    )]
    TruncatedHeader { offset: usize, available: usize },
    #[error("ext record at offset {offset}: schema_id must be non-zero")]
    ZeroSchemaId { offset: usize },
    #[error("ext record at offset {offset}: unsupported flags {flags:#06x}")]
    InvalidFlags { offset: usize, flags: u16 },
    #[error("ext record at offset {offset}: payload_bytes {len} exceeds remaining {available}")]
    LengthOutOfBounds {
        offset: usize,
        len: u32,
        available: usize,
    },
    #[error(
        "ext record at offset {offset}: truncated padding (need end {required_end}, have {available})"
    )]
    TruncatedPadding {
        offset: usize,
        required_end: usize,
        available: usize,
    },
    #[error("ext record at offset {offset}: non-zero padding byte at position {position}")]
    NonZeroPadding { offset: usize, position: usize },
    #[error("ext record at offset {offset}: unknown required schema_id {schema_id}")]
    UnknownRequired { offset: usize, schema_id: u16 },
    #[error("ext record at offset {offset}: schema_id {schema_id} invalid for scope {expected:?}")]
    WrongScope {
        offset: usize,
        schema_id: u16,
        expected: ExtensionScope,
    },
    #[error(
        "ext record at offset {offset}: schema_id {schema_id} invalid for direction {expected:?}"
    )]
    WrongDirection {
        offset: usize,
        schema_id: u16,
        expected: ExtensionDirection,
    },
    #[error("ext record at offset {offset}: duplicate singleton schema_id {schema_id}")]
    DuplicateSingleton { offset: usize, schema_id: u16 },
    #[error("ext record at offset {offset}: schema_id {schema_id} conflicting required flag")]
    ConflictingRequiredFlag { offset: usize, schema_id: u16 },
    #[error(
        "ext record at offset {offset}: schema_id {schema_id} payload {len} exceeds limit {limit}"
    )]
    PayloadExceedsLimit {
        offset: usize,
        schema_id: u16,
        len: u32,
        limit: u32,
    },
    #[error("ext slice range invalid: {0}")]
    InvalidSliceRange(&'static str),
    #[error("ext writer: container capacity {capacity} exceeded (needed {required})")]
    CapacityExceeded {
        offset: usize,
        required: usize,
        capacity: usize,
    },
    #[error("ext writer: payload length {len} exceeds u32")]
    PayloadTooLarge { len: usize },
}

/// Wire size of one extension record (8-byte header + payload + zero pad to 8).
pub fn encoded_record_len(payload_len: usize) -> Option<usize> {
    EXT_HDR_BYTES
        .checked_add(payload_len)?
        .checked_next_multiple_of(EXT_ALIGN)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExtWriter {
    buf: Vec<u8>,
    capacity: usize,
    records: usize,
}

impl ExtWriter {
    pub fn new(capacity: usize) -> Self {
        Self {
            buf: Vec::new(),
            records: 0,
            capacity: capacity.min(WIRE_MAX_BYTES),
        }
    }

    pub fn push(
        &mut self,
        schema_id: u16,
        required: bool,
        payload: &[u8],
    ) -> Result<usize, ExtError> {
        if self.records >= MAX_RECORDS {
            return Err(ExtError::InvalidSliceRange("too many extension records"));
        }
        if schema_id == 0 {
            return Err(ExtError::ZeroSchemaId {
                offset: self.buf.len(),
            });
        }
        let len = u32::try_from(payload.len())
            .map_err(|_| ExtError::PayloadTooLarge { len: payload.len() })?;
        let offset = self.buf.len();
        let rec_len = encoded_record_len(payload.len())
            .ok_or(ExtError::PayloadTooLarge { len: payload.len() })?;
        let required_end = offset
            .checked_add(rec_len)
            .ok_or(ExtError::CapacityExceeded {
                offset,
                required: usize::MAX,
                capacity: self.capacity,
            })?;
        if required_end > self.capacity {
            return Err(ExtError::CapacityExceeded {
                offset,
                required: required_end,
                capacity: self.capacity,
            });
        }
        let flags = if required { EXT_FLAG_REQUIRED } else { 0 };
        self.buf.reserve(rec_len);
        self.buf.extend_from_slice(&schema_id.to_le_bytes());
        self.buf.extend_from_slice(&flags.to_le_bytes());
        self.buf.extend_from_slice(&len.to_le_bytes());
        self.buf.extend_from_slice(payload);
        self.buf.resize(required_end, 0);
        self.records += 1;
        Ok(offset)
    }

    pub fn len(&self) -> usize {
        self.buf.len()
    }

    pub fn is_empty(&self) -> bool {
        self.buf.is_empty()
    }

    pub fn as_bytes(&self) -> &[u8] {
        &self.buf
    }

    pub fn into_bytes(self) -> Vec<u8> {
        self.buf
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExtRecord<'a> {
    pub schema_id: u16,
    pub required: bool,
    pub offset: usize,
    pub payload: &'a [u8],
}

#[derive(Debug, Clone)]
pub struct ExtReader<'a> {
    buf: &'a [u8],
    pos: usize,
    done: bool,
}

impl<'a> ExtReader<'a> {
    pub fn new(buf: &'a [u8]) -> Self {
        Self {
            buf,
            pos: 0,
            done: false,
        }
    }
}

impl<'a> Iterator for ExtReader<'a> {
    type Item = Result<ExtRecord<'a>, ExtError>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.done || self.pos == self.buf.len() {
            return None;
        }
        match parse_record(self.buf, self.pos) {
            Ok((rec, next)) => {
                self.pos = next;
                Some(Ok(rec))
            }
            Err(err) => {
                self.done = true;
                Some(Err(err))
            }
        }
    }
}

fn parse_record(buf: &[u8], offset: usize) -> Result<(ExtRecord<'_>, usize), ExtError> {
    let available = buf.len() - offset;
    if available < EXT_HDR_BYTES {
        return Err(ExtError::TruncatedHeader { offset, available });
    }
    let schema_id = u16::from_le_bytes([buf[offset], buf[offset + 1]]);
    let flags = u16::from_le_bytes([buf[offset + 2], buf[offset + 3]]);
    let payload_bytes = u32::from_le_bytes([
        buf[offset + 4],
        buf[offset + 5],
        buf[offset + 6],
        buf[offset + 7],
    ]);
    if schema_id == 0 {
        return Err(ExtError::ZeroSchemaId { offset });
    }
    if (flags & !EXT_FLAG_REQUIRED) != 0 {
        return Err(ExtError::InvalidFlags { offset, flags });
    }
    let payload_start = offset + EXT_HDR_BYTES;
    let body_avail = buf.len() - payload_start;
    let plen = payload_bytes as usize;
    if plen > body_avail {
        return Err(ExtError::LengthOutOfBounds {
            offset,
            len: payload_bytes,
            available: body_avail,
        });
    }
    let payload_end = payload_start + plen;
    let rec_len = encoded_record_len(plen).ok_or(ExtError::LengthOutOfBounds {
        offset,
        len: payload_bytes,
        available: body_avail,
    })?;
    let record_end = offset
        .checked_add(rec_len)
        .ok_or(ExtError::TruncatedPadding {
            offset,
            required_end: usize::MAX,
            available: buf.len(),
        })?;
    if record_end > buf.len() {
        return Err(ExtError::TruncatedPadding {
            offset,
            required_end: record_end,
            available: buf.len(),
        });
    }
    if let Some(rel) = buf[payload_end..record_end].iter().position(|&b| b != 0) {
        return Err(ExtError::NonZeroPadding {
            offset,
            position: payload_end + rel,
        });
    }
    Ok((
        ExtRecord {
            schema_id,
            required: (flags & EXT_FLAG_REQUIRED) != 0,
            offset,
            payload: &buf[payload_start..payload_end],
        },
        record_end,
    ))
}

/// Validates framing, alignment, and zero-padding of a standalone extension container.
pub fn validate_ext_container_framing(buf: &[u8]) -> Result<(), ExtError> {
    if !buf.len().is_multiple_of(EXT_ALIGN) {
        return Err(ExtError::TruncatedPadding {
            offset: buf.len() - (buf.len() % EXT_ALIGN),
            required_end: buf.len().next_multiple_of(EXT_ALIGN),
            available: buf.len(),
        });
    }
    for (idx, rec) in ExtReader::new(buf).enumerate() {
        if idx >= MAX_RECORDS {
            return Err(ExtError::InvalidSliceRange("too many extension records"));
        }
        rec?;
    }
    Ok(())
}

/// Enforces disjoint, exhaustive 8-byte-aligned ranges for step and member extensions:
/// `[0, step_ext_bytes)` plus all non-empty member `(offset, len)` ranges must partition
/// `[0, total_len)` with zero gaps and zero overlaps.
pub fn validate_disjoint_exhaustive_ranges(
    total_len: usize,
    step_ext_bytes: usize,
    member_ranges: &[(usize, usize)],
) -> Result<(), ExtError> {
    if !total_len.is_multiple_of(EXT_ALIGN) || !step_ext_bytes.is_multiple_of(EXT_ALIGN) {
        return Err(ExtError::InvalidSliceRange(
            "step/total ext lengths must be 8-byte aligned",
        ));
    }
    if step_ext_bytes > total_len {
        return Err(ExtError::InvalidSliceRange(
            "step_ext_bytes exceeds total_ext_bytes",
        ));
    }
    let mut intervals: Vec<(usize, usize)> = Vec::with_capacity(member_ranges.len() + 1);
    if step_ext_bytes > 0 {
        intervals.push((0, step_ext_bytes));
    }
    for &(off, len) in member_ranges {
        if !off.is_multiple_of(EXT_ALIGN) || !len.is_multiple_of(EXT_ALIGN) {
            return Err(ExtError::InvalidSliceRange(
                "member ext_offset and ext_len must be 8-byte aligned",
            ));
        }
        let end = off
            .checked_add(len)
            .ok_or(ExtError::InvalidSliceRange("member ext range overflow"))?;
        if end > total_len {
            return Err(ExtError::InvalidSliceRange(
                "member ext range exceeds total_ext_bytes",
            ));
        }
        if len > 0 {
            if off < step_ext_bytes {
                return Err(ExtError::InvalidSliceRange(
                    "member ext range overlaps step_ext prefix",
                ));
            }
            intervals.push((off, end));
        }
    }
    intervals.sort_unstable();
    let mut cursor = 0usize;
    for (start, end) in intervals {
        if start < cursor {
            return Err(ExtError::InvalidSliceRange("overlapping ext ranges"));
        }
        if start > cursor {
            return Err(ExtError::InvalidSliceRange(
                "gap in ext ranges (not exhaustive)",
            ));
        }
        cursor = end;
    }
    if cursor != total_len {
        return Err(ExtError::InvalidSliceRange(
            "ext ranges do not cover total_ext_bytes",
        ));
    }
    Ok(())
}

/// Session-scoped registry built from `Select` bindings.
#[derive(Debug, Clone, Default)]
pub struct ExtensionRegistry {
    by_id: HashMap<u16, ExtensionDescriptor>,
    by_name: HashMap<(String, String, ExtensionScope, ExtensionDirection), u16>,
}

impl ExtensionRegistry {
    /// Assign dense nonzero IDs `1..=N` from a list of selected descriptors.
    pub fn assign(descriptors: &[ExtensionDescriptor]) -> Result<Vec<ExtensionBinding>, OpenError> {
        let mut out = Vec::with_capacity(descriptors.len());
        for (idx, desc) in descriptors.iter().enumerate() {
            let id = u16::try_from(idx + 1)
                .map_err(|_| OpenError::Invalid("too many extensions (exceeds u16::MAX)".into()))?;
            out.push(ExtensionBinding {
                schema_id: id,
                descriptor: desc.clone(),
            });
        }
        Self::from_bindings(&out)?;
        Ok(out)
    }

    pub fn from_bindings(bindings: &[ExtensionBinding]) -> Result<Self, OpenError> {
        let mut reg = Self::default();
        for (idx, b) in bindings.iter().enumerate() {
            b.descriptor.validate()?;
            let expected_id = u16::try_from(idx + 1)
                .map_err(|_| OpenError::Invalid("too many extension bindings".into()))?;
            if b.schema_id == 0 || b.schema_id != expected_id {
                return Err(OpenError::Invalid(format!(
                    "extension schema_ids must be dense starting at 1 (got {} at index {idx})",
                    b.schema_id
                )));
            }
            let (ns, name, scope, direction) = b.descriptor.instance_key();
            let name_key = (ns.into(), name.into(), scope, direction);
            let conflict = match direction {
                ExtensionDirection::Bidirectional => [
                    ExtensionDirection::EngineToNode,
                    ExtensionDirection::NodeToEngine,
                ]
                .into_iter()
                .any(|dir| reg.lookup(ns, name, scope, dir).is_some()),
                _ => reg.lookup(ns, name, scope, direction).is_some(),
            };
            if conflict || reg.by_name.insert(name_key, b.schema_id).is_some() {
                return Err(OpenError::Invalid(format!(
                    "ambiguous extension binding for {}.{}",
                    b.descriptor.namespace, b.descriptor.name
                )));
            }
            reg.by_id.insert(b.schema_id, b.descriptor.clone());
        }
        Ok(reg)
    }

    pub fn get(&self, schema_id: u16) -> Option<&ExtensionDescriptor> {
        self.by_id.get(&schema_id)
    }

    pub fn lookup(
        &self,
        namespace: &str,
        name: &str,
        scope: ExtensionScope,
        direction: ExtensionDirection,
    ) -> Option<u16> {
        let find = |dir| {
            self.by_name
                .get(&(namespace.to_owned(), name.to_owned(), scope, dir))
                .copied()
        };
        find(direction).or_else(|| find(ExtensionDirection::Bidirectional))
    }

    /// Validates every record in `buf` against this session's negotiated registry, returning
    /// known records (skipping unknown optional records after framing validation).
    pub fn validate_container<'a>(
        &self,
        buf: &'a [u8],
        scope: ExtensionScope,
        direction: ExtensionDirection,
    ) -> Result<Vec<ExtRecord<'a>>, ExtError> {
        if buf.len() > WIRE_MAX_BYTES {
            return Err(ExtError::InvalidSliceRange(
                "container exceeds wire byte limit",
            ));
        }
        let mut seen_singletons = HashSet::new();
        let mut known = Vec::new();
        for (idx, rec) in ExtReader::new(buf).enumerate() {
            if idx >= MAX_RECORDS {
                return Err(ExtError::InvalidSliceRange("too many extension records"));
            }
            let rec = rec?;
            let Some(desc) = self.by_id.get(&rec.schema_id) else {
                if rec.required {
                    return Err(ExtError::UnknownRequired {
                        offset: rec.offset,
                        schema_id: rec.schema_id,
                    });
                }
                continue;
            };
            if desc.scope != scope {
                return Err(ExtError::WrongScope {
                    offset: rec.offset,
                    schema_id: rec.schema_id,
                    expected: scope,
                });
            }
            let dir_ok =
                desc.direction == direction || desc.direction == ExtensionDirection::Bidirectional;
            if !dir_ok {
                return Err(ExtError::WrongDirection {
                    offset: rec.offset,
                    schema_id: rec.schema_id,
                    expected: direction,
                });
            }
            if desc.required != rec.required {
                return Err(ExtError::ConflictingRequiredFlag {
                    offset: rec.offset,
                    schema_id: rec.schema_id,
                });
            }
            if rec.payload.len() > desc.max_bytes as usize {
                return Err(ExtError::PayloadExceedsLimit {
                    offset: rec.offset,
                    schema_id: rec.schema_id,
                    len: rec.payload.len() as u32,
                    limit: desc.max_bytes,
                });
            }
            if desc.cardinality == ExtensionCardinality::Singleton
                && !seen_singletons.insert(rec.schema_id)
            {
                return Err(ExtError::DuplicateSingleton {
                    offset: rec.offset,
                    schema_id: rec.schema_id,
                });
            }
            known.push(rec);
        }
        Ok(known)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ext::std_extension_descriptors;

    #[test]
    fn ext_envelope_roundtrip_and_rejection_cases() {
        let mut w = ExtWriter::new(1024);
        let o0 = w.push(1, true, &[1, 2, 3]).unwrap();
        let o1 = w.push(2, false, &[0xaa; 8]).unwrap();
        assert_eq!((o0, o1, w.len()), (0, 16, 32));
        let bytes = w.into_bytes();

        let recs: Vec<_> = ExtReader::new(&bytes).collect::<Result<_, _>>().unwrap();
        assert_eq!(recs.len(), 2);
        assert_eq!(recs[0].schema_id, 1);
        assert!(recs[0].required);
        assert_eq!(recs[0].payload, &[1, 2, 3]);
        assert_eq!(recs[1].schema_id, 2);
        assert!(!recs[1].required);

        // Non-zero padding rejected.
        let mut bad_pad = bytes.clone();
        bad_pad[11] = 1;
        assert!(matches!(
            validate_ext_container_framing(&bad_pad),
            Err(ExtError::NonZeroPadding {
                offset: 0,
                position: 11
            })
        ));

        // Unknown flags bit rejected.
        let mut bad_flags = bytes.clone();
        bad_flags[2] = 0x02;
        assert!(matches!(
            validate_ext_container_framing(&bad_flags),
            Err(ExtError::InvalidFlags {
                offset: 0,
                flags: 2
            })
        ));

        // Zero schema_id rejected.
        let mut zero_id = bytes.clone();
        zero_id[0] = 0;
        zero_id[1] = 0;
        assert!(matches!(
            validate_ext_container_framing(&zero_id),
            Err(ExtError::ZeroSchemaId { offset: 0 })
        ));
    }

    #[test]
    fn registry_enforces_scope_singleton_required_and_unknown_optional() {
        let descs = std_extension_descriptors();
        let bindings = ExtensionRegistry::assign(&descs).unwrap();
        let reg = ExtensionRegistry::from_bindings(&bindings).unwrap();

        let pen_id = reg
            .lookup(
                "std",
                "penalties",
                ExtensionScope::Generation,
                ExtensionDirection::NodeToEngine,
            )
            .unwrap();

        // Unknown optional skipped; unknown required rejected.
        let mut w = ExtWriter::new(256);
        w.push(999, false, &[1, 2]).unwrap();
        let ok = reg
            .validate_container(
                w.as_bytes(),
                ExtensionScope::Generation,
                ExtensionDirection::NodeToEngine,
            )
            .unwrap();
        assert!(ok.is_empty());

        let mut w_req = ExtWriter::new(256);
        w_req.push(999, true, &[1, 2]).unwrap();
        assert!(matches!(
            reg.validate_container(
                w_req.as_bytes(),
                ExtensionScope::Generation,
                ExtensionDirection::NodeToEngine,
            ),
            Err(ExtError::UnknownRequired { schema_id: 999, .. })
        ));

        // Wrong scope rejected.
        let mut w_scope = ExtWriter::new(256);
        w_scope.push(pen_id, true, &[0; 16]).unwrap();
        assert!(matches!(
            reg.validate_container(
                w_scope.as_bytes(),
                ExtensionScope::Member,
                ExtensionDirection::NodeToEngine,
            ),
            Err(ExtError::WrongScope { .. })
        ));

        // Conflicting required flag rejected (std.penalties is required=true).
        let mut w_conf = ExtWriter::new(256);
        w_conf.push(pen_id, false, &[0; 16]).unwrap();
        assert!(matches!(
            reg.validate_container(
                w_conf.as_bytes(),
                ExtensionScope::Generation,
                ExtensionDirection::NodeToEngine,
            ),
            Err(ExtError::ConflictingRequiredFlag { .. })
        ));

        // Duplicate singleton rejected.
        let mut w_dup = ExtWriter::new(256);
        w_dup.push(pen_id, true, &[0; 16]).unwrap();
        w_dup.push(pen_id, true, &[0; 16]).unwrap();
        assert!(matches!(
            reg.validate_container(
                w_dup.as_bytes(),
                ExtensionScope::Generation,
                ExtensionDirection::NodeToEngine,
            ),
            Err(ExtError::DuplicateSingleton { .. })
        ));
    }

    #[test]
    fn disjoint_exhaustive_slice_checks() {
        assert!(validate_disjoint_exhaustive_ranges(48, 16, &[(16, 16), (32, 16)]).is_ok());
        assert!(validate_disjoint_exhaustive_ranges(48, 16, &[(32, 16), (16, 16), (0, 0)]).is_ok());
        // Overlap
        assert!(validate_disjoint_exhaustive_ranges(48, 16, &[(16, 24), (32, 16)]).is_err());
        // Gap
        assert!(validate_disjoint_exhaustive_ranges(48, 16, &[(24, 24)]).is_err());
        // Unaligned
        assert!(validate_disjoint_exhaustive_ranges(48, 16, &[(16, 12), (28, 20)]).is_err());
    }
}
