//! Assembly of `StepBatch.ext` from the TLV records components push during step assembly.
//!
//! Each step-level record and each member's records are framed with an 8-byte extension header
//! padded to an 8-byte boundary. All records for a given member slot are laid out side by side
//! so `[ext_offset, ext_offset + ext_len)` is itself a valid TLV container.

use std::collections::HashMap;

use crate::planning::StepMember;
use keel_engine_protocol::tlv::{ExtError, ExtWriter, encoded_record_len};

use crate::component::{ComponentError, ExtSink};

pub(crate) struct StepExt {
    step: ExtWriter,
    members: HashMap<u32, ExtWriter>,
    member_bytes: usize,
}

impl StepExt {
    pub(crate) fn new() -> Self {
        Self {
            step: ExtWriter::new(usize::MAX),
            members: HashMap::new(),
            member_bytes: 0,
        }
    }

    /// Lays out the step region and every member slice as TLV records, writes the
    /// `ext_offset` and `ext_len` of each `StepMember` that has records, and returns
    /// the whole container.
    pub(crate) fn finish(self, members: &mut [StepMember]) -> Result<Vec<u8>, ComponentError> {
        let mut out = self.step.into_bytes();
        if self.members.is_empty() {
            return Ok(out);
        }
        let size = out.len() + self.member_bytes;
        if size > u32::MAX as usize {
            return Err(tlv_error(ExtError::CapacityExceeded {
                offset: out.len(),
                required: size,
                capacity: u32::MAX as usize,
            }));
        }
        out.reserve(self.member_bytes);
        for m in members {
            if let Some(records) = self.members.get(&m.slot) {
                m.ext_offset = out.len() as u32;
                m.ext_len = records.len() as u32;
                out.extend_from_slice(records.as_bytes());
            }
        }
        Ok(out)
    }
}

fn tlv_error(e: ExtError) -> ComponentError {
    ComponentError::Host {
        reason: e.to_string(),
    }
}

impl ExtSink for StepExt {
    fn push_step_record(&mut self, schema_id: u16, payload: &[u8]) -> Result<u32, ComponentError> {
        Ok(self
            .step
            .push(schema_id, true, payload)
            .map_err(tlv_error)? as u32)
    }

    fn push_member_record(
        &mut self,
        slot: u32,
        schema_id: u16,
        payload: &[u8],
    ) -> Result<(u32, u32), ComponentError> {
        let offset = self.member_bytes;
        let len = encoded_record_len(payload.len()).ok_or_else(|| ComponentError::Host {
            reason: "record size overflow".into(),
        })?;
        self.members
            .entry(slot)
            .or_insert_with(|| ExtWriter::new(usize::MAX))
            .push(schema_id, true, payload)
            .map_err(tlv_error)?;
        self.member_bytes += len;
        Ok((offset as u32, len as u32))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::planning::InputSource;
    const MEDIA_EXT_MAGIC: u16 = 2;
    const PREFILL_EXT_MAGIC: u16 = 3;
    const PREFILL_EXT_BYTES: usize = 36;
    use keel_engine_protocol::tlv::ExtReader;

    fn member(slot: u32) -> StepMember {
        StepMember {
            slot,
            input_source: InputSource::Tokens,
            spec_width: 0,
            position: 0,
            flags: 0,
            tokens_offset: 0,
            tokens_len: 1,
            ext_offset: 0,
            ext_len: 0,
        }
    }

    #[test]
    fn tlv_layout_wraps_each_record_and_keeps_member_records_contiguous() {
        let mut ext = StepExt::new();
        let step_magic = 1;
        let step_rec = [7u8; 56];
        ext.push_step_record(step_magic, &step_rec)
            .expect("step record");

        let kmed = vec![0u8; 36];

        let kpf1 = vec![0u8; PREFILL_EXT_BYTES];

        ext.push_member_record(1, MEDIA_EXT_MAGIC, &kmed)
            .expect("kmed");
        ext.push_member_record(2, MEDIA_EXT_MAGIC, &kmed).unwrap();
        ext.push_member_record(1, PREFILL_EXT_MAGIC, &kpf1)
            .expect("kpf1");

        let mut members = [member(0), member(1), member(2)];
        let bytes = ext.finish(&mut members).expect("finish");

        assert_eq!(bytes.len() % 8, 0);
        assert_eq!(
            members[0].ext_len, 0,
            "slot without records is left untouched"
        );
        let slice = &bytes
            [members[1].ext_offset as usize..(members[1].ext_offset + members[1].ext_len) as usize];
        let records: Vec<(u16, usize)> = ExtReader::new(slice)
            .map(|r| {
                let r = r.expect("valid record");
                (r.schema_id, r.payload.len())
            })
            .collect();
        assert_eq!(
            records,
            vec![
                (MEDIA_EXT_MAGIC, 36),
                (PREFILL_EXT_MAGIC, PREFILL_EXT_BYTES)
            ]
        );
        assert_eq!(
            members[2].ext_offset,
            members[1].ext_offset + members[1].ext_len
        );
        assert_eq!(
            members[2].ext_offset + members[2].ext_len,
            bytes.len() as u32
        );
        let step_records: Vec<u16> = ExtReader::new(&bytes[..members[1].ext_offset as usize])
            .map(|r| r.expect("valid step record").schema_id)
            .collect();
        assert_eq!(step_records, vec![step_magic]);
    }
}
