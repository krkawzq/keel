//! Model extension payloads carried by the negotiated engine registry.
use keel_engine_protocol::{
    ExtensionCardinality, ExtensionDescriptor, ExtensionDirection, ExtensionScope,
};
use serde::{Deserialize, Serialize};

pub const DEEPSEEK_V41_FRONTIER_RESTORE_VERSION: u32 = 1;
pub const DEEPSEEK_V41_FRONTIER_RESTORE_BYTES: usize = 96;
pub const DEEPSEEK_V41_FRONTIER_RESTORE_LAYOUT: &str = "<IIQQQQQQQQQQII:version,flags,source_position,restore_cursor,protected_end,late_from,early_begin,early_end,late_begin,late_end,draft_begin,draft_end,pending_c2_mask,selected_groups_mask";
pub const DEEPSEEK_V41_FRONTIER_RESTORE_DIGEST: &str =
    "40fdb8ad5718d81f09f4bc32b862dd77b54f431fcee2ef62bad70c75fbe01372";

pub const DEEPSEEK_V41_FRONTIER_FLAG_IS_HANDOFF: u32 = 1 << 0;
pub const DEEPSEEK_V41_FRONTIER_FLAG_HAS_PENDING_C2_MASK: u32 = 1 << 1;
pub const DEEPSEEK_V41_FRONTIER_FLAG_DROP_LATE_DRAFT: u32 = 1 << 2;
pub const DEEPSEEK_V41_FRONTIER_FLAG_HAS_PRIVATE_TAIL: u32 = 1 << 3;
pub const DEEPSEEK_V41_FRONTIER_KNOWN_FLAGS: u32 = DEEPSEEK_V41_FRONTIER_FLAG_IS_HANDOFF
    | DEEPSEEK_V41_FRONTIER_FLAG_HAS_PENDING_C2_MASK
    | DEEPSEEK_V41_FRONTIER_FLAG_DROP_LATE_DRAFT
    | DEEPSEEK_V41_FRONTIER_FLAG_HAS_PRIVATE_TAIL;

pub const DEEPSEEK_V41_FRONTIER_GROUP_EARLY: u32 = 1 << 0;
pub const DEEPSEEK_V41_FRONTIER_GROUP_LATE: u32 = 1 << 1;
pub const DEEPSEEK_V41_FRONTIER_GROUP_DRAFT: u32 = 1 << 2;
pub const DEEPSEEK_V41_FRONTIER_KNOWN_GROUPS: u32 = DEEPSEEK_V41_FRONTIER_GROUP_EARLY
    | DEEPSEEK_V41_FRONTIER_GROUP_LATE
    | DEEPSEEK_V41_FRONTIER_GROUP_DRAFT;

/// Returns the canonical `ExtensionDescriptor` for `vendor.deepseek_v41.frontier_restore`.
pub fn deepseek_v41_frontier_restore_descriptor() -> ExtensionDescriptor {
    let digest = keel_engine_protocol::sha256_hex(
        format!(
            "vendor.deepseek_v41.frontier_restore:restore:{DEEPSEEK_V41_FRONTIER_RESTORE_LAYOUT}"
        )
        .as_bytes(),
    );
    debug_assert_eq!(digest, DEEPSEEK_V41_FRONTIER_RESTORE_DIGEST);
    ExtensionDescriptor {
        namespace: "vendor.deepseek_v41".to_owned(),
        name: "frontier_restore".to_owned(),
        schema_digest: digest,
        scope: ExtensionScope::Restore,
        direction: ExtensionDirection::NodeToEngine,
        cardinality: ExtensionCardinality::Singleton,
        required: true,
        max_bytes: DEEPSEEK_V41_FRONTIER_RESTORE_BYTES as u32,
        control_mutating: false,
        control_fd_arity: (0, 0),
    }
}

/// Fixed 96-byte little-endian payload for `vendor.deepseek_v41.frontier_restore`.
///
/// Wire layout matches `keel_deepseek_v41_frontier_restore_v1_t` in `include/keel_deepseek_v41_ext.h`
/// and Python `struct.Struct("<IIQQQQQQQQQQII")` byte-for-byte.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeepSeekV41FrontierRestore {
    pub version: u32,
    pub flags: u32,
    pub source_position: u64,
    pub restore_cursor: u64,
    pub protected_end: u64,
    pub late_from: u64,
    pub early_begin: u64,
    pub early_end: u64,
    pub late_begin: u64,
    pub late_end: u64,
    pub draft_begin: u64,
    pub draft_end: u64,
    pub pending_c2_mask: u32,
    pub selected_groups_mask: u32,
}

/// Constraints the engine derives from its active model and speculation mode.
#[derive(Clone, Copy, Debug)]
pub struct FrontierLimits {
    pub sliding_window: u64,
    pub expected_c2_mask: u32,
    pub has_draft: bool,
}

impl DeepSeekV41FrontierRestore {
    pub fn is_handoff(&self) -> bool {
        self.flags & DEEPSEEK_V41_FRONTIER_FLAG_IS_HANDOFF != 0
    }

    pub fn has_pending_c2(&self) -> bool {
        self.flags & DEEPSEEK_V41_FRONTIER_FLAG_HAS_PENDING_C2_MASK != 0
    }

    pub fn drop_late_draft(&self) -> bool {
        self.flags & DEEPSEEK_V41_FRONTIER_FLAG_DROP_LATE_DRAFT != 0
    }

    pub fn has_private_tail(&self) -> bool {
        self.flags & DEEPSEEK_V41_FRONTIER_FLAG_HAS_PRIVATE_TAIL != 0
    }

    /// Structural validation independent of outer `Restore` fields.
    pub fn validate_basic(&self) -> Result<(), &'static str> {
        if self.version != DEEPSEEK_V41_FRONTIER_RESTORE_VERSION {
            return Err("vendor.deepseek_v41.frontier_restore unsupported version");
        }
        if self.flags & !DEEPSEEK_V41_FRONTIER_KNOWN_FLAGS != 0 {
            return Err("vendor.deepseek_v41.frontier_restore unknown flags");
        }
        if self.selected_groups_mask & !DEEPSEEK_V41_FRONTIER_KNOWN_GROUPS != 0 {
            return Err("vendor.deepseek_v41.frontier_restore unknown selected_groups_mask");
        }
        if self.early_begin > self.early_end
            || self.late_begin > self.late_end
            || self.draft_begin > self.draft_end
        {
            return Err("vendor.deepseek_v41.frontier_restore inverted group range");
        }
        if self.has_private_tail() != (self.restore_cursor > self.protected_end) {
            return Err("vendor.deepseek_v41.frontier_restore private tail flag mismatch");
        }
        if self.has_pending_c2() {
            if self.restore_cursor.is_multiple_of(2) || self.pending_c2_mask == 0 {
                return Err("vendor.deepseek_v41.frontier_restore invalid pending_c2_mask");
            }
            if self.restore_cursor != self.source_position {
                return Err(
                    "vendor.deepseek_v41.frontier_restore pending C2 requires cursor == source_position",
                );
            }
        } else if self.pending_c2_mask != 0 {
            return Err(
                "vendor.deepseek_v41.frontier_restore non-zero pending_c2_mask without flag",
            );
        }
        if self.is_handoff() {
            if self.drop_late_draft() {
                return Err("vendor.deepseek_v41.frontier_restore handoff cannot drop Late/Draft");
            }
            if self.source_position != self.restore_cursor {
                return Err(
                    "vendor.deepseek_v41.frontier_restore handoff requires source_position == cursor",
                );
            }
            for (beg, end, bit) in [
                (
                    self.early_begin,
                    self.early_end,
                    DEEPSEEK_V41_FRONTIER_GROUP_EARLY,
                ),
                (
                    self.late_begin,
                    self.late_end,
                    DEEPSEEK_V41_FRONTIER_GROUP_LATE,
                ),
                (
                    self.draft_begin,
                    self.draft_end,
                    DEEPSEEK_V41_FRONTIER_GROUP_DRAFT,
                ),
            ] {
                if end > self.restore_cursor {
                    return Err(
                        "vendor.deepseek_v41.frontier_restore handoff interval exceeds cursor",
                    );
                }
                if beg < end {
                    if end != self.restore_cursor || self.selected_groups_mask & bit == 0 {
                        return Err("vendor.deepseek_v41.frontier_restore handoff group mismatch");
                    }
                } else if self.selected_groups_mask & bit != 0 {
                    return Err("vendor.deepseek_v41.frontier_restore empty group marked selected");
                }
            }
        } else {
            if self.late_from < self.restore_cursor {
                return Err("vendor.deepseek_v41.frontier_restore late_from precedes cursor");
            }
            if self.drop_late_draft()
                && (self.selected_groups_mask
                    & (DEEPSEEK_V41_FRONTIER_GROUP_LATE | DEEPSEEK_V41_FRONTIER_GROUP_DRAFT)
                    != 0
                    || self.late_begin != self.late_from
                    || self.late_end != self.late_from
                    || self.draft_begin != self.late_from
                    || self.draft_end != self.late_from)
            {
                return Err(
                    "vendor.deepseek_v41.frontier_restore dropped Late/Draft must be empty at late_from",
                );
            }
            for (beg, end, bit, allow_late_anchor) in [
                (
                    self.early_begin,
                    self.early_end,
                    DEEPSEEK_V41_FRONTIER_GROUP_EARLY,
                    false,
                ),
                (
                    self.late_begin,
                    self.late_end,
                    DEEPSEEK_V41_FRONTIER_GROUP_LATE,
                    true,
                ),
                (
                    self.draft_begin,
                    self.draft_end,
                    DEEPSEEK_V41_FRONTIER_GROUP_DRAFT,
                    true,
                ),
            ] {
                if beg < end {
                    if end != self.restore_cursor || self.selected_groups_mask & bit == 0 {
                        return Err(
                            "vendor.deepseek_v41.frontier_restore non-empty group must end at cursor",
                        );
                    }
                } else {
                    if self.selected_groups_mask & bit != 0 {
                        return Err(
                            "vendor.deepseek_v41.frontier_restore empty group marked selected",
                        );
                    }
                    let valid_anchor =
                        beg == self.restore_cursor || (allow_late_anchor && beg == self.late_from);
                    if !valid_anchor {
                        return Err(
                            "vendor.deepseek_v41.frontier_restore invalid empty group anchor",
                        );
                    }
                }
            }
        }
        Ok(())
    }

    /// Context-aware validation against the outer `SlotOp::Restore` parameters.
    pub fn validate_for_restore(
        &self,
        prompt_len: u64,
        cursor_c: u64,
        protected_r: u64,
        handoff: bool,
        has_snapshot: bool,
        limits: FrontierLimits,
    ) -> Result<(), &'static str> {
        self.validate_basic()?;
        let FrontierLimits {
            sliding_window,
            expected_c2_mask,
            has_draft,
        } = limits;
        if !has_draft && self.selected_groups_mask & DEEPSEEK_V41_FRONTIER_GROUP_DRAFT != 0 {
            return Err(
                "vendor.deepseek_v41.frontier_restore selects Draft group when draft is disabled",
            );
        }
        if self.restore_cursor != cursor_c || self.protected_end != protected_r {
            return Err(
                "vendor.deepseek_v41.frontier_restore cursor/protected mismatch with RestoreOp",
            );
        }
        if self.is_handoff() != handoff {
            return Err(
                "vendor.deepseek_v41.frontier_restore handoff flag mismatch with RestoreOp",
            );
        }
        if has_snapshot {
            if self.restore_cursor > self.source_position {
                return Err(
                    "vendor.deepseek_v41.frontier_restore restore_cursor exceeds source_position",
                );
            }
        } else if self.selected_groups_mask != 0 || self.has_pending_c2() {
            return Err(
                "vendor.deepseek_v41.frontier_restore selects frontier state without snapshot",
            );
        }
        if !handoff {
            if prompt_len == 0 || cursor_c >= prompt_len {
                return Err("vendor.deepseek_v41.frontier_restore violates new-request P-1 rule");
            }
            if self.late_from > prompt_len {
                return Err("vendor.deepseek_v41.frontier_restore late_from exceeds prompt_len");
            }
        } else if cursor_c != prompt_len || self.late_from != cursor_c {
            return Err("vendor.deepseek_v41.frontier_restore handoff must resume the prompt cut");
        }
        if expected_c2_mask != 0
            && cursor_c % 2 == 1
            && (!self.has_pending_c2() || self.pending_c2_mask != expected_c2_mask)
        {
            return Err(
                "vendor.deepseek_v41.frontier_restore odd cursor requires complete pending C2",
            );
        }
        if sliding_window > 0 {
            for (beg, end) in [
                (self.early_begin, self.early_end),
                (self.late_begin, self.late_end),
                (self.draft_begin, self.draft_end),
            ] {
                if end - beg > sliding_window {
                    return Err(
                        "vendor.deepseek_v41.frontier_restore group interval exceeds sliding_window",
                    );
                }
            }
        }
        Ok(())
    }

    pub fn encode(&self) -> Result<[u8; DEEPSEEK_V41_FRONTIER_RESTORE_BYTES], &'static str> {
        self.validate_basic()?;
        let mut out = [0u8; DEEPSEEK_V41_FRONTIER_RESTORE_BYTES];
        out[0..4].copy_from_slice(&self.version.to_le_bytes());
        out[4..8].copy_from_slice(&self.flags.to_le_bytes());
        out[8..16].copy_from_slice(&self.source_position.to_le_bytes());
        out[16..24].copy_from_slice(&self.restore_cursor.to_le_bytes());
        out[24..32].copy_from_slice(&self.protected_end.to_le_bytes());
        out[32..40].copy_from_slice(&self.late_from.to_le_bytes());
        out[40..48].copy_from_slice(&self.early_begin.to_le_bytes());
        out[48..56].copy_from_slice(&self.early_end.to_le_bytes());
        out[56..64].copy_from_slice(&self.late_begin.to_le_bytes());
        out[64..72].copy_from_slice(&self.late_end.to_le_bytes());
        out[72..80].copy_from_slice(&self.draft_begin.to_le_bytes());
        out[80..88].copy_from_slice(&self.draft_end.to_le_bytes());
        out[88..92].copy_from_slice(&self.pending_c2_mask.to_le_bytes());
        out[92..96].copy_from_slice(&self.selected_groups_mask.to_le_bytes());
        Ok(out)
    }

    pub fn decode(buf: &[u8]) -> Result<Self, &'static str> {
        if buf.len() != DEEPSEEK_V41_FRONTIER_RESTORE_BYTES {
            return Err("vendor.deepseek_v41.frontier_restore invalid byte length");
        }
        let val = Self {
            version: u32::from_le_bytes(buf[0..4].try_into().unwrap()),
            flags: u32::from_le_bytes(buf[4..8].try_into().unwrap()),
            source_position: u64::from_le_bytes(buf[8..16].try_into().unwrap()),
            restore_cursor: u64::from_le_bytes(buf[16..24].try_into().unwrap()),
            protected_end: u64::from_le_bytes(buf[24..32].try_into().unwrap()),
            late_from: u64::from_le_bytes(buf[32..40].try_into().unwrap()),
            early_begin: u64::from_le_bytes(buf[40..48].try_into().unwrap()),
            early_end: u64::from_le_bytes(buf[48..56].try_into().unwrap()),
            late_begin: u64::from_le_bytes(buf[56..64].try_into().unwrap()),
            late_end: u64::from_le_bytes(buf[64..72].try_into().unwrap()),
            draft_begin: u64::from_le_bytes(buf[72..80].try_into().unwrap()),
            draft_end: u64::from_le_bytes(buf[80..88].try_into().unwrap()),
            pending_c2_mask: u32::from_le_bytes(buf[88..92].try_into().unwrap()),
            selected_groups_mask: u32::from_le_bytes(buf[92..96].try_into().unwrap()),
        };
        val.validate_basic()?;
        Ok(val)
    }
}

/// Validate the model's snapshot source against the enclosing mock Restore
/// command with the same wire decoder used for contract checks.
pub fn mock_restore_validator(
    limits: FrontierLimits,
) -> impl Fn(keel_engine_mock::RestoreRecord<'_>) -> Result<Option<u64>, &'static str> {
    let descriptor = deepseek_v41_frontier_restore_descriptor();
    move |input| {
        let d = input.descriptor;
        if d.namespace != descriptor.namespace || d.name != descriptor.name {
            return Ok(None);
        }
        if *d != descriptor || !input.record.required {
            return Err("incompatible vendor.deepseek_v41.frontier_restore");
        }
        let fr = DeepSeekV41FrontierRestore::decode(input.record.payload)?;
        fr.validate_for_restore(
            input.prompt_len,
            input.cursor,
            input.protected_end,
            input.handoff,
            !input.snapshots.is_empty(),
            limits,
        )?;
        Ok(Some(fr.source_position))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frontier_layout_and_schema_match() {
        let fr = DeepSeekV41FrontierRestore {
            version: DEEPSEEK_V41_FRONTIER_RESTORE_VERSION,
            flags: DEEPSEEK_V41_FRONTIER_FLAG_HAS_PENDING_C2_MASK
                | DEEPSEEK_V41_FRONTIER_FLAG_HAS_PRIVATE_TAIL,
            source_position: 8255,
            restore_cursor: 8255,
            protected_end: 8192,
            late_from: 8255,
            early_begin: 8127,
            early_end: 8255,
            late_begin: 8127,
            late_end: 8255,
            draft_begin: 8127,
            draft_end: 8255,
            pending_c2_mask: 0b111,
            selected_groups_mask: DEEPSEEK_V41_FRONTIER_GROUP_EARLY
                | DEEPSEEK_V41_FRONTIER_GROUP_LATE
                | DEEPSEEK_V41_FRONTIER_GROUP_DRAFT,
        };
        let enc = fr.encode().unwrap();
        assert_eq!(enc.len(), DEEPSEEK_V41_FRONTIER_RESTORE_BYTES);
        assert_eq!(DeepSeekV41FrontierRestore::decode(&enc).unwrap(), fr);
        assert_eq!(
            deepseek_v41_frontier_restore_descriptor().schema_digest,
            DEEPSEEK_V41_FRONTIER_RESTORE_DIGEST
        );
    }
}
