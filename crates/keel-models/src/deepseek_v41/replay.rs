//! Model boundaries use absolute positions. C2 only constrains the replay
//! cursor. It never changes the end of the immutable shared page range.
//!
//! Bundled model frontier restore policy:
//! - Short suffixes without a snapshot replay protected rows to warm SWA.
//! - New requests obey `C = min(K, P - 1)` with odd C2 rounding unless exact
//!   pending C2 at `C` is proven for all C2 sources.
//! - Absolute `L = max(C, P - late_tail)` stays fixed across every prefill chunk.
//! - Emits `vendor.deepseek_v41.engram_lookback` and (when negotiated) `vendor.deepseek_v41.frontier_restore`.
use super::wire::{
    DEEPSEEK_V41_FRONTIER_FLAG_DROP_LATE_DRAFT, DEEPSEEK_V41_FRONTIER_FLAG_HAS_PENDING_C2_MASK,
    DEEPSEEK_V41_FRONTIER_FLAG_HAS_PRIVATE_TAIL, DEEPSEEK_V41_FRONTIER_FLAG_IS_HANDOFF,
    DEEPSEEK_V41_FRONTIER_RESTORE_BYTES, DEEPSEEK_V41_FRONTIER_RESTORE_DIGEST,
    DEEPSEEK_V41_FRONTIER_RESTORE_VERSION, DeepSeekV41FrontierRestore,
};
use keel_engine::ReplayAdapter;
use keel_engine_protocol::{
    Capabilities, ExecMode, ExtWriter, ExtensionCardinality, ExtensionDirection, ExtensionRegistry,
    ExtensionScope, sha256_hex,
};
use keel_engine_protocol::{GroupRule, ReplayRequirements};
use keel_scheduling::kv::RestorePlan;

pub const FEATURE_DEEPSEEK_V41_FRONTIER_RESTORE: &str = "vendor.deepseek_v41.frontier_restore";
pub const DEEPSEEK_V41_DEFAULT_FULL_C2_MASK: u32 = 0b111;
const RETRY_BYTES: usize = 608;

impl Default for Replay {
    fn default() -> Self {
        Self {
            window: 128,
            late_tail: 140,
        }
    }
}

pub struct Replay {
    pub window: u64,
    pub late_tail: u64,
}

impl Replay {
    pub(super) fn negotiated_tail(caps: &Capabilities) -> u64 {
        match keel_scheduling::kv::effective_late_tail(caps) {
            0 => Self::default().late_tail,
            rows => rows,
        }
    }

    fn retry_start(&self, end: u64) -> u64 {
        end.saturating_sub(self.window.max(self.late_tail)) & !1
    }

    fn retry_fits(&self, end: u64) -> bool {
        end - self.retry_start(end).saturating_sub(3) <= ((RETRY_BYTES - 16) / 4) as u64
    }
}

fn schema(
    registry: &ExtensionRegistry,
    name: &str,
    scope: ExtensionScope,
    layout: &str,
    max_bytes: u32,
) -> Result<u16, String> {
    let digest = sha256_hex(format!("vendor.deepseek_v41.{name}:{layout}").as_bytes());
    registry
        .lookup(
            "vendor.deepseek_v41",
            name,
            scope,
            ExtensionDirection::NodeToEngine,
        )
        .filter(|&id| {
            registry.get(id).is_some_and(|d| {
                d.schema_digest == digest
                    && d.max_bytes == max_bytes
                    && d.required
                    && d.cardinality == ExtensionCardinality::Singleton
            })
        })
        .ok_or_else(|| format!("incompatible vendor.deepseek_v41.{name}"))
}

fn retry_schema(registry: &ExtensionRegistry, end: u64) -> Result<Option<u16>, String> {
    if end == 0
        || registry
            .lookup(
                "vendor.deepseek_v41",
                "retry_window",
                ExtensionScope::Restore,
                ExtensionDirection::NodeToEngine,
            )
            .is_none()
    {
        return Ok(None);
    }
    schema(
        registry,
        "retry_window",
        ExtensionScope::Restore,
        "restore:<QII;u32[]:start,lookback,media,ids",
        RETRY_BYTES as u32,
    )
    .map(Some)
}

/// Converts an authoritative [`RestorePlan`] into the 96-byte wire record
/// for `vendor.deepseek_v41.frontier_restore`.
pub fn encode_frontier_restore(
    plan: &RestorePlan,
) -> Result<DeepSeekV41FrontierRestore, &'static str> {
    let mut flags = 0u32;
    if plan.is_handoff {
        flags |= DEEPSEEK_V41_FRONTIER_FLAG_IS_HANDOFF;
    }
    let (source_position, pending_c2_mask) = match plan.frontier {
        Some(f) => {
            if f.has_exact_residual {
                flags |= DEEPSEEK_V41_FRONTIER_FLAG_HAS_PENDING_C2_MASK;
            }
            (f.source_position, f.residual_mask)
        }
        None => (plan.cursor, 0),
    };
    if plan.anchor(1) > plan.cursor {
        flags |= DEEPSEEK_V41_FRONTIER_FLAG_DROP_LATE_DRAFT;
    }
    if plan.cursor > plan.protected_end {
        flags |= DEEPSEEK_V41_FRONTIER_FLAG_HAS_PRIVATE_TAIL;
    }
    let group = |i| {
        plan.groups
            .get(i)
            .copied()
            .unwrap_or(keel_pages::ValidInterval::empty_at(plan.anchor(1)))
    };
    let rec = DeepSeekV41FrontierRestore {
        version: DEEPSEEK_V41_FRONTIER_RESTORE_VERSION,
        flags,
        source_position,
        restore_cursor: plan.cursor,
        protected_end: plan.protected_end,
        late_from: plan.anchor(1),
        early_begin: group(0).begin,
        early_end: group(0).end,
        late_begin: group(1).begin,
        late_end: group(1).end,
        draft_begin: group(2).begin,
        draft_end: group(2).end,
        pending_c2_mask,
        selected_groups_mask: plan.selected_groups_mask,
    };
    rec.validate_basic()?;
    Ok(rec)
}

impl ReplayAdapter for Replay {
    fn draft_block_rows(&self) -> u32 {
        // Speculative drafting feeds an anchor and four noise positions even for a narrow LM head.
        5
    }

    fn requirements(&self, caps: &Capabilities) -> ReplayRequirements {
        let draft =
            caps.supports_mode(ExecMode::SpecDraft) || caps.supports_mode(ExecMode::SpecVerify);
        let tail = self.late_tail.max(self.window);
        ReplayRequirements {
            alignment: 2,
            residual_mask: DEEPSEEK_V41_DEFAULT_FULL_C2_MASK,
            replay_tokens: 0,
            groups: [0, tail, tail]
                .into_iter()
                .take(if draft { 3 } else { 2 })
                .map(|restart_tail| GroupRule {
                    window: self.window,
                    restart_tail,
                })
                .collect(),
        }
    }

    fn saved_frontier(
        &self,
        bytes: &[u8],
        position: u64,
    ) -> Option<(keel_pages::GroupIntervals, keel_pages::ResidualValidity)> {
        use keel_pages::{GroupIntervals, ResidualValidity, ValidInterval};
        // Snapshot host format. SwaSnapshotLayout aligns the header, each
        // C2 latent/gate/position record and the trailing lookback to 64 bytes.
        let u32_at = |i: usize| Some(u32::from_le_bytes(bytes.get(i..i + 4)?.try_into().ok()?));
        if u64::from_le_bytes(bytes.get(..8)?.try_into().ok()?) != position
            || u32_at(40)? != 3
            || u32_at(44)? != 0
        {
            return None;
        }
        let interval = |offset| {
            let v = ValidInterval::new(u64::from(u32_at(offset)?), u64::from(u32_at(offset + 4)?));
            (v.is_valid_for_cut(position)
                && v.len() <= self.window
                && (v.is_empty() || v.end == position))
                .then_some(v)
        };
        let groups = GroupIntervals::from([interval(8)?, interval(16)?, interval(24)?]);
        // Both parities require a full SWA region, three C2 records and the
        // padded lookback. The negotiated slot determines the number of layers.
        let base = bytes.len().checked_sub(64 + 3 * 4160)?;
        let swa = base.checked_sub(64)?;
        let plane = usize::try_from(self.window)
            .ok()?
            .checked_mul(528)?
            .checked_next_multiple_of(512)?;
        if plane == 0 || swa == 0 || !swa.is_multiple_of(plane) {
            return None;
        }
        let mut pending = ResidualValidity::default();
        if position % 2 == 1 {
            for i in 0..3 {
                if u64::from(u32_at(base + i * 4160 + 4096)?) == position - 1 {
                    pending.valid_mask |= 1 << i;
                }
            }
            pending.complete_at_cut = pending.valid_mask == 0b111;
        }
        Some((groups, pending))
    }

    fn prefill(
        &self,
        registry: &ExtensionRegistry,
        prompt: u64,
        start: u64,
        end: u64,
        protected: u64,
        plan: Option<&RestorePlan>,
    ) -> Result<Option<(u16, Vec<u8>)>, String> {
        let tail = self.late_tail.max(self.window);
        let at = plan.map_or_else(|| prompt.saturating_sub(tail), |p| p.anchor(1));
        if plan.is_none() && prompt <= tail && end == prompt && start <= protected {
            return Ok(None);
        }
        if at == 0 && start == 0 && end == prompt && prompt <= tail {
            return Ok(None);
        }
        let id = schema(
            registry,
            "prefill",
            ExtensionScope::Member,
            "member:<IIQQ:presence,reserved,late_from,seed_from",
            24,
        )?;
        let mut bytes = vec![0; 24];
        bytes[..4].copy_from_slice(&3u32.to_le_bytes());
        bytes[8..16].copy_from_slice(&at.to_le_bytes());
        bytes[16..].copy_from_slice(&at.to_le_bytes());
        Ok(Some((id, bytes)))
    }

    fn supports_retry(
        &self,
        registry: &ExtensionRegistry,
        media: &[keel_engine::MediaInput],
        end: u64,
    ) -> bool {
        match retry_schema(registry, end) {
            Ok(None) => return true,
            Err(_) => return false,
            Ok(Some(_)) => {}
        }
        let start = self.retry_start(end);
        self.retry_fits(end)
            && !media
                .iter()
                .any(|m| u64::from(m.span.0) < end && u64::from(m.span.1) > start)
    }

    fn retry_restore(
        &self,
        registry: &ExtensionRegistry,
        request: &keel_engine::Request,
        history: &[u32],
        end: u64,
    ) -> Result<Vec<u8>, String> {
        let Some(id) = retry_schema(registry, end)? else {
            return Ok(Vec::new());
        };
        if !self.retry_fits(end) {
            return Err("retry window exceeds negotiated record".into());
        }
        if !self.supports_retry(registry, &request.media, end) {
            return Err("retry window requires media embeddings".into());
        }
        let start = self.retry_start(end);
        let from = start.saturating_sub(3);
        let range = usize::try_from(from).map_err(|_| "retry cursor overflow")?
            ..usize::try_from(end).map_err(|_| "retry cursor overflow")?;
        let mut data = Vec::with_capacity(16 + range.len() * 4);
        data.extend_from_slice(&start.to_le_bytes());
        data.extend_from_slice(&((start - from) as u32).to_le_bytes());
        data.extend_from_slice(&0u32.to_le_bytes());
        for i in range {
            let token = request
                .tokens
                .get(i)
                .or_else(|| history.get(i - request.tokens.len()))
                .ok_or("retry window exceeds retained input")?;
            data.extend_from_slice(&token.to_le_bytes());
        }
        let mut writer = ExtWriter::new(RETRY_BYTES + 8);
        writer.push(id, true, &data).map_err(|e| e.to_string())?;
        Ok(writer.into_bytes())
    }

    fn restore(
        &self,
        registry: &ExtensionRegistry,
        prompt: &[u32],
        history: &[u32],
        end: u64,
        plan: Option<&RestorePlan>,
    ) -> Result<Vec<u8>, String> {
        let lb_id = schema(
            registry,
            "engram_lookback",
            ExtensionScope::Restore,
            "restore:<QI3I:end,count,ids",
            24,
        )?;
        let payload = lookback(prompt, history, end)?;
        let mut writer = ExtWriter::new(160);
        writer
            .push(lb_id, true, &payload)
            .map_err(|e| e.to_string())?;

        if let Some(plan) = plan {
            if plan.cursor != end {
                return Err("frontier cursor disagrees with restore position".into());
            }
            let fr_id = registry
                .lookup(
                    "vendor.deepseek_v41",
                    "frontier_restore",
                    ExtensionScope::Restore,
                    ExtensionDirection::NodeToEngine,
                )
                .filter(|&id| {
                    registry.get(id).is_some_and(|d| {
                        d.schema_digest == DEEPSEEK_V41_FRONTIER_RESTORE_DIGEST
                            && d.max_bytes == DEEPSEEK_V41_FRONTIER_RESTORE_BYTES as u32
                            && d.required
                            && d.cardinality == ExtensionCardinality::Singleton
                    })
                });
            let requires_frontier_ext = !plan.is_handoff
                && (plan
                    .frontier
                    .is_some_and(|f| plan.cursor < f.source_position)
                    || plan.anchor(1) > plan.cursor
                    || !plan.tail_copies.is_empty());
            if let Some(id) = fr_id {
                let rec = encode_frontier_restore(plan).map_err(|e| e.to_string())?;
                let bytes = rec.encode().map_err(|e| e.to_string())?;
                writer.push(id, true, &bytes).map_err(|e| e.to_string())?;
            } else if requires_frontier_ext {
                return Err(
                    "peer does not negotiate compatible vendor.deepseek_v41.frontier_restore"
                        .into(),
                );
            }
        }
        Ok(writer.into_bytes())
    }
}

fn lookback(prompt: &[u32], history: &[u32], end: u64) -> Result<[u8; 24], String> {
    let pos = usize::try_from(end).map_err(|_| "cursor overflow")?;
    if pos > prompt.len().saturating_add(history.len().saturating_sub(1)) {
        return Err("lookback includes pending input".into());
    }
    let n = pos.min(3);
    let mut payload = [0; 24];
    payload[..8].copy_from_slice(&end.to_le_bytes());
    payload[8..12].copy_from_slice(&(n as u32).to_le_bytes());
    for (dst, i) in payload[12..].chunks_exact_mut(4).zip(pos - n..pos) {
        let tok = prompt.get(i).unwrap_or_else(|| &history[i - prompt.len()]);
        dst.copy_from_slice(&tok.to_le_bytes());
    }
    Ok(payload)
}

#[test]
fn replay_warms_swa_preserves_protected_extent_and_excludes_pending_input() {
    let model = Replay {
        window: 128,
        late_tail: 140,
    };
    let mut caps = keel_engine_mock::MockConfig::default().capabilities();
    caps.replay = Some(model.requirements(&caps));
    let cursor = |prompt, prefix, boundary| {
        keel_scheduling::kv::prefix_restore_pos(&caps, prefix, prompt, boundary)
    };
    let protected = 4 * 64;
    assert!(model.retry_fits(u64::MAX));
    assert!(
        !Replay {
            window: 160,
            late_tail: 140
        }
        .retry_fits(4097)
    );
    assert_eq!(cursor(257, protected, false), 128);
    assert_eq!(cursor(257, protected, true), 256);
    assert_eq!(cursor(64, 64, false), 0);
    assert_eq!(cursor(8224, 8192, false), 8096);
    assert_eq!(cursor(8192, 8192, false), 8064);
    assert_eq!(cursor(8320, 8192, false), 8192);

    let data = lookback(&[1, 2, 3], &[4, 5], 4).unwrap();
    assert_eq!(&data[12..], &[2, 0, 0, 0, 3, 0, 0, 0, 4, 0, 0, 0]);
    assert!(lookback(&[1, 2, 3], &[4, 5], 5).is_err());
}

#[test]
fn frontier_requires_whole_planes_and_trailer_at_both_parities() {
    let replay = Replay::default();
    let mut bytes = vec![0; 64 + 128 * 528 + 3 * 4160 + 64];
    bytes[40] = 3;
    for pos in [8u64, 9] {
        bytes[..8].copy_from_slice(&pos.to_le_bytes());
        assert!(replay.saved_frontier(&bytes, pos).is_some());
        for n in [0, 47, 48, 64, 128 + 3 * 4160, bytes.len() - 1] {
            assert!(replay.saved_frontier(&bytes[..n], pos).is_none());
        }
        let oversized = Replay {
            window: u64::MAX,
            ..Replay::default()
        };
        assert!(oversized.saved_frontier(&bytes, pos).is_none());
    }
}

#[test]
fn saved_frontier_preserves_short_history_and_checks_each_c2_source() {
    let replay = Replay {
        window: 128,
        late_tail: 140,
    };
    let mut bytes = vec![0u8; 2_918_720];
    let pos = 8225u64;
    bytes[..8].copy_from_slice(&pos.to_le_bytes());
    for (i, v) in [8192u32, 8225, 8210, 8225, 8225, 8225]
        .into_iter()
        .enumerate()
    {
        bytes[8 + i * 4..12 + i * 4].copy_from_slice(&v.to_le_bytes());
    }
    bytes[40..44].copy_from_slice(&3u32.to_le_bytes());
    let base = 64 + 43 * 128 * 528;
    for i in 0..3 {
        let at = base + i * 4160 + 4096;
        bytes[at..at + 4].copy_from_slice(&8224u32.to_le_bytes());
    }
    let (groups, c2) = replay.saved_frontier(&bytes, pos).unwrap();
    assert_eq!(groups[0].len(), 33);
    assert_eq!(groups[1].len(), 15);
    assert!(groups[2].is_empty());
    assert!(c2.complete_at_cut);
    bytes[base + 4160 + 4096] ^= 2;
    let (_, c2) = replay.saved_frontier(&bytes, pos).unwrap();
    assert_eq!(c2.valid_mask, 0b101);
    assert!(!c2.complete_at_cut);
    bytes[12] ^= 1;
    assert!(replay.saved_frontier(&bytes, pos).is_none());
}
