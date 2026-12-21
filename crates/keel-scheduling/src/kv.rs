//! Shared admission and transfer rules. No transport handles or model-specific layouts.
use crate::prefix::{MediaInput, media_digest};
use keel_engine_protocol::{Capabilities, Coverage, ExecMode, KindId};
use keel_pages::{PageKey, Salt, catalog::CheckpointKey};
use serde::{Deserialize, Serialize};
use twox_hash::XxHash3_128;

type FrontierRegions<'a, R> = (&'a [(KindId, R)], &'a [(KindId, R)]);

/// Build the complete per-kind copy list before exposing either half of a
/// frontier move. The arena owns a tail slot even when its valid length is zero.
pub fn frontier_move_parts<R: Copy>(
    record: &keel_pages::FrontierRecord,
    source: FrontierRegions<'_, R>,
    destination: FrontierRegions<'_, R>,
) -> Option<Vec<(KindId, LogicalAnchor, R, R)>> {
    let mut parts = Vec::new();
    for (src, dst, anchor) in [
        (
            source.0,
            destination.0,
            LogicalAnchor::State {
                position: record.position,
            },
        ),
        (
            source.1,
            destination.1,
            LogicalAnchor::Tail {
                index: (record.position / u64::from(record.page_tokens.max(1)))
                    .try_into()
                    .ok()?,
                valid_tokens: record.tail_len,
            },
        ),
    ] {
        if matches!(
            anchor,
            LogicalAnchor::Tail {
                valid_tokens: 0,
                ..
            }
        ) {
            continue;
        }
        if src.is_empty() || src.len() != dst.len() {
            return None;
        }
        for &(kind, from) in src {
            let &(_, to) = dst.iter().find(|(k, _)| *k == kind)?;
            parts.push((kind, anchor, from, to));
        }
    }
    Some(parts)
}

/// Length of the union of all suffix-only stage ranges. This is the
/// per-step budgeting envelope, independent of the number of state groups.
pub fn effective_late_tail(caps: &Capabilities) -> u64 {
    caps.extensions
        .get("late_tail")
        .and_then(|v| v.as_u64())
        .filter(|&n| n > 0)
        .or_else(|| {
            caps.replay
                .as_ref()
                .and_then(|r| r.groups.iter().map(|g| g.restart_tail).max())
        })
        .unwrap_or(0)
}

pub fn prefill_late_rows(start_pos: u64, rows: usize, prompt_len: u64, late_tail: u64) -> usize {
    if late_tail == 0 || rows == 0 {
        return 0;
    }
    let late_start = prompt_len.saturating_sub(late_tail);
    let chunk_end = start_pos.saturating_add(rows as u64).min(prompt_len);
    chunk_end.saturating_sub(start_pos.max(late_start)) as usize
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum LogicalAnchor {
    Page { index: u32 },
    Tail { index: u32, valid_tokens: u32 },
    State { position: u64 },
}

pub use keel_pages::{GroupIntervals as GroupRanges, ValidInterval as GroupRange};

/// Each bit in a plan maps to the corresponding index in the registered policy.
pub const MAX_RESTORE_GROUPS: usize = u32::BITS as usize;

fn selected_mask(groups: &GroupRanges) -> u32 {
    groups
        .iter()
        .take(MAX_RESTORE_GROUPS)
        .enumerate()
        .fold(0, |mask, (i, range)| {
            mask | (u32::from(!range.is_empty()) << i)
        })
}

/// Source of a partial-page KV tail copy (`C - R` common rows into a fresh private writable page).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TailCopySource {
    /// Overlapping private tail stored inside a host Frontier Group.
    FrontierPrivateTail {
        /// Frontier group reservation / generation identifier.
        frontier_generation: u64,
        /// Physical tail length available in the frontier group (`0..B`).
        source_tail_tokens: u32,
    },
    /// Fork inside a sealed full page of an older branch.
    /// The old page is pinned and its common prefix (`valid_tokens`) is cloned
    /// plane-aware into a fresh private writable page; its old full-page key
    /// MUST NEVER enter the new page table as a shared page.
    SealedPageClone {
        /// Full-page key of the older branch's sealed page (for pinning only, never table insertion).
        source_page_key: PageKey,
        /// Canonical incarnation of the older branch's sealed page.
        source_incarnation: u64,
    },
}

/// Descriptor for copying `valid_tokens` common rows into a fresh private writable page at `page_index`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TailCopyDescriptor {
    /// Logical page index (`R / B`).
    pub page_index: u32,
    /// Number of valid common tokens to clone (`1..B`, never exceeding `C - R`).
    pub valid_tokens: u32,
    /// Plane-aware copy source (frontier private tail or sealed full page clone).
    pub source: TailCopySource,
}

pub use keel_engine_protocol::GroupRule;

/// Shared numerical contract for admission, projection, capture and execution.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct RestorePolicy {
    /// Tokens per immutable page.
    pub page_tokens: u64,
    /// State-only checkpoints need no corresponding page chain.
    pub page_independent: bool,
    /// A non-aligned cursor needs exact residual state from the same cut.
    pub alignment: u64,
    /// Required sources for non-aligned cuts. Zero prohibits those cuts.
    pub residual_mask: u32,
    /// Number of prompt rows to replay without a snapshot.
    pub replay_tokens: u64,
    /// Stable order shared by the snapshot decoder, planner and restore codec.
    pub groups: smallvec::SmallVec<[GroupRule; 4]>,
}

impl RestorePolicy {
    pub fn validate(&self) -> Result<(), &'static str> {
        if self.page_tokens == 0 {
            return Err("page size must be positive");
        }
        keel_engine_protocol::ReplayRequirements::validate_rules(
            self.alignment,
            self.residual_mask,
            &self.groups,
        )
    }

    pub fn max_window(&self) -> u64 {
        self.groups.iter().map(|g| g.window).max().unwrap_or(0)
    }

    /// Use only for a checkpoint contract guaranteeing all state through the cut.
    /// A partial snapshot must instead supply the decoder's measured intervals.
    pub fn full_state(&self, cut: u64) -> (GroupRanges, keel_pages::ResidualValidity) {
        let ranges = self
            .groups
            .iter()
            .map(|g| GroupRange::new(cut.saturating_sub(g.window), cut))
            .collect();
        let valid_mask = if cut.is_multiple_of(self.alignment.max(1)) {
            0
        } else {
            self.residual_mask
        };
        (
            ranges,
            keel_pages::ResidualValidity {
                valid_mask,
                complete_at_cut: valid_mask != 0,
            },
        )
    }

    /// An execution policy may elect to replay a protected prefix from zero.
    pub fn fresh(&self, prompt_len: u64, protected_end: u64) -> RestorePlan {
        self.prefix_only(prompt_len, protected_end, 0)
    }

    /// Preserve immutable ownership even when a boundary snapshot or replay
    /// establishes a cursor strictly below the protected extent.
    pub fn prefix_only(&self, prompt_len: u64, protected_end: u64, cursor: u64) -> RestorePlan {
        RestorePlan {
            prompt_len,
            protected_end,
            available_kv_end: protected_end,
            cursor,
            prefill_work: prompt_len.saturating_sub(cursor),
            alignment_replay: 0,
            is_handoff: false,
            frontier: None,
            groups: self
                .groups
                .iter()
                .map(|g| GroupRange::empty_at(g.anchor(cursor, prompt_len)))
                .collect(),
            selected_groups_mask: 0,
            tail_copies: Vec::new(),
        }
    }

    /// A paged restore can extend the verified chain by at most one partial
    /// page. State-only snapshots have no such bound. Every plan needs a logit.
    pub fn can_reach_frontier(&self, matched: u32, prompt_tokens: u64, minimum: u32) -> bool {
        let minimum = u64::from(minimum);
        let page = self.page_tokens.max(1);
        prompt_tokens > minimum
            && (self.page_independent || (u64::from(matched) + 1).saturating_mul(page) > minimum)
    }

    /// Copy the small common case inline. The local and remote scheduling
    /// projections both carry the adapter's validated registration.
    pub fn from_caps(caps: &Capabilities) -> Self {
        let replay = caps.replay.as_ref();
        Self {
            page_tokens: u64::from(caps.page_tokens),
            page_independent: !caps.has_page_cache(),
            alignment: replay.map_or(1, |r| r.alignment),
            residual_mask: replay.map_or(0, |r| r.residual_mask),
            replay_tokens: replay.map_or(0, |r| r.replay_tokens),
            groups: replay
                .map(|r| r.groups.iter().copied().collect())
                .unwrap_or_default(),
        }
    }
}

/// One candidate retained frontier (and optional partial-page fragment) evaluated by `plan_restore`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FrontierCandidate {
    /// Generation / reservation identity of the frontier record.
    pub generation: u64,
    /// Source snapshot position `F` (may be greater than `P` for an older longer branch).
    pub source_position: u64,
    /// Proven common prefix end between the source branch and the new prompt,
    /// verified via rolling witnesses and canonical page incarnations up to `R`.
    pub common_prefix_end: u64,
    /// Whether the candidate's canonical anchor incarnation matches the installed full pages up to `R`.
    pub anchor_incarnation_matches: bool,
    /// Optional partial-page fragment covering `[R, R + valid_tokens)` (`0 < valid_tokens < B`).
    /// Either a frontier private tail or a sealed full page clone from an older branch.
    pub fragment: Option<TailCopyDescriptor>,
    /// Stored per-group valid intervals at `F`.
    pub saved_groups: GroupRanges,
    /// Bitmask of sources with exact residual state at `F`.
    pub residual_mask_at_f: u32,
    /// `true` iff every declared source has exact residual state at `F`.
    pub residual_complete_at_f: bool,
    /// Estimated transfer cost (bytes or relative rank; lower is cheaper on ties).
    pub transfer_cost: u64,
}

/// Selected frontier source metadata attached to a `RestorePlan`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct FrontierSource {
    /// Source snapshot position `F`.
    pub source_position: u64,
    /// Reservation / generation identifier.
    pub generation: u64,
    /// Bitmask of verified sources at this cut.
    pub residual_mask: u32,
    /// `true` iff exact residual state at `C` is valid for all declared sources.
    pub has_exact_residual: bool,
}

/// Single authoritative per-request restore plan shared by placement, QoS projection,
/// router admission, local cache, replica validation, and engine wire encoding.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RestorePlan {
    /// Prompt length `P`.
    pub prompt_len: u64,
    /// End of actually installed, immutable full pages `R` (multiple of `B`).
    pub protected_end: u64,
    /// End of physically available matching KV `K = R + proved_matching_fragment_length`.
    pub available_kv_end: u64,
    /// Next input position `C` for the request.
    pub cursor: u64,
    /// Actual prefill work `N = P - C` (`0` on same-request P/D handoff).
    pub prefill_work: u64,
    /// Replay caused by rounding down to a legal alignment block.
    pub alignment_replay: u64,
    /// `true` iff this is a same-request P/D continuation handoff.
    pub is_handoff: bool,
    /// Selected frontier source metadata (`None` if no frontier snapshot is restored).
    pub frontier: Option<FrontierSource>,
    /// Per-group half-open valid history intervals `[begin, end)` to restore on the engine.
    pub groups: GroupRanges,
    /// Groups with nonempty restored history, by policy index.
    pub selected_groups_mask: u32,
    /// Partial-page tail copy descriptors (0 or 1 logical descriptor; never exposes rows past `C`).
    pub tail_copies: Vec<TailCopyDescriptor>,
}

impl RestorePlan {
    /// First execution position for this group. A delayed group starts with
    /// empty history at its own anchor, independent of the prefill chunk.
    pub fn anchor(&self, index: usize) -> u64 {
        self.groups
            .get(index)
            .map_or(self.cursor, |range| range.end.max(self.cursor))
    }
}

/// Validation failure when planning a same-request P/D handoff restore.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HandoffRestoreError {
    /// `protected_end` is not page-aligned or exceeds `source_position`.
    InvalidProtectedExtent,
    /// One or more group intervals are malformed (`begin > end`, `end > F`,
    /// non-empty interval not ending at `F`, or length exceeding `sliding_window`).
    InvalidGroupInterval,
    /// A cut inside an alignment block requires an exact residual proof.
    MissingResidual,
}

/// Moves `pos` down to the greatest cut `<= pos` that does not split any media span `(start, end)`.
pub fn legal_multimodal_cut(mut pos: u64, media_spans: &[(u32, u32)]) -> u64 {
    loop {
        let mut moved = false;
        for &(start, end) in media_spans {
            let s = u64::from(start);
            let e = u64::from(end);
            if s < pos && pos < e {
                pos = s;
                moved = true;
            }
        }
        if !moved {
            return pos;
        }
    }
}

fn residual_at(policy: &RestorePolicy, cut: u64, mask: u32, complete: bool) -> u32 {
    let required = policy.residual_mask;
    if !cut.is_multiple_of(policy.alignment.max(1)) && complete && mask & required == required {
        required
    } else {
        0
    }
}

/// Alignment and media boundaries can invalidate each other. A rounded cut
/// never inherits residual state belonging to a different source position.
fn legal_cursor(
    policy: &RestorePolicy,
    mut cut: u64,
    spans: &[(u32, u32)],
    candidate: Option<&FrontierCandidate>,
) -> (u64, u32, u64) {
    let alignment = policy.alignment.max(1);
    let mut rounded = 0;
    loop {
        cut = legal_multimodal_cut(cut, spans);
        let rem = cut % alignment;
        if rem == 0 {
            return (cut, 0, rounded);
        }
        if let Some(c) = candidate
            && cut == c.source_position
            && cut <= c.common_prefix_end
        {
            let mask = residual_at(policy, cut, c.residual_mask_at_f, c.residual_complete_at_f);
            if mask != 0 {
                return (cut, mask, rounded);
            }
        }
        rounded += rem;
        cut -= rem;
    }
}

fn fragment_covers(
    fragment: TailCopyDescriptor,
    protected_end: u64,
    source_position: u64,
    page_tokens: u64,
) -> bool {
    let tokens = u64::from(fragment.valid_tokens);
    if u64::from(fragment.page_index) != protected_end / page_tokens
        || tokens == 0
        || tokens >= page_tokens
    {
        return false;
    }
    match fragment.source {
        TailCopySource::FrontierPrivateTail {
            source_tail_tokens, ..
        } => {
            fragment.valid_tokens <= source_tail_tokens
                && u64::from(source_tail_tokens) < page_tokens
                && protected_end.checked_add(u64::from(source_tail_tokens)) == Some(source_position)
        }
        TailCopySource::SealedPageClone {
            source_incarnation, ..
        } => {
            source_incarnation != 0 && source_position.saturating_sub(protected_end) >= page_tokens
        }
    }
}

fn clip_groups(
    policy: &RestorePolicy,
    saved: &GroupRanges,
    cursor: u64,
    prompt: u64,
) -> Option<GroupRanges> {
    let mut ranges = GroupRanges::default();
    let replay = prompt.saturating_sub(cursor);
    for (i, group) in policy.groups.iter().enumerate() {
        let anchor = group.anchor(cursor, prompt);
        let range = match saved.get(i) {
            Some(s) if anchor == cursor && s.begin < cursor && cursor <= s.end => {
                GroupRange::new(s.begin.max(cursor.saturating_sub(group.window)), cursor)
            }
            _ => GroupRange::empty_at(anchor),
        };
        if !policy.page_independent && range.len() < group.window.min(prompt).saturating_sub(replay)
        {
            return None;
        }
        ranges.push(range);
    }
    Some(ranges)
}

#[test]
fn checkpoint_positions_require_representable_page_geometry() {
    let input = ResumeInput {
        scope: 0,
        format: 1,
        page_size: 0,
        checkpoint_alignment: 1,
        tokens: &[1, 2],
        keys: &[],
        media: &[],
    };
    assert!(!input.valid(1));
    assert!(input.key(1).is_none());
    let input = ResumeInput {
        page_size: 2,
        ..input
    };
    assert!(input.key(1).is_some());
    assert!(input.key(2).is_none());
    let input = ResumeInput {
        keys: &[PageKey(7)],
        ..input
    };
    assert!(input.key(2).is_some());
    assert!(input.key(3).is_none());
    let mut policy = RestorePolicy {
        page_tokens: 0,
        page_independent: false,
        alignment: 1,
        residual_mask: 0,
        replay_tokens: 0,
        groups: Default::default(),
    };
    assert!(plan_checkpoint(&policy, 1, 0, 2, &[]).is_none());
    policy.page_tokens = 64;
    let start = (u64::from(u32::MAX) + 1) * 64;
    assert!(plan_checkpoint(&policy, start + 1, start, start + 2, &[]).is_none());
    policy.page_tokens = 1 << 34;
    assert!(plan_checkpoint(&policy, 1 << 33, 0, (1 << 33) + 1, &[]).is_none());
}

/// A catalog checkpoint is an exact snapshot. If prefix-only replay ties
/// the snapshot at a page boundary, the caller still holds a snapshot read
/// and must stage its state even when it declares no window groups.
pub fn plan_checkpoint(
    policy: &RestorePolicy,
    position: u64,
    protected_end: u64,
    prompt_len: u64,
    spans: &[(u32, u32)],
) -> Option<RestorePlan> {
    if position == 0 || position < protected_end || position >= prompt_len {
        return None;
    }
    let pt = policy.page_tokens;
    if pt == 0 {
        return None;
    }
    let (saved_groups, residual) = policy.full_state(position);
    let fragment = if !policy.page_independent && position > protected_end {
        let tail = u32::try_from(position - protected_end).ok()?;
        Some(TailCopyDescriptor {
            page_index: u32::try_from(protected_end / pt).ok()?,
            valid_tokens: tail,
            source: TailCopySource::FrontierPrivateTail {
                frontier_generation: 0,
                source_tail_tokens: tail,
            },
        })
    } else {
        None
    };
    let candidate = FrontierCandidate {
        generation: 0,
        source_position: position,
        common_prefix_end: position,
        anchor_incarnation_matches: true,
        fragment,
        saved_groups,
        residual_mask_at_f: residual.valid_mask,
        residual_complete_at_f: residual.complete_at_cut,
        transfer_cost: 0,
    };
    let mut plan = plan_restore(policy, prompt_len, protected_end, spans, &[candidate]);
    if plan.cursor != position {
        return None;
    }
    plan.frontier.get_or_insert(FrontierSource {
        source_position: position,
        generation: 0,
        residual_mask: 0,
        has_exact_residual: false,
    });
    Some(plan)
}

/// Choose the furthest legal cut with a proved prefix, then the most reusable
/// history and the least transfer cost. A new request always executes its last
/// prompt row. Aligned replay never reduces the immutable ownership boundary.
pub fn plan_restore(
    policy: &RestorePolicy,
    prompt_len: u64,
    protected_end: u64,
    media_spans: &[(u32, u32)],
    candidates: &[FrontierCandidate],
) -> RestorePlan {
    plan_candidates(policy, prompt_len, protected_end, media_spans, candidates)
}

fn plan_candidates<'a>(
    policy: &RestorePolicy,
    prompt_len: u64,
    protected_end: u64,
    media_spans: &[(u32, u32)],
    candidates: impl IntoIterator<Item = &'a FrontierCandidate>,
) -> RestorePlan {
    let pt = policy.page_tokens.max(1);
    let r = (protected_end.min(prompt_len) / pt) * pt;
    let upper = prompt_len.saturating_sub(1);

    let base_limit = r.min(prompt_len.saturating_sub(policy.replay_tokens.max(1)));
    let (base_cursor, _, rounded) = legal_cursor(policy, base_limit, media_spans, None);
    let mut best_plan = policy.prefix_only(prompt_len, r, base_cursor);
    best_plan.alignment_replay = rounded;
    // Score tuple (maximize): (cursor, restored_rows, restored_groups_count, Reverse(transfer_cost))
    let mut best_score = (best_plan.cursor, 0u64, 0u32, std::cmp::Reverse(0u64));

    if prompt_len == 0 {
        return best_plan;
    }

    // 2. Evaluate each candidate frontier.
    for cand in candidates {
        // Never bridge a gap between F and R; never accept a stale incarnation;
        // never let an older checkpoint force replay of later matched pages.
        if !cand.anchor_incarnation_matches
            || !cand.saved_groups.is_valid_for_cut(cand.source_position)
            || cand.source_position < r
            || cand.common_prefix_end < r
        {
            continue;
        }
        let proved_common = cand
            .common_prefix_end
            .min(cand.source_position)
            .min(prompt_len);
        let max_tail = proved_common.saturating_sub(r).min(pt.saturating_sub(1));

        // Check optional partial-page fragment (overlapping private tail or sealed page clone).
        // State-only (page-independent) models carry full state in the frontier snapshot with no KV pages.
        let (k, valid_frag) = if policy.page_independent {
            (proved_common, None)
        } else {
            match cand.fragment {
                Some(frag)
                    if fragment_covers(frag, r, cand.source_position, pt) && max_tail > 0 =>
                {
                    let t = u64::from(frag.valid_tokens).min(max_tail);
                    (r + t, Some(frag))
                }
                _ => (r, None),
            }
        };

        let (c, residual_mask, alignment_replay) =
            legal_cursor(policy, k.min(upper), media_spans, Some(cand));
        if c < base_cursor {
            continue;
        }
        let Some(groups) = clip_groups(policy, &cand.saved_groups, c, prompt_len) else {
            continue;
        };
        let n = prompt_len - c;
        let selected_groups_mask = selected_mask(&groups);

        // Only copy the prefix up to C (`C - R` tokens); private rows past C are never copied.
        let mut tail_copies = Vec::new();
        if c > r
            && let Some(mut frag) = valid_frag
        {
            let copy_tokens = (c - r) as u32;
            debug_assert!(copy_tokens > 0 && u64::from(copy_tokens) < pt);
            frag.valid_tokens = copy_tokens;
            tail_copies.push(frag);
        }

        let rows = groups.total_rows();
        let group_count = selected_groups_mask.count_ones();
        if c == base_cursor && rows == 0 && residual_mask == 0 && tail_copies.is_empty() {
            continue;
        }

        let score = (c, rows, group_count, std::cmp::Reverse(cand.transfer_cost));
        if score > best_score {
            best_score = score;
            best_plan = RestorePlan {
                prompt_len,
                protected_end: r,
                available_kv_end: k,
                cursor: c,
                prefill_work: n,
                alignment_replay,
                is_handoff: false,
                frontier: Some(FrontierSource {
                    source_position: cand.source_position,
                    generation: cand.generation,
                    residual_mask,
                    has_exact_residual: residual_mask != 0,
                }),
                groups,
                selected_groups_mask,
                tail_copies,
            };
        }
    }

    // Rank against the original prefix first, so fallback replay never
    // displaces a usable snapshot. Each uncovered group must warm its window.
    if best_plan.frontier.is_none() && !policy.page_independent {
        let limit = r.min(prompt_len.saturating_sub(policy.max_window()));
        if limit < best_plan.cursor {
            let (cursor, _, rounded) = legal_cursor(policy, limit, media_spans, None);
            best_plan = policy.prefix_only(prompt_len, r, cursor);
            best_plan.alignment_replay = rounded;
        }
    }
    best_plan
}

/// Same-request continuation preserves the exact cut with no prefill. A
/// short or empty interval is valid if the producer actually saved it.
#[allow(clippy::too_many_arguments)]
pub fn plan_handoff_restore(
    policy: &RestorePolicy,
    prompt_len: u64,
    source_position: u64,
    protected_end: u64,
    generation: u64,
    saved_groups: GroupRanges,
    residual_mask: u32,
    residual_complete: bool,
) -> Result<RestorePlan, HandoffRestoreError> {
    let pt = policy.page_tokens.max(1);
    if !protected_end.is_multiple_of(pt) || protected_end > source_position {
        return Err(HandoffRestoreError::InvalidProtectedExtent);
    }
    if saved_groups.len() < policy.groups.len() {
        return Err(HandoffRestoreError::InvalidGroupInterval);
    }
    for (g, rule) in saved_groups.iter().zip(&policy.groups) {
        if !g.is_valid_for_cut(source_position)
            || (!g.is_empty() && (g.end != source_position || g.len() > rule.window))
        {
            return Err(HandoffRestoreError::InvalidGroupInterval);
        }
    }
    let mask = residual_at(policy, source_position, residual_mask, residual_complete);
    if !source_position.is_multiple_of(policy.alignment.max(1)) && mask == 0 {
        return Err(HandoffRestoreError::MissingResidual);
    }
    let groups = if saved_groups.len() == policy.groups.len() {
        saved_groups
    } else {
        saved_groups
            .iter()
            .copied()
            .take(policy.groups.len())
            .collect()
    };
    let selected_groups_mask = selected_mask(&groups);

    Ok(RestorePlan {
        prompt_len,
        protected_end,
        available_kv_end: source_position,
        cursor: source_position,
        prefill_work: 0,
        alignment_replay: 0,
        is_handoff: true,
        frontier: Some(FrontierSource {
            source_position,
            generation,
            residual_mask: mask,
            has_exact_residual: mask != 0,
        }),
        groups,
        selected_groups_mask,
        tail_copies: Vec::new(),
    })
}

/// Validates a `RestorePlan` against the actual admitted lease mapping and protected extent.
pub fn validate_restore_plan(
    plan: &RestorePlan,
    policy: &RestorePolicy,
    media_spans: &[(u32, u32)],
    installed_protected_end: u64,
    mapped_pages: u64,
) -> Result<(), &'static str> {
    let pt = policy.page_tokens.max(1);
    if !plan.protected_end.is_multiple_of(pt) {
        return Err("protected_end is not page-aligned");
    }
    if plan.protected_end != installed_protected_end {
        return Err("protected_end does not match installed immutable prefix");
    }
    if plan.available_kv_end < plan.protected_end || plan.cursor > plan.available_kv_end {
        return Err("cursor or protected extent exceeds available KV");
    }
    let required_pages = plan.cursor.max(plan.protected_end).div_ceil(pt);
    if !policy.page_independent && mapped_pages < required_pages {
        return Err("lease page table too short for restore plan");
    }
    policy.validate()?;
    if plan.groups.len() != policy.groups.len()
        || plan.selected_groups_mask != selected_mask(&plan.groups)
    {
        return Err("restored intervals disagree with selected groups");
    }
    for (range, rule) in plan.groups.iter().zip(&policy.groups) {
        let valid_end = if plan.is_handoff {
            range.end <= plan.cursor && (range.is_empty() || range.end == plan.cursor)
        } else {
            let anchor = rule.anchor(plan.cursor, plan.prompt_len);
            range.end == anchor && (anchor == plan.cursor || range.is_empty())
        };
        if !valid_end || range.begin > range.end || range.len() > rule.window {
            return Err("invalid restore interval");
        }
        if plan.frontier.is_some()
            && !plan.is_handoff
            && !policy.page_independent
            && range.len()
                < rule
                    .window
                    .min(plan.prompt_len)
                    .saturating_sub(plan.prefill_work)
        {
            return Err("insufficient history for restore");
        }
    }
    if let Some(f) = plan.frontier {
        if plan.available_kv_end > f.source_position {
            return Err("available KV exceeds frontier source");
        }
        if f.has_exact_residual {
            if plan.cursor.is_multiple_of(policy.alignment)
                || f.source_position != plan.cursor
                || policy.residual_mask == 0
                || f.residual_mask != policy.residual_mask
            {
                return Err("invalid residual proof");
            }
        } else if f.residual_mask != 0 {
            return Err("residual mask without an exact proof");
        }
    } else {
        if plan.available_kv_end != plan.protected_end || plan.selected_groups_mask != 0 {
            return Err("restore plan references missing frontier data");
        }
        let minimum = if policy.page_independent {
            policy.replay_tokens
        } else {
            policy.replay_tokens.max(policy.max_window())
        };
        if plan.cursor > plan.prompt_len.saturating_sub(minimum) {
            return Err("prefix-only restore omits required replay");
        }
    }
    if plan.is_handoff {
        let Some(f) = plan.frontier else {
            return Err("handoff restore plan missing frontier metadata");
        };
        if plan.cursor != f.source_position
            || plan.prefill_work != 0
            || plan.alignment_replay != 0
            || !plan.tail_copies.is_empty()
        {
            return Err("handoff restore plan violated exact continuation invariants");
        }
        if !plan.cursor.is_multiple_of(policy.alignment) && !f.has_exact_residual {
            return Err("unaligned handoff cursor missing exact residual");
        }
        return Ok(());
    }
    if plan.prompt_len == 0
        || plan.cursor >= plan.prompt_len
        || plan.available_kv_end > plan.prompt_len
        || (!policy.page_independent && plan.available_kv_end - plan.protected_end >= pt)
    {
        return Err("new request restore cursor violates P-1 rule");
    }
    if legal_multimodal_cut(plan.cursor, media_spans) != plan.cursor {
        return Err("restore cursor splits a multimodal media span");
    }
    if plan.prefill_work != plan.prompt_len - plan.cursor {
        return Err("prefill_work mismatch");
    }
    if !plan.cursor.is_multiple_of(policy.alignment)
        && !plan.frontier.is_some_and(|f| f.has_exact_residual)
    {
        return Err("unaligned restore cursor missing exact residual");
    }
    if plan.alignment_replay > plan.available_kv_end.min(plan.prompt_len - 1) - plan.cursor {
        return Err("alignment replay exceeds available history");
    }
    if !policy.page_independent && plan.cursor > plan.protected_end {
        let [tc] = plan.tail_copies.as_slice() else {
            return Err("cursor past protected_end requires exactly one tail copy descriptor");
        };
        let source = plan.frontier.ok_or("tail copy without source")?;
        if !fragment_covers(*tc, plan.protected_end, source.source_position, pt)
            || u64::from(tc.valid_tokens) != plan.cursor - plan.protected_end
        {
            return Err("tail copy descriptor mismatch with C - R");
        }
    } else if !plan.tail_copies.is_empty() {
        return Err("unexpected tail copy without a writable tail");
    }
    Ok(())
}

/// The same descriptor space may have different physical budgets on different workspaces.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ArenaConfig {
    pub align: u64,
    pub max: u64,
    pub stride: u64,
    pub budget: Option<u64>,
    pub aligned_payload: bool,
}

impl ArenaConfig {
    pub fn from_caps(caps: &Capabilities, kind: KindId) -> Option<Self> {
        let (align, max) = caps.span_spec(kind)?;
        Some(Self {
            align,
            max,
            stride: max.checked_next_multiple_of(align)?,
            budget: caps.arena_bytes(kind),
            aligned_payload: caps.aligned_payload(kind),
        })
    }

    pub fn bytes(self, slots: u32, workspace: bool) -> Option<u64> {
        if self.align == 0 || self.stride == 0 {
            return None;
        }
        let limit = self.stride.checked_mul(u64::from(slots))?;
        let bytes = if workspace {
            self.budget.unwrap_or(limit)
        } else {
            limit
        };
        (bytes <= limit && bytes.is_multiple_of(self.align) && (slots == 0 || bytes >= self.stride))
            .then_some(bytes)
    }

    pub fn configure(
        self,
        dir: &mut keel_pages::Directory,
        region: keel_pages::RegionId,
        slots: u32,
        workspace: bool,
    ) -> Result<(), keel_pages::ConfigError> {
        let bytes = self
            .bytes(slots, workspace)
            .ok_or(keel_pages::ConfigError::TooManySlots)?;
        dir.configure_arena(region, bytes, self.align, self.max)
    }
}

#[test]
fn million_slot_geometry_and_late_suffix_intersections() {
    let mut arena = ArenaConfig {
        align: 256,
        max: 65536,
        stride: 65536,
        budget: Some(44 << 30),
        aligned_payload: true,
    };
    assert_eq!(arena.bytes(1 << 20, false), Some(64 << 30));
    assert_eq!(arena.bytes(1 << 20, true), Some(44 << 30));
    arena.stride = u64::MAX;
    assert_eq!(arena.bytes(1 << 20, true), None);
    arena.align = 0;
    assert_eq!(arena.bytes(0, false), None);
    let end = 1 << 20;
    assert_eq!(prefill_late_rows(end - 256, 128, end, 128), 0);
    assert_eq!(prefill_late_rows(end - 256, 150, end, 128), 22);
    assert_eq!(prefill_late_rows(end - 1, usize::MAX, end, 128), 1);
    assert_eq!(prefill_late_rows(end, 1, end, 128), 0);
}

/// Replay alignment and history come from the selected model adapter / restore policy.
pub fn prefix_restore_pos(caps: &Capabilities, prefix: u64, prompt: u64, boundary: bool) -> u64 {
    let upper = prompt.saturating_sub(1);
    if boundary
        && prefix <= upper
        && caps
            .replay
            .as_ref()
            .is_none_or(|r| prefix.is_multiple_of(r.alignment.max(1)))
    {
        return prefix;
    }
    if caps.replay.is_none() {
        return 0;
    }
    let policy = RestorePolicy::from_caps(caps);
    plan_restore(&policy, prompt, prefix, &[], &[]).cursor
}

pub fn can_checkpoint(caps: &Capabilities) -> bool {
    let mut any = false;
    for kind in &caps.kv_kinds {
        if kind.coverage == Coverage::Handoff {
            if !caps.reusable(kind.id) {
                return false;
            }
            any = true;
        }
    }
    any
}

fn append_replay_identity(buf: &mut Vec<u8>, caps: &Capabilities) {
    // State bytes cannot be reused under a different interval or residual
    // interpretation, even when the immutable page data is compatible.
    buf.push(u8::from(caps.replay.is_some()));
    if let Some(replay) = &caps.replay {
        buf.extend_from_slice(&replay.alignment.to_le_bytes());
        buf.extend_from_slice(&replay.residual_mask.to_le_bytes());
        buf.extend_from_slice(&replay.replay_tokens.to_le_bytes());
        buf.extend_from_slice(&(replay.groups.len() as u32).to_le_bytes());
        for group in &replay.groups {
            buf.extend_from_slice(&group.window.to_le_bytes());
            buf.extend_from_slice(&group.restart_tail.to_le_bytes());
        }
    }
}

pub struct ResumeInput<'a> {
    pub scope: u128,
    pub format: u128,
    page_size: usize,
    checkpoint_alignment: u64,
    tokens: &'a [u32],
    keys: &'a [PageKey],
    media: &'a [MediaInput],
}

impl<'a> ResumeInput<'a> {
    pub fn new(
        caps: &Capabilities,
        tenant: &[u8],
        tokens: &'a [u32],
        keys: &'a [PageKey],
        media: &'a [MediaInput],
    ) -> Self {
        let scope = Salt::new(1, tenant).0;
        let mut identity = Vec::new();
        identity.extend_from_slice(
            &caps
                .handoff_tag()
                .expect("validated capabilities")
                .to_le_bytes(),
        );
        identity.extend_from_slice(
            &caps
                .prefix_tag()
                .expect("validated capabilities")
                .to_le_bytes(),
        );
        identity.extend_from_slice(&caps.page_tokens.to_le_bytes());
        append_replay_identity(&mut identity, caps);
        for k in &caps.kv_kinds {
            let format = caps.cache_format(k.id).as_bytes();
            identity.extend_from_slice(&(format.len() as u64).to_le_bytes());
            identity.extend_from_slice(format);
            let layout = caps.sharding(k.id).encode();
            identity.extend_from_slice(&(layout.len() as u64).to_le_bytes());
            identity.extend_from_slice(&layout);
        }
        Self {
            scope,
            format: XxHash3_128::oneshot(&identity),
            page_size: caps.page_tokens as usize,
            checkpoint_alignment: caps
                .replay
                .as_ref()
                .filter(|r| r.residual_mask == 0)
                .map_or(1, |r| r.alignment.max(1)),
            tokens,
            keys,
            media,
        }
    }

    /// The last prompt token must execute to produce logits for a new request.
    pub fn max_position(&self) -> u64 {
        self.tokens.len().saturating_sub(1) as u64
    }

    pub fn prompt_len(&self) -> u64 {
        self.tokens.len() as u64
    }

    pub fn media_spans(&self) -> Vec<(u32, u32)> {
        self.media.iter().map(|m| m.span).collect()
    }

    pub fn valid(&self, pos: u64) -> bool {
        self.page_size > 0
            && pos > 0
            && pos <= self.max_position()
            && pos.is_multiple_of(self.checkpoint_alignment)
            && (pos as usize / self.page_size) <= self.keys.len()
            && !self
                .media
                .iter()
                .any(|m| u64::from(m.span.0) < pos && pos < u64::from(m.span.1))
    }

    /// Publication can use the full prompt. Restore candidates must also pass `valid`.
    pub fn key(&self, position: u64) -> Option<CheckpointKey> {
        let end = usize::try_from(position).ok()?;
        let full = end.checked_div(self.page_size)?;
        let start = full * self.page_size;
        let tail = self.tokens.get(start..end)?;
        let parent = self.keys.get(..full)?.last().copied();
        let digest = media_digest(start, end, self.media);
        Some(CheckpointKey::new(
            self.scope,
            self.format,
            position,
            parent,
            tail,
            digest.as_ref(),
        ))
    }
}

pub fn can_restore(s: &keel_engine_protocol::SamplingParams) -> bool {
    s.repetition_penalty == 1.0 && s.presence_penalty == 0.0 && s.frequency_penalty == 0.0
}

use keel_pages::{
    Directory, LeaseId, SlotId,
    catalog::{CheckpointRead, ReqNodeId},
};

/// Keeps the source group alive until the borrowing lease has stopped all physical reads.
pub struct RestoreGrant {
    pub read: CheckpointRead,
    pub parent: ReqNodeId,
    pub position: u64,
    pub copies: Vec<(KindId, LogicalAnchor, SlotId, SlotId)>,
}

/// Validates and pins a checkpoint restore against the admitted lease's actual mapping,
/// copy plan, and protected extent `R = matched * page_tokens`.
///
/// An exact state must cover all protected pages. A private tail can only
/// target the first writable page immediately after that chain.
pub fn restore(
    dir: &mut Directory,
    lease: LeaseId,
    candidates: impl IntoIterator<Item = CheckpointKey>,
    matched: u32,
    page_tokens: u32,
    independent: bool,
) -> Option<RestoreGrant> {
    let pt = u64::from(page_tokens).max(1);
    let protected_end = u64::from(matched) * pt;
    for key in candidates {
        let index = key.position / pt;
        if !independent && index != u64::from(matched) {
            continue;
        }
        let Some(id) = dir.find_checkpoint(key) else {
            continue;
        };
        let Ok((read, cp)) = dir.read_checkpoint(id, key) else {
            continue;
        };
        let plan = (|| {
            let view = dir.lease(lease)?;
            // Validate tail copy legality against protected extent R and actual lease mapping:
            // - A private tail copy MUST land at page `index == matched` (writable private page),
            //   never below R (which is immutable shared prefix) and never past `matched` (gap).
            if !independent {
                let tail_tokens = key.position % pt;
                if !cp.tail.is_empty() {
                    if index != u64::from(matched) || tail_tokens == 0 {
                        return None;
                    }
                } else if tail_tokens != 0 && key.position > protected_end {
                    // Missing tail fragment cannot supply KV past R.
                    return None;
                }
            }
            let mut copies = Vec::with_capacity(cp.states.len() + cp.tail.len());
            for (k, src) in cp.states {
                let dst = *view
                    .private()
                    .iter()
                    .find(|s| dir.region_kind(s.region()) == Some(k))?;
                match (dir.span(src), dir.span(dst)) {
                    (Some(a), Some(b)) if a.len > 0 && a.len <= b.capacity => (),
                    (None, None) => (),
                    _ => return None,
                }
                copies.push((
                    KindId(k.0),
                    LogicalAnchor::State {
                        position: key.position,
                    },
                    src,
                    dst,
                ));
            }
            for (k, src) in cp.tail {
                let table = view.table(k)?;
                let dst = *table.get(index as usize)?;
                // Destination for a partial tail must be a writable private slot past the
                // shared prefix (never alias the source slot itself).
                if dst == src {
                    return None;
                }
                copies.push((
                    KindId(k.0),
                    LogicalAnchor::Tail {
                        index: index as u32,
                        valid_tokens: (key.position % pt) as u32,
                    },
                    src,
                    dst,
                ));
            }
            Some(copies)
        })();
        if let Some(copies) = plan {
            return Some(RestoreGrant {
                read,
                parent: id,
                position: key.position,
                copies,
            });
        }
        let _ = dir.finish_checkpoint_read(read);
    }
    None
}

// ---------------------------------------------------------------------------
// Shared Host Frontier Group Lookup, Anchor Indexing & Witness Evaluation
// ---------------------------------------------------------------------------

/// Packs a [`keel_pages::FrontierGroupId`] into a unique `u64` candidate generation key.
pub const fn frontier_group_generation_key(id: keel_pages::FrontierGroupId) -> u64 {
    ((id.generation() as u64) << 32) | (id.index() as u64)
}

/// Unpacks a candidate generation key back into a [`keel_pages::FrontierGroupId`].
pub const fn frontier_group_id_from_key(key: u64) -> keel_pages::FrontierGroupId {
    keel_pages::FrontierGroupId::from_raw(key as u32, (key >> 32) as u32)
}

/// Count the union of ranks covered by the tail and snapshot. A compact mask
/// keeps the common case allocation-free. Zero vetoes an unrepresentable grant.
pub fn frontier_rank_count(caps: &Capabilities) -> u16 {
    let mut low = 0u64;
    let mut high = std::collections::HashSet::new();
    for k in &caps.kv_kinds {
        if matches!(k.coverage, Coverage::EveryPage | Coverage::Handoff) {
            for r in &k.ranks {
                if r.rank < 64 {
                    low |= 1u64 << r.rank;
                } else {
                    high.insert(r.rank);
                }
            }
        }
    }
    u16::try_from(low.count_ones() as usize + high.len()).unwrap_or(0)
}

/// Computes the deterministic [`keel_pages::TpLayout`] compatibility identity for
/// a replica's negotiated [`Capabilities`].
pub fn frontier_tp_layout(caps: &Capabilities) -> keel_pages::TpLayout {
    let rank_count = frontier_rank_count(caps);
    let mut buf = Vec::with_capacity(128);
    buf.extend_from_slice(&rank_count.to_le_bytes());
    buf.extend_from_slice(&caps.page_tokens.to_le_bytes());
    let has_draft =
        caps.supports_mode(ExecMode::SpecDraft) || caps.supports_mode(ExecMode::SpecVerify);
    buf.push(u8::from(has_draft));
    append_replay_identity(&mut buf, caps);
    if let Some(tag) = caps.prefix_tag() {
        buf.extend_from_slice(&tag.to_le_bytes());
    }
    if let Some(tag) = caps.handoff_tag() {
        buf.extend_from_slice(&tag.to_le_bytes());
    }
    for k in &caps.kv_kinds {
        buf.extend_from_slice(&k.id.0.to_le_bytes());
        buf.push(match k.coverage {
            Coverage::EveryPage => 1,
            Coverage::Boundary => 2,
            Coverage::Handoff => 3,
        });
        buf.extend_from_slice(caps.cache_format(k.id).as_bytes());
        buf.extend_from_slice(&caps.sharding(k.id).encode());
        for r in &k.ranks {
            buf.extend_from_slice(&r.rank.to_le_bytes());
            buf.extend_from_slice(r.packing.as_bytes());
        }
    }
    let hash = XxHash3_128::oneshot(&buf);
    keel_pages::TpLayout {
        rank_count,
        layout_tag: hash as u64,
    }
}

/// Returns the 16-byte media digest intersecting token index `pos_idx`, if any.
pub fn frontier_media_digest_at(pos_idx: usize, media: &[MediaInput]) -> Option<[u8; 16]> {
    media_digest(pos_idx, pos_idx.checked_add(1)?, media)
}

/// Builds the primary anchor, bounded anchor-bucket list (intersecting the last
/// `sliding_window` tokens plus the anchor before any partial tail and root `0`),
/// and bounded rolling per-cut witnesses through `cut_pos`.
#[allow(clippy::too_many_arguments)]
pub fn build_frontier_anchors_and_witnesses(
    page_incarnation: impl Fn(PageKey) -> Option<u64>,
    scope: u128,
    format: u128,
    page_tokens: u32,
    sliding_window: u64,
    tokens: &[u32],
    page_keys: &[PageKey],
    media: &[MediaInput],
    cut_pos: u64,
) -> Option<(
    keel_pages::FrontierAnchor,
    Vec<keel_pages::FrontierAnchor>,
    Vec<keel_pages::CutWitness>,
)> {
    let pt = u64::from(page_tokens).max(1);
    let cut_usize = usize::try_from(cut_pos).ok()?;
    if cut_pos == 0 || cut_usize > tokens.len() {
        return None;
    }
    let full_pages = (cut_pos / pt) as usize;
    if full_pages > page_keys.len() {
        return None;
    }
    let primary_anchor = if full_pages == 0 {
        keel_pages::FrontierAnchor::Root { scope }
    } else {
        let key = page_keys[full_pages - 1];
        let inc = page_incarnation(key)?;
        keel_pages::FrontierAnchor::Page {
            key,
            incarnation: inc,
        }
    };

    // Determine earliest indexed page start intersecting [cut_pos - sliding_window, cut_pos)
    // while keeping witness length within MAX_FRONTIER_WITNESSES.
    let win_start = cut_pos.saturating_sub(sliding_window);
    let earliest_base = cut_pos.saturating_sub(keel_pages::MAX_FRONTIER_WITNESSES as u64);
    let mut earliest_page = (win_start / pt).max(earliest_base.div_ceil(pt)) as usize;
    if earliest_page > full_pages {
        // Even the partial tail cannot be witnessed within the storage limit.
        return None;
    }
    // Keep anchor count within MAX_INDEXED_ANCHORS (4).
    if full_pages.saturating_sub(earliest_page) + 1 > keel_pages::MAX_INDEXED_ANCHORS {
        earliest_page = full_pages
            .saturating_add(1)
            .saturating_sub(keel_pages::MAX_INDEXED_ANCHORS);
    }

    let mut indexed_anchors = Vec::with_capacity(keel_pages::MAX_INDEXED_ANCHORS);
    if earliest_page == 0 {
        indexed_anchors.push(keel_pages::FrontierAnchor::Root { scope });
    }
    for key in page_keys
        .iter()
        .take(full_pages)
        .skip(earliest_page.saturating_sub(1))
    {
        if indexed_anchors.len() >= keel_pages::MAX_INDEXED_ANCHORS {
            break;
        }
        if let Some(inc) = page_incarnation(*key) {
            let anchor = keel_pages::FrontierAnchor::Page {
                key: *key,
                incarnation: inc,
            };
            if !indexed_anchors.contains(&anchor) {
                indexed_anchors.push(anchor);
            }
        }
    }
    if !indexed_anchors.contains(&primary_anchor) {
        if indexed_anchors.len() >= keel_pages::MAX_INDEXED_ANCHORS {
            indexed_anchors.pop();
        }
        indexed_anchors.push(primary_anchor);
    }

    let base_pos = (earliest_page as u64) * pt;
    let base_usize = base_pos as usize;
    let predecessor = earliest_page.checked_sub(1).map(|i| page_keys[i]);
    let witnesses = keel_pages::build_witnesses(
        scope,
        format,
        predecessor,
        base_pos,
        &tokens[base_usize..cut_usize],
        |rel| frontier_media_digest_at(base_usize + rel, media),
    )
    .ok()?;
    Some((primary_anchor, indexed_anchors, witnesses))
}

/// Verified host frontier candidate resolved against live directory anchors and
/// rolling witnesses, ready for [`plan_restore`] and pinning.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedFrontierMatch {
    pub group_id: keel_pages::FrontierGroupId,
    pub tier: keel_pages::FrontierTier,
    pub node: keel_pages::FrontierNodeId,
    pub exact: bool,
    pub candidate: FrontierCandidate,
}

/// Queries the host `FrontierDirectory` embedded in `dir` (exact lookup first,
/// then bounded anchor-bucket scan), verifies canonical page incarnations up to
/// `R = matched * B`, computes the proven common prefix via rolling witnesses,
/// and constructs [`FrontierCandidate`]s supporting both:
/// - overlapping private tails (`FrontierPrivateTail`), and
/// - forks inside an older branch's sealed full page (`SealedPageClone`).
#[allow(clippy::too_many_arguments)]
pub fn evaluate_frontier_candidates(
    dir: &Directory,
    policy: &RestorePolicy,
    caps: &Capabilities,
    scope: u128,
    format: u128,
    tokens: &[u32],
    page_keys: &[PageKey],
    media: &[MediaInput],
    matched: u32,
    max_candidates: usize,
    transfer_cost_fn: impl Fn(
        keel_pages::FrontierTier,
        keel_pages::FrontierNodeId,
        Option<(PageKey, u64)>,
    ) -> Option<u64>,
) -> Vec<ResolvedFrontierMatch> {
    let pt = policy.page_tokens.max(1);
    let prompt_len = tokens.len() as u64;
    if prompt_len == 0 || max_candidates == 0 {
        return Vec::new();
    }
    let matched_usize = matched as usize;
    if matched_usize > page_keys.len() || u64::from(matched) > prompt_len / pt {
        return Vec::new();
    }
    let protected_end = u64::from(matched) * pt;
    let tp_layout = frontier_tp_layout(caps);

    // Every eligible branch must carry the exact anchor at R. Earlier buckets
    // could exhaust the candidate budget with branches diverging before R.
    let anchor = if matched_usize == 0 {
        keel_pages::FrontierAnchor::Root { scope }
    } else {
        let key = page_keys[matched_usize - 1];
        let Some(incarnation) = dir.page_incarnation(key) else {
            return Vec::new();
        };
        keel_pages::FrontierAnchor::Page { key, incarnation }
    };

    // Check exact lookup at P - 1 first if P - 1 >= R (common fast path when prompt extends F directly).
    let exact_key = if prompt_len > 1 && (prompt_len - 1) >= protected_end {
        let exact_pos = prompt_len - 1;
        let full = (exact_pos / pt) as usize;
        if full == matched_usize {
            build_frontier_anchors_and_witnesses(
                |k| dir.page_incarnation(k),
                scope,
                format,
                caps.page_tokens,
                policy.max_window(),
                tokens,
                page_keys,
                media,
                exact_pos,
            )
            .and_then(|(primary_anchor, _, witnesses)| {
                let cut_witness = witnesses.last()?.digest;
                Some(keel_pages::ExactCutKey {
                    scope,
                    format,
                    tp_layout,
                    point: keel_pages::FrontierPoint::Output,
                    position: exact_pos,
                    primary_anchor,
                    tail_len: (exact_pos % pt) as u32,
                    cut_witness,
                })
            })
        } else {
            None
        }
    } else {
        None
    };

    let query = keel_pages::FrontierLookupQuery {
        scope,
        format,
        tp_layout,
        exact_key,
        anchors: &[anchor],
        max_candidates,
    };
    let raw_candidates = dir.find_frontier_candidates(&query);
    let mut out = Vec::with_capacity(raw_candidates.len());

    for cand in raw_candidates {
        let Some(rec) = dir.frontiers().get(cand.id) else {
            continue;
        };
        if rec.witnesses.is_empty() || u64::from(rec.page_tokens) != pt {
            continue;
        }
        if !rec.indexed_anchors.contains(&anchor) {
            continue;
        }

        // Reconstruct candidate's witness base position and verify base_pos <= R.
        let first_w = rec.witnesses[0].position;
        let rec_base =
            if rec.witnesses.len() == 1 && first_w == rec.position && rec.position % pt == 0 {
                rec.position
            } else {
                first_w.saturating_sub(1)
            };
        if rec_base > protected_end || rec_base % pt != 0 {
            continue;
        }
        let base_page = (rec_base / pt) as usize;
        if base_page > matched_usize {
            continue;
        }
        let probe_end = (rec.position.min(prompt_len)) as usize;
        let base_usize = rec_base as usize;
        if probe_end < base_usize {
            continue;
        }
        let predecessor = base_page.checked_sub(1).map(|i| page_keys[i]);
        let Ok(probe) = keel_pages::build_witnesses(
            scope,
            format,
            predecessor,
            rec_base,
            &tokens[base_usize..probe_end],
            |rel| frontier_media_digest_at(base_usize + rel, media),
        ) else {
            continue;
        };
        let Some(common_prefix_end) = rec.longest_matching_cut(&probe) else {
            continue;
        };
        if common_prefix_end == 0 {
            continue;
        }

        // Determine optional partial-page fragment past R:
        // Case 1: Overlapping private tail in the frontier group itself (F / B == matched).
        // Case 2: Fork inside an older branch's sealed full page (F / B > matched).
        let mut sealed_fork_key: Option<(PageKey, u64)> = None;
        let mut fragment = if common_prefix_end > protected_end && !policy.page_independent {
            let rec_full_pages = (rec.position / pt) as usize;
            let want_tokens = (common_prefix_end - protected_end).min(pt.saturating_sub(1)) as u32;
            if rec_full_pages == matched_usize && rec.tail_len > 0 && want_tokens > 0 {
                let valid = want_tokens.min(rec.tail_len);
                Some(TailCopyDescriptor {
                    page_index: matched_usize as u32,
                    valid_tokens: valid,
                    source: TailCopySource::FrontierPrivateTail {
                        frontier_generation: rec.alloc.generation,
                        source_tail_tokens: rec.tail_len,
                    },
                })
            } else if rec_full_pages > matched_usize && want_tokens > 0 {
                // Find the older branch's sealed page at depth == matched + 1 whose parent matches R.
                let expected_parent = matched_usize.checked_sub(1).map(|i| page_keys[i]);
                let old_page = rec.indexed_anchors.iter().find_map(|a| {
                    let keel_pages::FrontierAnchor::Page { key, incarnation } = *a else {
                        return None;
                    };
                    if dir.page_depth(key) == Some((matched_usize + 1) as u32)
                        && dir.page_parent(key) == Some(expected_parent)
                        && dir.page_incarnation(key) == Some(incarnation)
                        && dir.page_copies(key, incarnation).is_some()
                    {
                        Some((key, incarnation))
                    } else {
                        None
                    }
                });
                if let Some((source_page_key, source_incarnation)) = old_page {
                    sealed_fork_key = Some((source_page_key, source_incarnation));
                    Some(TailCopyDescriptor {
                        page_index: matched_usize as u32,
                        valid_tokens: want_tokens,
                        source: TailCopySource::SealedPageClone {
                            source_page_key,
                            source_incarnation,
                        },
                    })
                } else {
                    // Fragment cannot be proved/read -> K remains R, history may still help at R.
                    None
                }
            } else {
                None
            }
        } else {
            None
        };

        let transfer_cost = match transfer_cost_fn(cand.tier, cand.node, sealed_fork_key) {
            Some(cost) => cost,
            None if sealed_fork_key.is_some() => {
                // The host snapshot can still contribute history at R even when
                // the branch's full page has no readable path to this replica.
                let Some(cost) = transfer_cost_fn(cand.tier, cand.node, None) else {
                    continue;
                };
                fragment = None;
                cost
            }
            None => continue,
        };

        let saved_groups = rec.intervals.clone();
        let gen_key = frontier_group_generation_key(cand.id);
        out.push(ResolvedFrontierMatch {
            group_id: cand.id,
            tier: cand.tier,
            node: cand.node,
            exact: cand.exact || common_prefix_end == rec.position,
            candidate: FrontierCandidate {
                generation: gen_key,
                source_position: rec.position,
                common_prefix_end,
                anchor_incarnation_matches: true,
                fragment,
                saved_groups,
                residual_mask_at_f: rec.residual.valid_mask,
                residual_complete_at_f: rec.residual.complete_at_cut,
                transfer_cost,
            },
        });
    }
    out
}

/// Selects the single best restore plan from `matches` using the authoritative
/// pure planner [`plan_restore`] and returns `(plan, winning_match)`.
pub fn select_best_frontier_restore(
    policy: &RestorePolicy,
    prompt_len: u64,
    protected_end: u64,
    media_spans: &[(u32, u32)],
    matches: &[ResolvedFrontierMatch],
) -> (RestorePlan, Option<ResolvedFrontierMatch>) {
    let candidates = matches.iter().map(|m| &m.candidate);
    let plan = plan_candidates(policy, prompt_len, protected_end, media_spans, candidates);
    let selected = plan.frontier.and_then(|src| {
        matches
            .iter()
            .find(|m| m.candidate.generation == src.generation)
            .cloned()
    });
    (plan, selected)
}
