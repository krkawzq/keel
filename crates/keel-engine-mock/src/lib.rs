//! Standalone deterministic Engine Slave mock implementing the `keel-engine-protocol`
//! Master <-> Engine IPC contract.
//!
//! Runs as an independent OS process (either spawned via `KEEL_ENGINE_FD` or
//! listening on a Unix domain socket), imports Master-owned Host/GPU KV pools,
//! writes deterministic signatures into shared KV pages and state slots, and
//! executes asynchronous pipelined batches including Lookahead Decode and
//! SpecDraft/SpecVerify.

use std::collections::HashMap;
use std::io;
use std::os::fd::OwnedFd;
use std::path::PathBuf;
use std::time::Duration;

mod distributed;
pub use distributed::{run_distributed_slave, run_member};
pub use keel_engine_protocol::distributed::DistributedConfig;
mod groups;
mod scenario;
mod spans;
pub use scenario::MockScenario;

use keel_cuda::{Device, Driver, IpcDesc, IpcExport, IpcMapping};
use keel_engine_protocol::RegionId as PoolId;
use keel_engine_protocol::*;
mod backend;
use backend::*;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use twox_hash::XxHash3_64;

/// Configuration for a standalone mock Engine Slave process.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct MockConfig {
    pub exact_resume: bool,
    pub request_mode: bool,
    pub leased: bool,
    pub export_slots: Option<u32>,
    pub fused: bool,
    pub accept_proposals: Option<u16>,
    pub shapes: Vec<StepShape>,
    pub fail_extent_rank: Option<u32>,
    pub fail_bind: Option<u32>,
    pub fail_prepare: bool,
    pub deny_preserve_rank: Option<u32>,
    pub stale_result: bool,
    pub reverse_aux: bool,
    pub fail_transfer: Option<TransferOp>,
    pub script_scores: Vec<ScoreEntry>,
    pub model_id: String,
    pub cache_compat: String,
    pub page_tokens: u32,
    pub vocab_size: u32,
    pub sample_vocab: Option<u32>,
    /// Fixed completion for each slot, indexed by accepted generation progress.
    /// The last token ends the script with Length unless it is EOS or a stop.
    #[serde(default)]
    pub scripted_tokens: Option<Vec<u32>>,
    pub max_seqs: u32,
    pub max_batch_tokens: u32,
    pub max_queue_depth: u32,
    pub ranks: u32,
    /// Optional global participants for each declared kind in dense kind order.
    pub state_ranks: Vec<Vec<u32>>,
    pub replicated_pages: bool,
    /// Ordered shard IDs per page group. Empty distributes each page over all ranks.
    #[serde(default)]
    pub page_groups: Vec<Vec<u32>>,
    pub slot_bytes: u64,
    pub has_boundary: bool,
    pub has_handoff: bool,
    #[serde(default)]
    pub variable_pages: bool,
    #[serde(default)]
    pub variable_frontier: bool,
    #[serde(default)]
    pub reusable_frontier: bool,
    #[serde(default)]
    pub state_only: bool,
    #[serde(default)]
    pub arena_bytes: Option<u64>,
    pub support_spec: bool,
    pub gpu_ordinals: Vec<u32>,
    #[serde(default)]
    pub layout: KvLayout,
    pub layer_planes: u16,
    #[serde(default)]
    pub available_kv_bytes: Option<u64>,
    #[serde(default)]
    pub prepared_buckets: Vec<StepBucket>,
    #[serde(default)]
    pub extensions: Vec<keel_engine_protocol::ExtensionDescriptor>,
    pub extra_features: Vec<String>,
    /// Optional explicit execution modes override (defaults to all standard modes + spec if enabled).
    #[serde(default)]
    pub modes: Option<Vec<ExecMode>>,
    /// When true, advertise `aux.max_concurrency = 0` so `VISION_BATCH_V1` is not offered.
    #[serde(default)]
    pub disable_vision: bool,
}

impl Default for MockConfig {
    fn default() -> Self {
        Self {
            exact_resume: false,
            request_mode: false,
            leased: false,
            export_slots: None,
            fused: false,
            accept_proposals: None,
            shapes: vec![],
            fail_extent_rank: None,
            fail_bind: None,
            fail_prepare: false,
            deny_preserve_rank: None,
            stale_result: false,
            reverse_aux: false,
            fail_transfer: None,
            script_scores: vec![],
            model_id: "mock-model".into(),
            cache_compat: format!("{:032x}", 0x1122_3344_5566_7788_99aa_bbcc_ddee_ff01u128),
            page_tokens: 4,
            vocab_size: 1024,
            sample_vocab: None,
            scripted_tokens: None,
            max_seqs: 16,
            max_batch_tokens: 256,
            max_queue_depth: 4,
            ranks: 1,
            state_ranks: Vec::new(),
            replicated_pages: false,
            page_groups: Vec::new(),
            slot_bytes: 128,
            has_boundary: true,
            has_handoff: true,
            variable_pages: false,
            variable_frontier: false,
            reusable_frontier: false,
            state_only: false,
            arena_bytes: None,
            support_spec: true,
            gpu_ordinals: Vec::new(),
            layout: KvLayout::SlotMajor,
            layer_planes: 2,
            available_kv_bytes: None,
            prepared_buckets: Vec::new(),
            extensions: vec![],
            extra_features: Vec::new(),
            modes: None,
            disable_vision: false,
        }
    }
}

impl MockConfig {
    pub fn validate(&self) -> Result<(), String> {
        if self.ranks == 0 {
            return Err("mock execution requires at least one rank".into());
        }
        if self.layout == KvLayout::LayerMajor
            && (self.layer_planes == 0 || u64::from(self.layer_planes) > self.slot_bytes)
        {
            return Err("invalid layer plane count".into());
        }
        if !self.state_ranks.is_empty() {
            let count = if self.state_only {
                usize::from(self.has_handoff)
            } else {
                1 + usize::from(self.has_handoff) + usize::from(self.has_boundary)
            };
            if self.state_ranks.len() != count
                || self.state_ranks.iter().any(|participants| {
                    let mut seen = std::collections::HashSet::new();
                    participants.is_empty()
                        || participants
                            .iter()
                            .any(|&r| r >= self.ranks || !seen.insert(r))
                })
            {
                return Err("invalid per-kind mock rank sets".into());
            }
        }
        self.validate_groups()?;
        if let Some(tokens) = &self.scripted_tokens
            && (tokens.is_empty() || tokens.iter().any(|&id| id >= self.vocab_size))
        {
            return Err("expected a nonempty mock script of in-vocabulary tokens".into());
        }
        Ok(())
    }

    fn device_uuid(&self, rank: u32) -> Option<[u8; 16]> {
        let gpu = *self.gpu_ordinals.get(rank as usize)?;
        Driver::load(None).ok()?.device_uuid(gpu).ok()
    }

    /// Builds `Capabilities` matching this mock configuration.
    pub fn capabilities(&self) -> Capabilities {
        let modes = if let Some(modes) = &self.modes {
            modes.clone()
        } else {
            let mut modes = vec![
                ExecMode::Prefill,
                ExecMode::ChunkedPrefill,
                ExecMode::Decode,
                ExecMode::Mixed,
            ];
            if self.support_spec {
                modes.push(ExecMode::SpecDraft);
                modes.push(ExecMode::SpecVerify);
            }
            modes
        };

        let make_ranks = || -> Vec<KvRankSpec> {
            (0..self.ranks)
                .map(|r| {
                    let half = self.slot_bytes / 2;
                    let gpu_ordinal = self.gpu_ordinals.get(r as usize).copied();
                    let parts = match self.layout {
                        KvLayout::SlotMajor => vec![
                            PartSpec {
                                offset: 0,
                                len: half,
                            },
                            PartSpec {
                                offset: half,
                                len: self.slot_bytes - half,
                            },
                        ],
                        KvLayout::LayerMajor => {
                            let count = u64::from(self.layer_planes);
                            (0..count)
                                .map(|i| PartSpec {
                                    offset: 0,
                                    len: if i + 1 == count {
                                        self.slot_bytes / count + self.slot_bytes % count
                                    } else {
                                        self.slot_bytes / count
                                    },
                                })
                                .collect()
                        }
                    };
                    KvRankSpec {
                        rank: r,
                        gpu_uuid: self.device_uuid(r),
                        gpu_ordinal,
                        // CPU mock ranks have no device locality to advertise.
                        numa: gpu_ordinal.map(|_| 0),
                        slot_bytes: self.slot_bytes,
                        part_ids: (0..parts.len()).map(|i| format!("part-{i}")).collect(),
                        parts,
                        layout: self.layout,
                        dtype: "u8".into(),
                        packing: "raw".into(),
                    }
                })
                .collect()
        };

        let mut kv_kinds = vec![KvKindSpec {
            id: KindId(0),
            name: "kv".into(),
            coverage: Coverage::EveryPage,
            schema: CacheKindSchema::default(),
            ranks: make_ranks(),
        }];
        let mut next_id = 1u16;
        if self.has_boundary {
            kv_kinds.push(KvKindSpec {
                id: KindId(next_id),
                name: "boundary".into(),
                coverage: Coverage::Boundary,
                schema: CacheKindSchema::default(),
                ranks: make_ranks(),
            });
            next_id += 1;
        }
        if self.has_handoff {
            kv_kinds.push(KvKindSpec {
                id: KindId(next_id),
                name: "handoff".into(),
                coverage: Coverage::Handoff,
                schema: CacheKindSchema::default(),
                ranks: make_ranks(),
            });
        }

        let extensions = self.declare_storage(&mut kv_kinds);
        for (kind, participants) in kv_kinds.iter_mut().zip(&self.state_ranks) {
            kind.ranks.retain(|r| participants.contains(&r.rank));
        }
        Capabilities {
            scheduling: Default::default(),
            replay: None,
            protocol_version: PROTOCOL_VERSION,
            engine_name: "keel-engine-mock".into(),
            build_id: "mock-v1".into(),
            model_id: self.model_id.clone(),
            cache_compat: self.cache_compat.clone(),
            page_tokens: self.page_tokens,
            vocab_size: self.vocab_size,
            max_seqs: self.max_seqs,
            max_batch_tokens: self.max_batch_tokens,
            max_queue_depth: self.max_queue_depth,
            modes,
            features: self.extra_features.clone(),
            kv_kinds,
            buckets: vec![StepBucket {
                mode: ExecMode::Decode,
                rows: vec![1, 4, 16],
                contexts: vec![256, 1024],
            }],
            extensions,
        }
    }

    /// Spawns the `keel-engine-mock` standalone slave binary and returns a connected `EngineClient`.
    pub fn spawn(&self, bin: impl Into<PathBuf>) -> Result<EngineClient, OpenError> {
        self.validate().map_err(OpenError::Invalid)?;
        let json_cfg = serde_json::to_string(self)
            .map_err(|e| OpenError::Invalid(format!("serialize MockConfig: {e}")))?;
        let mut spawn = SpawnConfig::new(bin);
        spawn.args.push("--config-json".into());
        spawn.args.push(json_cfg);
        spawn.client = ClientConfig::default();
        EngineClient::spawn(spawn, false)
    }
}

/// Locates the compiled `keel-engine-mock` binary adjacent to the current test executable.
pub fn mock_binary_path() -> PathBuf {
    if let Ok(path) = std::env::var("KEEL_ENGINE_MOCK_BIN") {
        return PathBuf::from(path);
    }
    let exe = std::env::current_exe().expect("current_exe");
    let dir = exe.parent().expect("exe parent");
    let candidate = dir.join("keel-engine-mock");
    if candidate.exists() {
        return candidate;
    }
    if let Some(parent) = dir.parent() {
        let up = parent.join("keel-engine-mock");
        if up.exists() {
            return up;
        }
    }
    candidate
}

enum AttachedMemory {
    Host(SharedMapping),
    #[allow(dead_code)]
    Device(IpcMapping),
}

struct AttachedPool {
    kind: KindId,
    rank: u32,
    replicated: bool,
    num_slots: u32,
    placements: Vec<PartPlacement>,
    mem: AttachedMemory,
    arena_bytes: Option<u64>,
}

impl AttachedPool {
    fn write_signature(&self, slot: u32, tag: u64) -> Result<(), u32> {
        if slot >= self.num_slots {
            return Err(2);
        }
        let AttachedMemory::Host(ref map) = self.mem else {
            return Ok(());
        };
        for (p_idx, placement) in self.placements.iter().enumerate() {
            let start = placement
                .base
                .checked_add(u64::from(slot).checked_mul(placement.stride).ok_or(3u32)?)
                .ok_or(3u32)? as usize;
            let len = placement.len as usize;
            if start.checked_add(len).is_none_or(|end| end > map.len()) {
                return Err(3);
            }
            let stamp = hash_u64(&[
                tag,
                if self.replicated {
                    0
                } else {
                    u64::from(self.rank)
                },
                p_idx as u64,
                u64::from(self.kind.0),
            ]);
            let bytes = stamp.to_le_bytes();
            // SAFETY: bounds verified against sealed memfd mapping length.
            let slice =
                unsafe { std::slice::from_raw_parts_mut(map.ptr().as_ptr().add(start), len) };
            for (i, b) in slice.iter_mut().enumerate() {
                *b = bytes[i % 8];
            }
        }
        Ok(())
    }

    fn read_signature(&self, slot: u32) -> Result<Option<u64>, u32> {
        if slot >= self.num_slots {
            return Err(2);
        }
        let AttachedMemory::Host(ref map) = self.mem else {
            return Ok(None);
        };
        let Some(first) = self.placements.first() else {
            return Ok(None);
        };
        if first.len < 8 {
            return Err(3);
        }
        let start = first
            .base
            .checked_add(u64::from(slot).checked_mul(first.stride).ok_or(3u32)?)
            .ok_or(3u32)? as usize;
        if start.checked_add(8).is_none_or(|end| end > map.len()) {
            return Err(3);
        }
        // SAFETY: bounds verified against sealed memfd mapping length.
        let slice = unsafe { std::slice::from_raw_parts(map.ptr().as_ptr().add(start), 8) };
        Ok(Some(u64::from_le_bytes(slice.try_into().unwrap())))
    }
}

#[derive(Clone)]
struct SlotState {
    cut_identity: Option<(AttemptId, u64)>,
    /// The mock uses a rolling fingerprint of the selected penalty history.
    penalty: Option<(StdPenalties, u64)>,
    banned: Vec<u32>,
    sampling: SamplingParams,
    max_new_tokens: u32,
    generated: u32,
    position: u64,
    rolling_hash: u64,
    last_token: Option<u32>,
    draft_tokens: Vec<u32>,
    finished: bool,
    /// kind -> logical page index -> (pool_id, virtual slot)
    page_tables: HashMap<KindId, Vec<Option<(PoolId, u32)>>>,
    span_tables: HashMap<KindId, Vec<Option<(PoolId, SpanEntry)>>>,
}

fn initial_hash(seed: u64) -> u64 {
    hash_u64(&[seed, 0x9e37_79b9_7f4a_7c15])
}
fn token_hash(hash: u64, token: u32, position: u64) -> u64 {
    hash_u64(&[hash, u64::from(token), position])
}

impl SlotState {
    fn new(sampling: SamplingParams, max_new_tokens: u32) -> Self {
        let seed = sampling.seed;
        Self {
            cut_identity: None,
            penalty: None,
            sampling,
            banned: vec![],
            max_new_tokens,
            generated: 0,
            position: 0,
            rolling_hash: initial_hash(seed),
            last_token: None,
            draft_tokens: Vec::new(),
            finished: false,
            page_tables: HashMap::new(),
            span_tables: HashMap::new(),
        }
    }

    fn mix_token(&mut self, tok: u32) {
        if let Some((policy, history)) = &mut self.penalty
            && (self.generated > 0 || policy.history_scope == PenaltyHistoryScope::PromptAndOutput)
        {
            *history = token_hash(*history, tok, self.position);
        }
        self.rolling_hash = token_hash(self.rolling_hash, tok, self.position);
        self.position += 1;
        self.last_token = Some(tok);
    }

    fn sample_next(&mut self, cfg: &MockConfig) -> (u32, Option<FinishReason>) {
        let mut next = match &cfg.scripted_tokens {
            Some(tokens) => tokens[self.generated as usize],
            None => {
                (hash_u64(&[
                    self.rolling_hash,
                    self.sampling.seed ^ self.penalty.map_or(0, |(_, h)| h),
                    u64::from(self.generated),
                ]) % u64::from(cfg.sample_vocab.unwrap_or(cfg.vocab_size).max(2)))
                    as u32
            }
        };
        for _ in 0..self.banned.len() {
            if !self.banned.contains(&next) {
                break;
            }
            next = (next + 1) % cfg.vocab_size;
        }
        self.generated += 1;
        let finish = self.finish_for(cfg, next);
        (next, finish)
    }
    fn finish_for(&mut self, cfg: &MockConfig, next: u32) -> Option<FinishReason> {
        let finish = if self.sampling.eos_token == Some(next) {
            Some(FinishReason::Eos)
        } else if self.sampling.stop_token_ids.contains(&next) {
            Some(FinishReason::Stop)
        } else if self.generated >= self.max_new_tokens
            || cfg
                .scripted_tokens
                .as_ref()
                .is_some_and(|s| self.generated as usize == s.len())
        {
            Some(FinishReason::Length)
        } else {
            None
        };
        if finish.is_some() {
            self.finished = true;
        }
        finish
    }
}

/// Negotiated record and enclosing operation supplied to the restore hook.
/// The envelope, scope, direction, cardinality and byte limit have been checked.
pub struct RestoreRecord<'a> {
    pub descriptor: &'a ExtensionDescriptor,
    pub record: ExtRecord<'a>,
    pub prompt_len: u64,
    pub cursor: u64,
    pub protected_end: u64,
    pub handoff: bool,
    pub snapshots: &'a [SnapshotRef],
}

type RestoreHook = Box<dyn Fn(RestoreRecord<'_>) -> Result<Option<u64>, &'static str> + Send>;

struct MockSlave {
    dispatch: Option<distributed::Dispatcher>,
    restore_hook: Option<RestoreHook>,
    state: Backend,
    cfg: MockConfig,
    caps: Capabilities,
    pools: HashMap<PoolId, Vec<AttachedPool>>,
    slots: HashMap<u32, SlotState>,
    prepared: bool,
    prepare_count: u32,
    inject_next_step_fault: Option<u32>,
    inject_crash_after_tickets: Option<u32>,
    tickets_processed: u32,
    scenario: Option<MockScenario>,
}

impl MockSlave {
    fn new(cfg: MockConfig) -> Self {
        let caps = cfg.capabilities();
        Self {
            state: Backend::default(),
            dispatch: None,
            restore_hook: None,
            cfg,
            caps,
            pools: HashMap::new(),
            slots: HashMap::new(),
            prepared: false,
            prepare_count: 0,
            inject_next_step_fault: None,
            inject_crash_after_tickets: None,
            tickets_processed: 0,
            scenario: None,
        }
    }

    fn attach_pool(
        &mut self,
        spec: RegionBinding,
        mut fds: Vec<OwnedFd>,
    ) -> Result<PoolId, String> {
        let arena_bytes = self.validate_arena(&spec)?;
        let mem = match spec.backing {
            RegionBacking::SharedHostMemfd { len, .. } => {
                let fd = fds
                    .pop()
                    .ok_or_else(|| "SharedHost AttachKvPool missing memfd".to_string())?;
                let map = SharedMapping::map(&fd, len as usize, true)
                    .map_err(|e| format!("map shared host kv pool: {e}"))?;
                AttachedMemory::Host(map)
            }
            RegionBacking::CudaDevice {
                desc_hex,
                handle_kind,
            } => {
                let desc_bytes = hex_decode(&desc_hex).map_err(|e| e.to_string())?;
                let desc = IpcDesc::from_bytes(&desc_bytes).map_err(|e| e.to_string())?;
                let fd = if handle_kind == RegionHandleKind::CudaVmmFd {
                    Some(
                        fds.pop()
                            .ok_or_else(|| "CudaDevice VMM AttachKvPool missing fd".to_string())?,
                    )
                } else {
                    None
                };
                let driver = Driver::load(None).map_err(|e| format!("load CUDA driver: {e}"))?;
                let caps = keel_cuda::probe(&driver).map_err(|e| format!("probe CUDA: {e}"))?;
                let ordinal = caps
                    .gpus
                    .iter()
                    .find(|g| g.pci_bus_id.eq_ignore_ascii_case(desc.pci_bus_id()))
                    .map(|g| g.ordinal)
                    .ok_or_else(|| format!("GPU {} not visible", desc.pci_bus_id()))?;
                let dev =
                    Device::open(&driver, ordinal).map_err(|e| format!("open CUDA device: {e}"))?;
                let mapping = dev
                    .ipc_import(&IpcExport { desc, fd })
                    .map_err(|e| format!("import CUDA IPC kv pool: {e}"))?;
                AttachedMemory::Device(mapping)
            }
        };

        let placements = spec.placements;
        let pool_id = spec.region_id;
        let count = if spec.storage == CacheStorage::Span {
            u32::MAX
        } else if let Some(s) = &spec.segmented
            && !s.ext_initially_mapped
        {
            s.base_slots
        } else {
            spec.slot_count
        };
        let ranks = self.pools.entry(pool_id).or_default();
        if ranks.iter().any(|r| {
            r.kind != spec.kind
                || r.rank == spec.rank
                || r.num_slots != count
                || r.arena_bytes != arena_bytes
        }) {
            return Err("inconsistent or duplicate rank in mock KV pool".into());
        }
        let pool = AttachedPool {
            kind: spec.kind,
            rank: spec.rank,
            replicated: spec.sharding.replicated,
            num_slots: count,
            placements,
            mem,
            arena_bytes,
        };
        if !self.cfg.page_groups.is_empty() && spec.kind == KindId(0) {
            pool.check_group_attachment()?;
        }
        ranks.push(pool);
        if !self.cfg.page_groups.is_empty()
            && ranks.len() == self.caps.kv_kinds[usize::from(spec.kind.0)].ranks.len()
        {
            ranks.sort_unstable_by_key(|r| r.rank);
        }
        Ok(pool_id)
    }

    fn write_kv_for_range(
        &self,
        slot: u32,
        start_pos: u64,
        end_pos: u64,
        writes: &mut Vec<WriteReceipt>,
    ) -> Result<(), u32> {
        let st = self.slots.get(&slot).ok_or(10u32)?;
        let pt = u64::from(self.cfg.page_tokens);
        let first_page = (start_pos / pt) as usize;
        let last_page = (end_pos.saturating_sub(1) / pt) as usize;
        if let Some(table) = st.page_tables.get(&KindId(0)) {
            for p in first_page..=last_page {
                if let Some(Some((pool_id, phys))) = table.get(p)
                    && let Some(ranks) = self.pools.get(pool_id)
                {
                    let tag = hash_u64(&[st.rolling_hash, p as u64]);
                    for pool in ranks {
                        pool.write_signature(*phys, tag)?;
                    }
                }
            }
        }
        if self.cfg.variable_pages && !self.cfg.state_only {
            let kind = KindId(0);
            let table = st.span_tables.get(&kind).ok_or(20u32)?;
            for p in first_page..=last_page {
                let &(pool_id, span) = table.get(p).and_then(Option::as_ref).ok_or(2u32)?;
                if span.len != 0 {
                    continue;
                }
                let index = u32::try_from(p).map_err(|_| 3u32)?;
                let full = (p as u64) < end_pos / pt;
                let mut len = None;
                for pool in self.ranks(pool_id, kind)? {
                    let n = pool.write_span_page(span, index, st.rolling_hash, full)?;
                    if len.replace(n).is_some_and(|old| old != n) {
                        return Err(3);
                    }
                }
                if full {
                    writes.push(WriteReceipt::page(
                        kind,
                        self.state.slot_ref(slot),
                        index,
                        len.ok_or(20u32)?,
                    ));
                }
            }
        }
        Ok(())
    }

    fn execute_member(
        &mut self,
        step: &StepBatch,
        m: &StepMember,
        writes: &mut Vec<WriteReceipt>,
    ) -> Result<StepMemberResult, u32> {
        let slot = m.slot_ref.slot;
        let cached_tokens = m.protected_prefix_end;
        let st = self.slots.get_mut(&slot).ok_or(10u32)?;
        if st.finished {
            return Err(12);
        }
        let start_pos = st.position;
        let grouped = !self.cfg.page_groups.is_empty();
        if grouped
            && start_pos < cached_tokens
            && !start_pos.is_multiple_of(u64::from(self.cfg.page_tokens))
        {
            match groups::read_page(&self.cfg, &self.pools, st, start_pos, true) {
                Ok(Some(hash)) => st.rolling_hash = hash,
                Ok(None) => {}
                Err(code) => {
                    return Err(code);
                }
            }
        }
        let mut group_fault = None;
        let mut previous = st.rolling_hash;
        let mut consume = |st: &mut SlotState, token| {
            previous = st.rolling_hash;
            st.mix_token(token);
            if grouped
                && st.position > cached_tokens
                && group_fault.is_none()
                && st.position.is_multiple_of(u64::from(self.cfg.page_tokens))
            {
                group_fault = groups::write_page(&self.cfg, &self.pools, st, previous).err();
            }
        };
        let mut emitted = Vec::new();
        let mut accepted_drafts = 0u16;
        let mut finish = None;

        match m.action {
            StepAction::Draft => {
                if m.tokens_len == 1 {
                    st.last_token = Some(step.tokens[m.tokens_offset as usize]);
                }
                let k = m.spec_width;
                st.draft_tokens = (0..k)
                    .map(|i| {
                        self.cfg
                            .scripted_tokens
                            .as_ref()
                            .and_then(|v| v.get(st.generated as usize + usize::from(i)))
                            .copied()
                            .unwrap_or_else(|| {
                                (hash_u64(&[st.rolling_hash, u64::from(i), 0x51a7])
                                    % u64::from(self.cfg.vocab_size))
                                    as u32
                            })
                    })
                    .collect();
                emitted = st.draft_tokens.clone();
            }
            StepAction::Verify | StepAction::Decode if m.spec_width > 0 => {
                if m.action == StepAction::Verify && m.input_source == InputSource::Tokens {
                    if m.tokens_len != u32::from(m.spec_width) + 1 || m.chained.is_some() {
                        return Err(13);
                    }
                    let offset = m.tokens_offset as usize;
                    let inputs = step
                        .tokens
                        .get(offset..offset + m.tokens_len as usize)
                        .ok_or(13u32)?;
                    st.last_token = Some(inputs[0]);
                    st.draft_tokens.clear();
                    st.draft_tokens.extend_from_slice(&inputs[1..]);
                }
                if m.action == StepAction::Verify
                    && st.draft_tokens.len() != usize::from(m.spec_width)
                {
                    return Err(13);
                }
                let accepted = self
                    .cfg
                    .accept_proposals
                    .unwrap_or(m.spec_width)
                    .min(m.spec_width);
                for i in 0..=accepted {
                    let input = st
                        .last_token
                        .or_else(|| step.tokens.get(m.tokens_offset as usize).copied())
                        .ok_or(13u32)?;
                    consume(st, input);
                    let (tok, end) = if i < accepted
                        && m.action == StepAction::Verify
                        && self.cfg.scripted_tokens.is_none()
                    {
                        let tok = st.draft_tokens[usize::from(i)];
                        st.generated += 1;
                        (tok, st.finish_for(&self.cfg, tok))
                    } else {
                        st.sample_next(&self.cfg)
                    };
                    if i < accepted {
                        accepted_drafts += 1;
                    }
                    emitted.push(tok);
                    st.last_token = Some(tok);
                    finish = end;
                    if finish.is_some() {
                        break;
                    }
                }
                st.draft_tokens.clear();
            }
            _ => {
                let remote = match &mut self.dispatch {
                    Some(d) => d.apply(m, st, step)?,
                    None => false,
                };
                if !remote {
                    if m.input_source == InputSource::Tokens {
                        for &tok in &step.tokens[m.tokens_offset as usize
                            ..m.tokens_offset as usize + m.tokens_len as usize]
                        {
                            consume(st, tok);
                        }
                    } else {
                        let prev = st.last_token.ok_or(14u32)?;
                        consume(st, prev);
                    }
                }
                if m.flags & 1 != 0 {
                    let (tok, end) = st.sample_next(&self.cfg);
                    st.last_token = Some(tok);
                    emitted.push(tok);
                    finish = end;
                }
            }
        }
        let scores = if m.flags & 2 != 0 && m.action != StepAction::Draft {
            score_slice(&self.cfg, st.generated, &emitted)
        } else {
            vec![]
        };
        let committed_pos = st.position;
        let writable = start_pos.max(cached_tokens);
        let write_fault = if grouped {
            if committed_pos > writable
                && group_fault.is_none()
                && !committed_pos.is_multiple_of(u64::from(self.cfg.page_tokens))
            {
                group_fault = groups::write_page(&self.cfg, &self.pools, st, previous).err();
            }
            group_fault
        } else if committed_pos > writable {
            let start = writes.len();
            let fault = self
                .write_kv_for_range(slot, writable, committed_pos, writes)
                .err();
            if fault.is_some() {
                writes.truncate(start);
            }
            fault
        } else {
            None
        };

        if let Some(code) = write_fault {
            return Err(code);
        }
        Ok(StepMemberResult {
            slot_ref: m.slot_ref,
            committed_pos,
            accepted_proposals: accepted_drafts,
            finish_reason: finish,
            status: MemberStatus::Ok,
            fault_code: 0,
            tokens: emitted,
            scores,
            ext: vec![],
        })
    }
}

/// Runs one Engine Slave session on `conn` until graceful `Shutdown` or disconnect.
pub fn run_slave_conn(cfg: MockConfig, conn: SlaveConn) -> io::Result<()> {
    run_slave_with_step_hook(cfg, conn, || {})
}
pub fn run_slave_with_step_hook(
    cfg: MockConfig,
    conn: SlaveConn,
    before_step: impl FnMut(),
) -> io::Result<()> {
    serve(cfg, conn, before_step, None, None)
}

/// Install model-owned restore semantics for this connection. Return a snapshot
/// source position when the stored cut differs from the replay cursor. All
/// records that name a source must agree. Errors reject the operation before
/// reading snapshot bytes or updating slot state.
pub fn run_slave_with_restore_hook(
    cfg: MockConfig,
    conn: SlaveConn,
    hook: impl Fn(RestoreRecord<'_>) -> Result<Option<u64>, &'static str> + Send + 'static,
) -> io::Result<()> {
    serve(cfg, conn, || {}, Some(Box::new(hook)), None)
}

fn serve(
    cfg: MockConfig,
    mut conn: SlaveConn,
    mut before_step: impl FnMut(),
    restore_hook: Option<RestoreHook>,
    dispatch: Option<distributed::Dispatcher>,
) -> io::Result<()> {
    cfg.validate().map_err(io::Error::other)?;
    let mut slave = MockSlave::new(cfg);
    slave.restore_hook = restore_hook;
    slave.dispatch = dispatch;
    let mut pending = scenario::Pending::default();
    let mut wait = Duration::from_millis(50);
    loop {
        let (ctrl_ready, _) = conn.wait_any(wait)?;
        if ctrl_ready {
            if conn.master_closed()? {
                break;
            }
            let (rpc_id, req, fds) = conn.recv_control(Duration::from_secs(10))?;
            if let ControlRequest::ExtCall {
                schema_id, params, ..
            } = &req
                && slave
                    .scenario
                    .as_ref()
                    .is_some_and(|s| s.disconnect_on_profile)
                && elastic::binding(&slave.state.registry, "profile_activation") == Some(*schema_id)
                && params.get("reconfigure_profile").is_some()
            {
                return Ok(());
            }
            if let ControlRequest::ExtCall { schema_id, .. } = &req
                && slave.scenario.as_ref().is_some_and(|s| s.drop_next_export)
                && ["cut_receipt", "cut_receipt_fd"]
                    .iter()
                    .any(|name| elastic::binding(&slave.state.registry, name) == Some(*schema_id))
            {
                slave.scenario.as_mut().unwrap().drop_next_export = false;
                continue;
            }
            if matches!(req, ControlRequest::Shutdown { drain: true }) {
                // The control socket can overtake earlier ring submissions.
                // No future credit can be assumed while the master waits for ACK.
                if let Some(scenario) = &mut slave.scenario {
                    scenario.hold_completions = false;
                }
                loop {
                    slave.cancel_streams();
                    let delay = pending.drive(&mut slave, &mut conn, &mut before_step)?;
                    if delay.is_zero() {
                        continue;
                    }
                    if pending.is_empty() && !slave.waiting() {
                        break;
                    }
                    if conn.wait_any(delay)?.0 {
                        return Err(io::Error::other("control interrupted shutdown"));
                    }
                }
            }
            if !conn.handle_control(&mut slave, rpc_id, req, fds, Duration::from_secs(10))? {
                break;
            }
        }
        wait = pending.drive(&mut slave, &mut conn, &mut before_step)?;
    }
    Ok(())
}

/// Listens on a Unix domain socket and serves one Engine Slave connection per accept.
pub fn run_slave_listener(cfg: MockConfig, uds_path: PathBuf) -> io::Result<()> {
    use std::os::unix::fs::MetadataExt;
    let listener = SlaveListener::bind(&uds_path)?;
    let bound = std::fs::symlink_metadata(&uds_path)?;
    let res = listener.accept().and_then(|conn| run_slave_conn(cfg, conn));
    if std::fs::symlink_metadata(&uds_path)
        .is_ok_and(|m| (m.dev(), m.ino()) == (bound.dev(), bound.ino()))
    {
        let _ = std::fs::remove_file(&uds_path);
    }
    res
}

fn hash_u64(words: &[u64]) -> u64 {
    let mut bytes = Vec::with_capacity(words.len() * 8);
    for &w in words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    XxHash3_64::oneshot(&bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn scripted_sampling_uses_each_slots_generation_progress() {
        let mut cfg = MockConfig {
            scripted_tokens: Some(vec![3, 8, 9]),
            support_spec: false,
            ..Default::default()
        };
        cfg.validate().unwrap();
        let mut first = SlotState::new(SamplingParams::default(), 2);
        let mut second = SlotState::new(
            SamplingParams {
                eos_token: Some(8),
                ..Default::default()
            },
            10,
        );
        assert_eq!(first.sample_next(&cfg), (3, None));
        assert_eq!(second.sample_next(&cfg), (3, None));
        assert_eq!(first.sample_next(&cfg), (8, Some(FinishReason::Length)));
        assert_eq!(second.sample_next(&cfg), (8, Some(FinishReason::Eos)));
        let mut restored = SlotState::new(SamplingParams::default(), 10);
        restored.generated = 2;
        assert_eq!(restored.sample_next(&cfg), (9, Some(FinishReason::Length)));
        cfg.support_spec = true;
        cfg.validate().unwrap();
    }
}
