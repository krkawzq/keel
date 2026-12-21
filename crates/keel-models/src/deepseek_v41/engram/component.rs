//! Asynchronous Engram lookup component.
//!
//! Gathers Engram rows for a step into a staging ring that the Host Engram process fills,
//! and prefetches lookups for upcoming prefill chunks so host hashing overlaps with GPU work.
//! Step lookups are non-blocking: `fill_step` submits the lookup over UDS and returns
//! `StepFill::Pending`; once the reply arrives on the component fd, `on_ready` drains it and
//! the replica retries `fill_step` to emit `vendor.deepseek_v41.engram`.

use std::any::Any;
use std::collections::{HashMap, VecDeque};
use std::os::fd::{AsFd, RawFd};
use std::time::{Duration, Instant};

use keel_engine::{
    CompletionCx, ComponentError, ComponentHost, Gate, IdleCx, IoCx, Phase, ReplicaComponent,
    SchedView, SeqEnd, SeqFacts, SeqView, StepCx, StepFill, SubmittedStep,
};
use keel_engine_protocol::{BufferId, BufferPurpose, Capabilities, ExecMode, Ticket};

use super::{
    EngramHostClient, EngramRowFormat, LookupReply, PendingLookup, StepEngramRef, TableExportLayout,
};

use keel_engine::planning::{Completion, InputSource};

const COMPONENT: &str = "engram";
/// Env override controlling read-only Record272 SHM table export to the engine slave.
/// Unset: auto-enabled when the slave advertises `engram_async_worker` or `engram_device`
/// and the table has `head_dim == 256`. Set `1`/`true` to force, `0`/`false` to disable.
const ENV_EXPORT_RECORD272: &str = "KEEL_ENGRAM_EXPORT_RECORD272";
/// `BufferPurpose` prefix for exported read-only Record272 Engram layer tables:
/// `engram-table-record272-l{layer_id}` (e.g. `engram-table-record272-l1`).
pub const ENGRAM_RECORD272_PURPOSE_PREFIX: &str = "engram-table-record272-l";
pub fn schemas(worker: bool) -> Vec<keel_engine_protocol::ExtensionDescriptor> {
    let mut schemas = vec![step_schema(
        "engram",
        "<8I4Q:format,buffer,generation,layers,cols,dim,tokens,reserved,rows,bytes,mask,bytes",
        64,
    )];
    if worker {
        schemas.push(step_schema(
            "engram_async_worker",
            "<II:depth,count;i32[count,depth];i32[count]",
            1 << 20,
        ));
    }
    schemas
}
fn step_schema(
    name: &str,
    layout: &str,
    max_bytes: u32,
) -> keel_engine_protocol::ExtensionDescriptor {
    use keel_engine_protocol::*;
    ExtensionDescriptor {
        namespace: "vendor.deepseek_v41".into(),
        name: name.into(),
        schema_digest: sha256_hex(format!("vendor.deepseek_v41.{name}:step:{layout}").as_bytes()),
        scope: ExtensionScope::Step,
        direction: ExtensionDirection::NodeToEngine,
        cardinality: ExtensionCardinality::Singleton,
        required: true,
        max_bytes,
        control_mutating: false,
        control_fd_arity: (0, 0),
    }
}
/// Smallest per-slot stride that can hold a lookup result plus its mask.
const MIN_SLOT_STRIDE: usize = 4096;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct PrefetchMemberKey {
    epoch: u32,
    slot: Option<u32>,
    req_id: u64,
    position: u64,
    tokens_len: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct PrefetchKey {
    members: Vec<PrefetchMemberKey>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct StepMemberKey {
    slot: u32,
    epoch: u32,
    tokens_offset: u32,
    draft_len: usize,
    in_flight: u32,
    req: u64,
    position: u64,
    tokens_len: u32,
    input_source: InputSource,
    spec_width: u16,
    /// Anchor token (last emitted/prompt token for decode/verify) so an in-place retry
    /// cannot alias a stale lookup at the same position.
    anchor_token: u32,
    emitted_len: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct StepKey {
    // The cursor alone cannot identify a speculative proposal.
    tokens: Vec<u32>,
    drafts: Vec<u32>,
    mode: ExecMode,
    members: Vec<StepMemberKey>,
}

impl StepKey {
    fn from_cx_indexed(
        cx: &StepCx<'_>,
        seq_by_req: &HashMap<u64, &SeqFacts<'_>>,
    ) -> Result<Self, String> {
        let mut members = Vec::with_capacity(cx.members.len());
        let mut drafts = Vec::new();
        for m in cx.members {
            let &seq = seq_by_req
                .get(&m.req)
                .ok_or("missing active sequence for Engram lookup")?;
            let (anchor_token, emitted_len) = (last_token(seq), seq.emitted.len());
            if m.input_source == InputSource::UseDraftBuffer {
                drafts.extend_from_slice(seq.draft_tokens);
            }
            members.push(StepMemberKey {
                req: m.req,
                epoch: seq.epoch,
                slot: m.slot,
                tokens_offset: m.tokens_offset,
                draft_len: seq.draft_tokens.len(),
                in_flight: seq.in_flight,
                position: m.position,
                tokens_len: m.tokens_len,
                input_source: m.input_source,
                spec_width: m.spec_width,
                anchor_token,
                emitted_len,
            });
        }
        Ok(Self {
            tokens: cx.tokens.to_vec(),
            drafts,
            mode: cx.mode,
            members,
        })
    }
}

fn prompt_lookback(prompt: &[u32], pos: usize, depth: usize) -> impl Iterator<Item = i32> + '_ {
    (1..=depth).map(move |offset| {
        pos.checked_sub(offset)
            .and_then(|i| prompt.get(i))
            .map_or(-1, |&t| t as i32)
    })
}

struct PrefetchedEntry {
    tokens: Vec<u32>,
    lookback: Vec<i32>,
    slot_idx: usize,
    pending: PendingLookup,
    ready: Option<Result<StepEngramRef, String>>,
}

struct PendingStepLookup {
    key: StepKey,
    lookback: Vec<i32>,
    slot_idx: usize,
    pending: PendingLookup,
    ready: Option<Result<StepEngramRef, String>>,
}

enum LookupTarget {
    Prefetch(PrefetchKey),
    Step,
    Discarded,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum StagedSource {
    Prefetch(PrefetchKey),
    PendingStep,
}

struct InFlightLookup {
    ticket: u64,
    deadline: Instant,
    target: LookupTarget,
    slot_idx: usize,
}

/// Geometry of the staging ring after the buffer is allocated.
struct Ring {
    buf_id: BufferId,
    ring_slots: usize,
    slot_stride: usize,
    next_slot: usize,
    slot_in_use: Vec<bool>,
}

pub struct EngramComponent {
    staging_id: u16,
    lookup_id: Option<u16>,
    decode_lookup: bool,
    client: Option<EngramHostClient>,
    caps: super::EngramCapabilities,
    format: EngramRowFormat,
    staging_bytes: usize,
    ring: Option<Ring>,
    prefetched: HashMap<PrefetchKey, PrefetchedEntry>,
    pending_step: Option<PendingStepLookup>,
    in_flight_lookups: VecDeque<InFlightLookup>,
    /// Staged lookup entry claimed by the step currently being assembled; consumed only
    /// once `on_submitted` confirms the batch reached the slave.
    staged: Option<(StagedSource, usize)>,
    /// Slot claimed by each submitted step, released on its completion.
    flights: VecDeque<(Ticket, usize)>,
    /// Auxiliary buffer IDs for read-only Record272 Engram SHM tables attached to the slave.
    exported_table_bufs: Vec<BufferId>,
}

impl EngramComponent {
    /// `staging_bytes` is the total ring size; the ring is split into one slot per queue
    /// entry plus a spare.
    pub fn new(client: EngramHostClient, format: EngramRowFormat, staging_bytes: usize) -> Self {
        let mut component = Self::from_caps(client.capabilities().clone(), format, staging_bytes);
        component.client = Some(client);
        component
    }

    fn from_caps(
        caps: super::EngramCapabilities,
        format: EngramRowFormat,
        staging_bytes: usize,
    ) -> Self {
        Self {
            staging_id: 0,
            lookup_id: None,
            decode_lookup: false,
            caps,
            client: None,
            format,
            staging_bytes,
            ring: None,
            prefetched: HashMap::new(),
            pending_step: None,
            in_flight_lookups: VecDeque::new(),
            staged: None,
            flights: VecDeque::new(),
            exported_table_bufs: Vec::new(),
        }
    }

    fn record272_export_mode(&self, host: &dyn ComponentHost) -> (bool, bool) {
        if let Ok(raw) = std::env::var(ENV_EXPORT_RECORD272) {
            let v = raw.trim().to_ascii_lowercase();
            if matches!(v.as_str(), "0" | "false" | "no" | "off") {
                return (false, false);
            }
            if matches!(v.as_str(), "1" | "true" | "yes" | "on") {
                return (true, true);
            }
        }
        let wants_direct_tables = host.has_feature("vendor.deepseek_v41.engram_async_worker")
            || host.has_feature("vendor.deepseek_v41.engram_device");
        let compatible_layout = self.caps.head_dim == 256;
        (wants_direct_tables && compatible_layout, false)
    }

    fn attach_exported_tables(
        &mut self,
        host: &mut dyn ComponentHost,
        strict: bool,
    ) -> Result<(), ComponentError> {
        if !self.exported_table_bufs.is_empty() {
            return Ok(());
        }
        let client = self.client.as_mut().ok_or_else(|| ComponentError::Host {
            reason: "Engram host disconnected".into(),
        })?;
        let exported = match client.export_tables(TableExportLayout::Record272) {
            Ok(layers) => layers,
            Err(e) if !strict => {
                eprintln!(
                    "warn: engram Record272 SHM export unavailable ({e}); falling back to UDS staging"
                );
                return Ok(());
            }
            Err(e) => {
                return Err(ComponentError::Failed {
                    component: COMPONENT,
                    reason: format!("export Record272 tables: {e}"),
                });
            }
        };
        let mut attached = Vec::with_capacity(exported.len());
        for (desc, fd) in exported {
            let purpose = BufferPurpose::new(format!(
                "{ENGRAM_RECORD272_PURPOSE_PREFIX}{}",
                desc.layer_id
            ));
            match host.attach_external_buffer(purpose, desc.byte_len as usize, fd) {
                Ok(aux) => attached.push(aux.buf_id),
                Err(e) if !strict => {
                    for buf_id in attached {
                        host.detach_buffer(buf_id);
                    }
                    eprintln!(
                        "warn: engram Record272 SHM attach skipped ({e}); falling back to UDS staging"
                    );
                    return Ok(());
                }
                Err(e) => {
                    for buf_id in attached {
                        host.detach_buffer(buf_id);
                    }
                    return Err(e);
                }
            }
        }
        self.exported_table_bufs = attached;
        Ok(())
    }

    fn alloc_free_slot(&mut self) -> Option<usize> {
        let ring = self.ring.as_mut()?;
        for off in 0..ring.ring_slots {
            let idx = (ring.next_slot + off) % ring.ring_slots;
            if !ring.slot_in_use[idx] {
                ring.slot_in_use[idx] = true;
                return Some(idx);
            }
        }
        // Evict one completed-but-unconsumed prefetch entry to reclaim a staging slot if needed.
        let staged_key = match &self.staged {
            Some((StagedSource::Prefetch(k), _)) => Some(k),
            _ => None,
        };
        let evict_key = self
            .prefetched
            .iter()
            .find(|(k, e)| e.ready.is_some() && Some(*k) != staged_key)
            .map(|(k, _)| k.clone());
        if let Some(key) = evict_key
            && let Some(entry) = self.prefetched.remove(&key)
        {
            return Some(entry.slot_idx);
        }
        None
    }

    fn release_slot(&mut self, slot_idx: usize) {
        if let Some(ring) = self.ring.as_mut()
            && let Some(flag) = ring.slot_in_use.get_mut(slot_idx)
        {
            *flag = false;
        }
    }

    fn discard_in_flight_ticket(&mut self, ticket: u64) {
        for t in &mut self.in_flight_lookups {
            if t.ticket == ticket {
                t.target = LookupTarget::Discarded;
            }
        }
    }

    fn discard_pending_step(&mut self) {
        if let Some(ps) = self.pending_step.take() {
            if ps.ready.is_some() {
                self.release_slot(ps.slot_idx);
            } else {
                self.discard_in_flight_ticket(ps.pending.ticket);
            }
        }
    }

    fn discard_prefetch(&mut self, key: &PrefetchKey) {
        if let Some(entry) = self.prefetched.remove(key) {
            if entry.ready.is_some() {
                self.release_slot(entry.slot_idx);
            } else {
                // Host writes own the slot until the matching receipt, even after cancellation.
                self.discard_in_flight_ticket(entry.pending.ticket);
            }
        }
    }

    fn discard_prefetches_for_req(&mut self, req_id: u64) {
        let keys: Vec<PrefetchKey> = self
            .prefetched
            .keys()
            .filter(|k| k.members.iter().any(|m| m.req_id == req_id))
            .cloned()
            .collect();
        for key in keys {
            self.discard_prefetch(&key);
        }
        if self
            .pending_step
            .as_ref()
            .is_some_and(|ps| ps.key.members.iter().any(|m| m.req == req_id))
        {
            self.discard_pending_step();
        }
    }

    fn apply_lookup_reply(&mut self, rep: LookupReply) {
        let Some(front) = self.in_flight_lookups.pop_front() else {
            return;
        };
        match front.target {
            LookupTarget::Prefetch(key) => {
                if let Some(entry) = self.prefetched.get_mut(&key)
                    && entry.pending.ticket == rep.ticket
                {
                    let res = self
                        .client
                        .as_ref()
                        .expect("reply from active session")
                        .finish_lookup(entry.pending, rep)
                        .map_err(|e| e.to_string());
                    entry.ready = Some(res);
                    return;
                }
                self.release_slot(front.slot_idx);
            }
            LookupTarget::Step => {
                if let Some(ps) = self.pending_step.as_mut()
                    && ps.pending.ticket == rep.ticket
                {
                    let res = self
                        .client
                        .as_ref()
                        .expect("reply from active session")
                        .finish_lookup(ps.pending, rep)
                        .map_err(|e| e.to_string());
                    ps.ready = Some(res);
                    return;
                }
                self.release_slot(front.slot_idx);
            }
            LookupTarget::Discarded => {
                self.release_slot(front.slot_idx);
            }
        }
    }

    fn fail_all_in_flight(&mut self, msg: &str) {
        let drained: Vec<InFlightLookup> = self.in_flight_lookups.drain(..).collect();
        for item in drained {
            match item.target {
                LookupTarget::Prefetch(key) => {
                    if let Some(entry) = self.prefetched.get_mut(&key)
                        && entry.pending.ticket == item.ticket
                        && entry.ready.is_none()
                    {
                        entry.ready = Some(Err(msg.to_string()));
                        continue;
                    }
                    self.release_slot(item.slot_idx);
                }
                LookupTarget::Step => {
                    if let Some(ps) = self.pending_step.as_mut()
                        && ps.pending.ticket == item.ticket
                        && ps.ready.is_none()
                    {
                        ps.ready = Some(Err(msg.to_string()));
                        continue;
                    }
                    self.release_slot(item.slot_idx);
                }
                LookupTarget::Discarded => {
                    self.release_slot(item.slot_idx);
                }
            }
        }
    }

    fn poll_nonblocking(&mut self) {
        while let Some(client) = &mut self.client {
            let reason = match client.try_recv_lookup() {
                Ok(Some(rep)) => {
                    self.apply_lookup_reply(rep);
                    continue;
                }
                Ok(None)
                    if self
                        .in_flight_lookups
                        .front()
                        .is_some_and(|l| l.deadline <= Instant::now()) =>
                {
                    "Engram lookup timed out".to_string()
                }
                Ok(None) => break,
                Err(err) => err.to_string(),
            };
            // Closing retires the epoll registration. Never reuse staging
            // with a session whose last write can no longer be accounted for.
            self.client = None;
            self.fail_all_in_flight(&reason);
            break;
        }
    }

    /// Returns prefetched-but-unconsumed slots to the free pool and drops the slots of
    /// batches that the old slave took with it.
    fn reset_ring(&mut self) {
        self.poll_nonblocking();
        self.discard_pending_step();
        let drained: Vec<PrefetchedEntry> = self.prefetched.drain().map(|(_, e)| e).collect();
        for entry in drained {
            if entry.ready.is_some() {
                self.release_slot(entry.slot_idx);
            } else {
                self.discard_in_flight_ticket(entry.pending.ticket);
            }
        }
        self.flights.clear();
        self.staged = None;
        let in_flight: Vec<usize> = self.in_flight_lookups.iter().map(|t| t.slot_idx).collect();
        if let Some(ring) = self.ring.as_mut() {
            for (idx, flag) in ring.slot_in_use.iter_mut().enumerate() {
                *flag = in_flight.contains(&idx);
            }
        }
    }

    /// Writes the step-level record and stages the entry for consumption on `on_submitted`.
    fn emit_async_lookback(&self, cx: &mut StepCx<'_>) -> Result<(), String> {
        let lookback_depth = usize::from(self.caps.max_ngram_size.saturating_sub(1));
        let n_members = cx.members.len();
        if n_members == 0 || lookback_depth == 0 || n_members > usize::from(u16::MAX) {
            return Ok(());
        }
        let seq_by_req: HashMap<u64, &SeqFacts<'_>> = cx
            .seqs
            .iter()
            .filter(|s| !s.queued)
            .map(|s| (s.req, s))
            .collect();
        let mut payload = Vec::with_capacity(4 + n_members * (lookback_depth + 1) * 4);
        if lookback_depth != 3 {
            return Err("unsupported Engram depth".into());
        }
        payload.extend_from_slice(&3u32.to_le_bytes());
        payload.extend_from_slice(&(n_members as u32).to_le_bytes());

        let mut first_tokens = Vec::with_capacity(n_members);
        for m in cx.members {
            let seq = seq_by_req
                .get(&m.req)
                .ok_or("missing active sequence for Engram lookback")?;
            let prompt_len = seq.prompt.len() as u64;
            for col in 0..lookback_depth {
                let target_pos = (m.position as i64) - 1 - (col as i64);
                let lb = if target_pos < 0 {
                    -1i32
                } else if (target_pos as u64) < prompt_len {
                    seq.prompt[target_pos as usize] as i32
                } else {
                    let em_idx =
                        seq.replayed_emitted_len + (target_pos as u64 - prompt_len) as usize;
                    seq.emitted.get(em_idx).map_or(-1i32, |&t| t as i32)
                };
                payload.extend_from_slice(&lb.to_le_bytes());
            }
            first_tokens.push(last_token(seq) as i32);
        }
        for tok in first_tokens {
            payload.extend_from_slice(&tok.to_le_bytes());
        }
        cx.ext
            .push_step_record(
                self.lookup_id.ok_or("worker lookup schema unavailable")?,
                &payload,
            )
            .map(|_| ())
            .map_err(|e| e.to_string())
    }

    fn emit(
        &mut self,
        cx: &mut StepCx<'_>,
        engram_ref: &StepEngramRef,
        source: StagedSource,
        slot_idx: usize,
    ) -> Result<(), String> {
        // Buffer generation one is scoped to this attachment. A reset drops every
        // unconsumed reference and fences outstanding writers by lookup ticket.
        let ring = self.ring.as_ref().ok_or("engram staging not attached")?;
        let base = (slot_idx * ring.slot_stride) as u64;
        if ring.slot_in_use.get(slot_idx) != Some(&true)
            || ring.buf_id.0 != engram_ref.buf_id
            || engram_ref.mask_offset != base
            || engram_ref.rows_offset
                != base + u64::from(engram_ref.num_tokens).next_multiple_of(64)
            || engram_ref
                .rows_offset
                .checked_add(engram_ref.rows_byte_len)
                .is_none_or(|end| end > base + ring.slot_stride as u64)
        {
            return Err("stale Engram staging reference".into());
        }
        cx.ext
            .push_step_record(self.staging_id, &engram_ref.encode())
            .map_err(|e| e.to_string())?;
        self.staged = Some((source, slot_idx));
        Ok(())
    }

    /// Drives a non-blocking step lookup. Returns:
    /// - `Ok(LookupStep::Ready(Some((ref, source, slot))))`: lookup completed and ready to emit.
    /// - `Ok(LookupStep::Ready(None))`: step runs without Engram rows (inputs not on host).
    /// - `Ok(LookupStep::Pending)`: async lookup is in flight; wait for `on_ready`.
    fn drive_step_lookup(&mut self, cx: &StepCx<'_>) -> Result<LookupStep, String> {
        let ring = self.ring.as_ref().ok_or("engram staging not attached")?;
        let slot_stride = ring.slot_stride;
        let buf_id = ring.buf_id;

        // Build an O(1) active-sequence index once so B=128+ batches avoid O(B^2) scans.
        let mut seq_by_req: HashMap<u64, &SeqFacts<'_>> = HashMap::with_capacity(cx.seqs.len());
        for s in cx.seqs {
            if !s.queued {
                seq_by_req.insert(s.req, s);
            }
        }

        // Fast path 1: single- or multi-member Prefill/ChunkedPrefill covered by an idle prefetch.
        // Borrow the completed entry without removing it until `on_submitted` confirms delivery.
        if !self.prefetched.is_empty()
            && !cx.members.is_empty()
            && cx
                .members
                .iter()
                .all(|m| m.input_source == InputSource::Tokens)
        {
            let key = PrefetchKey {
                members: cx
                    .members
                    .iter()
                    .map(|m| {
                        Some(PrefetchMemberKey {
                            req_id: m.req,
                            slot: cx.host.active_slot(m.req),
                            epoch: seq_by_req.get(&m.req)?.epoch,
                            position: m.position,
                            tokens_len: m.tokens_len,
                        })
                    })
                    .collect::<Option<_>>()
                    .ok_or("missing active sequence for Engram lookup")?,
            };
            let depth = self.caps.lookback_depth as usize;
            let mut cursor = 0;
            if let Some(entry) = self.prefetched.get(&key)
                && cx.members.iter().enumerate().all(|(i, m)| {
                    let pos = m.position as usize;
                    let offset = m.tokens_offset as usize;
                    let len = m.tokens_len as usize;
                    let seq = seq_by_req[&m.req];
                    let expected = entry.tokens.get(cursor..cursor + len);
                    cursor += len;
                    !seq.lookahead_blocked
                        && key.members[i].slot.is_none_or(|slot| slot == m.slot)
                        && expected.is_some()
                        && expected == seq.prompt.get(pos..pos.saturating_add(len))
                        && expected == cx.tokens.get(offset..offset + len)
                        && prompt_lookback(seq.prompt, pos, depth)
                            .eq(entry.lookback[i * depth..(i + 1) * depth].iter().copied())
                })
            {
                match entry.ready.as_ref() {
                    None => return Ok(LookupStep::Pending),
                    Some(Ok(engram_ref)) => {
                        return Ok(LookupStep::Ready(Some((
                            *engram_ref,
                            StagedSource::Prefetch(key),
                            entry.slot_idx,
                        ))));
                    }
                    Some(Err(_)) => {
                        let entry = self.prefetched.remove(&key).expect("entry exists");
                        let slot_idx = entry.slot_idx;
                        self.release_slot(slot_idx);
                        return Err(entry
                            .ready
                            .expect("ready checked above")
                            .expect_err("err checked above"));
                    }
                }
            }
        }

        if let Some(key) = self.prefetched.keys().next().cloned() {
            self.discard_prefetch(&key);
        }

        // Fast path 2: resume an in-flight async step lookup for this exact batch.
        // Keep `pending_step` intact until `on_submitted` so `on_not_submitted` can reuse it.
        let step_key = StepKey::from_cx_indexed(cx, &seq_by_req)?;
        let depth = self.caps.lookback_depth as usize;
        let history = || {
            cx.members.iter().flat_map(|m| {
                let seq = seq_by_req[&m.req];
                (1..=depth).map(move |offset| {
                    let Some(pos) = (m.position as usize).checked_sub(offset) else {
                        return -1;
                    };
                    seq.prompt
                        .get(pos)
                        .or_else(|| {
                            let i = seq
                                .replayed_emitted_len
                                .checked_add(pos - seq.prompt.len())?;
                            seq.emitted.get(i)
                        })
                        .map_or(-1, |&t| t as i32)
                })
            })
        };
        if let Some(ps) = self.pending_step.as_ref() {
            if ps.key == step_key && history().eq(ps.lookback.iter().copied()) {
                match ps.ready.as_ref() {
                    None => return Ok(LookupStep::Pending),
                    Some(Ok(engram_ref)) => {
                        return Ok(LookupStep::Ready(Some((
                            *engram_ref,
                            StagedSource::PendingStep,
                            ps.slot_idx,
                        ))));
                    }
                    Some(Err(_)) => {
                        let ps = self.pending_step.take().expect("pending_step exists");
                        let slot_idx = ps.slot_idx;
                        self.release_slot(slot_idx);
                        return Err(ps
                            .ready
                            .expect("ready checked above")
                            .expect_err("err checked above"));
                    }
                }
            }
            // Batch composition changed before the previous lookup completed; discard it.
            self.discard_pending_step();
        }

        // Burst-coalescing guard: if a previously discarded lookup is still running on
        // `keel-engram-host`, wait for it to drain before submitting a fresh lookup so
        // staggered arrivals (e.g. 16..32 simultaneous requests) never queue dozens of
        // wasted 100 MB gathers ahead of the final stable batch.
        if self
            .in_flight_lookups
            .iter()
            .any(|l| matches!(l.target, LookupTarget::Discarded))
        {
            return Ok(LookupStep::Pending);
        }

        let est_tokens: usize = cx
            .members
            .iter()
            .map(|m| match m.input_source {
                InputSource::Tokens => m.tokens_len as usize,
                InputSource::UseLastSampled => 1,
                InputSource::UseDraftBuffer => usize::from(m.spec_width) + 1,
            })
            .sum();
        let mut query_starts = Vec::with_capacity(cx.members.len() + 1);
        query_starts.push(0u32);
        let mut positions = Vec::with_capacity(est_tokens);
        let mut flat_tokens = Vec::with_capacity(est_tokens);

        for m in cx.members {
            let &seq = seq_by_req
                .get(&m.req)
                .ok_or("missing active sequence for Engram lookup")?;
            let tok_start = flat_tokens.len();
            match m.input_source {
                InputSource::Tokens => {
                    let s = m.tokens_offset as usize;
                    let e = s + m.tokens_len as usize;
                    flat_tokens.extend_from_slice(
                        cx.tokens.get(s..e).ok_or("invalid Engram token range")?,
                    );
                }
                InputSource::UseLastSampled => {
                    // A lookahead decode still in flight on the GPU has not produced its token
                    // on the host yet, so the lookup is left to the device.
                    if seq.in_flight > 0 {
                        return Ok(LookupStep::Ready(None));
                    }
                    flat_tokens.push(last_token(seq));
                }
                InputSource::UseDraftBuffer => {
                    // Exact draft tokens are required. If they live only on the device,
                    // skip the host lookup rather than hashing placeholder zeros.
                    let width = usize::from(m.spec_width);
                    if width == 0 || seq.draft_tokens.len() < width {
                        return Ok(LookupStep::Ready(None));
                    }
                    flat_tokens.push(last_token(seq));
                    flat_tokens.extend_from_slice(&seq.draft_tokens[..width]);
                }
            }
            let member_len = flat_tokens.len() - tok_start;
            for k in 0..member_len {
                positions.push(m.position + k as u64);
            }

            query_starts.push(flat_tokens.len() as u32);
        }

        let num_tokens = flat_tokens.len();
        if num_tokens == 0 {
            return Ok(LookupStep::Ready(None));
        }

        // Pre-validate that the gathered payload fits within one staging ring slot so
        // oversized steps fail cleanly without spilling across adjacent in-flight slots.
        let caps = &self.caps;
        let bytes_per_head = self.format.bytes_per_head(usize::from(caps.head_dim));
        let mask_reserve = num_tokens.next_multiple_of(64);
        let rows_bytes = caps
            .layer_ids
            .len()
            .checked_mul(num_tokens)
            .and_then(|v| v.checked_mul(usize::from(caps.n_hash_cols)))
            .and_then(|v| v.checked_mul(bytes_per_head));
        let total_needed = rows_bytes.and_then(|r| r.checked_add(mask_reserve));
        if total_needed.is_none_or(|n| n > slot_stride) {
            return Err(format!(
                "step engram payload ({total_needed:?} bytes for {num_tokens} tokens) exceeds single slot stride ({slot_stride} bytes)"
            ));
        }

        let Some(slot_idx) = self.alloc_free_slot() else {
            if !self.flights.is_empty() || !self.in_flight_lookups.is_empty() {
                return Ok(LookupStep::Pending);
            }
            return Err("no free engram staging ring slot".into());
        };
        let base_off = (slot_idx * slot_stride) as u64;
        let mask_off = base_off;
        let rows_off = base_off + mask_reserve as u64;
        let format = self.format;
        let mut lookback = Vec::with_capacity(cx.members.len() * depth);
        lookback.extend(history());

        let Some(client) = &mut self.client else {
            self.release_slot(slot_idx);
            return Err("Engram host disconnected".into());
        };
        let pending = match client.submit_lookup(
            buf_id,
            format,
            rows_off,
            mask_off,
            query_starts,
            positions,
            lookback.clone(),
            flat_tokens,
        ) {
            Ok(p) => p,
            Err(e) => {
                self.release_slot(slot_idx);
                if e.kind() == std::io::ErrorKind::WouldBlock {
                    return Ok(LookupStep::Pending);
                }
                return Err(e.to_string());
            }
        };

        self.in_flight_lookups.push_back(InFlightLookup {
            ticket: pending.ticket,
            deadline: Instant::now() + Duration::from_secs(60),
            target: LookupTarget::Step,
            slot_idx,
        });
        self.pending_step = Some(PendingStepLookup {
            key: step_key,
            lookback,
            slot_idx,
            pending,
            ready: None,
        });
        Ok(LookupStep::Pending)
    }

    /// Submits lookahead lookups for upcoming single- or multi-member prefill batches whose
    /// tokens are already on the host, so CPU hashing and gathering overlap with active GPU steps.
    fn prefetch_prefill(&mut self, cx: &IdleCx<'_>) {
        if cx.host.has_feature("vendor.deepseek_v41.engram_device") || self.client.is_none() {
            return;
        }
        self.poll_nonblocking();
        if cx.host.prefill_submission_held()
            || self.pending_step.is_some()
            || cx
                .seqs
                .iter()
                .any(|s| !s.queued && s.phase == Phase::Loading && !s.has_handoff_resume)
        {
            return;
        }
        let Some(ring) = self.ring.as_ref() else {
            return;
        };
        if self.staged.is_some()
            || (self.prefetched.is_empty()
                && (!self.in_flight_lookups.is_empty() || !ring.slot_in_use.contains(&false)))
        {
            return;
        }
        let slot_stride = ring.slot_stride;
        let buf_id = ring.buf_id;

        // Predict a single batch without changing policy credit or reserving a ticket.
        let mut eligible: Vec<(&SeqFacts<'_>, u64, usize)> = Vec::new();
        for seq in cx.seqs.iter().filter(|s| !s.queued && !s.lookahead_blocked) {
            let prompt_len = seq.prompt.len() as u64;
            let pos = match seq.phase {
                Phase::Prefill { next } => next.max(seq.upper),
                _ => continue,
            };
            if pos >= prompt_len {
                continue;
            }
            let remaining = (prompt_len - pos) as usize;
            eligible.push((seq, pos, remaining));
        }
        if eligible.is_empty() && self.prefetched.is_empty() {
            return;
        }
        let max_batch_tokens = self.prefill_row_limit(cx.host.caps()) as usize;
        let max_members = cx.host.caps().max_seqs as usize;
        let policy_chunk_hint = cx.host.prefill_chunk_hint() as usize;
        let lookback_depth = self.caps.lookback_depth as usize;
        eligible.sort_by_key(|&(seq, pos, rem)| (pos == 0, if pos > 0 { rem } else { 0 }, seq.req));
        let mut left = max_batch_tokens;
        let mut batch = Vec::new();
        let mut key = PrefetchKey {
            members: Vec::new(),
        };
        for (seq, pos, remaining) in eligible.into_iter().take(max_members) {
            if left == 0 {
                break;
            }
            let mut rows = remaining.min(left);
            if policy_chunk_hint > 0 {
                rows = rows.min(policy_chunk_hint);
            }
            if seq.last_prefill_chunk > 0 {
                rows = rows.min(seq.last_prefill_chunk as usize);
            }
            key.members.push(PrefetchMemberKey {
                req_id: seq.req,
                slot: cx.host.active_slot(seq.req),
                epoch: seq.epoch,
                position: pos,
                tokens_len: rows as u32,
            });
            batch.push((seq, pos, rows));
            left -= rows;
        }
        if let Some(old) = self.prefetched.keys().next() {
            if old == &key {
                return;
            }
            self.discard_prefetch(&old.clone());
        }
        if batch.is_empty() || !self.in_flight_lookups.is_empty() {
            return;
        }
        let Some(slot_idx) = self.alloc_free_slot() else {
            return;
        };

        let total_rows: usize = batch.iter().map(|&(_, _, r)| r).sum();
        let mut query_starts = Vec::with_capacity(batch.len() + 1);
        query_starts.push(0u32);
        let mut positions = Vec::with_capacity(total_rows);
        let mut lookback_tokens = Vec::with_capacity(batch.len() * lookback_depth);
        let mut flat_tokens = Vec::with_capacity(total_rows);

        for &(seq, pos, rows) in &batch {
            let start = pos as usize;
            flat_tokens.extend_from_slice(&seq.prompt[start..start + rows]);
            for k in 0..rows {
                positions.push(pos + k as u64);
            }
            lookback_tokens.extend(prompt_lookback(seq.prompt, start, lookback_depth));
            query_starts.push(flat_tokens.len() as u32);
        }

        let mask_reserve = total_rows.next_multiple_of(64);
        let base_off = (slot_idx * slot_stride) as u64;
        let mask_off = base_off;
        let rows_off = base_off + mask_reserve as u64;

        let Some(client) = &mut self.client else {
            self.release_slot(slot_idx);
            return;
        };
        match client.submit_lookup(
            buf_id,
            self.format,
            rows_off,
            mask_off,
            query_starts,
            positions,
            lookback_tokens.clone(),
            flat_tokens.clone(),
        ) {
            Ok(pending) => {
                self.in_flight_lookups.push_back(InFlightLookup {
                    ticket: pending.ticket,
                    deadline: Instant::now() + Duration::from_secs(60),
                    target: LookupTarget::Prefetch(key.clone()),
                    slot_idx,
                });
                self.prefetched.insert(
                    key,
                    PrefetchedEntry {
                        tokens: flat_tokens,
                        lookback: lookback_tokens,
                        slot_idx,
                        pending,
                        ready: None,
                    },
                );
            }
            Err(_) => {
                self.release_slot(slot_idx);
            }
        }
    }
}

enum LookupStep {
    Ready(Option<(StepEngramRef, StagedSource, usize)>),
    Pending,
}

/// Last token a member feeds the engine: the most recent emitted token, or the last prompt
/// token before anything was emitted.
fn last_token(seq: &SeqFacts<'_>) -> u32 {
    seq.emitted
        .last()
        .copied()
        .or_else(|| seq.prompt.last().copied())
        .unwrap_or(0)
}

impl ReplicaComponent for EngramComponent {
    fn movability(&self, _: keel_engine_protocol::CutPhase) -> keel_engine::component::Movability {
        // Host rows are derived from the prompt and retained tokens. The
        // engine owns the lookback cursor. Staging never changes owners.
        keel_engine::component::Movability::Stateless
    }

    fn name(&self) -> &'static str {
        COMPONENT
    }

    fn attach(&mut self, host: &mut dyn ComponentHost) -> Result<(), ComponentError> {
        let schemas = schemas(true);
        self.staging_id = host
            .schema_id(&schemas[0])
            .ok_or_else(|| ComponentError::Host {
                reason: "missing vendor.deepseek_v41.engram".into(),
            })?;
        self.lookup_id = host.schema_id(&schemas[1]);
        self.decode_lookup = self.lookup_id.is_some()
            && host
                .schema_id(&step_schema("engram_async_decode", "v1", 0))
                .is_some();
        if self.ring.is_some() {
            // Re-attach after a slave replacement: the replica re-attaches the staging buffer
            // itself, and the host-side mapping and ring geometry are unchanged.
            return Ok(());
        }
        let ring_slots = (host.caps().max_queue_depth as usize).max(1) + 1;
        let slot_stride = (self.staging_bytes / ring_slots) & !63;
        if slot_stride < MIN_SLOT_STRIDE {
            return Err(ComponentError::Failed {
                component: COMPONENT,
                reason: "engram staging_bytes too small for queue depth".into(),
            });
        }
        let total_bytes = slot_stride * ring_slots;
        let aux = host.alloc_buffer(BufferPurpose::new("engram-staging"), total_bytes)?;
        let handle = host
            .aux_buffer(aux.buf_id)
            .ok_or_else(|| ComponentError::Host {
                reason: "engram staging buffer is not registered".into(),
            })?;
        self.client
            .as_mut()
            .ok_or_else(|| ComponentError::Host {
                reason: "Engram host disconnected".into(),
            })?
            .attach_staging_with_stride(
                aux.buf_id,
                total_bytes as u64,
                Some(slot_stride as u64),
                handle.fd.as_fd(),
            )
            .map_err(|e| ComponentError::Failed {
                component: COMPONENT,
                reason: e.to_string(),
            })?;
        self.ring = Some(Ring {
            buf_id: aux.buf_id,
            ring_slots,
            slot_stride,
            next_slot: 0,
            slot_in_use: vec![false; ring_slots],
        });
        let (want_export, strict_export) = self.record272_export_mode(host);
        if want_export {
            self.attach_exported_tables(host, strict_export)?;
        }
        Ok(())
    }

    fn detach(&mut self, host: &mut dyn ComponentHost) {
        self.reset_ring();
        for buf_id in self.exported_table_bufs.drain(..) {
            host.detach_buffer(buf_id);
        }
        if let Some(ring) = self.ring.take() {
            if let Some(client) = &mut self.client {
                let _ = client.detach_staging(ring.buf_id);
            }
            host.detach_buffer(ring.buf_id);
        }
    }

    fn prefill_row_limit(&self, caps: &Capabilities) -> u32 {
        let Some(ring) = &self.ring else {
            return caps.max_batch_tokens;
        };
        if caps.has_feature("vendor.deepseek_v41.engram_device") {
            return caps.max_batch_tokens;
        }
        let row = self
            .format
            .bytes_per_head(self.caps.head_dim as usize)
            .saturating_mul(self.caps.n_hash_cols as usize)
            .saturating_mul(self.caps.layer_ids.len());
        let mut n = (caps.max_batch_tokens as usize).min(ring.slot_stride / row.saturating_add(1));
        while n > 0 && n * row > ring.slot_stride.saturating_sub(n.next_multiple_of(64)) {
            n -= 1;
        }
        n as u32
    }

    fn admit(&self, seq: &SeqView<'_>, sched: &SchedView<'_>) -> Gate {
        if sched.caps.has_feature("vendor.deepseek_v41.engram_device") {
            return Gate::Ready;
        }
        if seq.in_flight > 0
            && !matches!(seq.phase, Phase::Prefill { .. })
            && ((!seq.drafted && !seq.can_chain_draft) || self.requires_host_draft(sched.caps))
        {
            Gate::Blocked
        } else {
            Gate::Ready
        }
    }

    fn fill_step(&mut self, cx: &mut StepCx<'_>) -> Result<StepFill, ComponentError> {
        if cx.mode == ExecMode::SpecDraft
            || cx.members.is_empty()
            || cx.host.has_feature("vendor.deepseek_v41.engram_device")
            // Fused decode owns both draft and verification lookups on the worker.
            || (cx.mode == ExecMode::Decode
                && cx.host.has_feature(keel_engine_protocol::FUSED_SPEC_FAST_FEATURE)
                && cx.members.iter().any(|m| m.spec_width > 0))
        {
            return Ok(StepFill::Ready);
        }
        // Verify-only workers also accept the lookup record at the protocol
        // layer. Decode needs explicit support in the trunk and graph paths.
        let async_decode = cx.mode == ExecMode::Decode
            && self.decode_lookup
            && cx
                .host
                .has_feature("vendor.deepseek_v41.engram_async_decode");
        if (cx.mode == ExecMode::SpecVerify || async_decode)
            && !self.requires_host_draft(cx.host.caps())
        {
            self.emit_async_lookback(cx)
                .map_err(|reason| ComponentError::Failed {
                    component: COMPONENT,
                    reason,
                })?;
            return Ok(StepFill::Ready);
        }
        if !self.in_flight_lookups.is_empty() {
            self.poll_nonblocking();
        }
        match self.drive_step_lookup(cx) {
            Ok(LookupStep::Ready(Some((engram_ref, source, slot_idx)))) => {
                self.emit(cx, &engram_ref, source, slot_idx)
                    .map_err(|reason| ComponentError::Failed {
                        component: COMPONENT,
                        reason,
                    })?;
                Ok(StepFill::Ready)
            }
            Ok(LookupStep::Ready(None)) => Ok(StepFill::Ready),
            Ok(LookupStep::Pending) => Ok(StepFill::Pending),
            Err(reason) => Err(ComponentError::Failed {
                component: COMPONENT,
                reason,
            }),
        }
    }

    fn on_submitted(&mut self, step: &SubmittedStep<'_>) {
        if let Some((source, slot_idx)) = self.staged.take() {
            match source {
                StagedSource::Prefetch(key) => {
                    self.prefetched.remove(&key);
                }
                StagedSource::PendingStep => {
                    self.pending_step = None;
                }
            }
            self.flights.push_back((step.ticket, slot_idx));
            if let Some(ring) = self.ring.as_mut() {
                ring.next_slot = (slot_idx + 1) % ring.ring_slots;
            }
        }
    }

    fn on_not_submitted(&mut self) {
        // Leave the ready entry in `prefetched` or `pending_step` with its staging slot
        // intact so the next step can reuse it immediately without re-running the lookup.
        self.staged = None;
    }

    fn on_completion(&mut self, _cx: &mut CompletionCx<'_>, comp: &Completion) {
        if let Some(pos) = self.flights.iter().position(|(t, _)| *t == comp.ticket)
            && let Some((_, slot_idx)) = self.flights.remove(pos)
        {
            self.release_slot(slot_idx);
        }
    }

    fn on_seq_end(&mut self, req: u64, _end: SeqEnd) {
        self.discard_prefetches_for_req(req);
    }

    fn on_idle(&mut self, cx: &IdleCx<'_>) {
        self.prefetch_prefill(cx);
    }

    fn next_deadline(&self) -> Option<std::time::Instant> {
        // Component descriptors report readability only. Retry the unsent
        // suffix until the peer can receive the rest of the frame.
        let deadline = self.in_flight_lookups.front()?.deadline;
        let now = Instant::now();
        if self.client.as_ref()?.write_pending() || deadline <= now {
            Some(now + Duration::from_millis(1))
        } else {
            Some(deadline)
        }
    }

    fn fds(&self) -> Vec<RawFd> {
        self.client
            .iter()
            .map(EngramHostClient::as_raw_fd)
            .collect()
    }

    fn on_ready(&mut self, _cx: &mut IoCx<'_>) {
        self.poll_nonblocking();
    }

    fn on_slave_reset(&mut self) {
        self.reset_ring();
    }

    fn prepare_profile_change(&mut self) -> bool {
        if !self.flights.is_empty() {
            return false;
        }
        self.reset_ring();
        self.in_flight_lookups.is_empty()
    }

    fn requires_host_draft(&self, caps: &Capabilities) -> bool {
        !caps.has_feature("vendor.deepseek_v41.engram_device")
            && (self.lookup_id.is_none()
                || self.exported_table_bufs.is_empty()
                || !caps.has_feature("vendor.deepseek_v41.engram_async_worker"))
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use keel_engine::{AuxBuffer, AuxBufferHandle, ExtSink, MemberView};

    struct Host(Capabilities);

    impl ComponentHost for Host {
        fn active_slot(&self, _: u64) -> Option<u32> {
            Some(0)
        }

        fn caps(&self) -> &Capabilities {
            &self.0
        }
        fn alloc_buffer(
            &mut self,
            _: BufferPurpose,
            _: usize,
        ) -> Result<AuxBuffer, ComponentError> {
            unreachable!()
        }
        fn next_buffer_id(&mut self) -> BufferId {
            unreachable!()
        }
        fn detach_buffer(&mut self, _: BufferId) {
            unreachable!()
        }
        fn aux_buffer(&self, _: BufferId) -> Option<AuxBufferHandle> {
            None
        }
    }

    #[derive(Default)]
    struct Records(Vec<u16>);

    impl ExtSink for Records {
        fn push_step_record(&mut self, id: u16, _: &[u8]) -> Result<u32, ComponentError> {
            self.0.push(id);
            Ok(0)
        }
        fn push_member_record(
            &mut self,
            _: u32,
            _: u16,
            _: &[u8],
        ) -> Result<(u32, u32), ComponentError> {
            unreachable!()
        }
    }

    #[test]
    fn busy_ring_prefetch_validates_inputs_and_fences_discarded_host_writes() {
        use super::super::{EngramHasher, EngramHostServer, EngramLayoutConfig, EngramTableStore};
        use std::sync::Arc;
        let hasher = EngramHasher::from_config(EngramLayoutConfig {
            layer_ids: vec![1],
            num_embeddings: vec![2048],
            max_ngram_size: 4,
            n_heads: 2,
            head_dim: 64,
            engram_vocab_size: 200,
            compressed_vocab_size: 128,
            pad_token_id: 0,
            dead_token_ids: vec![],
            token_map: (0..256).map(|i| i % 128).collect(),
            multipliers: vec![],
        })
        .unwrap();
        let uds = std::env::temp_dir().join(format!("keel-ring-{}.sock", std::process::id()));
        let server =
            EngramHostServer::start(&uds, Arc::new(EngramTableStore::synthetic(hasher, 1)))
                .unwrap();
        let mut client = EngramHostClient::connect(&uds).unwrap();
        let stride = 16384;
        let (_mapping, fd) =
            keel_engine_protocol::SharedMapping::create(c"engram-ring", stride * 3).unwrap();
        client
            .attach_staging_with_stride(
                BufferId(9),
                (stride * 3) as u64,
                Some(stride as u64),
                fd.as_fd(),
            )
            .unwrap();
        let mut c = EngramComponent::new(client, EngramRowFormat::PackedFp8E8m0, stride * 3);
        c.ring = Some(Ring {
            buf_id: BufferId(9),
            ring_slots: 3,
            slot_stride: stride,
            next_slot: 0,
            slot_in_use: vec![true, true, false],
        });
        c.flights.extend([(Ticket(1), 0), (Ticket(2), 1)]);
        let host = Host(keel_engine_mock::MockConfig::default().capabilities());
        let prompt = [10, 11, 12, 13, 14, 15, 16, 17];
        let mut changed = [prompt; 5];
        changed[0][3] += 1;
        changed[1][4] += 1;
        let mut seqs = [SeqFacts {
            epoch: 7,
            req: 1,
            phase: Phase::Prefill { next: 0 },
            committed: 0,
            upper: 4,
            in_flight: 1,
            prompt: &prompt,
            emitted: &[],
            replayed_emitted_len: 0,
            draft_tokens: &[],
            media: &[],
            last_prefill_chunk: 4,
            has_handoff_resume: false,
            lookahead_blocked: false,
            queued: false,
        }];
        let mut members = [MemberView {
            req: 1,
            slot: 0,
            input_source: InputSource::Tokens,
            spec_width: 0,
            position: 4,
            tokens_offset: 0,
            tokens_len: 4,
        }];
        let drain = |c: &mut EngramComponent| {
            let until = Instant::now() + Duration::from_secs(3);
            while !c.in_flight_lookups.is_empty() {
                c.poll_nonblocking();
                assert!(Instant::now() < until);
                std::thread::yield_now();
            }
        };
        c.on_idle(&IdleCx {
            host: &host,
            seqs: &seqs,
        });
        assert_eq!(c.in_flight_lookups[0].slot_idx, 2);
        c.discard_prefetches_for_req(1);
        assert!(c.alloc_free_slot().is_none());
        drain(&mut c);
        assert_eq!(c.ring.as_ref().unwrap().slot_in_use, [true, true, false]);
        c.on_idle(&IdleCx {
            host: &host,
            seqs: &seqs,
        });
        drain(&mut c);
        c.on_idle(&IdleCx {
            host: &host,
            seqs: &[],
        });
        assert!(c.prefetched.is_empty());
        assert_eq!(c.ring.as_ref().unwrap().slot_in_use, [true, true, false]);
        for (change, actual) in changed.iter().enumerate() {
            c.on_idle(&IdleCx {
                host: &host,
                seqs: &seqs,
            });
            drain(&mut c);
            assert_eq!(c.prefetched.len(), 1);
            if change == 2 {
                seqs[0].epoch += 1;
            }
            members[0].slot = u32::from(change == 3);
            seqs[0].prompt = actual;
            let mut records = Records::default();
            let fill = c
                .fill_step(&mut StepCx {
                    host: &host,
                    ext: &mut records,
                    mode: ExecMode::Prefill,
                    members: &members,
                    tokens: &actual[4..],
                    seqs: &seqs,
                })
                .unwrap();
            if change < 4 {
                assert_eq!(fill, StepFill::Pending);
                assert!(c.prefetched.is_empty() && records.0.is_empty());
                drain(&mut c);
                c.discard_pending_step();
            } else {
                assert_eq!(fill, StepFill::Ready);
                c.on_submitted(&SubmittedStep {
                    ticket: Ticket(3),
                    members: &members,
                });
                assert_eq!(c.flights.back(), Some(&(Ticket(3), 2)));
                assert!(c.alloc_free_slot().is_none());
                assert!(!c.prepare_profile_change());
                assert!(c.alloc_free_slot().is_none());
            }
            seqs[0].prompt = &prompt;
        }
        c.on_slave_reset();
        c.on_idle(&IdleCx {
            host: &host,
            seqs: &seqs,
        });
        drain(&mut c);
        assert_eq!(c.prefetched.len(), 1);
        assert!(c.prepare_profile_change());
        assert!(c.prefetched.is_empty());
        assert_eq!(c.ring.as_ref().unwrap().slot_in_use, [false; 3]);
        drop(c);
        server.stop();
    }

    #[test]
    fn fused_decode_owns_engram_while_plain_decode_keeps_lookback() {
        let mut host = Host(keel_engine_mock::MockConfig::default().capabilities());
        host.0.features = vec![
            "vendor.deepseek_v41.engram_async_worker".into(),
            "vendor.deepseek_v41.engram_async_decode".into(),
            keel_engine_protocol::FUSED_SPEC_FAST_FEATURE.into(),
        ];
        let caps = super::super::EngramCapabilities {
            checkpoint_id: None,
            protocol_version: 1,
            layer_ids: vec![1],
            n_hash_cols: 1,
            head_dim: 256,
            max_ngram_size: 4,
            lookback_depth: 3,
            total_table_bytes: 0,
            meta_path: None,
        };
        let mut component = EngramComponent::from_caps(caps, EngramRowFormat::PackedFp8E8m0, 0);
        component.staging_id = 31;
        component.lookup_id = Some(32);
        component.exported_table_bufs.push(BufferId(1));
        let member = MemberView {
            req: 1,
            slot: 0,
            input_source: InputSource::UseLastSampled,
            spec_width: 0,
            position: 4,
            tokens_offset: 0,
            tokens_len: 0,
        };
        for (async_decode, width, expected) in [
            (false, 3, vec![]),
            (true, 3, vec![]),
            (true, 0, vec![32u16]),
        ] {
            component.decode_lookup = async_decode;
            let mut records = Records::default();
            let members = [
                member,
                MemberView {
                    req: 2,
                    slot: 1,
                    spec_width: width,
                    ..member
                },
            ];
            let seqs = members.map(|m| SeqFacts {
                epoch: 0,
                req: m.req,
                phase: Phase::Running,
                committed: m.position,
                upper: m.position,
                in_flight: 0,
                prompt: &[11, 12, 13, 14],
                emitted: &[15],
                replayed_emitted_len: 0,
                draft_tokens: &[],
                media: &[],
                last_prefill_chunk: 0,
                has_handoff_resume: false,
                lookahead_blocked: false,
                queued: false,
            });
            let fill = component
                .fill_step(&mut StepCx {
                    host: &host,
                    ext: &mut records,
                    mode: ExecMode::Decode,
                    members: &members,
                    tokens: &[],
                    seqs: &seqs,
                })
                .unwrap();
            assert_eq!(fill, StepFill::Ready);
            assert_eq!(records.0, expected);
            assert!(component.staged.is_none() && component.in_flight_lookups.is_empty());
        }
    }
}
