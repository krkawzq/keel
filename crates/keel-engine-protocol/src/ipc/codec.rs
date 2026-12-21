//! Language-neutral little-endian binary codec for all 16 hot-path SHM ring message families,
//! matching `schema/core_v1.json` and `include/keel_engine_ipc.h` byte-for-byte.

use std::collections::HashSet;

use crate::generation::{Continuation, GenerationSpec, RetainedHistory};
use crate::protocol::*;
use crate::schema_constants::*;
use crate::tlv::{validate_disjoint_exhaustive_ranges, validate_ext_container_framing};
use crate::writes::validate_write_receipts;

// ---------------------------------------------------------------------------
// Low-level Cursor & Writer helpers
// ---------------------------------------------------------------------------

struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8], &'static str> {
        let end = self.pos.checked_add(n).ok_or("binary buffer overflow")?;
        let slice = self
            .buf
            .get(self.pos..end)
            .ok_or("truncated binary record")?;
        self.pos = end;
        Ok(slice)
    }

    fn array<const N: usize>(&mut self) -> Result<[u8; N], &'static str> {
        self.take(N)?
            .try_into()
            .map_err(|_| "truncated binary record")
    }

    fn u8(&mut self) -> Result<u8, &'static str> {
        let [value] = self.array()?;
        Ok(value)
    }

    fn u16(&mut self) -> Result<u16, &'static str> {
        Ok(u16::from_le_bytes(self.array()?))
    }

    fn u32(&mut self) -> Result<u32, &'static str> {
        Ok(u32::from_le_bytes(self.array()?))
    }

    fn i32(&mut self) -> Result<i32, &'static str> {
        Ok(i32::from_le_bytes(self.array()?))
    }

    fn f32(&mut self) -> Result<f32, &'static str> {
        Ok(f32::from_le_bytes(self.array()?))
    }

    fn u64(&mut self) -> Result<u64, &'static str> {
        Ok(u64::from_le_bytes(self.array()?))
    }

    fn bytes16(&mut self) -> Result<[u8; 16], &'static str> {
        self.array()
    }

    fn bytes32(&mut self) -> Result<[u8; 32], &'static str> {
        self.array()
    }

    fn expect_zero_bytes(&mut self, n: usize) -> Result<(), &'static str> {
        let s = self.take(n)?;
        if s.iter().any(|&b| b != 0) {
            return Err("non-zero reserved or padding bytes");
        }
        Ok(())
    }

    fn align_pad8(&mut self, unaligned_len: usize) -> Result<(), &'static str> {
        let rem = unaligned_len % 8;
        if rem != 0 {
            self.expect_zero_bytes(8 - rem)?;
        }
        Ok(())
    }

    fn take_u32_vec(&mut self, count: usize) -> Result<Vec<u32>, &'static str> {
        let byte_len = count.checked_mul(4).ok_or("u32 array overflow")?;
        let raw = self.take(byte_len)?;
        let mut out = Vec::with_capacity(count);
        for &chunk in raw.as_chunks::<4>().0 {
            out.push(u32::from_le_bytes(chunk));
        }
        Ok(out)
    }

    fn take_u64_vec(&mut self, count: usize) -> Result<Vec<u64>, &'static str> {
        let byte_len = count.checked_mul(8).ok_or("u64 array overflow")?;
        let raw = self.take(byte_len)?;
        let mut out = Vec::with_capacity(count);
        for &chunk in raw.as_chunks::<8>().0 {
            out.push(u64::from_le_bytes(chunk));
        }
        Ok(out)
    }

    fn take_padded_bytes(&mut self, len: usize) -> Result<Vec<u8>, &'static str> {
        let b = self.take(len)?.to_vec();
        self.align_pad8(len)?;
        Ok(b)
    }

    fn take_padded_string(&mut self, len: usize) -> Result<String, &'static str> {
        let b = self.take(len)?;
        let s = std::str::from_utf8(b)
            .map_err(|_| "invalid UTF-8 string in binary record")?
            .to_owned();
        self.align_pad8(len)?;
        Ok(s)
    }

    fn take_ext(&mut self, ext_bytes: usize) -> Result<Vec<u8>, &'static str> {
        if !ext_bytes.is_multiple_of(8) {
            return Err("ext_bytes must be 8-byte aligned");
        }
        let b = self.take(ext_bytes)?;
        validate_ext_container_framing(b).map_err(|_| "malformed extension envelope")?;
        Ok(b.to_vec())
    }

    fn finish_exact(&self) -> Result<(), &'static str> {
        if self.pos != self.buf.len() {
            return Err("unexpected trailing bytes in binary record");
        }
        Ok(())
    }

    fn finish_padded(&self) -> Result<(), &'static str> {
        let rem = &self.buf[self.pos..];
        if rem.len() >= 8 || rem.iter().any(|&b| b != 0) {
            return Err("unexpected trailing bytes or non-zero ring padding");
        }
        Ok(())
    }
}

#[test]
fn truncated_fields_and_invalid_utf8_are_decode_errors() {
    for n in 0..32 {
        let mut reader = Cursor::new(&[0; 32][..n]);
        assert!(reader.bytes32().is_err());
        assert_eq!(reader.pos, 0);
    }
    let mut reader = Cursor::new(&[0xff; 8]);
    assert!(reader.take_padded_string(1).is_err());
    assert!(reader.take_u64_vec(usize::MAX).is_err());
}

#[inline]
fn push_u8(out: &mut Vec<u8>, v: u8) {
    out.push(v);
}
#[inline]
fn push_u16(out: &mut Vec<u8>, v: u16) {
    out.extend_from_slice(&v.to_le_bytes());
}
#[inline]
fn push_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}
#[inline]
fn push_i32(out: &mut Vec<u8>, v: i32) {
    out.extend_from_slice(&v.to_le_bytes());
}
#[inline]
fn push_f32(out: &mut Vec<u8>, v: f32) {
    out.extend_from_slice(&v.to_le_bytes());
}
#[inline]
fn push_u64(out: &mut Vec<u8>, v: u64) {
    out.extend_from_slice(&v.to_le_bytes());
}
#[inline]
fn push_zeros(out: &mut Vec<u8>, n: usize) {
    out.resize(out.len() + n, 0);
}
#[inline]
fn push_pad8_for(out: &mut Vec<u8>, len: usize) {
    let rem = len % 8;
    if rem != 0 {
        push_zeros(out, 8 - rem);
    }
}
#[inline]
fn push_u32_slice(out: &mut Vec<u8>, xs: &[u32]) {
    for &x in xs {
        push_u32(out, x);
    }
}

fn push_slot_ref(out: &mut Vec<u8>, s: SlotRef) {
    push_u32(out, s.slot);
    push_u32(out, s.generation);
}

fn read_slot_ref(cur: &mut Cursor<'_>) -> Result<SlotRef, &'static str> {
    Ok(SlotRef {
        slot: cur.u32()?,
        generation: cur.u32()?,
    })
}

fn push_attempt_id(out: &mut Vec<u8>, a: AttemptId) {
    let lo = a.request_id as u64;
    let hi = (a.request_id >> 64) as u64;
    push_u64(out, lo);
    push_u64(out, hi);
    push_u32(out, a.dispatch_gen);
    push_u32(out, a.output_epoch);
    push_u32(out, a.replica_incarnation);
    push_u32(out, a.role_gen);
}

fn read_attempt_id(cur: &mut Cursor<'_>) -> Result<AttemptId, &'static str> {
    let lo = cur.u64()?;
    let hi = cur.u64()?;
    let dispatch_gen = cur.u32()?;
    let output_epoch = cur.u32()?;
    let replica_incarnation = cur.u32()?;
    let role_gen = cur.u32()?;
    Ok(AttemptId {
        request_id: (u128::from(hi) << 64) | u128::from(lo),
        dispatch_gen,
        output_epoch,
        replica_incarnation,
        role_gen,
    })
}

fn push_buffer_slice(out: &mut Vec<u8>, s: BufferSlice) -> Result<(), &'static str> {
    s.validate()?;
    push_u32(out, s.buffer_id.0);
    push_u32(out, s.generation);
    push_u64(out, s.offset);
    push_u64(out, s.byte_len);
    Ok(())
}

fn read_buffer_slice(cur: &mut Cursor<'_>) -> Result<BufferSlice, &'static str> {
    let s = BufferSlice {
        buffer_id: BufferId(cur.u32()?),
        generation: cur.u32()?,
        offset: cur.u64()?,
        byte_len: cur.u64()?,
    };
    s.validate()?;
    Ok(s)
}

fn push_artifact_span(out: &mut Vec<u8>, s: ArtifactSpan) {
    out.extend_from_slice(&s.artifact_id);
    push_u32(out, s.token_offset);
    push_u32(out, s.token_len);
    push_u32(out, s.row_offset);
    push_u32(out, s.row_len);
}

fn read_artifact_span(cur: &mut Cursor<'_>) -> Result<ArtifactSpan, &'static str> {
    Ok(ArtifactSpan {
        artifact_id: cur.bytes16()?,
        token_offset: cur.u32()?,
        token_len: cur.u32()?,
        row_offset: cur.u32()?,
        row_len: cur.u32()?,
    })
}

fn push_snapshot_ref(out: &mut Vec<u8>, s: SnapshotRef) -> Result<(), &'static str> {
    s.validate()?;
    push_u16(out, s.kind.0);
    push_u8(out, s.storage_mode.to_wire());
    push_u8(out, s.flags);
    push_u32(out, s.region_id);
    push_u32(out, s.region_gen);
    push_u32(out, 0);
    push_u64(out, s.offset);
    push_u64(out, s.byte_len);
    Ok(())
}

fn read_snapshot_ref(cur: &mut Cursor<'_>) -> Result<SnapshotRef, &'static str> {
    let kind = KindId(cur.u16()?);
    let storage_mode =
        StorageMode::from_wire(cur.u8()?).ok_or("invalid SnapshotRef storage_mode")?;
    let flags = cur.u8()?;
    let region_id = cur.u32()?;
    let region_gen = cur.u32()?;
    if cur.u32()? != 0 {
        return Err("SnapshotRef non-zero reserved");
    }
    let offset = cur.u64()?;
    let byte_len = cur.u64()?;
    let s = SnapshotRef {
        kind,
        storage_mode,
        flags,
        region_id,
        region_gen,
        offset,
        byte_len,
    };
    s.validate()?;
    Ok(s)
}

fn push_save_target(out: &mut Vec<u8>, t: SaveTarget) -> Result<(), &'static str> {
    t.validate()?;
    push_u16(out, t.kind.0);
    push_u8(out, t.storage_mode.to_wire());
    push_u8(out, t.flags);
    push_u32(out, t.region_id);
    push_u32(out, t.region_gen);
    push_u32(out, 0);
    push_u64(out, t.offset);
    push_u64(out, t.capacity);
    Ok(())
}

fn read_save_target(cur: &mut Cursor<'_>) -> Result<SaveTarget, &'static str> {
    let kind = KindId(cur.u16()?);
    let storage_mode =
        StorageMode::from_wire(cur.u8()?).ok_or("invalid SaveTarget storage_mode")?;
    let flags = cur.u8()?;
    let region_id = cur.u32()?;
    let region_gen = cur.u32()?;
    if cur.u32()? != 0 {
        return Err("SaveTarget non-zero reserved");
    }
    let offset = cur.u64()?;
    let capacity = cur.u64()?;
    let t = SaveTarget {
        kind,
        storage_mode,
        flags,
        region_id,
        region_gen,
        offset,
        capacity,
    };
    t.validate()?;
    Ok(t)
}

fn push_score_entries(out: &mut Vec<u8>, scores: &[ScoreEntry]) -> Result<(), &'static str> {
    for entry in scores {
        entry.validate()?;
        let tc = u16::try_from(entry.top_scores.len()).map_err(|_| "too many top scores")?;
        push_f32(out, entry.chosen_logprob);
        push_u16(out, tc);
        push_u16(out, 0);
        for &(tok, lp) in &entry.top_scores {
            push_u32(out, tok);
            push_f32(out, lp);
        }
    }
    Ok(())
}

fn read_score_entries(cur: &mut Cursor<'_>, count: usize) -> Result<Vec<ScoreEntry>, &'static str> {
    let mut out = Vec::with_capacity(count.min(1024));
    for _ in 0..count {
        let chosen_logprob = cur.f32()?;
        let tc = cur.u16()? as usize;
        if cur.u16()? != 0 {
            return Err("ScoreEntry non-zero reserved");
        }
        let mut top_scores = Vec::with_capacity(tc.min(1024));
        for _ in 0..tc {
            let tok = cur.u32()?;
            let lp = cur.f32()?;
            top_scores.push((tok, lp));
        }
        let entry = ScoreEntry {
            chosen_logprob,
            top_scores,
        };
        entry.validate()?;
        out.push(entry);
    }
    Ok(out)
}

pub fn encode_generation_spec_into(
    spec: &GenerationSpec,
    out: &mut Vec<u8>,
) -> Result<(), &'static str> {
    spec.validate(None)?;
    validate_ext_container_framing(&spec.ext).map_err(|_| "malformed GenerationSpec ext")?;
    let eos_count = u32::try_from(spec.eos_token_ids.len()).map_err(|_| "too many eos ids")?;
    let stop_count = u32::try_from(spec.stop_token_ids.len()).map_err(|_| "too many stop ids")?;
    let ext_bytes = u32::try_from(spec.ext.len()).map_err(|_| "GenerationSpec ext too large")?;
    push_u64(out, spec.prompt_len);
    push_u64(out, spec.seed);
    push_u32(out, spec.max_new_tokens);
    push_f32(out, spec.temperature);
    push_f32(out, spec.top_p);
    push_i32(out, spec.top_k);
    push_u32(out, eos_count);
    push_u32(out, stop_count);
    push_u32(out, ext_bytes);
    push_u32(out, 0);
    push_u32_slice(out, &spec.eos_token_ids);
    push_u32_slice(out, &spec.stop_token_ids);
    push_pad8_for(
        out,
        (spec.eos_token_ids.len() + spec.stop_token_ids.len()) * 4,
    );
    out.extend_from_slice(&spec.ext);
    Ok(())
}

fn read_generation_spec(cur: &mut Cursor<'_>) -> Result<GenerationSpec, &'static str> {
    let prompt_len = cur.u64()?;
    let seed = cur.u64()?;
    let max_new_tokens = cur.u32()?;
    let temperature = cur.f32()?;
    let top_p = cur.f32()?;
    let top_k = cur.i32()?;
    let eos_count = cur.u32()? as usize;
    let stop_count = cur.u32()? as usize;
    let ext_bytes = cur.u32()? as usize;
    if cur.u32()? != 0 {
        return Err("GenerationSpec non-zero reserved");
    }
    let eos_token_ids = cur.take_u32_vec(eos_count)?;
    let stop_token_ids = cur.take_u32_vec(stop_count)?;
    let id_bytes = eos_count
        .checked_add(stop_count)
        .and_then(|n| n.checked_mul(4))
        .ok_or("GenerationSpec id length overflow")?;
    cur.align_pad8(id_bytes)?;
    let ext = cur.take_ext(ext_bytes)?;
    let spec = GenerationSpec {
        prompt_len,
        seed,
        max_new_tokens,
        temperature,
        top_p,
        top_k,
        eos_token_ids,
        stop_token_ids,
        ext,
    };
    spec.validate(None)?;
    Ok(spec)
}

pub fn encode_continuation(c: &Continuation) -> Result<Vec<u8>, &'static str> {
    c.validate()?;
    validate_ext_container_framing(&c.ext).map_err(|_| "malformed Continuation ext")?;
    let mut out = Vec::with_capacity(wire_sizes::KEEL_CONTINUATION_HDR + c.ext.len() + 64);
    push_attempt_id(&mut out, c.attempt);
    push_u64(&mut out, c.prompt_len);
    push_u64(&mut out, c.cursor_c);
    push_u64(&mut out, c.protected_r);
    push_u64(&mut out, c.seed);
    push_u64(&mut out, c.rng_state);
    out.extend_from_slice(&c.policy_digest);
    push_u32(&mut out, c.generated_g);
    push_u32(&mut out, c.original_budget);
    push_u32(&mut out, c.pending_token.unwrap_or(0));
    push_f32(&mut out, c.pending_logprob.unwrap_or(0.0));
    let mut flags = 0u32;
    if c.pending_token.is_some() {
        flags |= continuation_flags_wire::HAS_PENDING_TOKEN;
    }
    if c.pending_logprob.is_some() {
        flags |= continuation_flags_wire::HAS_PENDING_SCORE;
    }
    if c.lookback_includes_pending {
        flags |= continuation_flags_wire::LOOKBACK_INCLUDES_PENDING;
    }
    let history_count = match &c.history {
        RetainedHistory::Inline(toks) => {
            u32::try_from(toks.len()).map_err(|_| "Continuation history too large")?
        }
        RetainedHistory::Slice(_) => {
            flags |= continuation_flags_wire::HISTORY_IN_SLICE;
            0
        }
    };
    let rng_algo_len = u32::try_from(c.rng_algo.len()).map_err(|_| "rng_algo too large")?;
    let snapshot_count = u32::try_from(c.snapshots.len()).map_err(|_| "too many snapshots")?;
    let ext_bytes = u32::try_from(c.ext.len()).map_err(|_| "Continuation ext too large")?;
    push_u32(&mut out, flags);
    push_u32(&mut out, rng_algo_len);
    push_u32(&mut out, snapshot_count);
    push_u32(&mut out, history_count);
    push_u32(&mut out, ext_bytes);
    push_u32(&mut out, 0);

    out.extend_from_slice(c.rng_algo.as_bytes());
    push_pad8_for(&mut out, c.rng_algo.len());
    for &snap in &c.snapshots {
        push_snapshot_ref(&mut out, snap)?;
    }
    match &c.history {
        RetainedHistory::Inline(toks) => {
            push_u32_slice(&mut out, toks);
            push_pad8_for(&mut out, toks.len() * 4);
        }
        RetainedHistory::Slice(slice) => {
            push_buffer_slice(&mut out, *slice)?;
        }
    }
    out.extend_from_slice(&c.ext);
    Ok(out)
}

pub fn decode_continuation(buf: &[u8]) -> Result<Continuation, &'static str> {
    let mut cur = Cursor::new(buf);
    let attempt = read_attempt_id(&mut cur)?;
    let prompt_len = cur.u64()?;
    let cursor_c = cur.u64()?;
    let protected_r = cur.u64()?;
    let seed = cur.u64()?;
    let rng_state = cur.u64()?;
    let policy_digest = cur.bytes32()?;
    let generated_g = cur.u32()?;
    let original_budget = cur.u32()?;
    let pending_tok_raw = cur.u32()?;
    let pending_lp_raw = cur.f32()?;
    let flags = cur.u32()?;
    let allowed = continuation_flags_wire::HAS_PENDING_TOKEN
        | continuation_flags_wire::HAS_PENDING_SCORE
        | continuation_flags_wire::LOOKBACK_INCLUDES_PENDING
        | continuation_flags_wire::HISTORY_IN_SLICE;
    if (flags & !allowed) != 0 {
        return Err("Continuation invalid flags");
    }
    let rng_algo_len = cur.u32()? as usize;
    let snapshot_count = cur.u32()? as usize;
    let history_count = cur.u32()? as usize;
    let ext_bytes = cur.u32()? as usize;
    if cur.u32()? != 0 {
        return Err("Continuation non-zero reserved");
    }
    let rng_algo = cur.take_padded_string(rng_algo_len)?;
    let mut snapshots = Vec::with_capacity(snapshot_count.min(256));
    for _ in 0..snapshot_count {
        snapshots.push(read_snapshot_ref(&mut cur)?);
    }
    let history = if (flags & continuation_flags_wire::HISTORY_IN_SLICE) != 0 {
        if history_count != 0 {
            return Err("Continuation HISTORY_IN_SLICE requires history_count == 0");
        }
        RetainedHistory::Slice(read_buffer_slice(&mut cur)?)
    } else {
        let toks = cur.take_u32_vec(history_count)?;
        cur.align_pad8(history_count.checked_mul(4).ok_or("history overflow")?)?;
        RetainedHistory::Inline(toks)
    };
    let ext = cur.take_ext(ext_bytes)?;
    cur.finish_exact()?;

    let pending_token = if (flags & continuation_flags_wire::HAS_PENDING_TOKEN) != 0 {
        Some(pending_tok_raw)
    } else {
        if pending_tok_raw != 0 {
            return Err("Continuation non-zero pending_token without flag");
        }
        None
    };
    let pending_logprob = if (flags & continuation_flags_wire::HAS_PENDING_SCORE) != 0 {
        Some(pending_lp_raw)
    } else {
        if pending_lp_raw.to_bits() != 0 {
            return Err("Continuation non-zero pending_logprob without flag");
        }
        None
    };
    let c = Continuation {
        attempt,
        prompt_len,
        generated_g,
        cursor_c,
        protected_r,
        original_budget,
        pending_token,
        pending_logprob,
        seed,
        rng_algo,
        rng_state,
        policy_digest,
        lookback_includes_pending: (flags & continuation_flags_wire::LOOKBACK_INCLUDES_PENDING)
            != 0,
        snapshots,
        history,
        ext,
    };
    c.validate()?;
    Ok(c)
}

// ---------------------------------------------------------------------------
// Tag 1: StepSubmit
// ---------------------------------------------------------------------------

pub fn encode_step_submit(submit: &StepSubmit) -> Result<Vec<u8>, &'static str> {
    let mut out = Vec::with_capacity(256);
    encode_step_submit_into(submit, &mut out)?;
    Ok(out)
}

pub fn encode_step_submit_into(submit: &StepSubmit, out: &mut Vec<u8>) -> Result<(), &'static str> {
    out.clear();
    if submit.ticket.0 == 0 {
        return Err("StepSubmit ticket must be non-zero");
    }
    if submit.ops.is_empty() && submit.step.is_none() {
        return Err("StepSubmit requires at least one op or a step");
    }
    validate_ext_container_framing(&submit.ext).map_err(|_| "malformed StepSubmit ext")?;

    let op_count = u32::try_from(submit.ops.len()).map_err(|_| "too many ops")?;
    let ext_bytes = u32::try_from(submit.ext.len()).map_err(|_| "StepSubmit ext too large")?;
    push_u64(out, submit.ticket.0);
    push_u32(out, op_count);
    push_u32(out, u32::from(submit.step.is_some()));
    push_u32(out, ext_bytes);
    push_u32(out, 0);

    for op in &submit.ops {
        let (tag, slot_ref) = match op {
            SlotOp::Acquire { slot_ref, .. } => (slot_op_wire::ACQUIRE, *slot_ref),
            SlotOp::MapPages { slot_ref, .. } => (slot_op_wire::MAP_PAGES, *slot_ref),
            SlotOp::Restore { slot_ref, .. } => (slot_op_wire::RESTORE, *slot_ref),
            SlotOp::Save { slot_ref, .. } => (slot_op_wire::SAVE, *slot_ref),
            SlotOp::Release { slot_ref, .. } => (slot_op_wire::RELEASE, *slot_ref),
        };
        push_u16(out, tag);
        push_u16(out, 0);
        let len_pos = out.len();
        push_u32(out, 0);
        push_slot_ref(out, slot_ref);
        let payload_start = out.len();

        match op {
            SlotOp::Acquire {
                stream_id,
                attempt,
                role,
                flags,
                spec,
                ..
            } => {
                if stream_id.0 == 0 {
                    return Err("Acquire stream_id must be non-zero");
                }
                push_u64(out, stream_id.0);
                push_attempt_id(out, *attempt);
                push_u8(out, role.to_wire());
                push_u8(out, *flags);
                push_u16(out, 0);
                push_u32(out, 0);
                encode_generation_spec_into(spec, out)?;
            }
            SlotOp::MapPages {
                kind,
                region_id,
                region_gen,
                first_page,
                access,
                entries,
                ..
            } => {
                if *region_gen == 0 || !access.is_valid() {
                    return Err("MapPages requires non-zero region_gen and valid access rights");
                }
                let (storage_mode, count) = match entries {
                    PageMapEntries::FixedPages(pages) => {
                        let c = u32::try_from(pages.len()).map_err(|_| "page list too large")?;
                        if c == 0 || first_page.checked_add(c - 1).is_none() {
                            return Err("MapPages invalid page range");
                        }
                        (StorageMode::FixedPages, c)
                    }
                    PageMapEntries::ByteArenaSpans(spans) => {
                        let c = u32::try_from(spans.len()).map_err(|_| "span list too large")?;
                        if c == 0 || first_page.checked_add(c - 1).is_none() {
                            return Err("MapPages invalid span range");
                        }
                        if spans.iter().any(|s| !s.valid()) {
                            return Err("MapPages invalid SpanEntry");
                        }
                        (StorageMode::ByteArenaSpans, c)
                    }
                };
                push_u16(out, kind.0);
                push_u8(out, storage_mode.to_wire());
                push_u8(out, access.to_wire());
                push_u32(out, region_id.0);
                push_u32(out, *region_gen);
                push_u32(out, *first_page);
                push_u32(out, count);
                push_u32(out, 0);
                match entries {
                    PageMapEntries::FixedPages(pages) => {
                        push_u32_slice(out, pages);
                        push_pad8_for(out, pages.len() * 4);
                    }
                    PageMapEntries::ByteArenaSpans(spans) => {
                        for span in spans {
                            push_u64(out, span.offset);
                            push_u64(out, span.capacity);
                            push_u64(out, span.len);
                        }
                    }
                }
            }
            SlotOp::Restore {
                prompt_len,
                cursor_c,
                protected_r,
                generated_g,
                original_budget,
                rng_seed,
                rng_state,
                pending_token,
                pending_logprob,
                drop_stale_mappings,
                handoff,
                snapshots,
                history_tokens,
                ext,
                ..
            } => {
                if *prompt_len == 0 || *generated_g > *original_budget {
                    return Err("Restore invalid prompt_len or generated_g");
                }
                if pending_logprob.is_some() && pending_token.is_none() {
                    return Err("Restore pending_logprob requires pending_token");
                }
                if let Some(lp) = pending_logprob
                    && !lp.is_finite()
                {
                    return Err("Restore pending_logprob must be finite");
                }
                validate_ext_container_framing(ext).map_err(|_| "malformed Restore ext")?;
                let mut rflags = 0u32;
                if pending_token.is_some() {
                    rflags |= restore_flags_wire::HAS_PENDING_TOKEN;
                }
                if pending_logprob.is_some() {
                    rflags |= restore_flags_wire::HAS_PENDING_SCORE;
                }
                if *drop_stale_mappings {
                    rflags |= restore_flags_wire::DROP_STALE_MAPPINGS;
                }
                if *handoff {
                    rflags |= restore_flags_wire::HANDOFF;
                }
                let snap_count =
                    u32::try_from(snapshots.len()).map_err(|_| "too many restore snapshots")?;
                let hist_count =
                    u32::try_from(history_tokens.len()).map_err(|_| "too many history tokens")?;
                let ext_len = u32::try_from(ext.len()).map_err(|_| "Restore ext too large")?;
                push_u64(out, *prompt_len);
                push_u64(out, *cursor_c);
                push_u64(out, *protected_r);
                push_u64(out, *rng_seed);
                push_u64(out, *rng_state);
                push_u32(out, *generated_g);
                push_u32(out, *original_budget);
                push_u32(out, pending_token.unwrap_or(0));
                push_f32(out, pending_logprob.unwrap_or(0.0));
                push_u32(out, rflags);
                push_u32(out, snap_count);
                push_u32(out, hist_count);
                push_u32(out, ext_len);
                for &snap in snapshots {
                    push_snapshot_ref(out, snap)?;
                }
                push_u32_slice(out, history_tokens);
                push_pad8_for(out, history_tokens.len() * 4);
                out.extend_from_slice(ext);
            }
            SlotOp::Save {
                position,
                handoff,
                targets,
                ext,
                ..
            } => {
                if targets.is_empty() {
                    return Err("Save requires at least one target");
                }
                validate_ext_container_framing(ext).map_err(|_| "malformed Save ext")?;
                let sflags = if *handoff {
                    save_flags_wire::HANDOFF
                } else {
                    0
                };
                let target_count =
                    u32::try_from(targets.len()).map_err(|_| "too many save targets")?;
                let ext_len = u32::try_from(ext.len()).map_err(|_| "Save ext too large")?;
                push_u64(out, *position);
                push_u32(out, sflags);
                push_u32(out, target_count);
                push_u32(out, ext_len);
                push_u32(out, 0);
                for &target in targets {
                    push_save_target(out, target)?;
                }
                out.extend_from_slice(ext);
            }
            SlotOp::Release { flags, .. } => {
                push_u32(out, *flags);
                push_u32(out, 0);
            }
        }

        let payload_len = out.len() - payload_start;
        debug_assert!(payload_len.is_multiple_of(8));
        let plen_u32 = u32::try_from(payload_len).map_err(|_| "SlotOp payload overflow")?;
        out[len_pos..len_pos + 4].copy_from_slice(&plen_u32.to_le_bytes());
    }

    if let Some(step) = &submit.step {
        if step.members.is_empty() {
            return Err("StepBatch requires at least one logical member");
        }
        if step.members.len() != step.shape.member_count as usize {
            return Err("StepBatch member_count must match shape.member_count");
        }
        validate_ext_container_framing(&step.ext).map_err(|_| "malformed StepBatch ext")?;
        let mut ranges = Vec::with_capacity(step.members.len());
        let mut seen_slots = HashSet::with_capacity(step.members.len());
        for m in &step.members {
            if !seen_slots.insert(m.slot_ref) {
                return Err("duplicate slot_ref in StepBatch members");
            }
            let t_end = (m.tokens_offset as usize)
                .checked_add(m.tokens_len as usize)
                .ok_or("member token slice overflow")?;
            if t_end > step.tokens.len() {
                return Err("member token slice out of bounds");
            }
            ranges.push((m.ext_offset as usize, m.ext_len as usize));
            validate_member_chain(m)?;
        }
        validate_disjoint_exhaustive_ranges(step.ext.len(), step.step_ext_bytes as usize, &ranges)
            .map_err(|_| "StepBatch ext slices must be disjoint, 8B-aligned, and exhaustive")?;
        // Validate step-level ext and each member ext slice independently as well.
        validate_ext_container_framing(&step.ext[..step.step_ext_bytes as usize])
            .map_err(|_| "malformed step-level ext slice")?;
        for &(off, len) in &ranges {
            validate_ext_container_framing(&step.ext[off..off + len])
                .map_err(|_| "malformed member ext slice")?;
        }

        let token_count = u32::try_from(step.tokens.len()).map_err(|_| "too many step tokens")?;
        let total_ext = u32::try_from(step.ext.len()).map_err(|_| "step ext too large")?;

        // keel_step_shape_t (24 bytes)
        push_u16(out, step.shape.mode.to_wire());
        push_u16(out, step.shape.spec_width);
        push_u32(out, step.shape.member_count);
        push_u32(out, step.shape.token_rows);
        push_u32(out, step.shape.variant);
        push_u64(out, step.shape.context_class);
        // remainder of keel_step_hdr_t (24 bytes)
        push_u32(out, step.physical_row_budget);
        step.validate_wire_width(None)?;
        push_u16(out, u16::from(step.verify_width.is_some()));
        push_u16(out, step.verify_width.unwrap_or_default());
        push_u32(out, token_count);
        push_u32(out, step.step_ext_bytes);
        push_u32(out, total_ext);
        push_u32(out, 0);

        for m in &step.members {
            let (chain_kind, prod_ticket, prod_slot) = match m.chained {
                Some(c) => (
                    c.result_kind.to_wire(),
                    c.producer_ticket.0,
                    c.producer_slot_ref,
                ),
                None => (chain_result_kind_wire::NONE, 0, SlotRef::default()),
            };
            push_slot_ref(out, m.slot_ref);
            push_u8(out, m.action.to_wire());
            push_u8(out, m.input_source.to_wire());
            push_u8(out, chain_kind);
            push_u8(out, 0);
            push_u16(out, m.spec_width);
            push_u16(out, m.max_output);
            push_u64(out, m.position);
            push_u64(out, m.protected_prefix_end);
            push_u64(out, prod_ticket);
            push_slot_ref(out, prod_slot);
            push_u32(out, m.flags);
            push_u32(out, m.tokens_offset);
            push_u32(out, m.tokens_len);
            push_u32(out, m.ext_offset);
            push_u32(out, m.ext_len);
            push_u32(out, 0);
        }
        push_u32_slice(out, &step.tokens);
        push_pad8_for(out, step.tokens.len() * 4);
        out.extend_from_slice(&step.ext);
    }

    out.extend_from_slice(&submit.ext);
    Ok(())
}

fn validate_member_chain(m: &StepMember) -> Result<(), &'static str> {
    let allowed_flags =
        member_flags_wire::SAMPLE | member_flags_wire::SCORES | member_flags_wire::DEPENDENT_POS;
    if (m.flags & !allowed_flags) != 0 {
        return Err("StepMember unsupported flags");
    }
    match (m.input_source, m.chained) {
        (InputSource::Tokens, None) => Ok(()),
        (InputSource::Chained, Some(c)) => {
            if c.producer_ticket.0 == 0 || c.result_kind == ChainResultKind::None {
                return Err("Chained StepMember requires non-zero producer_ticket and result_kind");
            }
            if m.tokens_len != 0 {
                return Err("Chained StepMember must have tokens_len == 0");
            }
            Ok(())
        }
        _ => Err("StepMember input_source and chained descriptor mismatch"),
    }
}

pub fn decode_step_submit(buf: &[u8]) -> Result<StepSubmit, &'static str> {
    let mut cur = Cursor::new(buf);
    let ticket = Ticket(cur.u64()?);
    if ticket.0 == 0 {
        return Err("StepSubmit ticket must be non-zero");
    }
    let op_count = cur.u32()? as usize;
    let has_step = cur.u32()?;
    let ext_bytes = cur.u32()? as usize;
    if cur.u32()? != 0 {
        return Err("StepSubmit non-zero reserved");
    }
    if has_step > 1 || (op_count == 0 && has_step == 0) {
        return Err("StepSubmit invalid has_step or empty submission");
    }

    let mut ops = Vec::with_capacity(op_count.min(1024));
    for _ in 0..op_count {
        let op_tag = cur.u16()?;
        let op_flags = cur.u16()?;
        if op_flags != 0 {
            return Err("SlotOp non-zero header flags");
        }
        let plen = cur.u32()? as usize;
        if !plen.is_multiple_of(8) {
            return Err("SlotOp payload_bytes must be 8-byte aligned");
        }
        let slot_ref = read_slot_ref(&mut cur)?;
        let pslice = cur.take(plen)?;
        let mut op_cur = Cursor::new(pslice);

        let op = match op_tag {
            slot_op_wire::ACQUIRE => {
                let stream_id = StreamId(op_cur.u64()?);
                if stream_id.0 == 0 {
                    return Err("Acquire stream_id must be non-zero");
                }
                let attempt = read_attempt_id(&mut op_cur)?;
                let role = ExecutionRole::from_wire(op_cur.u8()?)
                    .ok_or("Acquire invalid ExecutionRole")?;
                let flags = op_cur.u8()?;
                if op_cur.u16()? != 0 || op_cur.u32()? != 0 {
                    return Err("Acquire non-zero reserved");
                }
                let spec = read_generation_spec(&mut op_cur)?;
                op_cur.finish_exact()?;
                SlotOp::Acquire {
                    slot_ref,
                    stream_id,
                    attempt,
                    role,
                    flags,
                    spec,
                }
            }
            slot_op_wire::MAP_PAGES => {
                let kind = KindId(op_cur.u16()?);
                let storage_mode =
                    StorageMode::from_wire(op_cur.u8()?).ok_or("MapPages invalid storage_mode")?;
                let access = AccessRights::from_wire(op_cur.u8()?)
                    .ok_or("MapPages invalid access rights")?;
                let region_id = RegionId(op_cur.u32()?);
                let region_gen = op_cur.u32()?;
                if region_gen == 0 {
                    return Err("MapPages region_gen must be non-zero");
                }
                let first_page = op_cur.u32()?;
                let count = op_cur.u32()?;
                if op_cur.u32()? != 0 {
                    return Err("MapPages non-zero reserved");
                }
                if count == 0 || first_page.checked_add(count - 1).is_none() {
                    return Err("MapPages invalid page range");
                }
                let entries = match storage_mode {
                    StorageMode::FixedPages => {
                        let pages = op_cur.take_u32_vec(count as usize)?;
                        op_cur.align_pad8((count as usize).checked_mul(4).ok_or("overflow")?)?;
                        PageMapEntries::FixedPages(pages)
                    }
                    StorageMode::ByteArenaSpans => {
                        let mut spans = Vec::with_capacity((count as usize).min(1024));
                        for _ in 0..count {
                            let s = SpanEntry {
                                offset: op_cur.u64()?,
                                capacity: op_cur.u64()?,
                                len: op_cur.u64()?,
                            };
                            if !s.valid() {
                                return Err("MapPages invalid SpanEntry");
                            }
                            spans.push(s);
                        }
                        PageMapEntries::ByteArenaSpans(spans)
                    }
                };
                op_cur.finish_exact()?;
                SlotOp::MapPages {
                    slot_ref,
                    kind,
                    region_id,
                    region_gen,
                    first_page,
                    access,
                    entries,
                }
            }
            slot_op_wire::RESTORE => {
                let prompt_len = op_cur.u64()?;
                let cursor_c = op_cur.u64()?;
                let protected_r = op_cur.u64()?;
                let rng_seed = op_cur.u64()?;
                let rng_state = op_cur.u64()?;
                let generated_g = op_cur.u32()?;
                let original_budget = op_cur.u32()?;
                if prompt_len == 0 || generated_g > original_budget {
                    return Err("Restore invalid prompt_len or generated_g");
                }
                let pending_tok_raw = op_cur.u32()?;
                let pending_lp_raw = op_cur.f32()?;
                let rflags = op_cur.u32()?;
                let allowed = restore_flags_wire::HAS_PENDING_TOKEN
                    | restore_flags_wire::HAS_PENDING_SCORE
                    | restore_flags_wire::DROP_STALE_MAPPINGS
                    | restore_flags_wire::HANDOFF;
                if (rflags & !allowed) != 0 {
                    return Err("Restore invalid flags");
                }
                let snap_count = op_cur.u32()? as usize;
                let hist_count = op_cur.u32()? as usize;
                let ext_len = op_cur.u32()? as usize;
                let mut snapshots = Vec::with_capacity(snap_count.min(256));
                for _ in 0..snap_count {
                    snapshots.push(read_snapshot_ref(&mut op_cur)?);
                }
                let history_tokens = op_cur.take_u32_vec(hist_count)?;
                op_cur.align_pad8(hist_count.checked_mul(4).ok_or("history overflow")?)?;
                let ext = op_cur.take_ext(ext_len)?;
                op_cur.finish_exact()?;

                let pending_token = if (rflags & restore_flags_wire::HAS_PENDING_TOKEN) != 0 {
                    Some(pending_tok_raw)
                } else {
                    if pending_tok_raw != 0 {
                        return Err("Restore non-zero pending_token without flag");
                    }
                    None
                };
                let pending_logprob = if (rflags & restore_flags_wire::HAS_PENDING_SCORE) != 0 {
                    if pending_token.is_none() || !pending_lp_raw.is_finite() {
                        return Err("Restore invalid pending_logprob");
                    }
                    Some(pending_lp_raw)
                } else {
                    if pending_lp_raw.to_bits() != 0 {
                        return Err("Restore non-zero pending_logprob without flag");
                    }
                    None
                };
                SlotOp::Restore {
                    slot_ref,
                    prompt_len,
                    cursor_c,
                    protected_r,
                    generated_g,
                    original_budget,
                    rng_seed,
                    rng_state,
                    pending_token,
                    pending_logprob,
                    drop_stale_mappings: (rflags & restore_flags_wire::DROP_STALE_MAPPINGS) != 0,
                    handoff: (rflags & restore_flags_wire::HANDOFF) != 0,
                    snapshots,
                    history_tokens,
                    ext,
                }
            }
            slot_op_wire::SAVE => {
                let position = op_cur.u64()?;
                let sflags = op_cur.u32()?;
                if (sflags & !save_flags_wire::HANDOFF) != 0 {
                    return Err("Save invalid flags");
                }
                let target_count = op_cur.u32()? as usize;
                let ext_len = op_cur.u32()? as usize;
                if op_cur.u32()? != 0 {
                    return Err("Save non-zero reserved");
                }
                if target_count == 0 {
                    return Err("Save requires at least one target");
                }
                let mut targets = Vec::with_capacity(target_count.min(256));
                for _ in 0..target_count {
                    targets.push(read_save_target(&mut op_cur)?);
                }
                let ext = op_cur.take_ext(ext_len)?;
                op_cur.finish_exact()?;
                SlotOp::Save {
                    slot_ref,
                    position,
                    handoff: (sflags & save_flags_wire::HANDOFF) != 0,
                    targets,
                    ext,
                }
            }
            slot_op_wire::RELEASE => {
                let flags = op_cur.u32()?;
                if op_cur.u32()? != 0 {
                    return Err("Release non-zero reserved");
                }
                op_cur.finish_exact()?;
                SlotOp::Release { slot_ref, flags }
            }
            _ => return Err("unknown SlotOp tag"),
        };
        ops.push(op);
    }

    let step = if has_step == 1 {
        let mode = ExecMode::from_wire(cur.u16()?).ok_or("StepBatch invalid ExecMode")?;
        let spec_width = cur.u16()?;
        let member_count = cur.u32()?;
        let token_rows = cur.u32()?;
        let variant = cur.u32()?;
        let context_class = cur.u64()?;
        if member_count == 0 {
            return Err("StepBatch member_count must be positive");
        }
        let shape = StepShape {
            mode,
            member_count,
            token_rows,
            context_class,
            spec_width,
            variant,
        };
        let physical_row_budget = cur.u32()?;
        let verify_width = match (cur.u16()?, cur.u16()?) {
            (0, 0) => None,
            (1, w) => Some(w),
            _ => return Err("invalid verify width"),
        };
        let token_count = cur.u32()? as usize;
        let step_ext_bytes = cur.u32()?;
        let total_ext_bytes = cur.u32()? as usize;
        if cur.u32()? != 0 {
            return Err("StepBatch non-zero reserved");
        }

        let mut members = Vec::with_capacity((member_count as usize).min(1024));
        let mut seen_slots = HashSet::with_capacity((member_count as usize).min(1024));
        let mut ranges = Vec::with_capacity((member_count as usize).min(1024));
        for _ in 0..member_count {
            let slot_ref = read_slot_ref(&mut cur)?;
            if !seen_slots.insert(slot_ref) {
                return Err("duplicate slot_ref in StepBatch members");
            }
            let action = StepAction::from_wire(cur.u8()?).ok_or("StepMember invalid action")?;
            let input_source =
                InputSource::from_wire(cur.u8()?).ok_or("StepMember invalid input_source")?;
            let chain_kind = ChainResultKind::from_wire(cur.u8()?)
                .ok_or("StepMember invalid chain_result_kind")?;
            if cur.u8()? != 0 {
                return Err("StepMember non-zero reserved0");
            }
            let m_spec_width = cur.u16()?;
            let max_output = cur.u16()?;
            let position = cur.u64()?;
            let protected_prefix_end = cur.u64()?;
            let prod_ticket = cur.u64()?;
            let prod_slot = read_slot_ref(&mut cur)?;
            let m_flags = cur.u32()?;
            let tokens_offset = cur.u32()?;
            let tokens_len = cur.u32()?;
            let ext_offset = cur.u32()?;
            let ext_len = cur.u32()?;
            if cur.u32()? != 0 {
                return Err("StepMember non-zero reserved1");
            }
            let chained = match input_source {
                InputSource::Tokens => {
                    if chain_kind != ChainResultKind::None
                        || prod_ticket != 0
                        || prod_slot != SlotRef::default()
                    {
                        return Err("Tokens StepMember has non-zero chained fields");
                    }
                    None
                }
                InputSource::Chained => Some(ChainedInput {
                    producer_slot_ref: prod_slot,
                    producer_ticket: Ticket(prod_ticket),
                    result_kind: chain_kind,
                }),
            };
            let t_end = (tokens_offset as usize)
                .checked_add(tokens_len as usize)
                .ok_or("member token slice overflow")?;
            if t_end > token_count {
                return Err("member token slice out of bounds");
            }
            let member = StepMember {
                slot_ref,
                action,
                input_source,
                chained,
                spec_width: m_spec_width,
                max_output,
                position,
                protected_prefix_end,
                flags: m_flags,
                tokens_offset,
                tokens_len,
                ext_offset,
                ext_len,
            };
            validate_member_chain(&member)?;
            ranges.push((ext_offset as usize, ext_len as usize));
            members.push(member);
        }

        let tokens = cur.take_u32_vec(token_count)?;
        cur.align_pad8(token_count.checked_mul(4).ok_or("step tokens overflow")?)?;
        let ext = cur.take_ext(total_ext_bytes)?;
        validate_disjoint_exhaustive_ranges(total_ext_bytes, step_ext_bytes as usize, &ranges)
            .map_err(|_| "StepBatch ext slices not disjoint/exhaustive")?;
        validate_ext_container_framing(&ext[..step_ext_bytes as usize])
            .map_err(|_| "malformed step-level ext slice")?;
        for &(off, len) in &ranges {
            validate_ext_container_framing(&ext[off..off + len])
                .map_err(|_| "malformed member ext slice")?;
        }
        let batch = StepBatch {
            shape,
            physical_row_budget,
            verify_width,
            members,
            tokens,
            step_ext_bytes,
            ext,
        };
        batch.validate_wire_width(None)?;
        Some(batch)
    } else {
        None
    };

    let ext = cur.take_ext(ext_bytes)?;
    cur.finish_padded()?;

    Ok(StepSubmit {
        ticket,
        ops,
        step,
        ext,
    })
}

// ---------------------------------------------------------------------------
// Tag 2: StepDone
// ---------------------------------------------------------------------------

pub fn encode_step_done(done: &StepDone) -> Result<Vec<u8>, &'static str> {
    let mut out = Vec::with_capacity(256);
    encode_step_done_into(done, &mut out)?;
    Ok(out)
}

pub fn encode_step_done_into(done: &StepDone, out: &mut Vec<u8>) -> Result<(), &'static str> {
    out.clear();
    if done.ticket.0 == 0 {
        return Err("StepDone ticket must be non-zero");
    }
    validate_write_receipts(&done.writes, &done.op_statuses)?;
    validate_ext_container_framing(&done.ext).map_err(|_| "malformed StepDone ext")?;

    let mut seen_op_idx = HashSet::with_capacity(done.op_statuses.len());
    for st in &done.op_statuses {
        if !seen_op_idx.insert(st.op_index) {
            return Err("StepDone duplicate op_index");
        }
        if st.status != OpStatusKind::Failed && st.fault_code != 0 {
            return Err("StepDone non-failed op has non-zero fault_code");
        }
    }

    let op_status_count =
        u32::try_from(done.op_statuses.len()).map_err(|_| "too many op_statuses")?;
    let result_count = u32::try_from(done.results.len()).map_err(|_| "too many results")?;
    let write_count = u32::try_from(done.writes.len()).map_err(|_| "too many writes")?;
    let ext_bytes = u32::try_from(done.ext.len()).map_err(|_| "StepDone ext too large")?;

    push_u64(out, done.ticket.0);
    push_u32(out, op_status_count);
    push_u32(out, result_count);
    push_u32(out, write_count);
    push_u32(out, ext_bytes);
    push_u32(out, done.flags);
    push_u32(out, 0);

    for st in &done.op_statuses {
        push_u32(out, st.op_index);
        push_slot_ref(out, st.slot_ref);
        push_u8(out, st.status.to_wire());
        push_zeros(out, 3);
        push_u32(out, st.fault_code);
        push_u32(out, 0);
    }

    for w in &done.writes {
        push_u32(out, w.op_index);
        push_slot_ref(out, w.slot_ref);
        push_u32(out, w.target_index);
        push_u16(out, w.kind.0);
        push_u16(out, 0);
        push_u32(out, 0);
        push_u64(out, w.written_bytes);
    }

    let mut seen_res_slots = HashSet::with_capacity(done.results.len());
    for r in &done.results {
        if !seen_res_slots.insert(r.slot_ref) {
            return Err("StepDone duplicate slot_ref in results");
        }
        if !r.scores.is_empty() && r.scores.len() != r.tokens.len() {
            return Err("StepMemberResult scores count must be 0 or match tokens count");
        }
        if r.status != MemberStatus::Fault && r.fault_code != 0 {
            return Err("StepMemberResult non-fault status with non-zero fault_code");
        }
        validate_ext_container_framing(&r.ext).map_err(|_| "malformed StepMemberResult ext")?;
        let tok_count = u32::try_from(r.tokens.len()).map_err(|_| "too many result tokens")?;
        let score_count = u32::try_from(r.scores.len()).map_err(|_| "too many result scores")?;
        let rext_len = u32::try_from(r.ext.len()).map_err(|_| "result ext too large")?;
        push_slot_ref(out, r.slot_ref);
        push_u64(out, r.committed_pos);
        push_u16(out, r.accepted_proposals);
        push_u8(
            out,
            r.finish_reason
                .map_or(finish_reason_wire::NONE, FinishReason::to_wire),
        );
        push_u8(out, r.status.to_wire());
        push_u32(out, r.fault_code);
        push_u32(out, tok_count);
        push_u32(out, score_count);
        push_u32(out, rext_len);
        push_u32(out, 0);
        push_u32_slice(out, &r.tokens);
        push_pad8_for(out, r.tokens.len() * 4);
        push_score_entries(out, &r.scores)?;
        out.extend_from_slice(&r.ext);
    }

    out.extend_from_slice(&done.ext);
    Ok(())
}

pub fn decode_step_done(buf: &[u8]) -> Result<StepDone, &'static str> {
    let mut cur = Cursor::new(buf);
    let ticket = Ticket(cur.u64()?);
    if ticket.0 == 0 {
        return Err("StepDone ticket must be non-zero");
    }
    let op_status_count = cur.u32()? as usize;
    let result_count = cur.u32()? as usize;
    let write_count = cur.u32()? as usize;
    let ext_bytes = cur.u32()? as usize;
    let flags = cur.u32()?;
    if cur.u32()? != 0 {
        return Err("StepDone non-zero reserved");
    }

    let mut op_statuses = Vec::with_capacity(op_status_count.min(1024));
    let mut seen_op_idx = HashSet::with_capacity(op_status_count.min(1024));
    for _ in 0..op_status_count {
        let op_index = cur.u32()?;
        if !seen_op_idx.insert(op_index) {
            return Err("StepDone duplicate op_index");
        }
        let slot_ref = read_slot_ref(&mut cur)?;
        let status = OpStatusKind::from_wire(cur.u8()?).ok_or("StepDone invalid OpStatus")?;
        cur.expect_zero_bytes(3)?;
        let fault_code = cur.u32()?;
        if cur.u32()? != 0 {
            return Err("OpStatus non-zero reserved1");
        }
        if status != OpStatusKind::Failed && fault_code != 0 {
            return Err("OpStatus non-zero fault_code on non-failed op");
        }
        op_statuses.push(OpStatus {
            op_index,
            slot_ref,
            status,
            fault_code,
        });
    }

    let mut writes = Vec::with_capacity(write_count.min(1024));
    for _ in 0..write_count {
        let op_index = cur.u32()?;
        let slot_ref = read_slot_ref(&mut cur)?;
        let target_index = cur.u32()?;
        let kind = KindId(cur.u16()?);
        if cur.u16()? != 0 || cur.u32()? != 0 {
            return Err("WriteReceipt non-zero reserved");
        }
        let written_bytes = cur.u64()?;
        writes.push(WriteReceipt {
            op_index,
            slot_ref,
            target_index,
            kind,
            written_bytes,
        });
    }
    validate_write_receipts(&writes, &op_statuses)?;

    let mut results = Vec::with_capacity(result_count.min(1024));
    let mut seen_res_slots = HashSet::with_capacity(result_count.min(1024));
    for _ in 0..result_count {
        let slot_ref = read_slot_ref(&mut cur)?;
        if !seen_res_slots.insert(slot_ref) {
            return Err("StepDone duplicate slot_ref in results");
        }
        let committed_pos = cur.u64()?;
        let accepted_proposals = cur.u16()?;
        let fr_raw = cur.u8()?;
        let finish_reason = if fr_raw == finish_reason_wire::NONE {
            None
        } else {
            Some(FinishReason::from_wire(fr_raw).ok_or("StepMemberResult invalid finish_reason")?)
        };
        let status = MemberStatus::from_wire(cur.u8()?).ok_or("StepMemberResult invalid status")?;
        let fault_code = cur.u32()?;
        if status != MemberStatus::Fault && fault_code != 0 {
            return Err("StepMemberResult non-zero fault_code on non-fault status");
        }
        let tok_count = cur.u32()? as usize;
        let score_count = cur.u32()? as usize;
        let rext_len = cur.u32()? as usize;
        if cur.u32()? != 0 {
            return Err("StepMemberResult non-zero reserved");
        }
        if score_count != 0 && score_count != tok_count {
            return Err("StepMemberResult score_count must be 0 or match token_count");
        }
        let tokens = cur.take_u32_vec(tok_count)?;
        cur.align_pad8(tok_count.checked_mul(4).ok_or("result tokens overflow")?)?;
        let scores = read_score_entries(&mut cur, score_count)?;
        let ext = cur.take_ext(rext_len)?;
        results.push(StepMemberResult {
            slot_ref,
            committed_pos,
            accepted_proposals,
            finish_reason,
            status,
            fault_code,
            tokens,
            scores,
            ext,
        });
    }

    let ext = cur.take_ext(ext_bytes)?;
    cur.finish_padded()?;

    Ok(StepDone {
        ticket,
        flags,
        op_statuses,
        writes,
        results,
        ext,
    })
}

// ---------------------------------------------------------------------------
// Tag 3: RequestStart
// ---------------------------------------------------------------------------

pub fn encode_request_start(req: &RequestStart) -> Result<Vec<u8>, &'static str> {
    if req.stream_id.0 == 0 {
        return Err("RequestStart stream_id must be non-zero");
    }
    validate_ext_container_framing(&req.ext).map_err(|_| "malformed RequestStart ext")?;

    let (token_source, inline_token_count) = match &req.tokens {
        TokenInput::Inline(toks) => {
            if toks.is_empty() {
                return Err("RequestStart inline prompt tokens must be non-empty");
            }
            (
                token_source_wire::INLINE,
                u32::try_from(toks.len()).map_err(|_| "too many inline tokens")?,
            )
        }
        TokenInput::Slice(s) => {
            s.validate()?;
            if s.byte_len == 0 || !s.byte_len.is_multiple_of(4) {
                return Err(
                    "RequestStart token BufferSlice byte_len must be positive multiple of 4",
                );
            }
            (token_source_wire::BUFFER_SLICE, 0)
        }
    };

    let cont_bytes = match &req.continuation {
        Some(c) => Some(encode_continuation(c)?),
        None => None,
    };
    let tres_bytes = match &req.transfer_reservation {
        Some(t) => {
            if t.transfer_id.0 == 0 || t.grant_gen == 0 {
                return Err("TransferReservation requires non-zero transfer_id and grant_gen");
            }
            let hlen = u32::try_from(t.handle.len()).map_err(|_| "transfer handle too large")?;
            let mut b = Vec::with_capacity(wire_sizes::KEEL_TRANSFER_RES_HDR + t.handle.len() + 8);
            push_u64(&mut b, t.transfer_id.0);
            push_u64(&mut b, t.grant_id);
            push_u32(&mut b, t.grant_gen);
            push_u32(&mut b, t.flags);
            push_u32(&mut b, hlen);
            push_u32(&mut b, 0);
            b.extend_from_slice(&t.handle);
            push_pad8_for(&mut b, t.handle.len());
            Some(b)
        }
        None => None,
    };

    let span_count =
        u32::try_from(req.artifact_spans.len()).map_err(|_| "too many artifact spans")?;
    let adapter_len = u32::try_from(req.adapter_id.len()).map_err(|_| "adapter_id too large")?;
    let scope_len = u32::try_from(req.cache_scope.len()).map_err(|_| "cache_scope too large")?;
    let cont_len = cont_bytes.as_ref().map_or(Ok(0u32), |b| {
        u32::try_from(b.len()).map_err(|_| "continuation too large")
    })?;
    let tres_len = tres_bytes.as_ref().map_or(Ok(0u32), |b| {
        u32::try_from(b.len()).map_err(|_| "transfer_res too large")
    })?;
    let ext_len = u32::try_from(req.ext.len()).map_err(|_| "RequestStart ext too large")?;

    let mut out = Vec::with_capacity(256);
    push_u64(&mut out, req.stream_id.0);
    push_attempt_id(&mut out, req.attempt);
    push_u8(&mut out, req.role.to_wire());
    push_u8(&mut out, token_source);
    push_u8(&mut out, u8::from(cont_bytes.is_some()));
    push_u8(&mut out, u8::from(tres_bytes.is_some()));
    push_i32(&mut out, req.priority);
    push_u64(&mut out, req.remaining_budget_ms);
    push_u64(&mut out, req.initial_credit_tokens);
    push_u64(&mut out, req.initial_credit_bytes);
    push_u32(&mut out, inline_token_count);
    push_u32(&mut out, span_count);
    push_u32(&mut out, adapter_len);
    push_u32(&mut out, scope_len);
    push_u32(&mut out, cont_len);
    push_u32(&mut out, tres_len);
    push_u32(&mut out, ext_len);
    push_u32(&mut out, 0);

    out.extend_from_slice(req.adapter_id.as_bytes());
    push_pad8_for(&mut out, req.adapter_id.len());
    out.extend_from_slice(req.cache_scope.as_bytes());
    push_pad8_for(&mut out, req.cache_scope.len());

    match &req.tokens {
        TokenInput::Inline(toks) => {
            push_u32_slice(&mut out, toks);
            push_pad8_for(&mut out, toks.len() * 4);
        }
        TokenInput::Slice(s) => {
            push_buffer_slice(&mut out, *s)?;
        }
    }
    for &sp in &req.artifact_spans {
        push_artifact_span(&mut out, sp);
    }
    encode_generation_spec_into(&req.spec, &mut out)?;
    if let Some(cb) = cont_bytes {
        out.extend_from_slice(&cb);
    }
    if let Some(tb) = tres_bytes {
        out.extend_from_slice(&tb);
    }
    out.extend_from_slice(&req.ext);
    Ok(out)
}

pub fn decode_request_start(buf: &[u8]) -> Result<RequestStart, &'static str> {
    let mut cur = Cursor::new(buf);
    let stream_id = StreamId(cur.u64()?);
    if stream_id.0 == 0 {
        return Err("RequestStart stream_id must be non-zero");
    }
    let attempt = read_attempt_id(&mut cur)?;
    let role = ExecutionRole::from_wire(cur.u8()?).ok_or("RequestStart invalid role")?;
    let token_source = cur.u8()?;
    let has_cont = cur.u8()?;
    let has_tres = cur.u8()?;
    if has_cont > 1 || has_tres > 1 {
        return Err("RequestStart invalid presence flags");
    }
    let priority = cur.i32()?;
    let remaining_budget_ms = cur.u64()?;
    let initial_credit_tokens = cur.u64()?;
    let initial_credit_bytes = cur.u64()?;
    let inline_token_count = cur.u32()? as usize;
    let span_count = cur.u32()? as usize;
    let adapter_len = cur.u32()? as usize;
    let scope_len = cur.u32()? as usize;
    let cont_bytes = cur.u32()? as usize;
    let tres_bytes = cur.u32()? as usize;
    let ext_bytes = cur.u32()? as usize;
    if cur.u32()? != 0 {
        return Err("RequestStart non-zero reserved");
    }

    let adapter_id = cur.take_padded_string(adapter_len)?;
    let cache_scope = cur.take_padded_string(scope_len)?;

    let tokens = match token_source {
        token_source_wire::INLINE => {
            if inline_token_count == 0 {
                return Err("RequestStart inline prompt tokens must be non-empty");
            }
            let toks = cur.take_u32_vec(inline_token_count)?;
            cur.align_pad8(inline_token_count.checked_mul(4).ok_or("tokens overflow")?)?;
            TokenInput::Inline(toks)
        }
        token_source_wire::BUFFER_SLICE => {
            if inline_token_count != 0 {
                return Err("RequestStart BufferSlice requires inline_token_count == 0");
            }
            let slice = read_buffer_slice(&mut cur)?;
            if slice.byte_len == 0 || !slice.byte_len.is_multiple_of(4) {
                return Err("RequestStart token BufferSlice byte_len invalid");
            }
            TokenInput::Slice(slice)
        }
        _ => return Err("RequestStart invalid token_source"),
    };

    let mut artifact_spans = Vec::with_capacity(span_count.min(256));
    for _ in 0..span_count {
        artifact_spans.push(read_artifact_span(&mut cur)?);
    }
    let spec = read_generation_spec(&mut cur)?;

    let continuation = if has_cont == 1 {
        if !cont_bytes.is_multiple_of(8) || cont_bytes < wire_sizes::KEEL_CONTINUATION_HDR {
            return Err("RequestStart invalid continuation_bytes");
        }
        Some(decode_continuation(cur.take(cont_bytes)?)?)
    } else {
        if cont_bytes != 0 {
            return Err("RequestStart non-zero continuation_bytes when absent");
        }
        None
    };

    let transfer_reservation = if has_tres == 1 {
        if !tres_bytes.is_multiple_of(8) || tres_bytes < wire_sizes::KEEL_TRANSFER_RES_HDR {
            return Err("RequestStart invalid transfer_res_bytes");
        }
        let mut tcur = Cursor::new(cur.take(tres_bytes)?);
        let transfer_id = TransferId(tcur.u64()?);
        let grant_id = tcur.u64()?;
        let grant_gen = tcur.u32()?;
        let flags = tcur.u32()?;
        let hlen = tcur.u32()? as usize;
        if tcur.u32()? != 0 {
            return Err("TransferReservation non-zero reserved");
        }
        if transfer_id.0 == 0 || grant_gen == 0 {
            return Err("TransferReservation invalid transfer_id or grant_gen");
        }
        let handle = tcur.take_padded_bytes(hlen)?;
        tcur.finish_exact()?;
        Some(TransferReservation {
            transfer_id,
            grant_id,
            grant_gen,
            flags,
            handle,
        })
    } else {
        if tres_bytes != 0 {
            return Err("RequestStart non-zero transfer_res_bytes when absent");
        }
        None
    };

    let ext = cur.take_ext(ext_bytes)?;
    cur.finish_padded()?;

    Ok(RequestStart {
        stream_id,
        attempt,
        role,
        adapter_id,
        cache_scope,
        tokens,
        artifact_spans,
        spec,
        continuation,
        transfer_reservation,
        priority,
        remaining_budget_ms,
        initial_credit_tokens,
        initial_credit_bytes,
        ext,
    })
}

// ---------------------------------------------------------------------------
// Tag 4: RequestDecision
// ---------------------------------------------------------------------------

pub fn encode_request_decision(d: &RequestDecision) -> Result<Vec<u8>, &'static str> {
    if d.stream_id.0 == 0 {
        return Err("RequestDecision stream_id must be non-zero");
    }
    if d.accepted && d.failure.is_some() {
        return Err("accepted RequestDecision must not carry failure");
    }
    if !d.accepted && d.failure.is_none() {
        return Err("rejected RequestDecision must carry StructuredFailure");
    }
    validate_ext_container_framing(&d.ext).map_err(|_| "malformed RequestDecision ext")?;

    let (dom, scope, retry, mut_st, code, detail) = match &d.failure {
        Some(f) => (
            f.domain.to_wire(),
            f.scope.to_wire(),
            u8::from(f.retryable),
            f.mutation_status.to_wire(),
            f.code,
            f.detail.as_bytes(),
        ),
        None => (0, 0, 0, 0, 0, &[][..]),
    };
    let dlen = u32::try_from(detail.len()).map_err(|_| "detail too large")?;
    let elen = u32::try_from(d.ext.len()).map_err(|_| "ext too large")?;

    let mut out =
        Vec::with_capacity(wire_sizes::KEEL_REQ_DECISION_HDR + detail.len() + d.ext.len() + 8);
    push_u64(&mut out, d.stream_id.0);
    push_u8(&mut out, u8::from(d.accepted));
    push_u8(&mut out, dom);
    push_u8(&mut out, scope);
    push_u8(&mut out, retry);
    push_u8(&mut out, mut_st);
    push_zeros(&mut out, 3);
    push_u32(&mut out, code);
    push_u32(&mut out, dlen);
    push_u32(&mut out, elen);
    push_u32(&mut out, 0);
    out.extend_from_slice(detail);
    push_pad8_for(&mut out, detail.len());
    out.extend_from_slice(&d.ext);
    Ok(out)
}

pub fn decode_request_decision(buf: &[u8]) -> Result<RequestDecision, &'static str> {
    let mut cur = Cursor::new(buf);
    let stream_id = StreamId(cur.u64()?);
    if stream_id.0 == 0 {
        return Err("RequestDecision stream_id must be non-zero");
    }
    let accepted_raw = cur.u8()?;
    if accepted_raw > 1 {
        return Err("RequestDecision invalid accepted byte");
    }
    let accepted = accepted_raw == 1;
    let domain = FaultDomain::from_wire(cur.u8()?).ok_or("RequestDecision invalid error_domain")?;
    let scope = FaultScope::from_wire(cur.u8()?).ok_or("RequestDecision invalid error_scope")?;
    let retry_raw = cur.u8()?;
    if retry_raw > 1 {
        return Err("RequestDecision invalid retryable byte");
    }
    let mutation_status =
        MutationStatus::from_wire(cur.u8()?).ok_or("RequestDecision invalid mutation_status")?;
    cur.expect_zero_bytes(3)?;
    let error_code = cur.u32()?;
    let detail_len = cur.u32()? as usize;
    let ext_bytes = cur.u32()? as usize;
    if cur.u32()? != 0 {
        return Err("RequestDecision non-zero reserved1");
    }
    let detail = cur.take_padded_string(detail_len)?;
    let ext = cur.take_ext(ext_bytes)?;
    cur.finish_padded()?;

    let failure = if accepted {
        if domain != FaultDomain::None
            || scope != FaultScope::None
            || retry_raw != 0
            || mutation_status != MutationStatus::None
            || error_code != 0
            || !detail.is_empty()
        {
            return Err("accepted RequestDecision has non-zero error fields");
        }
        None
    } else {
        Some(StructuredFailure::new(
            domain,
            error_code,
            scope,
            retry_raw == 1,
            mutation_status,
            detail,
        ))
    };

    Ok(RequestDecision {
        stream_id,
        accepted,
        failure,
        ext,
    })
}

// ---------------------------------------------------------------------------
// Tag 5: RequestCancel
// ---------------------------------------------------------------------------

pub fn encode_request_cancel(c: &RequestCancel) -> Result<Vec<u8>, &'static str> {
    if c.stream_id.0 == 0 {
        return Err("RequestCancel stream_id must be non-zero");
    }
    let mut out = Vec::with_capacity(wire_sizes::KEEL_REQ_CANCEL);
    push_u64(&mut out, c.stream_id.0);
    push_u32(&mut out, c.reason.to_wire());
    push_u32(&mut out, 0);
    Ok(out)
}

pub fn decode_request_cancel(buf: &[u8]) -> Result<RequestCancel, &'static str> {
    let mut cur = Cursor::new(buf);
    let stream_id = StreamId(cur.u64()?);
    if stream_id.0 == 0 {
        return Err("RequestCancel stream_id must be non-zero");
    }
    let reason = CancelReason::from_wire(cur.u32()?).ok_or("RequestCancel invalid reason")?;
    if cur.u32()? != 0 {
        return Err("RequestCancel non-zero reserved");
    }
    cur.finish_padded()?;
    Ok(RequestCancel { stream_id, reason })
}

// ---------------------------------------------------------------------------
// Tag 6: RequestDelta
// ---------------------------------------------------------------------------

pub fn encode_request_delta(d: &RequestDelta) -> Result<Vec<u8>, &'static str> {
    if d.stream_id.0 == 0 {
        return Err("RequestDelta stream_id must be non-zero");
    }
    if d.tokens.is_empty() {
        return Err("RequestDelta tokens must be non-empty");
    }
    if !d.scores.is_empty() && d.scores.len() != d.tokens.len() {
        return Err("RequestDelta scores count must be 0 or match tokens count");
    }
    if d.cached_tokens == Some(UNKNOWN_COUNT_U32) {
        return Err("RequestDelta cached_tokens uses u32::MAX sentinel for None");
    }
    validate_ext_container_framing(&d.ext).map_err(|_| "malformed RequestDelta ext")?;

    let tok_count = u32::try_from(d.tokens.len()).map_err(|_| "too many delta tokens")?;
    let score_count = u32::try_from(d.scores.len()).map_err(|_| "too many delta scores")?;
    let ext_len = u32::try_from(d.ext.len()).map_err(|_| "delta ext too large")?;

    let mut out =
        Vec::with_capacity(wire_sizes::KEEL_REQ_DELTA_HDR + d.tokens.len() * 4 + d.ext.len() + 16);
    push_u64(&mut out, d.stream_id.0);
    push_u64(&mut out, d.sequence);
    push_u64(&mut out, d.prompt_progress);
    push_u32(&mut out, d.first_index);
    push_u32(&mut out, tok_count);
    push_u32(&mut out, score_count);
    push_u32(&mut out, d.cached_tokens.unwrap_or(UNKNOWN_COUNT_U32));
    push_u32(&mut out, ext_len);
    push_u32(&mut out, 0);
    push_u32_slice(&mut out, &d.tokens);
    push_pad8_for(&mut out, d.tokens.len() * 4);
    push_score_entries(&mut out, &d.scores)?;
    out.extend_from_slice(&d.ext);
    Ok(out)
}

pub fn decode_request_delta(buf: &[u8]) -> Result<RequestDelta, &'static str> {
    let mut cur = Cursor::new(buf);
    let stream_id = StreamId(cur.u64()?);
    if stream_id.0 == 0 {
        return Err("RequestDelta stream_id must be non-zero");
    }
    let sequence = cur.u64()?;
    let prompt_progress = cur.u64()?;
    let first_index = cur.u32()?;
    let tok_count = cur.u32()? as usize;
    let score_count = cur.u32()? as usize;
    let cached_raw = cur.u32()?;
    let ext_bytes = cur.u32()? as usize;
    if cur.u32()? != 0 {
        return Err("RequestDelta non-zero reserved");
    }
    if tok_count == 0 {
        return Err("RequestDelta tokens must be non-empty");
    }
    if score_count != 0 && score_count != tok_count {
        return Err("RequestDelta score_count must be 0 or match token_count");
    }
    let tokens = cur.take_u32_vec(tok_count)?;
    cur.align_pad8(tok_count.checked_mul(4).ok_or("delta tokens overflow")?)?;
    let scores = read_score_entries(&mut cur, score_count)?;
    let ext = cur.take_ext(ext_bytes)?;
    cur.finish_padded()?;

    Ok(RequestDelta {
        stream_id,
        sequence,
        prompt_progress,
        first_index,
        tokens,
        scores,
        cached_tokens: (cached_raw != UNKNOWN_COUNT_U32).then_some(cached_raw),
        ext,
    })
}

// ---------------------------------------------------------------------------
// Tag 7: Credit
// ---------------------------------------------------------------------------

pub fn encode_credit(c: &Credit) -> Result<Vec<u8>, &'static str> {
    if c.stream_id.0 == 0 {
        return Err("Credit stream_id must be non-zero");
    }
    let mut out = Vec::with_capacity(wire_sizes::KEEL_CREDIT);
    push_u64(&mut out, c.stream_id.0);
    push_u64(&mut out, c.cumulative_tokens);
    push_u64(&mut out, c.cumulative_bytes);
    Ok(out)
}

pub fn decode_credit(buf: &[u8]) -> Result<Credit, &'static str> {
    let mut cur = Cursor::new(buf);
    let stream_id = StreamId(cur.u64()?);
    if stream_id.0 == 0 {
        return Err("Credit stream_id must be non-zero");
    }
    let cumulative_tokens = cur.u64()?;
    let cumulative_bytes = cur.u64()?;
    cur.finish_padded()?;
    Ok(Credit {
        stream_id,
        cumulative_tokens,
        cumulative_bytes,
    })
}

// ---------------------------------------------------------------------------
// Tag 8: RequestEnd
// ---------------------------------------------------------------------------

pub fn encode_request_end(e: &RequestEnd) -> Result<Vec<u8>, &'static str> {
    if e.stream_id.0 == 0 {
        return Err("RequestEnd stream_id must be non-zero");
    }
    if e.usage.cached_tokens == Some(UNKNOWN_COUNT_U64)
        || e.usage.replayed_tokens == Some(UNKNOWN_COUNT_U64)
    {
        return Err("RequestEnd usage uses u64::MAX sentinel for None");
    }
    if e.outcome == RequestOutcome::Error && e.failure.is_none() {
        return Err("RequestEnd Error outcome requires StructuredFailure");
    }
    validate_ext_container_framing(&e.ext).map_err(|_| "malformed RequestEnd ext")?;

    let cut_bytes = match &e.cut {
        Some(c) => Some(encode_continuation(c)?),
        None => None,
    };
    let (dom, scope, retry, mut_st, code, detail) = match &e.failure {
        Some(f) => (
            f.domain.to_wire(),
            f.scope.to_wire(),
            u8::from(f.retryable),
            f.mutation_status.to_wire(),
            f.code,
            f.detail.as_bytes(),
        ),
        None => (0, 0, 0, 0, 0, &[][..]),
    };
    let dlen = u32::try_from(detail.len()).map_err(|_| "detail too large")?;
    let clen = cut_bytes.as_ref().map_or(Ok(0u32), |b| {
        u32::try_from(b.len()).map_err(|_| "cut too large")
    })?;
    let elen = u32::try_from(e.ext.len()).map_err(|_| "ext too large")?;

    let mut out = Vec::with_capacity(
        wire_sizes::KEEL_REQ_END_HDR + detail.len() + clen as usize + e.ext.len() + 8,
    );
    push_u64(&mut out, e.stream_id.0);
    push_u64(&mut out, e.next_sequence);
    push_u64(&mut out, e.usage.prompt_tokens);
    push_u64(&mut out, e.usage.generated_tokens);
    push_u64(&mut out, e.usage.cached_tokens.unwrap_or(UNKNOWN_COUNT_U64));
    push_u64(
        &mut out,
        e.usage.replayed_tokens.unwrap_or(UNKNOWN_COUNT_U64),
    );
    push_u32(&mut out, e.final_count);
    push_u8(&mut out, e.outcome.to_wire());
    push_u8(&mut out, dom);
    push_u8(&mut out, scope);
    push_u8(&mut out, retry);
    push_u8(&mut out, mut_st);
    push_u8(&mut out, u8::from(cut_bytes.is_some()));
    push_u16(&mut out, 0);
    push_u32(&mut out, code);
    push_u32(&mut out, dlen);
    push_u32(&mut out, clen);
    push_u32(&mut out, elen);
    push_u32(&mut out, 0);

    out.extend_from_slice(detail);
    push_pad8_for(&mut out, detail.len());
    if let Some(cb) = cut_bytes {
        out.extend_from_slice(&cb);
    }
    out.extend_from_slice(&e.ext);
    Ok(out)
}

pub fn decode_request_end(buf: &[u8]) -> Result<RequestEnd, &'static str> {
    let mut cur = Cursor::new(buf);
    let stream_id = StreamId(cur.u64()?);
    if stream_id.0 == 0 {
        return Err("RequestEnd stream_id must be non-zero");
    }
    let next_sequence = cur.u64()?;
    let prompt_tokens = cur.u64()?;
    let generated_tokens = cur.u64()?;
    let cached_raw = cur.u64()?;
    let replayed_raw = cur.u64()?;
    let final_count = cur.u32()?;
    let outcome = RequestOutcome::from_wire(cur.u8()?).ok_or("RequestEnd invalid outcome")?;
    let domain = FaultDomain::from_wire(cur.u8()?).ok_or("RequestEnd invalid error_domain")?;
    let scope = FaultScope::from_wire(cur.u8()?).ok_or("RequestEnd invalid error_scope")?;
    let retry_raw = cur.u8()?;
    if retry_raw > 1 {
        return Err("RequestEnd invalid retryable");
    }
    let mutation_status =
        MutationStatus::from_wire(cur.u8()?).ok_or("RequestEnd invalid mutation_status")?;
    let has_cut = cur.u8()?;
    if has_cut > 1 {
        return Err("RequestEnd invalid has_cut");
    }
    if cur.u16()? != 0 {
        return Err("RequestEnd non-zero reserved0");
    }
    let error_code = cur.u32()?;
    let detail_len = cur.u32()? as usize;
    let cut_bytes = cur.u32()? as usize;
    let ext_bytes = cur.u32()? as usize;
    if cur.u32()? != 0 {
        return Err("RequestEnd non-zero reserved1");
    }

    let detail = cur.take_padded_string(detail_len)?;
    let cut = if has_cut == 1 {
        if !cut_bytes.is_multiple_of(8) || cut_bytes < wire_sizes::KEEL_CONTINUATION_HDR {
            return Err("RequestEnd invalid cut_bytes");
        }
        Some(decode_continuation(cur.take(cut_bytes)?)?)
    } else {
        if cut_bytes != 0 {
            return Err("RequestEnd non-zero cut_bytes when absent");
        }
        None
    };
    let ext = cur.take_ext(ext_bytes)?;
    cur.finish_padded()?;

    let has_err = domain != FaultDomain::None
        || scope != FaultScope::None
        || error_code != 0
        || !detail.is_empty();
    let failure = if has_err {
        Some(StructuredFailure::new(
            domain,
            error_code,
            scope,
            retry_raw == 1,
            mutation_status,
            detail,
        ))
    } else {
        if outcome == RequestOutcome::Error {
            return Err("RequestEnd Error outcome missing failure fields");
        }
        None
    };

    Ok(RequestEnd {
        stream_id,
        next_sequence,
        final_count,
        outcome,
        usage: RequestUsage {
            prompt_tokens,
            generated_tokens,
            cached_tokens: (cached_raw != UNKNOWN_COUNT_U64).then_some(cached_raw),
            replayed_tokens: (replayed_raw != UNKNOWN_COUNT_U64).then_some(replayed_raw),
        },
        failure,
        cut,
        ext,
    })
}

// ---------------------------------------------------------------------------
// Tag 9: AuxSubmit
// ---------------------------------------------------------------------------

pub fn encode_aux_submit(a: &AuxSubmit) -> Result<Vec<u8>, &'static str> {
    if a.ticket.0 == 0 || a.task_schema_id == 0 {
        return Err("AuxSubmit requires non-zero ticket and task_schema_id");
    }
    for dep in &a.dependencies {
        if dep.0 == 0 || dep.0 >= a.ticket.0 {
            return Err("AuxSubmit dependency must refer to an earlier non-zero ticket");
        }
    }
    validate_ext_container_framing(&a.ext).map_err(|_| "malformed AuxSubmit ext")?;

    let in_count = u32::try_from(a.input_slices.len()).map_err(|_| "too many input slices")?;
    let out_count = u32::try_from(a.output_grants.len()).map_err(|_| "too many output grants")?;
    let key_count = u32::try_from(a.artifact_keys.len()).map_err(|_| "too many artifact keys")?;
    let dep_count = u32::try_from(a.dependencies.len()).map_err(|_| "too many dependencies")?;
    let meta_len = u32::try_from(a.metadata.len()).map_err(|_| "metadata too large")?;
    let ext_len = u32::try_from(a.ext.len()).map_err(|_| "ext too large")?;

    let mut out = Vec::with_capacity(256);
    push_u64(&mut out, a.ticket.0);
    push_u16(&mut out, a.task_schema_id);
    push_u16(&mut out, a.flags);
    push_u32(&mut out, in_count);
    push_u32(&mut out, out_count);
    push_u32(&mut out, key_count);
    push_u32(&mut out, dep_count);
    push_u32(&mut out, meta_len);
    push_u32(&mut out, ext_len);
    push_u32(&mut out, 0);

    for &s in &a.input_slices {
        push_buffer_slice(&mut out, s)?;
    }
    for &g in &a.output_grants {
        push_buffer_slice(&mut out, g)?;
    }
    for k in &a.artifact_keys {
        out.extend_from_slice(&k.artifact_id);
        out.extend_from_slice(&k.content_digest);
        out.extend_from_slice(&k.scope_digest);
        out.extend_from_slice(&k.encoder_digest);
    }
    for dep in &a.dependencies {
        push_u64(&mut out, dep.0);
    }
    out.extend_from_slice(&a.metadata);
    push_pad8_for(&mut out, a.metadata.len());
    out.extend_from_slice(&a.ext);
    Ok(out)
}

pub fn decode_aux_submit(buf: &[u8]) -> Result<AuxSubmit, &'static str> {
    let mut cur = Cursor::new(buf);
    let ticket = Ticket(cur.u64()?);
    let task_schema_id = cur.u16()?;
    if ticket.0 == 0 || task_schema_id == 0 {
        return Err("AuxSubmit requires non-zero ticket and task_schema_id");
    }
    let flags = cur.u16()?;
    let in_count = cur.u32()? as usize;
    let out_count = cur.u32()? as usize;
    let key_count = cur.u32()? as usize;
    let dep_count = cur.u32()? as usize;
    let meta_len = cur.u32()? as usize;
    let ext_len = cur.u32()? as usize;
    if cur.u32()? != 0 {
        return Err("AuxSubmit non-zero reserved");
    }

    let mut input_slices = Vec::with_capacity(in_count.min(256));
    for _ in 0..in_count {
        input_slices.push(read_buffer_slice(&mut cur)?);
    }
    let mut output_grants = Vec::with_capacity(out_count.min(256));
    for _ in 0..out_count {
        output_grants.push(read_buffer_slice(&mut cur)?);
    }
    let mut artifact_keys = Vec::with_capacity(key_count.min(256));
    for _ in 0..key_count {
        artifact_keys.push(ArtifactKey {
            artifact_id: cur.bytes16()?,
            content_digest: cur.bytes32()?,
            scope_digest: cur.bytes16()?,
            encoder_digest: cur.bytes16()?,
        });
    }
    let dep_raw = cur.take_u64_vec(dep_count)?;
    let mut dependencies = Vec::with_capacity(dep_count);
    for d in dep_raw {
        if d == 0 || d >= ticket.0 {
            return Err("AuxSubmit dependency must refer to earlier non-zero ticket");
        }
        dependencies.push(Ticket(d));
    }
    let metadata = cur.take_padded_bytes(meta_len)?;
    let ext = cur.take_ext(ext_len)?;
    cur.finish_padded()?;

    Ok(AuxSubmit {
        ticket,
        task_schema_id,
        flags,
        input_slices,
        output_grants,
        artifact_keys,
        dependencies,
        metadata,
        ext,
    })
}

// ---------------------------------------------------------------------------
// Tag 10: AuxDone
// ---------------------------------------------------------------------------

pub fn encode_aux_done(d: &AuxDone) -> Result<Vec<u8>, &'static str> {
    if d.ticket.0 == 0 {
        return Err("AuxDone ticket must be non-zero");
    }
    validate_ext_container_framing(&d.ext).map_err(|_| "malformed AuxDone ext")?;
    let item_count = u32::try_from(d.items.len()).map_err(|_| "too many aux items")?;
    let ext_len = u32::try_from(d.ext.len()).map_err(|_| "AuxDone ext too large")?;
    let flags = if d.readers_released {
        aux_done_flags_wire::READERS_RELEASED
    } else {
        0
    };

    let mut out = Vec::with_capacity(
        wire_sizes::KEEL_AUX_DONE_HDR
            + d.items.len() * wire_sizes::KEEL_AUX_ITEM_RESULT
            + d.ext.len(),
    );
    push_u64(&mut out, d.ticket.0);
    push_u32(&mut out, item_count);
    push_u32(&mut out, flags);
    push_u32(&mut out, ext_len);
    push_u32(&mut out, 0);
    for it in &d.items {
        if it.valid_offset.checked_add(it.valid_bytes).is_none() {
            return Err("AuxItemResult valid range overflow");
        }
        out.extend_from_slice(&it.artifact_id);
        push_u8(&mut out, it.status.to_wire());
        push_u8(&mut out, it.flags);
        push_zeros(&mut out, 2);
        push_u32(&mut out, it.fault_code);
        push_u64(&mut out, it.valid_offset);
        push_u64(&mut out, it.valid_bytes);
    }
    out.extend_from_slice(&d.ext);
    Ok(out)
}

pub fn decode_aux_done(buf: &[u8]) -> Result<AuxDone, &'static str> {
    let mut cur = Cursor::new(buf);
    let ticket = Ticket(cur.u64()?);
    if ticket.0 == 0 {
        return Err("AuxDone ticket must be non-zero");
    }
    let item_count = cur.u32()? as usize;
    let flags = cur.u32()?;
    if (flags & !aux_done_flags_wire::READERS_RELEASED) != 0 {
        return Err("AuxDone invalid flags");
    }
    let ext_len = cur.u32()? as usize;
    if cur.u32()? != 0 {
        return Err("AuxDone non-zero reserved");
    }
    let mut items = Vec::with_capacity(item_count.min(256));
    for _ in 0..item_count {
        let artifact_id = cur.bytes16()?;
        let status = AuxItemStatus::from_wire(cur.u8()?).ok_or("AuxItemResult invalid status")?;
        let item_flags = cur.u8()?;
        cur.expect_zero_bytes(2)?;
        let fault_code = cur.u32()?;
        let valid_offset = cur.u64()?;
        let valid_bytes = cur.u64()?;
        if valid_offset.checked_add(valid_bytes).is_none() {
            return Err("AuxItemResult valid range overflow");
        }
        items.push(AuxItemResult {
            flags: item_flags,
            artifact_id,
            status,
            fault_code,
            valid_offset,
            valid_bytes,
        });
    }
    let ext = cur.take_ext(ext_len)?;
    cur.finish_padded()?;

    Ok(AuxDone {
        ticket,
        readers_released: (flags & aux_done_flags_wire::READERS_RELEASED) != 0,
        items,
        ext,
    })
}

// ---------------------------------------------------------------------------
// Tag 11: TransferCommand
// ---------------------------------------------------------------------------

pub fn encode_transfer_command(c: &TransferCommand) -> Result<Vec<u8>, &'static str> {
    if c.ticket.0 == 0 || c.transfer_id.0 == 0 {
        return Err("TransferCommand requires non-zero ticket and transfer_id");
    }
    validate_ext_container_framing(&c.ext).map_err(|_| "malformed TransferCommand ext")?;

    let range_count = u32::try_from(c.ranges.len()).map_err(|_| "too many transfer ranges")?;
    let handle_len = u32::try_from(c.opaque_handle.len()).map_err(|_| "opaque_handle too large")?;
    let ext_len = u32::try_from(c.ext.len()).map_err(|_| "TransferCommand ext too large")?;

    let mut out = Vec::with_capacity(
        wire_sizes::KEEL_TRANSFER_CMD_HDR
            + c.ranges.len() * wire_sizes::KEEL_TRANSFER_RANGE
            + c.opaque_handle.len()
            + c.ext.len()
            + 8,
    );
    push_u64(&mut out, c.ticket.0);
    push_u64(&mut out, c.transfer_id.0);
    push_u8(&mut out, c.op.to_wire());
    push_u8(&mut out, u8::from(c.has_manifest));
    push_u16(&mut out, 0);
    push_u32(&mut out, c.src_grant_gen);
    push_u32(&mut out, c.dst_grant_gen);
    push_u32(&mut out, c.flags);
    out.extend_from_slice(&c.manifest_digest);
    push_u64(&mut out, c.stream_id.0);
    push_u32(&mut out, range_count);
    push_u32(&mut out, handle_len);
    push_u32(&mut out, ext_len);
    push_u32(&mut out, 0);

    for r in &c.ranges {
        if r.logical_start.checked_add(r.logical_len).is_none()
            || r.byte_offset.checked_add(r.byte_len).is_none()
        {
            return Err("TransferRange overflow");
        }
        push_u16(&mut out, r.kind.0);
        push_u16(&mut out, r.part_id);
        push_u32(&mut out, r.src_rank);
        push_u32(&mut out, r.dst_rank);
        push_u32(&mut out, r.src_region_gen);
        push_u32(&mut out, r.dst_region_gen);
        push_u32(&mut out, 0);
        push_u64(&mut out, r.logical_start);
        push_u64(&mut out, r.logical_len);
        push_u64(&mut out, r.byte_offset);
        push_u64(&mut out, r.byte_len);
    }
    out.extend_from_slice(&c.opaque_handle);
    push_pad8_for(&mut out, c.opaque_handle.len());
    out.extend_from_slice(&c.ext);
    Ok(out)
}

pub fn decode_transfer_command(buf: &[u8]) -> Result<TransferCommand, &'static str> {
    let mut cur = Cursor::new(buf);
    let ticket = Ticket(cur.u64()?);
    let transfer_id = TransferId(cur.u64()?);
    if ticket.0 == 0 || transfer_id.0 == 0 {
        return Err("TransferCommand requires non-zero ticket and transfer_id");
    }
    let op = TransferOp::from_wire(cur.u8()?).ok_or("TransferCommand invalid op")?;
    let has_manifest_raw = cur.u8()?;
    if has_manifest_raw > 1 {
        return Err("TransferCommand invalid has_manifest");
    }
    if cur.u16()? != 0 {
        return Err("TransferCommand non-zero reserved0");
    }
    let src_grant_gen = cur.u32()?;
    let dst_grant_gen = cur.u32()?;
    let flags = cur.u32()?;
    let manifest_digest = cur.bytes32()?;
    let stream_id = StreamId(cur.u64()?);
    let range_count = cur.u32()? as usize;
    let handle_len = cur.u32()? as usize;
    let ext_len = cur.u32()? as usize;
    if cur.u32()? != 0 {
        return Err("TransferCommand non-zero reserved1");
    }

    let mut ranges = Vec::with_capacity(range_count.min(256));
    for _ in 0..range_count {
        let kind = KindId(cur.u16()?);
        let part_id = cur.u16()?;
        let src_rank = cur.u32()?;
        let dst_rank = cur.u32()?;
        let src_region_gen = cur.u32()?;
        let dst_region_gen = cur.u32()?;
        if cur.u32()? != 0 {
            return Err("TransferRange non-zero reserved");
        }
        let logical_start = cur.u64()?;
        let logical_len = cur.u64()?;
        let byte_offset = cur.u64()?;
        let byte_len = cur.u64()?;
        if logical_start.checked_add(logical_len).is_none()
            || byte_offset.checked_add(byte_len).is_none()
        {
            return Err("TransferRange overflow");
        }
        ranges.push(TransferRange {
            kind,
            part_id,
            src_rank,
            dst_rank,
            src_region_gen,
            dst_region_gen,
            logical_start,
            logical_len,
            byte_offset,
            byte_len,
        });
    }
    let opaque_handle = cur.take_padded_bytes(handle_len)?;
    let ext = cur.take_ext(ext_len)?;
    cur.finish_padded()?;

    Ok(TransferCommand {
        ticket,
        transfer_id,
        op,
        has_manifest: has_manifest_raw == 1,
        src_grant_gen,
        dst_grant_gen,
        flags,
        manifest_digest,
        stream_id,
        ranges,
        opaque_handle,
        ext,
    })
}

// ---------------------------------------------------------------------------
// Tag 12: TransferResult
// ---------------------------------------------------------------------------

pub fn encode_transfer_result(r: &TransferResult) -> Result<Vec<u8>, &'static str> {
    if r.ticket.0 == 0 || r.transfer_id.0 == 0 {
        return Err("TransferResult requires non-zero ticket and transfer_id");
    }
    validate_ext_container_framing(&r.ext).map_err(|_| "malformed TransferResult ext")?;

    let (dom, scope, retry, mut_st, code, detail) = match &r.failure {
        Some(f) => (
            f.domain.to_wire(),
            f.scope.to_wire(),
            u8::from(f.retryable),
            f.mutation_status.to_wire(),
            f.code,
            f.detail.as_bytes(),
        ),
        None => (0, 0, 0, 0, 0, &[][..]),
    };
    let hlen = u32::try_from(r.opaque_handle.len()).map_err(|_| "opaque_handle too large")?;
    let dlen = u32::try_from(detail.len()).map_err(|_| "detail too large")?;
    let elen = u32::try_from(r.ext.len()).map_err(|_| "ext too large")?;

    let mut out = Vec::with_capacity(
        wire_sizes::KEEL_TRANSFER_RESULT_HDR
            + r.opaque_handle.len()
            + detail.len()
            + r.ext.len()
            + 16,
    );
    push_u64(&mut out, r.ticket.0);
    push_u64(&mut out, r.transfer_id.0);
    push_u8(&mut out, r.op.to_wire());
    push_u8(&mut out, r.status.to_wire());
    push_u8(&mut out, dom);
    push_u8(&mut out, scope);
    push_u8(&mut out, retry);
    push_u8(&mut out, mut_st);
    push_u16(&mut out, 0);
    push_u32(&mut out, code);
    push_u32(&mut out, r.grant_gen);
    out.extend_from_slice(&r.manifest_digest);
    push_u64(&mut out, r.bytes_transferred);
    push_u32(&mut out, hlen);
    push_u32(&mut out, dlen);
    push_u32(&mut out, elen);
    push_u32(&mut out, 0);

    out.extend_from_slice(&r.opaque_handle);
    push_pad8_for(&mut out, r.opaque_handle.len());
    out.extend_from_slice(detail);
    push_pad8_for(&mut out, detail.len());
    out.extend_from_slice(&r.ext);
    Ok(out)
}

pub fn decode_transfer_result(buf: &[u8]) -> Result<TransferResult, &'static str> {
    let mut cur = Cursor::new(buf);
    let ticket = Ticket(cur.u64()?);
    let transfer_id = TransferId(cur.u64()?);
    if ticket.0 == 0 || transfer_id.0 == 0 {
        return Err("TransferResult requires non-zero ticket and transfer_id");
    }
    let op = TransferOp::from_wire(cur.u8()?).ok_or("TransferResult invalid op")?;
    let status = TransferStatus::from_wire(cur.u8()?).ok_or("TransferResult invalid status")?;
    let domain = FaultDomain::from_wire(cur.u8()?).ok_or("TransferResult invalid error_domain")?;
    let scope = FaultScope::from_wire(cur.u8()?).ok_or("TransferResult invalid error_scope")?;
    let retry_raw = cur.u8()?;
    if retry_raw > 1 {
        return Err("TransferResult invalid retryable");
    }
    let mutation_status =
        MutationStatus::from_wire(cur.u8()?).ok_or("TransferResult invalid mutation_status")?;
    if cur.u16()? != 0 {
        return Err("TransferResult non-zero reserved0");
    }
    let error_code = cur.u32()?;
    let grant_gen = cur.u32()?;
    let manifest_digest = cur.bytes32()?;
    let bytes_transferred = cur.u64()?;
    let handle_len = cur.u32()? as usize;
    let detail_len = cur.u32()? as usize;
    let ext_len = cur.u32()? as usize;
    if cur.u32()? != 0 {
        return Err("TransferResult non-zero reserved1");
    }

    let opaque_handle = cur.take_padded_bytes(handle_len)?;
    let detail = cur.take_padded_string(detail_len)?;
    let ext = cur.take_ext(ext_len)?;
    cur.finish_padded()?;

    let has_err = domain != FaultDomain::None
        || scope != FaultScope::None
        || error_code != 0
        || !detail.is_empty();
    let failure = has_err.then(|| {
        StructuredFailure::new(
            domain,
            error_code,
            scope,
            retry_raw == 1,
            mutation_status,
            detail,
        )
    });

    Ok(TransferResult {
        ticket,
        transfer_id,
        op,
        status,
        grant_gen,
        manifest_digest,
        bytes_transferred,
        opaque_handle,
        failure,
        ext,
    })
}

// ---------------------------------------------------------------------------
// Tag 13: CacheSync
// ---------------------------------------------------------------------------

pub fn encode_cache_sync(s: &CacheSync) -> Result<Vec<u8>, &'static str> {
    validate_ext_container_framing(&s.ext).map_err(|_| "malformed CacheSync ext")?;
    let scope_len = u32::try_from(s.scope.len()).map_err(|_| "CacheSync scope too large")?;
    let ext_len = u32::try_from(s.ext.len()).map_err(|_| "CacheSync ext too large")?;
    let mut out =
        Vec::with_capacity(wire_sizes::KEEL_CACHE_SYNC_HDR + s.scope.len() + s.ext.len() + 8);
    push_u64(&mut out, s.feed_incarnation);
    push_u64(&mut out, s.after_sequence);
    push_u8(&mut out, s.op.to_wire());
    push_zeros(&mut out, 3);
    push_u32(&mut out, scope_len);
    push_u32(&mut out, ext_len);
    push_u32(&mut out, 0);
    out.extend_from_slice(s.scope.as_bytes());
    push_pad8_for(&mut out, s.scope.len());
    out.extend_from_slice(&s.ext);
    Ok(out)
}

pub fn decode_cache_sync(buf: &[u8]) -> Result<CacheSync, &'static str> {
    let mut cur = Cursor::new(buf);
    let feed_incarnation = cur.u64()?;
    let after_sequence = cur.u64()?;
    let op = CacheSyncOp::from_wire(cur.u8()?).ok_or("CacheSync invalid op")?;
    cur.expect_zero_bytes(3)?;
    let scope_len = cur.u32()? as usize;
    let ext_len = cur.u32()? as usize;
    if cur.u32()? != 0 {
        return Err("CacheSync non-zero reserved1");
    }
    let scope = cur.take_padded_string(scope_len)?;
    let ext = cur.take_ext(ext_len)?;
    cur.finish_padded()?;
    Ok(CacheSync {
        feed_incarnation,
        after_sequence,
        op,
        scope,
        ext,
    })
}

// ---------------------------------------------------------------------------
// Tag 14: CacheEvent
// ---------------------------------------------------------------------------

pub fn encode_cache_event(e: &CacheEvent) -> Result<Vec<u8>, &'static str> {
    validate_ext_container_framing(&e.ext).map_err(|_| "malformed CacheEvent ext")?;
    let mut flags = 0u16;
    if e.parent_key.is_some() {
        flags |= cache_event_flags_wire::HAS_PARENT_KEY;
    }
    if e.gap_reset {
        flags |= cache_event_flags_wire::GAP_RESET;
    }
    let key_count = u32::try_from(e.block_keys.len()).map_err(|_| "too many block keys")?;
    let scope_len = u32::try_from(e.scope.len()).map_err(|_| "CacheEvent scope too large")?;
    let ks_len = u32::try_from(e.key_space.len()).map_err(|_| "CacheEvent key_space too large")?;
    let ext_len = u32::try_from(e.ext.len()).map_err(|_| "CacheEvent ext too large")?;

    let mut out = Vec::with_capacity(
        wire_sizes::KEEL_CACHE_EVENT_HDR
            + e.scope.len()
            + e.key_space.len()
            + e.block_keys.len() * 32
            + e.ext.len()
            + 16,
    );
    push_u64(&mut out, e.feed_incarnation);
    push_u64(&mut out, e.sequence);
    push_u8(&mut out, e.kind.to_wire());
    push_u8(&mut out, e.medium.to_wire());
    push_u16(&mut out, flags);
    push_u32(&mut out, e.group_id);
    push_u32(&mut out, e.depth);
    push_u32(&mut out, key_count);
    out.extend_from_slice(&e.parent_key.unwrap_or([0u8; 32]));
    push_u32(&mut out, scope_len);
    push_u32(&mut out, ks_len);
    push_u32(&mut out, ext_len);
    push_u32(&mut out, 0);

    out.extend_from_slice(e.scope.as_bytes());
    push_pad8_for(&mut out, e.scope.len());
    out.extend_from_slice(e.key_space.as_bytes());
    push_pad8_for(&mut out, e.key_space.len());
    for k in &e.block_keys {
        out.extend_from_slice(k);
    }
    out.extend_from_slice(&e.ext);
    Ok(out)
}

pub fn decode_cache_event(buf: &[u8]) -> Result<CacheEvent, &'static str> {
    let mut cur = Cursor::new(buf);
    let feed_incarnation = cur.u64()?;
    let sequence = cur.u64()?;
    let kind = CacheEventKind::from_wire(cur.u8()?).ok_or("CacheEvent invalid event_kind")?;
    let medium = CacheMedium::from_wire(cur.u8()?).ok_or("CacheEvent invalid medium")?;
    let flags = cur.u16()?;
    let allowed = cache_event_flags_wire::HAS_PARENT_KEY | cache_event_flags_wire::GAP_RESET;
    if (flags & !allowed) != 0 {
        return Err("CacheEvent invalid flags");
    }
    let group_id = cur.u32()?;
    let depth = cur.u32()?;
    let key_count = cur.u32()? as usize;
    let parent_raw = cur.bytes32()?;
    let parent_key = if (flags & cache_event_flags_wire::HAS_PARENT_KEY) != 0 {
        Some(parent_raw)
    } else {
        if parent_raw != [0u8; 32] {
            return Err("CacheEvent non-zero parent_key without HAS_PARENT_KEY");
        }
        None
    };
    let scope_len = cur.u32()? as usize;
    let ks_len = cur.u32()? as usize;
    let ext_len = cur.u32()? as usize;
    if cur.u32()? != 0 {
        return Err("CacheEvent non-zero reserved");
    }
    let scope = cur.take_padded_string(scope_len)?;
    let key_space = cur.take_padded_string(ks_len)?;
    let mut block_keys = Vec::with_capacity(key_count.min(1024));
    for _ in 0..key_count {
        block_keys.push(cur.bytes32()?);
    }
    let ext = cur.take_ext(ext_len)?;
    cur.finish_padded()?;

    Ok(CacheEvent {
        feed_incarnation,
        sequence,
        kind,
        medium,
        gap_reset: (flags & cache_event_flags_wire::GAP_RESET) != 0,
        group_id,
        depth,
        parent_key,
        scope,
        key_space,
        block_keys,
        ext,
    })
}

// ---------------------------------------------------------------------------
// Tag 15: AuxCancel
// ---------------------------------------------------------------------------

pub fn encode_aux_cancel(c: &AuxCancel) -> Result<Vec<u8>, &'static str> {
    if c.ticket.0 == 0 {
        return Err("AuxCancel ticket must be non-zero");
    }
    let mut out = Vec::with_capacity(wire_sizes::KEEL_AUX_CANCEL);
    push_u64(&mut out, c.ticket.0);
    push_u32(&mut out, c.reason.to_wire());
    push_u32(&mut out, 0);
    Ok(out)
}

pub fn decode_aux_cancel(buf: &[u8]) -> Result<AuxCancel, &'static str> {
    let mut cur = Cursor::new(buf);
    let ticket = Ticket(cur.u64()?);
    if ticket.0 == 0 {
        return Err("AuxCancel ticket must be non-zero");
    }
    let reason = CancelReason::from_wire(cur.u32()?).ok_or("AuxCancel invalid reason")?;
    if cur.u32()? != 0 {
        return Err("AuxCancel non-zero reserved");
    }
    cur.finish_padded()?;
    Ok(AuxCancel { ticket, reason })
}

// ---------------------------------------------------------------------------
// Tag 16: Pressure
// ---------------------------------------------------------------------------

pub fn encode_pressure(p: &PressureSample) -> Result<Vec<u8>, &'static str> {
    validate_ext_container_framing(&p.ext).map_err(|_| "malformed Pressure ext")?;
    let mut flags = 0u8;
    if p.free_blocks.is_some() {
        flags |= pressure_flags_wire::HAS_FREE_BLOCKS;
    }
    if p.free_bytes.is_some() {
        flags |= pressure_flags_wire::HAS_FREE_BYTES;
    }
    let ext_len = u32::try_from(p.ext.len()).map_err(|_| "Pressure ext too large")?;
    let mut out = Vec::with_capacity(wire_sizes::KEEL_PRESSURE_HDR + p.ext.len());
    push_u64(&mut out, p.incarnation);
    push_u64(&mut out, p.sequence);
    push_u32(&mut out, p.interval_ms);
    push_u32(&mut out, p.active_requests);
    push_u32(&mut out, p.queued_requests);
    push_u8(&mut out, p.throttle_state.to_wire());
    push_u8(&mut out, flags);
    push_u16(&mut out, 0);
    push_u64(&mut out, p.queued_tokens);
    push_u64(&mut out, p.active_tokens);
    push_u64(&mut out, p.free_blocks.unwrap_or(UNKNOWN_COUNT_U64));
    push_u64(&mut out, p.free_bytes.unwrap_or(UNKNOWN_COUNT_U64));
    push_u32(&mut out, ext_len);
    push_u32(&mut out, 0);
    out.extend_from_slice(&p.ext);
    Ok(out)
}

pub fn decode_pressure(buf: &[u8]) -> Result<PressureSample, &'static str> {
    let mut cur = Cursor::new(buf);
    let incarnation = cur.u64()?;
    let sequence = cur.u64()?;
    let interval_ms = cur.u32()?;
    let active_requests = cur.u32()?;
    let queued_requests = cur.u32()?;
    let throttle_state =
        ThrottleState::from_wire(cur.u8()?).ok_or("Pressure invalid throttle_state")?;
    let flags = cur.u8()?;
    let allowed = pressure_flags_wire::HAS_FREE_BLOCKS | pressure_flags_wire::HAS_FREE_BYTES;
    if (flags & !allowed) != 0 {
        return Err("Pressure invalid flags");
    }
    if cur.u16()? != 0 {
        return Err("Pressure non-zero reserved0");
    }
    let queued_tokens = cur.u64()?;
    let active_tokens = cur.u64()?;
    let free_blocks_raw = cur.u64()?;
    let free_bytes_raw = cur.u64()?;
    let ext_len = cur.u32()? as usize;
    if cur.u32()? != 0 {
        return Err("Pressure non-zero reserved1");
    }
    let ext = cur.take_ext(ext_len)?;
    cur.finish_padded()?;

    let free_blocks = if (flags & pressure_flags_wire::HAS_FREE_BLOCKS) != 0 {
        Some(free_blocks_raw)
    } else {
        if free_blocks_raw != UNKNOWN_COUNT_U64 {
            return Err("Pressure absent free_blocks must carry UNKNOWN_COUNT_U64");
        }
        None
    };
    let free_bytes = if (flags & pressure_flags_wire::HAS_FREE_BYTES) != 0 {
        Some(free_bytes_raw)
    } else {
        if free_bytes_raw != UNKNOWN_COUNT_U64 {
            return Err("Pressure absent free_bytes must carry UNKNOWN_COUNT_U64");
        }
        None
    };

    Ok(PressureSample {
        incarnation,
        sequence,
        interval_ms,
        active_requests,
        queued_requests,
        throttle_state,
        queued_tokens,
        active_tokens,
        free_blocks,
        free_bytes,
        ext,
    })
}

// ---------------------------------------------------------------------------
// Unified Command / Event Dispatch
// ---------------------------------------------------------------------------

pub fn encode_command(cmd: &RingCommand) -> Result<(u16, Vec<u8>), &'static str> {
    let bytes = match cmd {
        RingCommand::StepSubmit(v) => encode_step_submit(v)?,
        RingCommand::RequestStart(v) => encode_request_start(v)?,
        RingCommand::RequestCancel(v) => encode_request_cancel(v)?,
        RingCommand::Credit(v) => encode_credit(v)?,
        RingCommand::AuxSubmit(v) => encode_aux_submit(v)?,
        RingCommand::TransferCommand(v) => encode_transfer_command(v)?,
        RingCommand::CacheSync(v) => encode_cache_sync(v)?,
        RingCommand::AuxCancel(v) => encode_aux_cancel(v)?,
    };
    Ok((cmd.tag(), bytes))
}

pub fn decode_command(tag: u16, buf: &[u8]) -> Result<RingCommand, &'static str> {
    match tag {
        ring_tags::STEP_SUBMIT => Ok(RingCommand::StepSubmit(decode_step_submit(buf)?)),
        ring_tags::REQUEST_START => Ok(RingCommand::RequestStart(decode_request_start(buf)?)),
        ring_tags::REQUEST_CANCEL => Ok(RingCommand::RequestCancel(decode_request_cancel(buf)?)),
        ring_tags::CREDIT => Ok(RingCommand::Credit(decode_credit(buf)?)),
        ring_tags::AUX_SUBMIT => Ok(RingCommand::AuxSubmit(decode_aux_submit(buf)?)),
        ring_tags::TRANSFER_COMMAND => {
            Ok(RingCommand::TransferCommand(decode_transfer_command(buf)?))
        }
        ring_tags::CACHE_SYNC => Ok(RingCommand::CacheSync(decode_cache_sync(buf)?)),
        ring_tags::AUX_CANCEL => Ok(RingCommand::AuxCancel(decode_aux_cancel(buf)?)),
        _ => Err("unexpected command ring record tag"),
    }
}

pub fn encode_event(evt: &RingEvent) -> Result<(u16, Vec<u8>), &'static str> {
    let bytes = match evt {
        RingEvent::StepDone(v) => encode_step_done(v)?,
        RingEvent::RequestDecision(v) => encode_request_decision(v)?,
        RingEvent::RequestDelta(v) => encode_request_delta(v)?,
        RingEvent::RequestEnd(v) => encode_request_end(v)?,
        RingEvent::AuxDone(v) => encode_aux_done(v)?,
        RingEvent::TransferResult(v) => encode_transfer_result(v)?,
        RingEvent::CacheEvent(v) => encode_cache_event(v)?,
        RingEvent::Pressure(v) => encode_pressure(v)?,
    };
    Ok((evt.tag(), bytes))
}

pub fn decode_event(tag: u16, buf: &[u8]) -> Result<RingEvent, &'static str> {
    match tag {
        ring_tags::STEP_DONE => Ok(RingEvent::StepDone(decode_step_done(buf)?)),
        ring_tags::REQUEST_DECISION => {
            Ok(RingEvent::RequestDecision(decode_request_decision(buf)?))
        }
        ring_tags::REQUEST_DELTA => Ok(RingEvent::RequestDelta(decode_request_delta(buf)?)),
        ring_tags::REQUEST_END => Ok(RingEvent::RequestEnd(decode_request_end(buf)?)),
        ring_tags::AUX_DONE => Ok(RingEvent::AuxDone(decode_aux_done(buf)?)),
        ring_tags::TRANSFER_RESULT => Ok(RingEvent::TransferResult(decode_transfer_result(buf)?)),
        ring_tags::CACHE_EVENT => Ok(RingEvent::CacheEvent(decode_cache_event(buf)?)),
        ring_tags::PRESSURE => Ok(RingEvent::Pressure(decode_pressure(buf)?)),
        _ => Err("unexpected event ring record tag"),
    }
}

/// Reusable scratch buffer for hot-path `StepSubmit` / `StepDone` encoding.
#[derive(Default)]
pub struct CodecScratch {
    buf: Vec<u8>,
}

impl CodecScratch {
    pub fn new(capacity: usize) -> Self {
        Self {
            buf: Vec::with_capacity(capacity),
        }
    }

    pub fn encode_step_submit(&mut self, submit: &StepSubmit) -> Result<&[u8], &'static str> {
        encode_step_submit_into(submit, &mut self.buf)?;
        Ok(&self.buf)
    }

    pub fn encode_step_done(&mut self, done: &StepDone) -> Result<&[u8], &'static str> {
        encode_step_done_into(done, &mut self.buf)?;
        Ok(&self.buf)
    }
}
