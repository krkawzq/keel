//! Publication journal. Slot identities and predecessor edges become visible
//! only after the SPSC writer publishes the whole record.
use crate::{Advance, Request, SessionDriver, planning as local};
use keel_engine_protocol::*;
use std::collections::{HashMap, VecDeque};

/// Decoders can combine non-overlapping observations from multiple result records.
#[derive(Default, Debug)]
pub struct StepFeedback {
    pub expected_drafts: std::collections::BTreeMap<u16, f32>,
    pub survival: std::collections::BTreeMap<u16, f32>,
    pub selected_k: Vec<u16>,
}

pub type StepResultDecoder =
    fn(&[u8], &[StepMember], &mut StepFeedback) -> Result<(), &'static str>;

pub(crate) type ResultBindings = Vec<(ExtensionDescriptor, StepResultDecoder)>;

impl SessionDriver {
    pub(crate) fn result_bindings(&self) -> ResultBindings {
        self.journal
            .decoders
            .iter()
            .map(|(&id, &decode)| (self.extensions().get(id).unwrap().clone(), decode))
            .collect()
    }

    pub(crate) fn restore_result_bindings(
        &mut self,
        bindings: &ResultBindings,
    ) -> Result<(), OpenError> {
        for (descriptor, decode) in bindings {
            let id = self.extensions().lookup(
                &descriptor.namespace,
                &descriptor.name,
                descriptor.scope,
                descriptor.direction,
            );
            if id.is_none() && !descriptor.required {
                continue;
            }
            if id.is_some_and(|id| self.journal.decoders.contains_key(&id)) {
                continue;
            }
            self.bind_step_result(descriptor, *decode)?;
        }
        Ok(())
    }

    pub fn bind_step_result(
        &mut self,
        descriptor: &ExtensionDescriptor,
        decode: StepResultDecoder,
    ) -> Result<(), OpenError> {
        let id = self
            .extensions()
            .lookup(
                &descriptor.namespace,
                &descriptor.name,
                ExtensionScope::Result,
                ExtensionDirection::EngineToNode,
            )
            .filter(|&id| self.extensions().get(id) == Some(descriptor))
            .ok_or_else(|| {
                OpenError::Invalid("result decoder does not match selected schema".into())
            })?;
        if self.journal.decoders.contains_key(&id) {
            return Err(OpenError::Invalid("duplicate result decoder".into()));
        }
        self.journal.decoders.insert(id, decode);
        Ok(())
    }
}

pub(crate) struct Context<'a> {
    pub replay: Option<&'a dyn crate::ReplayAdapter>,
    pub request: &'a Request,
    pub epoch: u32,
    pub advance: Advance,
    pub role: ExecutionRole,
    pub protected: u64,
    pub history: &'a [u32],
    pub restore_plan: Option<&'a keel_scheduling::kv::RestorePlan>,
}
#[derive(Default)]
pub(crate) struct Journal {
    #[cfg(test)]
    pub(crate) full_before_publish: bool,
    #[cfg(test)]
    pub(crate) last_ops: Vec<SlotOp>,
    pub(crate) generations: HashMap<u32, u32>,
    producer: HashMap<SlotRef, (Ticket, ChainResultKind)>,
    steps: VecDeque<Pending>,
    aux: HashMap<Ticket, Vec<[u8; 16]>>,
    pub attempts: HashMap<u64, AttemptId>,
    // The runtime can return a managed producer permit after its exact
    // deferred Release is acknowledged, even during uninterrupted prefill.
    pub(crate) handoffs: Option<HashMap<SlotRef, AttemptId>>,
    pub(crate) released_handoffs: Vec<AttemptId>,
    decoders: HashMap<u16, StepResultDecoder>,
    pub(crate) feedback: HashMap<Ticket, StepFeedback>,
}
impl Journal {
    fn decode_feedback(
        &self,
        ext: &[u8],
        members: &[StepMember],
        results: &[local::MemberResult],
    ) -> Result<Option<StepFeedback>, Lost> {
        let mut feedback = None;
        for record in ExtReader::new(ext) {
            let record = record.map_err(|_| lost("invalid StepDone extension"))?;
            if let Some(decode) = self.decoders.get(&record.schema_id) {
                decode(
                    record.payload,
                    members,
                    feedback.get_or_insert_with(StepFeedback::default),
                )
                .map_err(lost)?;
            } else if record.required {
                return Err(lost("unbound required step result"));
            }
        }
        if let Some(f) = &feedback {
            if !f.selected_k.is_empty()
                && (f.selected_k.len() != members.len()
                    || f.selected_k
                        .iter()
                        .zip(members)
                        .zip(results)
                        .any(|((&k, m), r)| k > m.spec_width || k < r.accepted_drafts))
            {
                return Err(lost("invalid selected widths"));
            }
            if f.survival.values().any(|v| !(0.0..=1.0).contains(v))
                || f.expected_drafts
                    .iter()
                    .any(|(&width, v)| !(0.0..=f32::from(width)).contains(v))
            {
                return Err(lost("invalid step statistics"));
            }
        }
        Ok(feedback)
    }

    pub(crate) fn touching(&self, slot: u32) -> bool {
        self.steps.iter().any(|step| {
            step.members.iter().any(|m| m.slot_ref.slot == slot)
                || step.ops.iter().any(|(s, ..)| s.slot == slot)
        })
    }

    /// A cold control request can overtake both unsubmitted releases and
    /// outstanding ring operations. Index the whole fence once on contention.
    pub(crate) fn import_seat(&self, free: &VecDeque<u32>, releases: &[u32]) -> Option<usize> {
        let first = *free.front()?;
        if !releases.contains(&first) && !self.touching(first) {
            return Some(0);
        }
        if free.len() == 1 {
            return None;
        }
        let mut blocked: std::collections::HashSet<u32> = releases.iter().copied().collect();
        for step in &self.steps {
            blocked.extend(step.members.iter().map(|m| m.slot_ref.slot));
            blocked.extend(step.ops.iter().map(|(slot, ..)| slot.slot));
        }
        free.iter().position(|slot| !blocked.contains(slot))
    }

    /// Restore and certified proposal discard both invalidate predecessor edges.
    pub(crate) fn reset_producer(&mut self, slot: SlotRef) {
        self.producer.remove(&slot);
    }

    #[cfg(test)]
    pub(crate) fn last_members(&self) -> &[StepMember] {
        &self.steps.back().unwrap().members
    }
}

struct Pending {
    ticket: Ticket,
    ops: Vec<(SlotRef, u32, bool)>,
    members: Vec<StepMember>,
}
fn invalid(reason: impl ToString) -> SubmitError {
    SubmitError::Invalid(reason.to_string())
}
fn lost(reason: &str) -> Lost {
    Lost {
        reason: reason.into(),
    }
}
fn storage(size: u64) -> StorageMode {
    if size == 0 {
        StorageMode::FixedPages
    } else {
        StorageMode::ByteArenaSpans
    }
}

pub(crate) struct BoundGeneration {
    pub spec: GenerationSpec,
    pub constrained: bool,
}

pub(crate) fn generation(
    req: &Request,
    driver: &SessionDriver,
) -> Result<BoundGeneration, SubmitError> {
    let s = &req.sampling;
    let mut w = ExtWriter::new(1 << 20);
    let schema = |name: &str| {
        driver
            .extensions()
            .lookup(
                "std",
                name,
                ExtensionScope::Generation,
                ExtensionDirection::NodeToEngine,
            )
            .ok_or_else(|| invalid(format!("missing std.{name}")))
    };
    if !keel_scheduling::kv::can_restore(s) {
        if !driver.plan.generation.supports_penalties {
            return Err(invalid("unsupported penalties"));
        }
        let p = StdPenalties {
            repetition_penalty: s.repetition_penalty,
            presence_penalty: s.presence_penalty,
            frequency_penalty: s.frequency_penalty,
            history_scope: if s.presence_penalty != 0.0 || s.frequency_penalty != 0.0 {
                PenaltyHistoryScope::OutputOnly
            } else {
                PenaltyHistoryScope::PromptAndOutput
            },
        };
        w.push(schema("penalties")?, true, &p.encode().map_err(invalid)?)
            .map_err(invalid)?;
    }
    if let Some(count) = req.top_logprobs {
        if u16::from(count) > driver.plan.generation.max_top_logprobs {
            return Err(invalid("unsupported top logprobs count"));
        }
        let score = StdScoresReq {
            top_count: count.into(),
            semantics: ScoreSemantics::LogProb,
            include_prompt_first: true,
        };
        w.push(schema("scores")?, true, &score.encode())
            .map_err(invalid)?;
    }
    let options = generation::GenerationOptions::decode(&req.extra).map_err(invalid)?;
    options
        .check_capabilities(&driver.plan.generation, driver.plan.identity.vocab_size)
        .map_err(invalid)?;
    if let Some(v) = options.min_p {
        w.push(schema("min_p")?, true, &v.encode().map_err(invalid)?)
            .map_err(invalid)?;
    }
    if let Some(v) = &options.filter {
        w.push(schema("token_filter")?, true, &v.encode().map_err(invalid)?)
            .map_err(invalid)?;
    }
    options
        .write_constraints(&mut w, driver.extensions(), driver.plan.identity.vocab_size)
        .map_err(invalid)?;
    for (ns, name, digest, bytes) in options.vendor {
        let id = driver
            .extensions()
            .lookup(
                &ns,
                &name,
                ExtensionScope::Generation,
                ExtensionDirection::NodeToEngine,
            )
            .filter(|&id| {
                ns.starts_with("vendor.")
                    && driver
                        .extensions()
                        .get(id)
                        .is_some_and(|d| d.schema_digest == digest)
            })
            .ok_or_else(|| invalid(format!("unsupported {ns}.{name}")))?;
        w.push(id, driver.extensions().get(id).unwrap().required, &bytes)
            .map_err(invalid)?;
    }
    let ext = w.into_bytes();
    driver
        .extensions()
        .validate_container(
            &ext,
            ExtensionScope::Generation,
            ExtensionDirection::NodeToEngine,
        )
        .map_err(invalid)?;
    let spec = GenerationSpec {
        prompt_len: req.tokens.len() as u64,
        max_new_tokens: req.max_new_tokens,
        seed: s.seed,
        temperature: s.temperature,
        top_p: s.top_p,
        top_k: s.top_k,
        eos_token_ids: s.eos_token.into_iter().collect(),
        stop_token_ids: s.stop_token_ids.clone(),
        ext,
    };
    spec.validate(Some(driver.plan.identity.vocab_size))
        .map_err(invalid)?;
    Ok(BoundGeneration {
        spec,
        constrained: options.constraint.is_some(),
    })
}

impl SessionDriver {
    pub(crate) fn in_flight_steps(&self) -> usize {
        self.journal.steps.len()
    }
    pub(crate) fn in_flight_aux(&self) -> usize {
        self.journal.aux.len()
    }
    pub(crate) fn in_flight_total(&self) -> usize {
        self.in_flight_steps() + self.in_flight_aux()
    }
    fn media(&mut self, b: &local::SubmitBatch) -> Result<(), SubmitError> {
        let task = self
            .plan
            .extensions
            .iter()
            .find(|e| {
                e.scope == ExtensionScope::Aux
                    && e.name == "media"
                    && e.direction == ExtensionDirection::NodeToEngine
            })
            .ok_or_else(|| invalid("missing media task schema"))?;
        let id = self
            .extensions()
            .lookup(&task.namespace, &task.name, task.scope, task.direction)
            .ok_or_else(|| invalid("unregistered media schema"))?;
        let mut inputs = Vec::new();
        let mut keys = Vec::new();
        let mut metadata = Vec::new();
        for op in &b.ops {
            let artifact_id = match op {
                local::SlotOp::PrefetchMedia {
                    media_id,
                    buf_id,
                    offset,
                    byte_len,
                    width,
                    height,
                    grid_h,
                    grid_w,
                    ..
                } => {
                    inputs.push(BufferSlice {
                        buffer_id: *buf_id,
                        generation: 1,
                        offset: *offset,
                        byte_len: u64::from(*byte_len),
                    });
                    metadata.extend(width.to_le_bytes());
                    metadata.extend(height.to_le_bytes());
                    metadata.extend(u32::from(*grid_h).to_le_bytes());
                    metadata.extend(u32::from(*grid_w).to_le_bytes());
                    *media_id
                }
                local::SlotOp::EvictMedia { media_id } => *media_id,
                _ => return Err(invalid("mixed auxiliary and text operations")),
            };
            keys.push(ArtifactKey {
                artifact_id,
                scope_digest: [0; 16],
                content_digest: sha256(&artifact_id),
                encoder_digest: [0; 16],
            });
        }
        let ids = keys.iter().map(|k| k.artifact_id).collect();
        self.wire
            .submit_command(&RingCommand::AuxSubmit(AuxSubmit {
                ticket: b.ticket,
                task_schema_id: id,
                flags: 0,
                input_slices: inputs,
                output_grants: vec![],
                artifact_keys: keys,
                dependencies: vec![],
                metadata,
                ext: vec![],
            }))?;
        self.journal.aux.insert(b.ticket, ids);
        Ok(())
    }

    pub(crate) fn submit(
        &mut self,
        b: &local::SubmitBatch,
        contexts: &HashMap<u32, Context<'_>>,
    ) -> Result<(), SubmitError> {
        use local::SlotOp as Op;
        if b.ops.iter().any(Op::requires_aux_ticket) {
            if b.step.is_some() {
                return Err(invalid("auxiliary operations cannot share a text step"));
            }
            return self.media(b);
        }
        let mut ops = Vec::new();
        let mut indices = Vec::new();
        let mut changed = HashMap::new();
        let ctx = |slot: &u32| {
            contexts
                .get(slot)
                .ok_or_else(|| invalid("missing request context"))
        };
        for (idx, op) in b.ops.iter().enumerate() {
            let slot = match op {
                Op::Acquire { slot, .. }
                | Op::Release { slot }
                | Op::SetPageTable { slot, .. }
                | Op::SetSpanTable { slot, .. }
                | Op::LoadState { slot, .. }
                | Op::LoadFrontier { slot, .. }
                | Op::Truncate { slot, .. }
                | Op::SaveState { slot, .. }
                | Op::SaveFrontier { slot, .. } => *slot,

                _ => return Err(invalid("unsupported operation")),
            };
            let mut generation_id = changed
                .get(&slot)
                .or_else(|| self.journal.generations.get(&slot))
                .copied()
                .unwrap_or(0u32);
            if matches!(op, Op::Acquire { .. }) {
                generation_id = generation_id
                    .checked_add(1)
                    .ok_or_else(|| invalid("slot generation overflow"))?;
                changed.insert(slot, generation_id);
            }
            if generation_id == 0 {
                return Err(invalid("slot has no live acquisition"));
            }
            let slot_ref = SlotRef {
                slot,
                generation: generation_id,
            };
            let command = match *op {
                Op::Acquire { .. } => {
                    let c = ctx(&slot)?;
                    let mut attempt =
                        self.journal
                            .attempts
                            .get(&c.request.id)
                            .copied()
                            .unwrap_or(AttemptId {
                                request_id: c.request.id.into(),
                                ..Default::default()
                            });
                    attempt.output_epoch = c.epoch;
                    SlotOp::Acquire {
                        slot_ref,
                        stream_id: self.wire.next_stream_id()?,
                        attempt,
                        role: c.role,
                        flags: 0,
                        spec: generation(c.request, self)?.spec,
                    }
                }
                Op::Release { .. } => SlotOp::Release { slot_ref, flags: 0 },
                Op::SetPageTable {
                    kind,
                    pool_id,
                    first_page,
                    access,
                    ref pages,
                    ..
                } => SlotOp::MapPages {
                    slot_ref,
                    kind,
                    region_id: pool_id,
                    region_gen: 1,
                    first_page,
                    access,
                    entries: PageMapEntries::FixedPages(pages.clone()),
                },
                Op::SetSpanTable {
                    kind,
                    pool_id,
                    first_page,
                    ref spans,
                    ..
                } => SlotOp::MapPages {
                    slot_ref,
                    kind,
                    region_id: pool_id,
                    region_gen: 1,
                    first_page,
                    access: AccessRights::READ_WRITE,
                    entries: PageMapEntries::ByteArenaSpans(spans.clone()),
                },
                Op::SaveState {
                    kind,
                    pool_id,
                    position,
                    ..
                }
                | Op::SaveFrontier {
                    kind,
                    pool_id,
                    position,
                    ..
                } => {
                    let (offset, capacity, handoff) = match *op {
                        Op::SaveState { state_slot, .. } => (
                            u64::from(state_slot),
                            0,
                            self.offer().kv_kinds[kind.0 as usize].coverage == Coverage::Handoff,
                        ),
                        Op::SaveFrontier {
                            offset,
                            capacity,
                            handoff,
                            ..
                        } => (offset, capacity, handoff),
                        _ => unreachable!(),
                    };
                    SlotOp::Save {
                        slot_ref,
                        position,
                        handoff,
                        targets: vec![SaveTarget {
                            kind,
                            storage_mode: storage(capacity),
                            flags: 0,
                            region_id: pool_id.0,
                            region_gen: 1,
                            offset,
                            capacity,
                        }],
                        ext: vec![],
                    }
                }
                Op::LoadState {
                    position,
                    rng_stream,
                    ..
                }
                | Op::LoadFrontier {
                    position,
                    rng_stream,
                    ..
                }
                | Op::Truncate {
                    position,
                    rng_stream,
                    ..
                } => {
                    let c = ctx(&slot)?;
                    let mut snaps = vec![];
                    let mut add = |kind, region_id, offset, byte_len| {
                        snaps.push(SnapshotRef {
                            kind,
                            storage_mode: storage(byte_len),
                            flags: 0,
                            region_id,
                            region_gen: 1,
                            offset,
                            byte_len,
                        })
                    };
                    let is_truncate = matches!(*op, Op::Truncate { .. });
                    let handoff = match *op {
                        Op::LoadState {
                            kind,
                            pool_id,
                            state_slot,
                            ..
                        } => {
                            add(kind, pool_id.0, state_slot.into(), 0);
                            c.role == ExecutionRole::Consume
                        }
                        Op::LoadFrontier {
                            kind,
                            pool_id,
                            offset,
                            len,
                            handoff,
                            ..
                        } => {
                            add(kind, pool_id.0, offset, len);
                            handoff
                        }
                        Op::Truncate { .. } => false,
                        _ => unreachable!(),
                    };
                    if let Some(SlotOp::Restore {
                        slot_ref: prev,
                        cursor_c,
                        handoff: prev_handoff,
                        snapshots,
                        ..
                    }) = ops.last_mut()
                        && *prev == slot_ref
                        && *cursor_c == position
                        && *prev_handoff == handoff
                        && !snaps.is_empty()
                    {
                        snapshots.extend(snaps);
                        continue;
                    }
                    let restore_plan = if is_truncate {
                        c.restore_plan.filter(|plan| {
                            !plan.is_handoff
                                && plan.frontier.is_none()
                                && plan.selected_groups_mask == 0
                                && plan.cursor == position
                                && plan.protected_end == c.protected
                                && c.history.is_empty()
                        })
                    } else {
                        c.restore_plan
                    };
                    SlotOp::Restore {
                        slot_ref,
                        prompt_len: c.request.tokens.len() as u64,
                        cursor_c: position,
                        protected_r: c.protected,
                        generated_g: c.history.len() as u32,
                        original_budget: c.request.max_new_tokens,
                        rng_seed: rng_stream,
                        rng_state: 0,
                        pending_token: c.history.last().copied(),
                        pending_logprob: None,
                        drop_stale_mappings: false,
                        handoff,
                        snapshots: snaps,
                        history_tokens: if keel_scheduling::kv::can_restore(&c.request.sampling) {
                            c.history.to_vec()
                        } else {
                            [c.request.tokens.as_slice(), c.history].concat()
                        },
                        ext: match c.replay {
                            Some(a) => {
                                let mut ext = a
                                    .restore(
                                        self.extensions(),
                                        &c.request.tokens,
                                        c.history,
                                        position,
                                        restore_plan,
                                    )
                                    .map_err(invalid)?;
                                if is_truncate && c.epoch > 0 && restore_plan.is_none() {
                                    ext.extend(
                                        a.retry_restore(
                                            self.extensions(),
                                            c.request,
                                            c.history,
                                            position,
                                        )
                                        .map_err(invalid)?,
                                    );
                                }
                                ext
                            }
                            None => vec![],
                        },
                    }
                }
                _ => unreachable!(),
            };
            indices.push((slot_ref, idx as u32, matches!(op, Op::Release { .. })));
            ops.push(command);
        }
        let ExecutionSpec::Step(policy) = &self.plan.execution else {
            return Err(invalid("not a step session"));
        };
        let step = if let Some(s) = &b.step {
            let mut members = Vec::with_capacity(s.members.len());
            let mut tokens = s.tokens.clone();
            let mut rows = 0u32;
            let mut context = 0;
            let mut width = 0;
            for m in &s.members {
                let c = ctx(&m.slot)?;
                let slot_ref = SlotRef {
                    slot: m.slot,
                    generation: *changed
                        .get(&m.slot)
                        .or_else(|| self.journal.generations.get(&m.slot))
                        .ok_or_else(|| invalid("unacquired slot"))?,
                };
                let (action, cost, max_output) = match c.advance {
                    Advance::Prefill { rows, sample } => {
                        (StepAction::Prefill, rows, u32::from(sample))
                    }
                    Advance::Decode { max_rows } => (StepAction::Decode, max_rows, max_rows),
                    Advance::SpecDraft { width } => {
                        (StepAction::Draft, u32::from(width), u32::from(width))
                    }
                    Advance::SpecVerify { max_rows } => (StepAction::Verify, max_rows, max_rows),
                };
                let mut offset = m.tokens_offset;
                let mut len = m.tokens_len;
                let chained = match m.input_source {
                    local::InputSource::UseLastSampled
                        if policy.max_chain_depth == 0
                            || !self.journal.producer.contains_key(&slot_ref)
                            || ops.iter().any(
                                |o| matches!(o,SlotOp::Restore{slot_ref:s,..} if *s==slot_ref),
                            ) =>
                    {
                        let input = c
                            .history
                            .last()
                            .copied()
                            .ok_or_else(|| invalid("missing pending sample"))?;
                        offset = tokens.len().try_into().map_err(invalid)?;
                        tokens.push(input);
                        len = 1;
                        None
                    }
                    local::InputSource::Tokens => None,
                    other => {
                        let &(t, kind) = self
                            .journal
                            .producer
                            .get(&slot_ref)
                            .ok_or_else(|| invalid("missing predecessor"))?;
                        let expected = if other == local::InputSource::UseDraftBuffer {
                            ChainResultKind::DraftProposal
                        } else {
                            ChainResultKind::LastSampled
                        };
                        if kind != expected || t >= b.ticket {
                            return Err(invalid("invalid predecessor kind or order"));
                        }
                        Some(ChainedInput {
                            producer_slot_ref: slot_ref,
                            producer_ticket: t,
                            result_kind: kind,
                        })
                    }
                };
                rows = rows
                    .checked_add(cost)
                    .ok_or_else(|| invalid("row count overflow"))?;
                context = context.max(
                    m.position
                        .checked_add(u64::from(cost))
                        .ok_or_else(|| invalid("cursor overflow"))?,
                );
                width = width.max(m.spec_width);
                let dependent = schema_constants::member_flags_wire::DEPENDENT_POS;
                if m.flags & dependent != 0
                    && (!policy.device_cursor_resolution || chained.is_none())
                {
                    return Err(invalid("dependent cursor needs a chained producer"));
                }
                let flags = m.flags
                    | if c.request.top_logprobs.is_some() {
                        2
                    } else {
                        0
                    }
                    | if chained.is_some() && policy.device_cursor_resolution {
                        dependent
                    } else {
                        0
                    };
                members.push(StepMember {
                    slot_ref,
                    action,
                    input_source: if chained.is_some() {
                        InputSource::Chained
                    } else {
                        InputSource::Tokens
                    },
                    chained,
                    spec_width: m.spec_width,
                    max_output: max_output.try_into().map_err(invalid)?,
                    position: m.position,
                    protected_prefix_end: c.protected,
                    flags,
                    tokens_offset: offset,
                    tokens_len: len,
                    ext_offset: m.ext_offset,
                    ext_len: m.ext_len,
                });
            }
            let count = members.len() as u32;
            if count > policy.max_members
                || rows > policy.max_rows
                || !policy.modes.contains(&s.mode)
            {
                return Err(invalid("unoffered execution shape"));
            }
            let shape = policy
                .shapes
                .iter()
                .filter(|x| {
                    x.mode == s.mode
                        && x.member_count == count
                        && x.spec_width == width
                        && x.context_class >= context
                        && (x.token_rows == rows
                            || policy.supports_masked_padding && x.token_rows >= rows)
                })
                .min_by_key(|x| (x.token_rows, x.context_class))
                .copied();
            if shape.is_none() && self.plan.resources.strict_graph_capture {
                return Err(invalid("missing strict shape"));
            }
            let shape = shape.unwrap_or(StepShape {
                mode: s.mode,
                member_count: count,
                token_rows: rows,
                context_class: context,
                spec_width: width,
                variant: 0,
            });
            let step_ext_bytes = members
                .iter()
                .filter(|m| m.ext_len != 0)
                .map(|m| m.ext_offset)
                .min()
                .unwrap_or(s.ext.len() as u32);
            for m in &members {
                let start = m.ext_offset as usize;
                let end = start
                    .checked_add(m.ext_len as usize)
                    .ok_or_else(|| invalid("member extension overflow"))?;
                self.extensions()
                    .validate_container(
                        s.ext
                            .get(start..end)
                            .ok_or_else(|| invalid("member extension out of bounds"))?,
                        ExtensionScope::Member,
                        ExtensionDirection::NodeToEngine,
                    )
                    .map_err(invalid)?;
            }
            self.extensions()
                .validate_container(
                    &s.ext[..step_ext_bytes as usize],
                    ExtensionScope::Step,
                    ExtensionDirection::NodeToEngine,
                )
                .map_err(invalid)?;
            Some(StepBatch {
                shape,
                physical_row_budget: shape.token_rows,
                verify_width: s.verify_width,
                members,
                tokens,
                step_ext_bytes,
                ext: s.ext.clone(),
            })
        } else {
            None
        };
        let cmd = RingCommand::StepSubmit(StepSubmit {
            ticket: b.ticket,
            ops,
            step,
            ext: vec![],
        });
        #[cfg(test)]
        if std::mem::take(&mut self.journal.full_before_publish) {
            return Err(SubmitError::Full);
        }
        let size = self.wire.submit_counted(&cmd)?;
        self.account(size);
        for (slot, g) in changed {
            if let Some(old) = self.journal.generations.insert(slot, g) {
                self.journal.producer.remove(&SlotRef {
                    slot,
                    generation: old,
                });
            }
        }
        let RingCommand::StepSubmit(StepSubmit { ops, step, .. }) = cmd else {
            unreachable!()
        };
        let members = step.map_or_else(Vec::new, |s| s.members);
        {
            #[cfg(test)]
            self.journal.last_ops.clone_from(&ops);
            for op in &ops {
                if let SlotOp::Restore { slot_ref, .. } | SlotOp::Release { slot_ref, .. } = op {
                    self.journal.producer.remove(slot_ref);
                }
            }
        }
        for m in &members {
            let kind = if m.action == StepAction::Draft {
                ChainResultKind::DraftProposal
            } else {
                ChainResultKind::LastSampled
            };
            self.journal.producer.insert(m.slot_ref, (b.ticket, kind));
        }
        self.journal.steps.push_back(Pending {
            ticket: b.ticket,
            ops: indices,
            members,
        });
        Ok(())
    }

    pub(crate) fn poll_budgeted(
        &mut self,
        out: &mut Vec<local::Completion>,
        limit: usize,
    ) -> Result<bool, Lost> {
        let mut events = vec![];
        let result = if self.budget.is_some() {
            loop {
                let (more, bytes) = match self.wire.poll_one_counted(&mut events) {
                    Ok(record) => record,
                    Err(lost) => break Err(lost),
                };
                if bytes != 0 {
                    self.account(bytes);
                }
                if !more || !self.can_drive() || events.len() >= limit {
                    break Ok(more);
                }
            }
        } else {
            self.wire.poll_events(&mut events, limit)
        };
        for event in events {
            match event {
                RingEvent::StepDone(d) => {
                    let p = self
                        .journal
                        .steps
                        .pop_front()
                        .ok_or_else(|| lost("unknown step"))?;
                    if d.ticket != p.ticket
                        || d.results.len() != p.members.len()
                        || d.op_statuses.len() != p.ops.len()
                    {
                        return Err(lost("invalid step result cardinality"));
                    }
                    let mut faults = vec![];
                    for (i, r) in d.op_statuses.iter().enumerate() {
                        let (slot, op_index, release) = p.ops[i];
                        if r.op_index as usize != i || r.slot_ref != slot {
                            return Err(lost("stale operation generation"));
                        }
                        if release
                            && let Some(attempt) =
                                self.journal.handoffs.as_mut().and_then(|h| h.remove(&slot))
                        {
                            if r.status != OpStatusKind::Ok {
                                return Err(lost("unconfirmed slot mutation (handoff release)"));
                            }
                            self.journal.released_handoffs.push(attempt);
                        }
                        if r.status != OpStatusKind::Ok {
                            faults.push(local::OpFault {
                                op_index,
                                slot: r.slot_ref.slot,
                                code: r.fault_code,
                            });
                        }
                    }
                    let mut results = Vec::with_capacity(p.members.len());
                    for (m, r) in p.members.iter().zip(d.results) {
                        if r.status == MemberStatus::Ok {
                            let delta = match m.action {
                                StepAction::Draft => 0,
                                StepAction::Prefill => u64::from(m.tokens_len),
                                _ => r.tokens.len() as u64,
                            };
                            if m.flags & 4 == 0
                                && m.position.checked_add(delta) != Some(r.committed_pos)
                            {
                                return Err(lost("inconsistent committed cursor"));
                            }
                            if m.action != StepAction::Draft
                                && ((m.flags & 2 != 0 && r.scores.len() != r.tokens.len())
                                    || r.scores.iter().any(|s| {
                                        s.top_scores.len()
                                            > self.plan.generation.max_top_logprobs as usize
                                    }))
                            {
                                return Err(lost("incorrect score count"));
                            }
                        }
                        if r.slot_ref != m.slot_ref
                            || r.tokens.len() > usize::from(m.max_output)
                            || r.accepted_proposals > m.spec_width
                            || r.tokens.iter().any(|&t| t >= self.plan.identity.vocab_size)
                            || (!r.scores.is_empty() && r.scores.len() != r.tokens.len())
                        {
                            return Err(lost("invalid result generation or output bounds"));
                        }
                        results.push(local::MemberResult {
                            slot: r.slot_ref.slot,
                            committed_pos: r.committed_pos,
                            accepted_drafts: r.accepted_proposals,
                            finish: r.finish_reason,
                            // Fenced predecessors drain skipped successors. A live
                            // slot must never consume an unresolved reservation.
                            fault: match r.status {
                                MemberStatus::Ok => None,
                                MemberStatus::Fault => Some(r.fault_code),
                                MemberStatus::Skipped => {
                                    Some(schema_constants::fault_code_wire::INVALID_STATE)
                                }
                            },
                            tokens: r.tokens,
                            scores: r
                                .scores
                                .into_iter()
                                .map(|s| local::TokenLogprob {
                                    logprob: s.chosen_logprob,
                                    top_logprobs: s.top_scores,
                                })
                                .collect(),
                        });
                    }
                    let mut writes = vec![];
                    for w in d.writes {
                        let op_index = if w.page_kind().is_some() {
                            if !p.members.iter().any(|m| m.slot_ref == w.slot_ref) {
                                return Err(lost("stale page receipt"));
                            }
                            w.op_index
                        } else {
                            p.ops
                                .get(w.op_index as usize)
                                .filter(|x| x.0 == w.slot_ref)
                                .ok_or_else(|| lost("unknown save receipt"))?
                                .1
                        };
                        writes.push(local::WriteResult {
                            op_index,
                            slot: w.slot_ref.slot,
                            index: w.target_index,
                            len: w.written_bytes,
                        });
                    }
                    if !d.ext.is_empty()
                        && let Some(feedback) =
                            self.journal.decode_feedback(&d.ext, &p.members, &results)?
                    {
                        self.journal.feedback.insert(d.ticket, feedback);
                    }
                    out.push(local::Completion {
                        ticket: d.ticket,
                        op_faults: faults,
                        results,
                        writes,
                    });
                }
                RingEvent::AuxDone(d) if self.journal.aux.contains_key(&d.ticket) => {
                    let keys = self.journal.aux.remove(&d.ticket).unwrap();
                    if !d.readers_released
                        || keys.len() != d.items.len()
                        || keys.iter().zip(&d.items).any(|(k, i)| *k != i.artifact_id)
                    {
                        return Err(lost("incomplete aux receipt"));
                    }
                    let op_faults = d
                        .items
                        .iter()
                        .enumerate()
                        .filter(|(_, i)| {
                            !matches!(i.status, AuxItemStatus::Ok | AuxItemStatus::Evicted)
                        })
                        .map(|(n, i)| local::OpFault {
                            op_index: n as u32,
                            slot: u32::MAX,
                            code: i.fault_code,
                        })
                        .collect();
                    out.push(local::Completion {
                        ticket: d.ticket,
                        op_faults,
                        results: vec![],
                        writes: vec![],
                    });
                }
                other => self.events.push(other),
            }
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Output, ReplayAdapter};
    use keel_engine_mock::MockConfig;
    use keel_scheduling::kv::{
        GroupRange, GroupRanges, RestorePlan, RestorePolicy, plan_handoff_restore, plan_restore,
    };
    use std::os::unix::net::UnixStream;
    use std::sync::{Arc, mpsc};
    use std::thread;
    use std::time::Duration;

    #[test]
    fn import_seat_respects_all_outstanding_releases_across_a_large_wave() {
        let mut journal = Journal::default();
        let n = 8192;
        let mut free: VecDeque<u32> = (0..n).collect();
        let releases: Vec<u32> = (0..n).step_by(2).collect();
        journal.steps.push_back(Pending {
            ticket: Ticket(1),
            members: Vec::new(),
            ops: (1..n)
                .step_by(2)
                .map(|slot| {
                    (
                        SlotRef {
                            slot,
                            generation: 4,
                        },
                        slot,
                        true,
                    )
                })
                .collect(),
        });
        assert_eq!(journal.import_seat(&free, &releases), None);
        free.push_back(n);
        assert_eq!(journal.import_seat(&free, &releases), Some(n as usize));
        journal.steps.pop_front();
        assert_eq!(journal.import_seat(&free, &releases), Some(1));
        assert_eq!(journal.import_seat(&free, &[]), Some(0));
    }

    #[derive(Default)]
    struct NoopOutput;
    impl Output for NoopOutput {
        fn append(&self, _: u32, _: &[u32]) -> bool {
            true
        }
        fn finish(&self, _: u32, _: keel_render::FinishReason) -> bool {
            true
        }
    }

    struct TestReplay;
    impl ReplayAdapter for TestReplay {
        fn requirements(&self, _: &Capabilities) -> ReplayRequirements {
            ReplayRequirements {
                groups: vec![GroupRule {
                    window: 128,
                    restart_tail: 0,
                }],
                ..ReplayRequirements::default()
            }
        }
        fn prefill(
            &self,
            _registry: &ExtensionRegistry,
            _prompt: u64,
            _start: u64,
            _end: u64,
            _protected: u64,
            _plan: Option<&RestorePlan>,
        ) -> Result<Option<(u16, Vec<u8>)>, String> {
            Ok(None)
        }
        fn restore(
            &self,
            registry: &ExtensionRegistry,
            prompt: &[u32],
            history: &[u32],
            end: u64,
            plan: Option<&RestorePlan>,
        ) -> Result<Vec<u8>, String> {
            let lb_id = registry
                .lookup(
                    "vendor.fixture",
                    "history",
                    ExtensionScope::Restore,
                    ExtensionDirection::NodeToEngine,
                )
                .ok_or("missing history")?;
            let pos = usize::try_from(end).map_err(|_| "cursor overflow")?;
            if pos > prompt.len() + history.len().saturating_sub(1) {
                return Err("lookback includes pending input".into());
            }
            let n = pos.min(3);
            let mut lb = [0u8; 24];
            lb[..8].copy_from_slice(&end.to_le_bytes());
            lb[8..12].copy_from_slice(&(n as u32).to_le_bytes());
            for (dst, i) in lb[12..].chunks_exact_mut(4).zip(pos - n..pos) {
                let tok = prompt.get(i).unwrap_or_else(|| &history[i - prompt.len()]);
                dst.copy_from_slice(&tok.to_le_bytes());
            }
            let mut w = ExtWriter::new(160);
            w.push(lb_id, true, &lb).map_err(|e| e.to_string())?;
            if let Some(plan) = plan {
                let fr_id = registry
                    .lookup(
                        "vendor.fixture",
                        "checkpoint",
                        ExtensionScope::Restore,
                        ExtensionDirection::NodeToEngine,
                    )
                    .ok_or("missing checkpoint")?;
                let mut bytes = [0u8; 17];
                bytes[0] = u8::from(plan.is_handoff);
                bytes[1..9].copy_from_slice(&plan.cursor.to_le_bytes());
                bytes[9..].copy_from_slice(&plan.protected_end.to_le_bytes());
                w.push(fr_id, true, &bytes).map_err(|e| e.to_string())?;
            }
            Ok(w.into_bytes())
        }
    }

    struct CaptureHandler {
        cfg: MockConfig,
        plan: Option<Plan>,
    }
    impl EngineHandler for CaptureHandler {
        fn offer(&self, session_id: SessionId) -> Offer {
            self.cfg.offer(session_id)
        }
        fn select(&mut self, plan_id: u64, plan: Plan) -> Result<Selected, StructuredFailure> {
            let bindings = ExtensionRegistry::assign(&plan.extensions).unwrap();
            let effective_limits = plan.limits;
            self.plan = Some(plan);
            Ok(Selected {
                plan_id,
                effective_limits,
                extension_table: bindings,
            })
        }
        fn prepare(
            &mut self,
            plan_id: u64,
            purpose: PreparePurpose,
            binding_digest: String,
        ) -> Result<Prepared, StructuredFailure> {
            let p = self.plan.as_ref().unwrap();
            Ok(Prepared {
                plan_id,
                purpose,
                binding_digest,
                preserved_kv: true,
                effective_limits: p.limits,
                captured_shapes: Some(vec![]),
                eager_fallback_shapes: vec![],
                mode_workspaces: vec![],
                rank_receipts: vec![RankPrepareReceipt {
                    rank: 0,
                    gpu_uuid: None,
                    preserved_kv: true,
                    mapped_region_bytes: 0,
                    post_prepare_free_bytes: 1 << 30,
                    captured_shapes: Some(vec![]),
                }],
            })
        }
        fn activate(
            &mut self,
            plan_id: u64,
            session_id: SessionId,
        ) -> Result<Ready, StructuredFailure> {
            let p = self.plan.clone().unwrap();
            Ok(Ready {
                plan_id,
                session_id,
                registration: Registration {
                    identity: p.identity,
                    execution: p.execution,
                    roles: p.roles,
                    cache: p.cache,
                    backing: p.backing.ownership,
                    movement: p.movement,
                    generation: p.generation,
                    aux: p.aux,
                    limits: p.limits,
                    kv_kinds: self.cfg.offer(session_id).kv_kinds,
                    captured_shapes: Some(vec![]),
                },
            })
        }
    }

    fn fixture_policy(driver: &SessionDriver) -> RestorePolicy {
        let mut caps = driver.capabilities().clone();
        caps.replay = Some(TestReplay.requirements(&caps));
        RestorePolicy::from_caps(&caps)
    }

    #[test]
    fn bound_result_decoder_consumes_repeated_records_and_rejects_bad_data() {
        let mut journal = Journal::default();
        journal.decoders.insert(23, |payload, _, feedback| {
            let &[width, mass] = payload else {
                return Err("expected width and mass");
            };
            feedback.expected_drafts.insert(width.into(), mass.into());
            Ok(())
        });
        let mut ext = ExtWriter::new(128);
        ext.push(9, false, &[1]).unwrap();
        ext.push(23, false, &[7, 6]).unwrap();
        ext.push(23, false, &[12, 9]).unwrap();
        let accepted = journal
            .decode_feedback(ext.as_bytes(), &[], &[])
            .unwrap()
            .unwrap();
        assert_eq!(accepted.expected_drafts[&7], 6.0);
        assert_eq!(accepted.expected_drafts[&12], 9.0);
        ext.push(23, false, &[7]).unwrap();
        assert!(journal.decode_feedback(ext.as_bytes(), &[], &[]).is_err());
    }

    fn fixture_record(name: &str, max_bytes: u32) -> ExtensionDescriptor {
        ExtensionDescriptor {
            namespace: "vendor.fixture".into(),
            name: name.into(),
            scope: ExtensionScope::Restore,
            direction: ExtensionDirection::NodeToEngine,
            cardinality: ExtensionCardinality::Singleton,
            required: true,
            max_bytes,
            control_mutating: false,
            control_fd_arity: (0, 0),
            schema_digest: sha256_hex(name.as_bytes()),
        }
    }

    fn open_capture_driver() -> (
        SessionDriver,
        mpsc::Receiver<StepSubmit>,
        thread::JoinHandle<()>,
    ) {
        let cfg = MockConfig {
            page_tokens: 64,
            max_queue_depth: 16,
            has_boundary: false,
            has_handoff: true,
            reusable_frontier: true,
            extensions: vec![
                fixture_record("history", 24),
                fixture_record("checkpoint", 17),
            ],
            ..MockConfig::default()
        };
        let (node_sock, eng_sock) = UnixStream::pair().unwrap();
        let (tx, rx) = mpsc::channel();
        let worker = thread::spawn(move || {
            let mut conn = SlaveConn::from_stream(eng_sock).unwrap();
            let mut handler = CaptureHandler { cfg, plan: None };
            let timeout = Duration::from_secs(5);
            // Hello, Select, AttachRings, Prepare, Activate
            for _ in 0..5 {
                let (id, req, fds) = conn.recv_control(timeout).unwrap();
                conn.handle_control(&mut handler, id, req, fds, timeout)
                    .unwrap();
            }
            loop {
                let (ctrl_ready, cmd_ready) = conn.wait_any(Duration::from_millis(50)).unwrap();
                if cmd_ready {
                    while let Some(cmd) = conn.try_pop_command().unwrap() {
                        if let RingCommand::StepSubmit(sub) = cmd {
                            tx.send(sub).unwrap();
                        }
                    }
                }
                if ctrl_ready {
                    let (id, req, fds) = conn.recv_control(timeout).unwrap();
                    let is_shutdown = matches!(req, ControlRequest::Shutdown { .. });
                    let _ = conn.handle_control(&mut handler, id, req, fds, timeout);
                    if is_shutdown {
                        break;
                    }
                }
            }
        });
        let wire = EngineClient::from_stream(node_sock, ClientConfig::default()).unwrap();
        let mut driver = SessionDriver::step(wire).unwrap();
        driver
            .wire
            .prepare(PreparePurpose::Fresh, compute_binding_digest(&[]))
            .unwrap();
        driver.wire.activate().unwrap();
        (driver, rx, worker)
    }

    type Lookback = (u64, u32, [u32; 3]);
    type Checkpoint = (bool, u64, u64);

    fn decode_restore_exts(
        driver: &SessionDriver,
        ext: &[u8],
    ) -> (Option<Lookback>, Option<Checkpoint>) {
        let mut lb = None;
        let mut fr = None;
        for rec in ExtReader::new(ext) {
            let rec = rec.unwrap();
            let desc = driver.extensions().get(rec.schema_id).unwrap();
            match desc.name.as_str() {
                "history" => {
                    let end = u64::from_le_bytes(rec.payload[0..8].try_into().unwrap());
                    let cnt = u32::from_le_bytes(rec.payload[8..12].try_into().unwrap());
                    let ids = [
                        u32::from_le_bytes(rec.payload[12..16].try_into().unwrap()),
                        u32::from_le_bytes(rec.payload[16..20].try_into().unwrap()),
                        u32::from_le_bytes(rec.payload[20..24].try_into().unwrap()),
                    ];
                    lb = Some((end, cnt, ids));
                }
                "checkpoint" => {
                    fr = Some((
                        rec.payload[0] != 0,
                        u64::from_le_bytes(rec.payload[1..9].try_into().unwrap()),
                        u64::from_le_bytes(rec.payload[9..].try_into().unwrap()),
                    ));
                }
                other => panic!("unexpected restore ext: {other}"),
            }
        }
        (lb, fr)
    }

    #[test]
    fn consume_truncate_clears_handoff_and_stale_restore_plan_for_keep_nonzero_and_zero() {
        let (mut driver, rx, worker) = open_capture_driver();
        let replay = TestReplay;
        let prompt: Vec<u32> = (10..78).collect(); // len = 68 (1 full page + 4 tail tokens)
        let req = Request {
            id: 42,
            tokens: prompt.clone(),
            media: vec![],
            sampling: SamplingParams {
                seed: 123,
                ..SamplingParams::default()
            },
            max_new_tokens: 16,
            priority: 0,
            tenant: b"t".to_vec(),
            extra: vec![],
            top_logprobs: None,
            output: Arc::new(NoopOutput),
        };
        let policy = fixture_policy(&driver);
        let interval = GroupRange::new(0, 68);
        let handoff_plan = plan_handoff_restore(
            &policy,
            68,
            68,
            64,
            0,
            GroupRanges::from([interval]),
            0,
            false,
        )
        .unwrap();

        // 1. Initial P->D handoff LoadFrontier on Consume: handoff = true, checkpoint present.
        let t1 = driver.wire.next_ticket().unwrap();
        let hist1 = [200u32];
        let mut ctxs = HashMap::new();
        ctxs.insert(
            0,
            Context {
                replay: Some(&replay),
                request: &req,
                epoch: 0,
                advance: Advance::Decode { max_rows: 1 },
                role: ExecutionRole::Consume,
                protected: 64,
                history: &hist1,
                restore_plan: Some(&handoff_plan),
            },
        );
        let batch1 = local::SubmitBatch {
            ticket: t1,
            ops: vec![
                local::SlotOp::Acquire {
                    slot: 0,
                    sampling: req.sampling.clone(),
                    max_new_tokens: req.max_new_tokens,
                    extra: vec![],
                },
                local::SlotOp::LoadFrontier {
                    slot: 0,
                    kind: KindId(1),
                    pool_id: RegionId(1),
                    offset: 0,
                    len: 0,
                    position: 68,
                    prev_tokens: [75, 76, 77],
                    prev_count: 3,
                    rng_stream: 123,
                    handoff: true,
                },
            ],
            step: Some(local::StepBatch {
                mode: ExecMode::Decode,
                verify_width: None,
                members: vec![local::StepMember {
                    slot: 0,
                    input_source: local::InputSource::UseLastSampled,
                    spec_width: 0,
                    position: 68,
                    flags: 0,
                    tokens_offset: 0,
                    tokens_len: 0,
                    ext_offset: 0,
                    ext_len: 0,
                }],
                tokens: vec![],
                ext: vec![],
            }),
        };
        driver.submit(&batch1, &ctxs).unwrap();
        let sub1 = rx.recv_timeout(Duration::from_secs(3)).unwrap();
        let SlotOp::Restore {
            handoff,
            snapshots,
            cursor_c,
            generated_g,
            pending_token,
            ext,
            ..
        } = &sub1.ops[1]
        else {
            panic!("expected Restore op");
        };
        assert!(*handoff);
        assert_eq!(snapshots.len(), 1);
        assert_eq!(*cursor_c, 68);
        assert_eq!(*generated_g, 1);
        assert_eq!(*pending_token, Some(200));
        let (lb1, fr1) = decode_restore_exts(&driver, ext);
        assert_eq!(lb1, Some((68, 3, [75, 76, 77])));
        assert_eq!(fr1, Some((true, 68, 64)));

        // 2. Mid-decode in-place Truncate (keep = 2) on Consume WITH stale handoff restore_plan:
        //    MUST set handoff = false, snapshots = [], drop stale checkpoint, keep history,
        //    and convert UseLastSampled -> Tokens([pending_token]).
        let t2 = driver.wire.next_ticket().unwrap();
        let hist2 = [200u32, 201];
        let mut ctxs2 = HashMap::new();
        ctxs2.insert(
            0,
            Context {
                replay: Some(&replay),
                request: &req,
                epoch: 1,
                advance: Advance::Decode { max_rows: 1 },
                role: ExecutionRole::Consume,
                protected: 64,
                history: &hist2,
                restore_plan: Some(&handoff_plan),
            },
        );
        let batch2 = local::SubmitBatch {
            ticket: t2,
            ops: vec![local::SlotOp::Truncate {
                slot: 0,
                position: 69, // prompt(68) + keep(2) - 1
                prev_tokens: [77, 200, 201],
                prev_count: 3,
                rng_stream: 999,
            }],
            step: Some(local::StepBatch {
                mode: ExecMode::Decode,
                verify_width: None,
                members: vec![local::StepMember {
                    slot: 0,
                    input_source: local::InputSource::UseLastSampled,
                    spec_width: 0,
                    position: 69,
                    flags: 0,
                    tokens_offset: 0,
                    tokens_len: 0,
                    ext_offset: 0,
                    ext_len: 0,
                }],
                tokens: vec![],
                ext: vec![],
            }),
        };
        driver.submit(&batch2, &ctxs2).unwrap();
        let sub2 = rx.recv_timeout(Duration::from_secs(3)).unwrap();
        let SlotOp::Restore {
            handoff,
            snapshots,
            cursor_c,
            generated_g,
            pending_token,
            rng_seed,
            history_tokens,
            ext,
            ..
        } = &sub2.ops[0]
        else {
            panic!("expected Restore op");
        };
        assert!(!*handoff, "Op::Truncate must NEVER set handoff=true");
        assert!(snapshots.is_empty());
        assert_eq!(*cursor_c, 69);
        assert_eq!(*generated_g, 2);
        assert_eq!(*pending_token, Some(201));
        assert_eq!(*rng_seed, 999);
        assert_eq!(history_tokens, &[200, 201]);
        let (lb2, fr2) = decode_restore_exts(&driver, ext);
        assert_eq!(lb2, Some((69, 3, [76, 77, 200])));
        assert!(
            fr2.is_none(),
            "stale handoff restore_plan must NOT be emitted on Truncate"
        );
        let step2 = sub2.step.as_ref().unwrap();
        assert_eq!(step2.members[0].input_source, InputSource::Tokens);
        assert!(step2.members[0].chained.is_none());
        assert_eq!(step2.tokens, vec![201]);

        // 3. Ops-only Truncate (step = None) clears journal.producer so the NEXT UseLastSampled step
        //    also uses InputSource::Tokens instead of a stale Chained predecessor!
        let t3 = driver.wire.next_ticket().unwrap();
        driver
            .submit(
                &local::SubmitBatch {
                    ticket: t3,
                    ops: vec![local::SlotOp::Truncate {
                        slot: 0,
                        position: 69,
                        prev_tokens: [77, 200, 201],
                        prev_count: 3,
                        rng_stream: 1001,
                    }],
                    step: None,
                },
                &ctxs2,
            )
            .unwrap();
        let _sub3 = rx.recv_timeout(Duration::from_secs(3)).unwrap();
        let t4 = driver.wire.next_ticket().unwrap();
        driver
            .submit(
                &local::SubmitBatch {
                    ticket: t4,
                    ops: vec![],
                    step: Some(local::StepBatch {
                        mode: ExecMode::Decode,
                        verify_width: None,
                        members: vec![local::StepMember {
                            slot: 0,
                            input_source: local::InputSource::UseLastSampled,
                            spec_width: 0,
                            position: 69,
                            flags: 0,
                            tokens_offset: 0,
                            tokens_len: 0,
                            ext_offset: 0,
                            ext_len: 0,
                        }],
                        tokens: vec![],
                        ext: vec![],
                    }),
                },
                &ctxs2,
            )
            .unwrap();
        let sub4 = rx.recv_timeout(Duration::from_secs(3)).unwrap();
        let step4 = sub4.step.as_ref().unwrap();
        assert_eq!(step4.members[0].input_source, InputSource::Tokens);
        assert!(step4.members[0].chained.is_none());
        assert_eq!(step4.tokens, vec![201]);

        // 4. Full-output rewind (keep = 0) on Consume: handoff = false, generated_g = 0,
        //    pending_token = None, history at position 67, NO stale checkpoint.
        let t5 = driver.wire.next_ticket().unwrap();
        let mut ctxs5 = HashMap::new();
        ctxs5.insert(
            0,
            Context {
                replay: Some(&replay),
                request: &req,
                epoch: 2,
                advance: Advance::Prefill {
                    rows: 1,
                    sample: true,
                },
                role: ExecutionRole::Consume,
                protected: 64,
                history: &[],
                restore_plan: Some(&handoff_plan),
            },
        );
        driver
            .submit(
                &local::SubmitBatch {
                    ticket: t5,
                    ops: vec![local::SlotOp::Truncate {
                        slot: 0,
                        position: 67,
                        prev_tokens: [74, 75, 76],
                        prev_count: 3,
                        rng_stream: 2002,
                    }],
                    step: None,
                },
                &ctxs5,
            )
            .unwrap();
        let sub5 = rx.recv_timeout(Duration::from_secs(3)).unwrap();
        let SlotOp::Restore {
            handoff,
            snapshots,
            cursor_c,
            generated_g,
            pending_token,
            history_tokens,
            ext,
            ..
        } = &sub5.ops[0]
        else {
            panic!("expected Restore op");
        };
        assert!(!*handoff);
        assert!(snapshots.is_empty());
        assert_eq!(*cursor_c, 67);
        assert_eq!(*generated_g, 0);
        assert_eq!(*pending_token, None);
        assert!(history_tokens.is_empty());
        let (lb5, fr5) = decode_restore_exts(&driver, ext);
        assert_eq!(lb5, Some((67, 3, [74, 75, 76])));
        assert!(fr5.is_none());

        let _ = driver.wire.shutdown(false);
        worker.join().unwrap();
    }

    #[test]
    fn admission_snapshotless_truncate_preserves_matching_restore_plan() {
        let (mut driver, rx, worker) = open_capture_driver();
        let replay = TestReplay;
        let prompt: Vec<u32> = (10..202).collect(); // len = 192
        let req = Request {
            id: 43,
            tokens: prompt,
            media: vec![],
            sampling: SamplingParams::default(),
            max_new_tokens: 16,
            priority: 0,
            tenant: b"t".to_vec(),
            extra: vec![],
            top_logprobs: None,
            output: Arc::new(NoopOutput),
        };
        let policy = fixture_policy(&driver);
        let plan = plan_restore(&policy, 192, 128, &[], &[]);
        assert!(!plan.is_handoff && plan.frontier.is_none() && plan.cursor == 64);

        let t1 = driver.wire.next_ticket().unwrap();
        let mut ctxs = HashMap::new();
        ctxs.insert(
            0,
            Context {
                replay: Some(&replay),
                request: &req,
                epoch: 0,
                advance: Advance::Prefill {
                    rows: 128,
                    sample: true,
                },
                role: ExecutionRole::Generate,
                protected: 128,
                history: &[],
                restore_plan: Some(&plan),
            },
        );
        driver
            .submit(
                &local::SubmitBatch {
                    ticket: t1,
                    ops: vec![
                        local::SlotOp::Acquire {
                            slot: 0,
                            sampling: req.sampling.clone(),
                            max_new_tokens: req.max_new_tokens,
                            extra: vec![],
                        },
                        local::SlotOp::Truncate {
                            slot: 0,
                            position: 64,
                            prev_tokens: [71, 72, 73],
                            prev_count: 3,
                            rng_stream: 0,
                        },
                    ],
                    step: None,
                },
                &ctxs,
            )
            .unwrap();
        let sub = rx.recv_timeout(Duration::from_secs(3)).unwrap();
        let SlotOp::Restore {
            handoff,
            snapshots,
            cursor_c,
            ext,
            ..
        } = &sub.ops[1]
        else {
            panic!("expected Restore op");
        };
        assert!(!*handoff);
        assert!(snapshots.is_empty());
        assert_eq!(*cursor_c, 64);
        let (lb, fr) = decode_restore_exts(&driver, ext);
        assert_eq!(lb, Some((64, 3, [71, 72, 73])));
        assert_eq!(fr, Some((false, 64, 128)));

        let _ = driver.wire.shutdown(false);
        worker.join().unwrap();
    }
}
