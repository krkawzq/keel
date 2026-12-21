//! A profile narrows the scheduling view while the selected plan and KV
//! bindings remain the authority for subsequent transitions.
use super::{ExecMode, OpenError, Replica};
use keel_engine_protocol::elastic::ProfileControl;
use keel_engine_protocol::{
    ExecutionRole, ExecutionSpec, Registration,
    elastic::{self, ResidentProfile},
};

/// Adapter-selected resident limits, in (token rows, members) order.
#[derive(Clone, Copy, Debug)]
pub struct ProfileSettings {
    pub prefill: (u32, u32),
    pub decode: (u32, u32),
    pub require_decode_graph: bool,
}

#[derive(Default)]
pub(super) struct Profiles {
    pub pending: Option<Transition>,
    pub hold_for_extent: bool,
    pub registration: Option<Registration>,
    pub restore: bool,
    pub identity: Option<([u8; 32], u64, u64)>,
    pub settings: Option<ProfileSettings>,
}

pub(super) struct Transition {
    decode: bool,
    current: Option<ResidentProfile>,
}

fn invalid() -> OpenError {
    OpenError::Invalid("inconsistent resident profile".into())
}

impl Replica {
    pub(super) fn check_profile_role(
        &self,
        produce: bool,
        consume: bool,
    ) -> Result<(), super::ReplicaError> {
        if let Some(reg) = self.profile_registration() {
            let role = match (produce, consume) {
                (true, false) => ExecutionRole::Produce,
                (false, true) => ExecutionRole::Consume,
                _ => return Err(super::ReplicaError::Invalid("expected a single P/D role")),
            };
            if !reg.roles.contains(&role) {
                return Err(super::ReplicaError::Invalid("inactive execution role"));
            }
        }
        Ok(())
    }

    pub fn profile_change_pending(&self) -> bool {
        self.profiles.pending.is_some()
    }

    pub fn needs_profile_restore(&self) -> bool {
        self.profiles.restore
    }

    pub fn supports_profiles(&self) -> bool {
        self.client
            .as_ref()
            .is_some_and(|c| elastic::binding(c.extensions(), "profile_activation").is_some())
    }

    /// Prepare physical storage without changing the scheduling or engine view.
    pub fn start_kv_expansion(
        &mut self,
        generation: u64,
        role: u64,
        epoch: u64,
    ) -> Result<(), OpenError> {
        self.kv_pool
            .start_expansion(
                self.fabric.clone(),
                generation,
                role,
                epoch,
                self.cache_notify.clone(),
                self.client.as_ref().ok_or_else(invalid)?,
            )
            .map_err(|e| OpenError::Invalid(e.to_string()))
    }

    fn set_extent_hold(&mut self, hold: bool) {
        // Retirement may consume the last completion wakeup of a live batch.
        if std::mem::replace(&mut self.profiles.hold_for_extent, hold) && !hold {
            self.cache_notify.notify();
        }
    }

    pub fn cancel_kv_expansion(&mut self) {
        self.set_extent_hold(false);
        self.kv_pool.cancel_expansion();
    }

    /// Carry an unpublished expansion across a Decode tier change on the same
    /// resident profile and engine session. Cancellation remains final.
    pub fn retarget_decode_expansion(&mut self, old: u64, new: u64, epoch: u64) {
        self.kv_pool.retarget_decode_expansion(old, new, epoch);
    }

    /// Retire producers at a step boundary. Resident sequences keep their
    /// existing page tables and do not need to finish generation.
    pub fn poll_kv_expansion(
        &mut self,
        role: u64,
        epoch: u64,
        mover: &crate::KvMover,
    ) -> Result<bool, OpenError> {
        if self.draining
            || self.dead.is_some()
            || self.recovery.in_progress()
            || self.profiles.pending.is_some()
            || self.profiles.restore
        {
            self.cancel_kv_expansion();
        }
        // Long-running auxiliary work must not hold unrelated Decode steps.
        let can_publish = mover.quiescent(self.kv_pool.layout_regions());
        let boundary = self.kv_pool.expansion_ready()
            && self.pending_cut.is_none()
            && self.pending_loads.is_empty()
            && self.chunked_loads.is_empty()
            && self.client.as_ref().is_some_and(|c| c.in_flight_aux() == 0)
            && !self
                .active
                .values()
                .any(|s| s.constraint_pending || s.held())
            && can_publish;
        let idle = boundary
            && self.in_flight.is_empty()
            && self.client.as_ref().is_some_and(|c| {
                c.in_flight_total() == 0
                    && !c.wire.has_pending_tickets()
                    && c.wire.control_deadline().is_none()
            })
            && self
                .active
                .values()
                .all(|s| !s.draft_queued && !s.verify_in_flight && s.in_flight == 0);
        let changed = self
            .kv_pool
            .poll_expansion(role, epoch, idle, can_publish, self.client.as_mut())
            .map_err(|e| OpenError::Invalid(e.to_string()))?;
        self.set_extent_hold(
            self.kv_pool.extent_mutating()
                || boundary
                    && self.kv_pool.expansion_ready()
                    && self
                        .client
                        .as_ref()
                        .is_some_and(|c| c.in_flight_total() > 0),
        );
        let Some(changed) = changed else {
            return Ok(false);
        };
        if changed.is_empty()
            || self.kv_pool.every_page_slots() == self.kv_pool.base_every_page_slots()
        {
            return Ok(false);
        }
        self.include_expanded_kinds(changed)?;
        Ok(true)
    }

    pub fn expand_kv_extent(&mut self, generation: u64) -> Result<(), OpenError> {
        let client = self.client.as_mut().ok_or_else(invalid)?;
        let changed = self
            .kv_pool
            .expand_ext(&self.fabric, client, generation)
            .map_err(|e| OpenError::Invalid(e.to_string()))?;
        self.include_expanded_kinds(changed)
    }

    fn include_expanded_kinds(
        &self,
        changed: Vec<(crate::planning::KindId, Vec<crate::RankPlace>)>,
    ) -> Result<(), OpenError> {
        if self.kv_pool.every_page_slots() == self.kv_pool.total_every_page_slots() {
            for (kind, _) in changed {
                let region = self.kv_pool.workspace().regions[kind.0 as usize];
                let g = self.cache.mapping_generation(region).ok_or_else(invalid)?;
                self.cache
                    .include_extent(region, g, true)
                    .ok_or_else(invalid)?;
            }
        }
        Ok(())
    }
    pub fn shrink_kv_extent(
        &mut self,
        mover: &crate::KvMover,
        generation: u64,
    ) -> Result<(), OpenError> {
        if !self.kv_pool.segmented() {
            return Ok(());
        }
        self.prepare_contraction(mover, generation)?;
        self.kv_pool
            .shrink_ext(
                &self.fabric,
                self.client.as_mut().ok_or_else(invalid)?,
                mover,
                generation,
            )
            .map_err(|e| OpenError::Invalid(e.to_string()))?;
        Ok(())
    }

    /// True means the caller must poll the existing extent lane before
    /// applying the role. A repeated, fully retired generation returns false.
    pub fn begin_kv_contraction(
        &mut self,
        mover: &crate::KvMover,
        generation: u64,
        role: u64,
        epoch: u64,
    ) -> Result<bool, OpenError> {
        if !self.kv_pool.segmented() {
            return Ok(false);
        }
        if generation == self.kv_pool.extent_generation()
            && self.kv_pool.every_page_slots() == self.kv_pool.base_every_page_slots()
            && !self.kv_pool.expansion_pending()
            && !self.kv_pool.binding_fenced()
        {
            return Ok(false);
        }
        self.prepare_contraction(mover, generation)?;
        self.kv_pool
            .begin_shrink(
                self.client.as_ref().ok_or_else(invalid)?,
                mover,
                generation,
                role,
                epoch,
            )
            .map_err(|e| OpenError::Invalid(e.to_string()))
    }

    fn prepare_contraction(
        &mut self,
        mover: &crate::KvMover,
        generation: u64,
    ) -> Result<(), OpenError> {
        // Closing the directory changes admission immediately. Reject stale
        // or conflicting owners before making that change, even for callers
        // that drive a Replica without a NodeMaster.
        if !self.quiescent()
            || self.kv_pool.binding_fenced()
            || generation < self.kv_pool.extent_generation()
            || (generation == self.kv_pool.extent_generation()
                && self.kv_pool.every_page_slots() != self.kv_pool.base_every_page_slots())
            || !mover.quiescent(self.kv_pool.layout_regions())
        {
            return Err(OpenError::Invalid("unsafe KV contraction".into()));
        }
        self.client.as_ref().ok_or_else(invalid)?;
        for kind in self
            .caps
            .kv_kinds
            .iter()
            .filter(|k| k.coverage == keel_engine_protocol::Coverage::EveryPage)
        {
            let region = self.kv_pool.workspace().regions[kind.id.0 as usize];
            let range = self.kv_pool.base_every_page_slots()..self.kv_pool.total_every_page_slots();
            let g = self
                .cache
                .exclude_extent(region, range)
                .ok_or_else(invalid)?;
            if !self.cache.extent_drained(region, g) {
                return Err(OpenError::Invalid("local KV extent in use".into()));
            }
        }
        Ok(())
    }
    /// Only startup may wait synchronously, before the replica joins a node.
    pub fn initialize_profiles(
        &mut self,
        decode: bool,
        prefill: (u32, u32),
        consume: (u32, u32),
        graph: bool,
    ) -> Result<(), OpenError> {
        self.profiles.settings = Some(ProfileSettings {
            prefill,
            decode: consume,
            require_decode_graph: graph,
        });
        if !self.start_profile_change(decode)? {
            return Err(invalid());
        }
        while !self.poll_profile_change()? {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        if decode && self.kv_pool.segmented() {
            self.expand_kv_extent(1)?;
        }
        Ok(())
    }

    /// False leaves the mutation lane free for component cleanup. Drive the
    /// replica normally and retry once its auxiliary tickets have retired.
    pub fn start_profile_change(&mut self, decode: bool) -> Result<bool, OpenError> {
        if !self.quiescent()
            || self.kv_pool.binding_fenced()
            || self.free_seq_slots() != self.caps.max_seqs
        {
            return Err(OpenError::Invalid(
                "profile change requires an idle replica".into(),
            ));
        }
        if !self
            .components
            .iter_mut()
            .all(|c| c.prepare_profile_change())
        {
            return Ok(false);
        }
        let client = self.client.as_mut().ok_or_else(invalid)?;
        client
            .wire
            .start_profile_control(ProfileControl::Profile {})?;
        self.profiles.pending = Some(Transition {
            decode,
            current: None,
        });
        Ok(true)
    }

    /// A remote Unapplied error preserves the published view. Any other
    /// failure requires a session fence before the node can accept work.
    pub fn poll_profile_change(&mut self) -> Result<bool, OpenError> {
        let mut pending = self.profiles.pending.take().ok_or_else(invalid)?;
        let result = self.advance_profile_change(&mut pending);
        match &result {
            Ok(false) => self.profiles.pending = Some(pending),
            Ok(true) | Err(OpenError::Remote(_)) => {}
            Err(_) => self.profiles.restore = true,
        }
        result
    }

    fn advance_profile_change(&mut self, pending: &mut Transition) -> Result<bool, OpenError> {
        if self.kv_pool.binding_fenced() {
            return Err(invalid());
        }
        let client = self.client.as_mut().ok_or_else(invalid)?;
        let Some(profile) = client.wire.poll_profile_control()? else {
            return Ok(false);
        };
        let decode = pending.decode;
        let role = if decode { "consume" } else { "produce" };
        let mut required_aux_ids: Vec<String> = self
            .components
            .iter()
            .filter_map(|c| {
                c.required_aux_id(client.capabilities(), decode)
                    .map(str::to_owned)
            })
            .collect();
        required_aux_ids.sort_unstable();
        required_aux_ids.dedup();
        if required_aux_ids.iter().any(String::is_empty) {
            return Err(invalid());
        }
        let mut reg = client.registration().clone();
        let graph = decode
            && self
                .profiles
                .settings
                .map(|s| s.require_decode_graph)
                .unwrap_or_else(|| {
                    reg.captured_shapes
                        .as_ref()
                        .is_some_and(|shapes| shapes.iter().any(|s| s.mode == ExecMode::Decode))
                });
        let ExecutionSpec::Step(step) = &mut reg.execution else {
            return Err(invalid());
        };
        let l = &profile.limits;
        let legal_shapes: std::collections::HashSet<_> = step
            .shapes
            .iter()
            .chain(reg.captured_shapes.iter().flatten())
            .collect();
        if profile.version != elastic::VERSION
            || profile.profile_generation == 0
            || profile.mapping_generation == 0
            || profile.replica == [0; 32]
            || profile.receipt == [0; 32]
            || profile.ready.is_empty()
            || l.batch_policy != "bounded"
            || !(1..=step.max_rows).contains(&l.rows)
            || !(1..=step.max_members).contains(&l.members)
            || l.context != u64::from(reg.limits.max_context_tokens)
            || !(1..=client.capabilities().max_queue_depth).contains(&l.tickets)
            || l.auxiliary > reg.limits.max_aux_tasks
            || l.modes.is_empty()
            || !l.modes.iter().all(|m| step.modes.contains(m))
            || !l.shapes.iter().all(|s| {
                l.modes.contains(&s.mode)
                    && legal_shapes.contains(s)
                    && s.member_count <= l.members
                    && s.token_rows <= l.rows
                    && s.context_class <= l.context
            })
        {
            return Err(invalid());
        }
        let limits = self
            .profiles
            .settings
            .map(|s| if decode { s.decode } else { s.prefill });
        let Some(current) = pending.current.as_ref() else {
            if self.profiles.registration.as_ref().is_some_and(|old| {
                let expected = if old.roles == [ExecutionRole::Consume] {
                    "consume"
                } else {
                    "produce"
                };
                profile.profile != expected
                    || !matches!(&old.execution, ExecutionSpec::Step(s)
                        if s.max_rows == l.rows && s.max_members == l.members
                        && s.modes == l.modes && s.max_tickets == l.tickets)
            }) || self.profiles.identity.is_some_and(|identity| {
                identity
                    != (
                        profile.replica,
                        profile.profile_generation,
                        profile.mapping_generation,
                    )
            }) {
                return Err(invalid());
            }
            client
                .wire
                .start_profile_control(ProfileControl::ReconfigureProfile {
                    role: if decode {
                        ExecutionRole::Consume
                    } else {
                        ExecutionRole::Produce
                    },
                    profile_generation: profile.profile_generation,
                    mapping_generation: profile.mapping_generation,
                    max_rows: limits.map(|l| l.0),
                    max_members: limits.map(|l| l.1),
                    require_graph: graph,
                    required_aux_ids,
                })?;
            pending.current = Some(profile);
            return Ok(false);
        };
        let ready = |key: &str| profile.ready.iter().any(|k| k == key);
        if current.replica != profile.replica
            || current.mapping_generation != profile.mapping_generation
            || current.profile_generation.checked_add(1) != Some(profile.profile_generation)
            || profile.profile != role
            || limits.is_some_and(|pair| pair != (l.rows, l.members))
            || !ready(if decode { "decode" } else { "text_prefill" })
            || (!required_aux_ids.is_empty()
                && (required_aux_ids.iter().any(|id| !ready(id))
                    || l.auxiliary == 0
                    || reg.aux.max_concurrency == 0))
            || (graph && !ready("decode_graph"))
            || !l.modes.contains(&if decode {
                ExecMode::Decode
            } else {
                ExecMode::Prefill
            })
            || !l.modes.iter().all(|m| {
                if decode {
                    matches!(
                        m,
                        ExecMode::Decode | ExecMode::SpecDraft | ExecMode::SpecVerify
                    )
                } else {
                    matches!(m, ExecMode::Prefill | ExecMode::ChunkedPrefill)
                }
            })
        {
            return Err(invalid());
        }

        step.max_rows = l.rows;
        step.max_members = l.members;
        step.max_tickets = l.tickets;
        step.modes = l.modes.clone();
        // Admissible shapes alone do not attest capture on every rank.
        // An empty shape list leaves the prepared inventory unrestricted.
        let allowed: std::collections::HashSet<_> = l.shapes.iter().collect();
        let mut shapes = reg.captured_shapes.take().unwrap_or_default();
        shapes.retain(|s| {
            (!decode || ready("decode_graph"))
                && l.modes.contains(&s.mode)
                && s.member_count > 0
                && s.member_count <= l.members.min(reg.limits.max_active_requests)
                && (1..=l.rows).contains(&s.token_rows)
                && s.context_class <= l.context
                && (allowed.is_empty() || allowed.contains(s))
        });
        if graph && !shapes.iter().any(|s| s.mode == ExecMode::Decode) {
            return Err(invalid());
        }
        step.shapes = shapes.clone();
        reg.captured_shapes = Some(shapes);
        reg.roles = vec![if decode {
            ExecutionRole::Consume
        } else {
            ExecutionRole::Produce
        }];
        reg.limits.max_aux_tasks = l.auxiliary;
        let mut caps = client.capabilities().clone();
        caps.replay = self.caps.replay.clone();
        caps.max_batch_tokens = l.rows;
        caps.max_seqs = l.members.min(reg.limits.max_active_requests);
        if caps.max_seqs == 0
            || limits.is_some_and(|(_, members)| members != caps.max_seqs)
            || !self.policy.valid_spec_schedule(caps.max_batch_tokens)
        {
            return Err(invalid());
        }
        caps.max_queue_depth = l.tickets;
        caps.modes = l.modes.clone();
        if required_aux_ids.is_empty() {
            caps.features
                .retain(|f| !crate::planning::AUXILIARY_FEATURES.contains(&f.as_str()));
            reg.aux.max_concurrency = 0;
            reg.aux.independent_execution = false;
        }
        let shapes = reg.captured_shapes.as_deref().unwrap_or_default();
        caps.buckets.retain(|b| l.modes.contains(&b.mode));
        crate::sched::project_graph_buckets(&mut caps, shapes);
        if decode && self.policy.spec_width_hint() > 0 {
            crate::sched::index_captured_spec(&mut caps, shapes);
        }
        caps.validate()?;
        for component in self.components.iter_mut() {
            component.on_profile_activated(&caps);
        }
        self.profiles.restore = false;
        self.profiles.identity = Some((
            profile.replica,
            profile.profile_generation,
            profile.mapping_generation,
        ));
        self.profiles.registration = Some(reg);
        self.free_slots = (0..caps.max_seqs).collect();
        self.caps = caps;
        self.policy.reset_spec_observations();
        self.last_verify_width = 0;
        self.accept_rate_ema_permille = 0;
        self.step_tpot_us = 0;
        Ok(true)
    }
}
