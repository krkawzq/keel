//! Negotiation and preparation run on the launch worker. Only the ring journal
//! and the readiness descriptor move to the reactor.
use crate::{Domain, KvPool, KvPoolError, KvPoolSpec, Layouts, LocalCache, journal::Journal};
use keel_engine_protocol::*;
use keel_transport::Fabric;
use std::{
    os::fd::{AsRawFd, OwnedFd, RawFd},
    sync::Arc,
};

#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub enum RestartMode {
    #[default]
    Disabled,
    FenceOnly,
    Negotiated,
    Reattach,
}

pub struct SessionDriver {
    pub(crate) wire: EngineClient,
    before_prepare: Option<std::sync::mpsc::Sender<()>>,
    pub(crate) plan: Plan,
    caps: Option<Capabilities>,
    pub(crate) journal: Journal,
    pub(crate) component_handles: std::collections::HashMap<BufferId, crate::AuxBufferHandle>,
    pub(crate) bound: Vec<(RegionId, u32)>,
    pub(crate) mapping_owners: Vec<keel_transport::Region>,
    pub(crate) buffers: Vec<(BufferId, u32)>,
    pub(crate) pinned: std::collections::HashMap<BufferId, (AuxBufferAttach, Arc<OwnedFd>)>,
    pub(crate) budget: Option<(crate::PollBudget, std::time::Instant)>,
    pub(crate) events: Vec<RingEvent>,
}
impl keel_constraints::runtime::AuxPort for SessionDriver {
    fn next_ticket(&mut self) -> Result<Ticket, SubmitError> {
        self.wire.next_ticket()
    }

    fn submit_command(&mut self, command: &RingCommand) -> Result<(), SubmitError> {
        self.wire.submit_command(command)
    }

    fn aux_capacity(&self) -> usize {
        self.plan
            .limits
            .max_aux_tasks
            .min(self.plan.aux.max_concurrency) as usize
    }
}

impl std::ops::Deref for SessionDriver {
    type Target = EngineClient;
    fn deref(&self) -> &EngineClient {
        &self.wire
    }
}
impl std::ops::DerefMut for SessionDriver {
    fn deref_mut(&mut self) -> &mut EngineClient {
        &mut self.wire
    }
}

fn invalid(msg: &str) -> OpenError {
    OpenError::Invalid(msg.into())
}

/// Use the core codecs for standard records. For adapter-defined alternatives,
/// prefer offer order and leave final compatibility checks to the adapter.
fn select_extensions(offer: &Offer) -> Result<Vec<ExtensionDescriptor>, OpenError> {
    let core = std_extension_descriptors();
    let offered: std::collections::HashSet<_> = offer.extensions.iter().collect();
    let mut occupied = std::collections::HashMap::new();
    let mut selected = Vec::new();
    for d in &offer.extensions {
        if d.namespace == "std"
            && let Some(canonical) = core.iter().find(|c| {
                c.name == d.name
                    && c.scope == d.scope
                    && (d.direction == c.direction
                        || d.direction == ExtensionDirection::Bidirectional)
            })
            && d != canonical
        {
            if !offered.contains(canonical) {
                return Err(invalid(&format!("incompatible std.{} descriptor", d.name)));
            }
            continue;
        }
        let mask = match d.direction {
            ExtensionDirection::NodeToEngine => 1,
            ExtensionDirection::EngineToNode => 2,
            ExtensionDirection::Bidirectional => 3,
        };
        let used = occupied
            .entry((&d.namespace, &d.name, d.scope))
            .or_insert(0);
        if *used & mask == 0 {
            *used |= mask;
            selected.push(d.clone());
        }
    }
    Ok(selected)
}

pub fn select_plan(
    o: &Offer,
    owner: SchedulerOwner,
    restart: RestartMode,
) -> Result<Plan, OpenError> {
    select_matching(o, owner, restart, |_| true)
}

impl KvPoolSpec {
    fn requires_direct(&self, owner: SchedulerOwner) -> bool {
        owner == SchedulerOwner::Step
            && matches!(
                self.backing,
                crate::KvBacking::CudaDevice {
                    gpu_direct_rdma: true
                }
            )
    }

    fn supports_direct(&self, backing: &BackingSpec, offer: &Offer, layouts: &Layouts) -> bool {
        backing.ownership == BackingOwnership::NodeAllocation
            && backing.handle_kinds.contains(&RegionHandleKind::CudaVmmFd)
            && offer
                .kv_kinds
                .iter()
                .flat_map(|kind| &kind.ranks)
                .all(|rank| {
                    backing
                        .handle_kinds
                        .contains(&self.backing.for_rank(rank, layouts).handle())
                })
    }

    fn direct_error() -> OpenError {
        OpenError::Unsupported("managed GPUDirect KV requires NodeAllocation with CudaVmmFd".into())
    }

    pub(crate) fn check_plan(
        &self,
        offer: &Offer,
        plan: &Plan,
        layouts: &Layouts,
    ) -> Result<(), OpenError> {
        let owner = plan.execution.owner();
        if self.requires_direct(owner) {
            if !self.supports_direct(&plan.backing, offer, layouts) {
                return Err(Self::direct_error());
            }
            for rank in offer.kv_kinds.iter().flat_map(|kind| &kind.ranks) {
                let handle = self.backing.for_rank(rank, layouts).handle();
                if !offer
                    .memory
                    .ranks
                    .iter()
                    .any(|m| m.rank == rank.rank && m.handle_kinds.contains(&handle))
                {
                    return Err(OpenError::Unsupported(format!(
                        "rank {} lacks required handle {handle:?}",
                        rank.rank
                    )));
                }
            }
            for rank in &offer.memory.ranks {
                if !rank.supports_gpudirect {
                    return Err(OpenError::Unsupported(format!(
                        "rank {} lacks GPUDirect support",
                        rank.rank
                    )));
                }
            }
        }
        Ok(())
    }

    /// Select a plan before sending Select. The node must register the original
    /// CUDA mapping because the engine's IPC alias can have different DMA rights.
    pub fn select_plan(
        &self,
        offer: &Offer,
        owner: SchedulerOwner,
        restart: RestartMode,
        layouts: &Layouts,
    ) -> Result<Plan, OpenError> {
        if !self.requires_direct(owner) {
            return select_plan(offer, owner, restart);
        }
        let supports = |b: &BackingSpec| self.supports_direct(b, offer, layouts);
        if !offer.backing_options.iter().any(supports) {
            return Err(Self::direct_error());
        }
        let plan = select_matching(offer, owner, restart, supports)?;
        self.check_plan(offer, &plan, layouts)?;
        Ok(plan)
    }
}

fn select_matching(
    o: &Offer,
    owner: SchedulerOwner,
    restart: RestartMode,
    accepts: impl Fn(&BackingSpec) -> bool,
) -> Result<Plan, OpenError> {
    for execution in &o.execution_options {
        if execution.owner() != owner {
            continue;
        }
        for cache in &o.cache_options {
            for backing in &o.backing_options {
                if !accepts(backing)
                    || (restart == RestartMode::Reattach
                        && backing.ownership != BackingOwnership::NodeAllocation)
                {
                    continue;
                }
                let mut routes: Vec<_> = o.movement_options.iter().collect();
                if cache.supports_handoff
                    && o.roles
                        .iter()
                        .any(|r| matches!(r, ExecutionRole::Produce | ExecutionRole::Consume))
                {
                    routes.sort_by_key(|m| !m.live_handoff);
                }
                for movement in routes {
                    if validate_legal_combination(
                        owner,
                        cache.authority,
                        backing.ownership,
                        &movement.kind,
                    )
                    .is_err()
                    {
                        continue;
                    }
                    let preserve = restart == RestartMode::Reattach
                        || (restart == RestartMode::Negotiated
                            && backing.ownership == BackingOwnership::NodeAllocation);
                    let p = Plan {
                        identity: o.identity.clone(),
                        execution: execution.clone(),
                        roles: o.roles.clone(),
                        cache: cache.clone(),
                        backing: backing.clone(),
                        movement: movement.clone(),
                        generation: o.generation.clone(),
                        aux: o.aux.clone(),
                        limits: o.limits,
                        extensions: select_extensions(o)?,
                        resources: ResourcesSpec {
                            strict_graph_capture: false,
                            allow_eager_fallback_shapes: vec![],
                            requires_kv_preservation: preserve,
                            reserved_private_peak_bytes: 0,
                        },
                    };
                    p.validate(o)?;
                    return Ok(p);
                }
            }
        }
    }
    Err(OpenError::Unsupported(format!(
        "no legal {owner:?} configuration"
    )))
}

fn projection(o: &Offer, p: &Plan) -> Option<Capabilities> {
    let ExecutionSpec::Step(x) = &p.execution else {
        return None;
    };
    let mut features = vec![crate::planning::MIXED_INPUT_SOURCE_V1.into()];
    if x.device_cursor_resolution {
        features.push("lookahead_decode".into());
    }
    let mut late_tail = None;
    for d in &p.extensions {
        if d.namespace.starts_with("vendor.")
            && d.direction != ExtensionDirection::EngineToNode
            && matches!(d.scope, ExtensionScope::Step | ExtensionScope::Restore)
        {
            let feature = format!("{}.{}", d.namespace, d.name);
            if feature == "vendor.keel.constraint_early_prefill"
                && d != &crate::sched::step_marker("constraint_early_prefill")
            {
                continue;
            }
            if feature == "vendor.keel.prefill_depth2"
                && (d != &crate::sched::step_marker("prefill_depth2")
                    || x.max_tickets.min(p.limits.max_unretired_tickets) < 2)
            {
                continue;
            }
            if let Some(rows) = feature.strip_prefix("vendor.keel.prefill_late_tail_") {
                let rows = rows.parse::<u32>().ok()?;
                if rows == 0
                    || late_tail.is_some()
                    || d != &crate::sched::step_marker(&format!("prefill_late_tail_{rows}"))
                {
                    return None;
                }
                late_tail = Some(rows);
            }
            if feature == keel_engine_protocol::ADAPTIVE_VERIFY_VW_FEATURE
                && (d != &crate::sched::step_marker("adaptive_verify_vw")
                    || !x.modes.contains(&ExecMode::SpecVerify)
                    || !matches!(x.speculation, SpeculationSupport::SplitDraftVerify { .. }))
            {
                continue;
            }
            if feature == crate::sched::SPEC_BUDGET_TRUNCATION
                && d != &crate::sched::spec_budget_marker()
            {
                continue;
            }
            if feature == crate::sched::SPEC_DEPTH2_DRAFT
                && (d != &crate::sched::spec_depth2_marker()
                    || !x.device_cursor_resolution
                    || x.max_chain_depth == 0
                    || x.max_tickets.min(p.limits.max_unretired_tickets) < 2
                    || !matches!(x.speculation, SpeculationSupport::SplitDraftVerify { .. }))
            {
                continue;
            }
            if feature == crate::sched::FUSED_SPEC_FAST
                && (d != &crate::sched::fused_spec_fast_marker()
                    || !x.device_cursor_resolution
                    || x.max_chain_depth == 0
                    || !x.modes.contains(&ExecMode::Decode)
                    || !matches!(x.speculation, SpeculationSupport::SplitDraftVerify { .. }))
            {
                continue;
            }
            if feature == "vendor.keel.host_verify"
                && d != &keel_engine_protocol::ext::host_verify_descriptor()
            {
                continue;
            }
            features.push(feature);
        }
    }
    if matches!(x.speculation, SpeculationSupport::Fused { .. }) {
        features.push("fused".into());
    }
    if x.supports_masked_padding {
        features.push(crate::planning::PADDED_STEP_BUCKETS_V1.into());
    }
    if p.aux.max_concurrency > 0 {
        features.push(crate::planning::VISION_BATCH_V1.into());
    }
    if p.aux.independent_execution {
        features.push(crate::planning::VISION_ASYNC_V1.into());
    }
    let width = match x.speculation {
        SpeculationSupport::None => 0,
        SpeculationSupport::Fused { max_width }
        | SpeculationSupport::SplitDraftVerify { max_width, .. } => max_width,
    };
    let i = &p.identity;
    let mut extensions = serde_json::json!({
        "handoff": i.handoff_fingerprint,
        "max_context_tokens": p.limits.max_context_tokens,
        "max_spec_tokens": width,
    });
    if let Some(limit) = x.max_host_verify_width {
        extensions["max_host_verify_width"] = limit.into();
    }
    if let Some(rows) = late_tail {
        extensions["late_tail"] = rows.into();
    }
    Some(Capabilities {
        scheduling: x.scheduling,
        // Cache replay may require reconstructing state from position zero.
        // A partial restart needs the adapter's explicit cut contract.
        replay: None,
        protocol_version: PROTOCOL_VERSION,
        engine_name: i.engine_name.clone(),
        build_id: i.build_id.clone(),
        model_id: i.model_id.clone(),
        cache_compat: i.prefix_fingerprint.clone(),
        vocab_size: i.vocab_size,
        page_tokens: x.page_tokens,
        max_seqs: p.limits.max_active_requests.min(x.max_members),
        max_batch_tokens: x.max_rows,
        max_queue_depth: x.max_tickets.min(p.limits.max_unretired_tickets),
        modes: x.modes.clone(),
        features,
        kv_kinds: o.kv_kinds.clone(),
        buckets: vec![],
        extensions,
    })
}

#[test]
fn managed_direct_selects_the_node_vmm_offer_before_binding() {
    let layouts = Layouts::default();
    let nonce = SessionId([85; 16]);
    let mut offer = keel_engine_mock::MockConfig::default().offer(nonce);
    let direct = BackingSpec {
        ownership: BackingOwnership::NodeAllocation,
        handle_kinds: vec![
            RegionHandleKind::SharedHostMemfd,
            RegionHandleKind::CudaVmmFd,
        ],
        supports_host_offload: true,
    };
    let mut host = direct.clone();
    host.handle_kinds = vec![RegionHandleKind::SharedHostMemfd];
    let mut export = direct.clone();
    export.ownership = BackingOwnership::EngineExport;
    offer.backing_options = vec![export.clone(), host, direct.clone()];
    for rank in &mut offer.memory.ranks {
        rank.handle_kinds.clone_from(&direct.handle_kinds);
        rank.supports_gpudirect = true;
    }
    offer.validate(nonce).unwrap();
    let spec = KvPoolSpec {
        backing: crate::KvBacking::CudaDevice {
            gpu_direct_rdma: true,
        },
        ..Default::default()
    };
    let owner = SchedulerOwner::Step;
    let generic = KvPoolSpec::default()
        .select_plan(&offer, owner, RestartMode::Negotiated, &layouts)
        .unwrap();
    assert_eq!(generic.backing, export);
    assert!(spec.check_plan(&offer, &generic, &layouts).is_err());
    for restart in [
        RestartMode::Disabled,
        RestartMode::Negotiated,
        RestartMode::Reattach,
    ] {
        let selected = spec.select_plan(&offer, owner, restart, &layouts).unwrap();
        assert_eq!(selected.backing, direct);
        assert_eq!(
            selected.resources.requires_kv_preservation,
            restart != RestartMode::Disabled
        );
    }
    let mixed = Layouts::default();
    mixed
        .register_packings([(
            offer.kv_kinds[0].ranks[0].packing.clone(),
            crate::KvPacking::new(crate::PackingBacking::Host),
        )])
        .unwrap();
    let mut cuda_only = direct.clone();
    cuda_only.handle_kinds = vec![RegionHandleKind::CudaVmmFd];
    offer.backing_options.insert(0, cuda_only);
    let selected = spec
        .select_plan(&offer, owner, RestartMode::Negotiated, &mixed)
        .unwrap();
    assert_eq!(selected.backing, direct);
    offer.memory.ranks[0]
        .handle_kinds
        .retain(|h| *h != RegionHandleKind::SharedHostMemfd);
    assert!(spec.check_plan(&offer, &selected, &mixed).is_err());
    offer.memory.ranks[0]
        .handle_kinds
        .clone_from(&direct.handle_kinds);
    offer.backing_options.remove(0);
    offer.backing_options.reverse();
    let replacement =
        select_matching(&offer, owner, RestartMode::Reattach, |b| b == &direct).unwrap();
    assert_eq!(replacement.backing, direct);
    offer.memory.ranks[0].supports_gpudirect = false;
    assert!(spec.check_plan(&offer, &replacement, &layouts).is_err());
    offer.memory.ranks[0].supports_gpudirect = true;
    offer.backing_options.retain(|b| b != &direct);
    let err = spec
        .select_plan(&offer, owner, RestartMode::Negotiated, &layouts)
        .unwrap_err();
    assert!(matches!(err, OpenError::Unsupported(reason) if reason.contains("NodeAllocation")));
    assert!(select_matching(&offer, owner, RestartMode::Reattach, |b| b == &direct).is_err());
}

#[test]
fn leased_request_preserves_engine_export_ownership() {
    let offer = keel_engine_mock::MockConfig {
        request_mode: true,
        export_slots: Some(16),
        ..Default::default()
    }
    .offer(SessionId([86; 16]));
    let spec = KvPoolSpec {
        backing: crate::KvBacking::CudaDevice {
            gpu_direct_rdma: true,
        },
        ..Default::default()
    };
    let plan = spec
        .select_plan(
            &offer,
            SchedulerOwner::Request,
            RestartMode::Disabled,
            &Layouts::default(),
        )
        .unwrap();
    assert_eq!(plan.cache.authority, CacheAuthority::Leased);
    assert_eq!(plan.backing.ownership, BackingOwnership::EngineExport);
}

#[test]
fn default_plan_resolves_competing_schemas_before_assigning_ids() {
    let nonce = SessionId([9; 16]);
    let mut offer = keel_engine_mock::MockConfig::default().offer(nonce);
    let canonical = offer
        .extensions
        .iter()
        .find(|d| d.name == "penalties")
        .unwrap()
        .clone();
    let mut other = canonical.clone();
    other.schema_digest = sha256_hex(b"alternative");
    offer.extensions.insert(0, other.clone());
    let first = crate::sched::step_marker("example");
    let mut reverse = first.clone();
    reverse.direction = ExtensionDirection::EngineToNode;
    let mut both = first.clone();
    both.direction = ExtensionDirection::Bidirectional;
    offer
        .extensions
        .extend([first.clone(), reverse.clone(), both.clone()]);
    offer.validate(nonce).unwrap();
    let plan = select_plan(&offer, SchedulerOwner::Step, RestartMode::Disabled).unwrap();
    assert!(plan.extensions.contains(&canonical));
    assert!(!plan.extensions.contains(&other));
    assert!(plan.extensions.contains(&first));
    assert!(plan.extensions.contains(&reverse));
    assert!(!plan.extensions.contains(&both));
    offer.extensions.retain(|d| d != &canonical);
    assert!(select_plan(&offer, SchedulerOwner::Step, RestartMode::Disabled).is_err());
}

#[test]
fn prefill_markers_require_exact_schemas_and_two_tickets_for_overlap() {
    let offer = keel_engine_mock::MockConfig {
        max_queue_depth: 2,
        extensions: vec![
            crate::sched::step_marker("prefill_depth2"),
            crate::sched::step_marker("constraint_early_prefill"),
            crate::sched::step_marker("prefill_late_tail_128"),
        ],
        ..Default::default()
    }
    .offer(SessionId([1; 16]));
    let mut plan = select_plan(&offer, SchedulerOwner::Step, RestartMode::Negotiated).unwrap();
    let caps = projection(&offer, &plan).unwrap();
    assert!(caps.has_feature("vendor.keel.prefill_depth2"));
    assert!(caps.has_feature("vendor.keel.constraint_early_prefill"));
    plan.extensions
        .iter_mut()
        .find(|d| d.name == "constraint_early_prefill")
        .unwrap()
        .max_bytes = 1;
    assert!(
        !projection(&offer, &plan)
            .unwrap()
            .has_feature("vendor.keel.constraint_early_prefill")
    );
    assert_eq!(keel_scheduling::kv::effective_late_tail(&caps), 128);
    plan.limits.max_unretired_tickets = 1;
    assert!(
        !projection(&offer, &plan)
            .unwrap()
            .has_feature("vendor.keel.prefill_depth2")
    );
    plan.extensions
        .iter_mut()
        .find(|d| d.name == "prefill_late_tail_128")
        .unwrap()
        .max_bytes = 1;
    assert!(projection(&offer, &plan).is_none());
}

#[test]
fn depth2_draft_needs_device_resolution_and_ticket_capacity() {
    let offer = keel_engine_mock::MockConfig {
        max_queue_depth: 2,
        extensions: vec![crate::sched::spec_depth2_marker()],
        ..Default::default()
    }
    .offer(SessionId([1; 16]));
    let original = select_plan(&offer, SchedulerOwner::Step, RestartMode::Negotiated).unwrap();
    let enabled = |plan: &Plan| {
        projection(&offer, plan)
            .unwrap()
            .has_feature(crate::sched::SPEC_DEPTH2_DRAFT)
    };
    assert!(enabled(&original));
    for (device, depth, tickets, limit) in [
        (false, 1, 2, 2),
        (true, 0, 2, 2),
        (true, 1, 1, 2),
        (true, 1, 2, 1),
    ] {
        let mut plan = original.clone();
        let ExecutionSpec::Step(step) = &mut plan.execution else {
            unreachable!()
        };
        step.device_cursor_resolution = device;
        step.max_chain_depth = depth;
        step.max_tickets = tickets;
        plan.limits.max_unretired_tickets = limit;
        assert!(!enabled(&plan));
    }
}

#[test]
fn adaptive_flags_require_the_negotiated_step_schema() {
    let mut marker = crate::sched::step_marker("adaptive_verify_vw");
    for valid in [true, false] {
        if !valid {
            marker.schema_digest = keel_engine_protocol::sha256_hex(b"other layout");
        }
        let offer = keel_engine_mock::MockConfig {
            extensions: vec![marker.clone()],
            ..Default::default()
        }
        .offer(SessionId([3; 16]));
        let plan = select_plan(&offer, SchedulerOwner::Step, RestartMode::Negotiated).unwrap();
        assert_eq!(
            projection(&offer, &plan)
                .unwrap()
                .has_feature(keel_engine_protocol::ADAPTIVE_VERIFY_VW_FEATURE),
            valid
        );
    }
}

#[test]
fn fused_spec_fast_requires_exact_schema_decode_mode_and_device_cursor() {
    let offer = keel_engine_mock::MockConfig {
        max_queue_depth: 2,
        extensions: vec![crate::sched::fused_spec_fast_marker()],
        ..Default::default()
    }
    .offer(SessionId([2; 16]));
    let original = select_plan(&offer, SchedulerOwner::Step, RestartMode::Negotiated).unwrap();
    let enabled = |plan: &Plan| {
        projection(&offer, plan)
            .unwrap()
            .has_feature(crate::sched::FUSED_SPEC_FAST)
    };
    assert!(enabled(&original));

    // Missing device cursor resolution or zero chain depth disables fused_spec_fast.
    for (device, depth) in [(false, 1), (true, 0)] {
        let mut plan = original.clone();
        let ExecutionSpec::Step(step) = &mut plan.execution else {
            unreachable!()
        };
        step.device_cursor_resolution = device;
        step.max_chain_depth = depth;
        assert!(!enabled(&plan));
    }
    // Missing Decode mode disables fused_spec_fast.
    let mut no_decode = original.clone();
    let ExecutionSpec::Step(step) = &mut no_decode.execution else {
        unreachable!()
    };
    step.modes.retain(|m| *m != ExecMode::Decode);
    assert!(!enabled(&no_decode));
}

impl SessionDriver {
    /// Negotiate and validate the selected plan before the engine commits to it.
    /// Callers may attach components before passing the driver to EngineSession::bind_selected.
    pub fn spawn_selected(
        cfg: SpawnConfig,
        owner: SchedulerOwner,
        restart: RestartMode,
        spec: &KvPoolSpec,
        layouts: &Layouts,
        validate: impl FnOnce(&Plan) -> Result<(), OpenError>,
    ) -> Result<Self, OpenError> {
        let wire = EngineClient::spawn(
            cfg,
            owner == SchedulerOwner::Request || restart != RestartMode::Disabled,
        )?;
        let plan = spec.select_plan(wire.offer(), owner, restart, layouts)?;
        validate(&plan)?;
        Self::select(wire, plan)
    }

    /// A retained workspace pins the backing contract across engine offers,
    /// including offers which reorder supported storage configurations.
    pub(crate) fn spawn_replacement(
        cfg: SpawnConfig,
        backing: &BackingSpec,
        spec: &KvPoolSpec,
        layouts: &Layouts,
    ) -> Result<Self, OpenError> {
        let wire = EngineClient::spawn(cfg, true)?;
        let plan = select_matching(
            wire.offer(),
            SchedulerOwner::Step,
            RestartMode::Reattach,
            |b| b == backing,
        )?;
        spec.check_plan(wire.offer(), &plan, layouts)?;
        Self::select(wire, plan)
    }

    pub fn spawn(cfg: SpawnConfig) -> Result<Self, OpenError> {
        Self::step(EngineClient::spawn(cfg, false)?)
    }
    pub fn spawn_supervised(cfg: SpawnConfig) -> Result<Self, OpenError> {
        Self::step(EngineClient::spawn(cfg, true)?)
    }
    pub fn connect(
        path: impl AsRef<std::path::Path>,
        cfg: ClientConfig,
    ) -> Result<Self, OpenError> {
        Self::step(EngineClient::connect(path, cfg)?)
    }
    pub fn step(wire: EngineClient) -> Result<Self, OpenError> {
        let plan = select_plan(wire.offer(), SchedulerOwner::Step, RestartMode::Negotiated)?;
        Self::select(wire, plan)
    }
    pub fn select(mut wire: EngineClient, plan: Plan) -> Result<Self, OpenError> {
        let o = wire.offer();
        let caps = projection(o, &plan);
        if let Some(c) = &caps {
            c.validate()?;
        } else if matches!(plan.execution, ExecutionSpec::Step(_)) {
            return Err(invalid("invalid or conflicting Prefill tail markers"));
        }
        wire.select(1, plan.clone())?;
        wire.attach_rings()?;
        Ok(Self {
            wire,
            plan,
            caps,
            journal: Journal::default(),
            component_handles: Default::default(),
            bound: vec![],
            mapping_owners: vec![],
            buffers: vec![],
            pinned: Default::default(),
            budget: None,
            events: vec![],
            before_prepare: None,
        })
    }
    pub fn capabilities(&self) -> &Capabilities {
        self.caps.as_ref().expect("step scheduling projection")
    }
    pub fn step_capabilities(&self) -> Option<&Capabilities> {
        self.caps.as_ref()
    }
    pub(crate) fn can_drive(&self) -> bool {
        self.budget
            .is_none_or(|(b, start)| b.bytes > 0 && b.records > 0 && start.elapsed() < b.elapsed)
    }
    pub(crate) fn account(&mut self, n: usize) {
        if let Some((b, _)) = &mut self.budget {
            b.bytes = b.bytes.saturating_sub(n);
            b.records = b.records.saturating_sub(1);
        }
    }
    pub fn registration(&self) -> &Registration {
        &self
            .wire
            .ready_receipt()
            .expect("activated session")
            .registration
    }
    pub fn reattach_allowed(&self) -> bool {
        self.plan.resources.requires_kv_preservation && self.supervised_config().is_some()
    }
    pub fn ext_call(
        &mut self,
        name: &str,
        value: serde_json::Value,
        fds: &[RawFd],
    ) -> Result<(serde_json::Value, Vec<OwnedFd>), OpenError> {
        let mut candidates = self
            .plan
            .extensions
            .iter()
            .filter(|d| d.name == name && d.scope == ExtensionScope::Control);
        let schema = candidates
            .next()
            .ok_or_else(|| invalid("missing control schema"))?;
        if candidates.next().is_some() {
            return Err(invalid("ambiguous control extension"));
        }
        let id = self
            .extensions()
            .lookup(&schema.namespace, name, schema.scope, schema.direction)
            .ok_or_else(|| invalid("unregistered control schema"))?;
        self.wire.ext_call(id, value, fds)
    }
    pub fn attach_buffer(
        &mut self,
        spec: AuxBufferAttach,
        fd: std::os::fd::BorrowedFd<'_>,
    ) -> Result<(), OpenError> {
        let key = (spec.buffer_id, spec.generation);
        if spec.generation == 0
            || spec.byte_len == 0
            || self.pinned.contains_key(&spec.buffer_id)
            || !spec.access.is_valid()
        {
            return Err(invalid("invalid or duplicate buffer grant"));
        }
        let owned = Arc::new(fd.try_clone_to_owned()?);
        // Validate the sealed size and permissions before transferring this descriptor.
        let size = usize::try_from(spec.byte_len).map_err(|_| invalid("buffer length overflow"))?;
        let seals = unsafe { libc::fcntl(fd.as_raw_fd(), libc::F_GET_SEALS) };
        if seals < 0 || seals & libc::F_SEAL_GROW == 0 {
            return Err(invalid("unsealed shared buffer"));
        }
        if spec.access.write {
            drop(SharedMapping::map(&owned, size, true)?);
        } else {
            drop(SharedMapping::map_readonly(&owned, size, true)?);
        }
        self.wire.attach_buffer(spec.clone(), fd)?;
        self.buffers.push(key);
        self.pinned.insert(key.0, (spec, owned));
        Ok(())
    }
    pub fn detach_buffer(&mut self, id: BufferId) -> Result<(), OpenError> {
        if self.in_flight_total() != 0 || self.wire.has_pending_tickets() {
            return Err(invalid("buffer readers not drained"));
        }
        let i = self
            .buffers
            .iter()
            .position(|b| b.0 == id)
            .ok_or_else(|| invalid("unbound buffer"))?;
        self.wire.detach_buffer(id, self.buffers[i].1)?;
        self.buffers.remove(i);
        self.pinned.remove(&id);
        Ok(())
    }
    pub(crate) fn rollback(&mut self) {
        for (id, g) in self.buffers.drain(..).rev() {
            let _ = self.wire.detach_buffer(id, g);
        }
        self.pinned.clear();
        for (id, g) in self.bound.drain(..).rev() {
            if self.wire.unbind_region(id, g).is_err() {
                let _ = self.wire.shutdown(false);
                break;
            }
        }
        while self.mapping_owners.pop().is_some() {}
    }
    pub fn shutdown(&mut self, drain: bool) -> Result<(), OpenError> {
        if !self.is_lost() && self.in_flight_total() == 0 && !self.wire.has_pending_tickets() {
            self.rollback();
        }
        self.wire.shutdown(drain)
    }
    pub fn shutdown_fenced(&mut self, drain: bool) -> Result<(), OpenError> {
        let pid = self
            .child_id()
            .filter(|_| self.supervised_config().is_some())
            .ok_or_else(|| invalid("no supervised process group"))? as i32;
        if !drain {
            self.wire.abort_supervised()?;
        } else {
            self.shutdown(true)?;
        }
        // The leader has been reaped. A numeric group ID can be reused,
        // so only query existence and keep mappings fenced on uncertainty.
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
        while std::time::Instant::now() < deadline {
            // SAFETY: signal zero only probes whether the group still exists.
            if unsafe { libc::kill(-pid, 0) } < 0
                && std::io::Error::last_os_error().raw_os_error() == Some(libc::ESRCH)
            {
                return Ok(());
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        Err(invalid("process group exit unconfirmed"))
    }
    /// Signal once after validation and materialization, before Prepare.
    /// Dropping a failed session disconnects the receiver.
    pub fn notify_before_prepare(&mut self, ready: std::sync::mpsc::Sender<()>) {
        self.before_prepare = Some(ready);
    }

    pub(crate) fn activate_bound(
        &mut self,
        purpose: PreparePurpose,
        bindings: &[RegionBinding],
        reserve: u64,
    ) -> Result<(), OpenError> {
        if self.plan.backing.ownership != BackingOwnership::Internal {
            validate_state_bindings(&self.offer().kv_kinds, bindings)?;
        }
        validate_non_overlapping_views(bindings)?;
        let digest = compute_binding_digest(bindings);
        if let Some(ready) = self.before_prepare.take() {
            let _ = ready.send(());
        }
        let receipt = self.wire.prepare(purpose, digest)?;
        let p = &self.plan;
        if !limits_within(receipt.effective_limits, p.limits)
            || receipt.effective_limits.max_active_requests == 0
            || matches!(p.execution, ExecutionSpec::Step(_))
                && receipt.effective_limits.max_unretired_tickets == 0
        {
            return Err(invalid("unagreed effective limits"));
        }
        let reserve = reserve
            .checked_add(p.resources.reserved_private_peak_bytes)
            .ok_or_else(|| invalid("private headroom overflow"))?;
        for r in &receipt.rank_receipts {
            let mapped = bindings
                .iter()
                .filter(|b| b.rank == r.rank)
                .try_fold(0u64, |n, b| n.checked_add(b.backing_extent))
                .ok_or_else(|| invalid("rank mapped bytes overflow"))?;
            let uuid = self
                .offer()
                .memory
                .ranks
                .iter()
                .find(|m| m.rank == r.rank)
                .and_then(|m| m.gpu_uuid);
            if r.gpu_uuid != uuid
                || mapped != r.mapped_region_bytes
                || r.post_prepare_free_bytes < reserve
                || receipt.captured_shapes.as_ref().is_some_and(|shapes| {
                    shapes
                        .iter()
                        .any(|s| !r.captured_shapes.as_ref().is_some_and(|v| v.contains(s)))
                })
            {
                return Err(OpenError::Invalid(format!(
                    "Prepare rank {} device {uuid:?}: expected {mapped} mapped bytes, reserve {reserve}, receipt {r:?}",
                    r.rank
                )));
            }
        }
        let expected = Registration {
            identity: p.identity.clone(),
            execution: p.execution.clone(),
            roles: p.roles.clone(),
            cache: p.cache.clone(),
            backing: p.backing.ownership,
            movement: p.movement.clone(),
            generation: p.generation.clone(),
            aux: p.aux.clone(),
            limits: receipt.effective_limits,
            kv_kinds: if p.backing.ownership == BackingOwnership::Internal {
                vec![]
            } else {
                self.offer().kv_kinds.clone()
            },
            captured_shapes: receipt.captured_shapes,
        };
        let ready = self.wire.activate()?;
        if ready.registration != expected {
            return Err(invalid("Ready differs from accepted Plan or Prepared"));
        }
        if let Some(c) = &mut self.caps {
            c.max_seqs = c.max_seqs.min(expected.limits.max_active_requests);
            c.max_queue_depth = c.max_queue_depth.min(expected.limits.max_unretired_tickets);
            c.extensions["max_context_tokens"] = expected.limits.max_context_tokens.into();
            for s in expected.captured_shapes.iter().flatten() {
                c.buckets.push(StepBucket {
                    mode: s.mode,
                    rows: vec![s.token_rows],
                    contexts: vec![s.context_class],
                });
            }
        }
        if !matches!(self.health()?, (true, SessionState::Active, _)) {
            return Err(invalid("not healthy after Activate"));
        }
        Ok(())
    }
}

pub struct EngineSession {
    pub client: SessionDriver,
    pub kv_pool: Option<KvPool>,
    pub cache: Option<Arc<LocalCache>>,
    pub slots_per_kind: Vec<u32>,
    pub leased: Option<crate::LeasedRegions>,
}
impl EngineSession {
    pub fn launch(
        spawn: SpawnConfig,
        owner: SchedulerOwner,
        restart: RestartMode,
        fabric: &Arc<Fabric>,
        layouts: &Arc<Layouts>,
        cache: Option<Arc<LocalCache>>,
        spec: &KvPoolSpec,
    ) -> Result<Self, KvPoolError> {
        let driver =
            SessionDriver::spawn_selected(spawn, owner, restart, spec, layouts, |_| Ok(()))?;
        Self::bind_selected(driver, fabric, layouts, cache, spec, &[])
    }
    pub fn into_step(
        self,
        fabric: Arc<Fabric>,
        layouts: Arc<Layouts>,
        policy: Box<dyn crate::BatchPolicy>,
        config: crate::ReplicaConfig,
    ) -> Result<crate::StepReplica, crate::ReplicaError> {
        let pool = self
            .kv_pool
            .ok_or(crate::ReplicaError::Invalid("missing managed pool"))?;
        let cache = self
            .cache
            .ok_or(crate::ReplicaError::Invalid("missing local cache"))?;
        let replica =
            crate::Replica::open(self.client, pool, cache, fabric, layouts, policy, config)?;
        crate::StepReplica::new(replica)
    }

    pub fn bind(
        wire: EngineClient,
        plan: Plan,
        fabric: &Arc<Fabric>,
        layouts: &Arc<Layouts>,
        cache: Option<Arc<LocalCache>>,
        spec: &KvPoolSpec,
    ) -> Result<Self, KvPoolError> {
        Self::bind_with_buffers(wire, plan, fabric, layouts, cache, spec, &[])
    }
    pub fn bind_with_buffers(
        wire: EngineClient,
        plan: Plan,
        fabric: &Arc<Fabric>,
        layouts: &Arc<Layouts>,
        cache: Option<Arc<LocalCache>>,
        spec: &KvPoolSpec,
        buffers: &[(AuxBufferAttach, Arc<OwnedFd>)],
    ) -> Result<Self, KvPoolError> {
        spec.check_plan(wire.offer(), &plan, layouts)?;
        Self::bind_selected(
            SessionDriver::select(wire, plan)?,
            fabric,
            layouts,
            cache,
            spec,
            buffers,
        )
    }
    pub fn bind_selected(
        mut client: SessionDriver,
        fabric: &Arc<Fabric>,
        layouts: &Arc<Layouts>,
        cache: Option<Arc<LocalCache>>,
        spec: &KvPoolSpec,
        buffers: &[(AuxBufferAttach, Arc<OwnedFd>)],
    ) -> Result<Self, KvPoolError> {
        use std::os::fd::AsFd;
        if let Err(e) = spec.check_plan(client.offer(), &client.plan, layouts) {
            client.rollback();
            return Err(e.into());
        }
        for (meta, fd) in buffers {
            if let Err(e) = client.attach_buffer(meta.clone(), fd.as_fd()) {
                client.rollback();
                return Err(e.into());
            }
        }
        if client.plan.backing.ownership == BackingOwnership::Internal {
            if let Err(e) = client.activate_bound(PreparePurpose::Fresh, &[], 0) {
                client.rollback();
                return Err(e.into());
            }
            return Ok(Self {
                client,
                kv_pool: None,
                cache: None,
                slots_per_kind: vec![],
                leased: None,
            });
        }
        if client.plan.cache.authority == CacheAuthority::Leased {
            let leased = crate::kv_pool::LeasedRegions::bind(fabric, layouts, &mut client, spec)?;
            return Ok(Self {
                client,
                kv_pool: None,
                cache: None,
                slots_per_kind: vec![],
                leased: Some(leased),
            });
        }
        let cache =
            cache.unwrap_or_else(|| Arc::new(LocalCache::new(Domain::of(client.capabilities()))));
        let pool = KvPool::alloc_and_attach(fabric, cache.as_ref(), layouts, &mut client, spec)?;
        let slots_per_kind = client
            .offer()
            .kv_kinds
            .iter()
            .map(|k| match k.coverage {
                Coverage::EveryPage => pool.total_every_page_slots(),
                Coverage::Boundary => spec.boundary_slots,
                Coverage::Handoff => spec.handoff_slots,
            })
            .collect();
        Ok(Self {
            client,
            kv_pool: Some(pool),
            cache: Some(cache),
            slots_per_kind,
            leased: None,
        })
    }
}
