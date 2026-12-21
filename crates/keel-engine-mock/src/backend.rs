use super::*;
mod cuts;
use std::collections::{BTreeMap, HashSet};
pub(super) fn score_slice(cfg: &MockConfig, n: u32, tokens: &[u32]) -> Vec<ScoreEntry> {
    tokens
        .iter()
        .enumerate()
        .map(|(i, &t)| {
            cfg.script_scores
                .get(n as usize - tokens.len() + i)
                .cloned()
                .unwrap_or(ScoreEntry {
                    chosen_logprob: -0.25,
                    top_scores: vec![(t, -0.25)],
                })
        })
        .collect()
}
fn failure(e: impl ToString) -> StructuredFailure {
    StructuredFailure::new(
        FaultDomain::Memory,
        1,
        FaultScope::Session,
        false,
        MutationStatus::Unapplied,
        e.to_string(),
    )
}
fn sampling(s: &GenerationSpec) -> SamplingParams {
    SamplingParams {
        seed: s.seed,
        eos_token: s.eos_token_ids.first().copied(),
        stop_token_ids: s.stop_token_ids.clone(),
        temperature: s.temperature,
        top_p: s.top_p,
        top_k: s.top_k,
        ..Default::default()
    }
}

#[derive(Default)]
struct MockExtent {
    generation: u64,
    planes: BTreeMap<u32, OwnedFd>,
}

#[derive(Default)]
pub(super) struct Backend {
    plan: Option<Plan>,
    profile: Option<elastic::ResidentProfile>,
    media: HashSet<[u8; 16]>,
    pub(super) registry: ExtensionRegistry,
    cuts: HashMap<SlotRef, cuts::Barrier>,
    bindings: Vec<RegionBinding>,
    extents: HashMap<(u32, u32), MockExtent>,
    buffers: HashMap<(BufferId, u32), SharedMapping>,
    generations: HashMap<u32, u32>,
    gates: HashMap<u32, Gate>,
    last: HashMap<SlotRef, (Ticket, ChainResultKind, bool)>,
    streams: BTreeMap<StreamId, Native>,
    turns: std::collections::VecDeque<StreamId>,
    sequence: u64,
    frozen: HashMap<TransferId, Vec<u8>>,
    installed: HashMap<TransferId, Vec<u8>>,
    pressure: Option<PressureSample>,
}
impl Backend {
    pub(super) fn slot_ref(&self, slot: u32) -> SlotRef {
        SlotRef {
            slot,
            generation: self.generations.get(&slot).copied().unwrap_or(1),
        }
    }
}
struct Native {
    state: SlotState,
    gate: Option<Gate>,
    start: RequestStart,
    seq: u64,
    bytes: u64,
    score: bool,
    cancel: bool,
}

impl MockConfig {
    pub fn offer(&self, session_id: SessionId) -> Offer {
        let caps = self.capabilities();
        let internal = self.request_mode && self.export_slots.is_none();
        let leased = self.request_mode && (self.leased || !internal);
        let split = leased && self.exact_resume && internal;
        let mut extensions = std_extension_descriptors();
        extensions.retain(|d| d.scope != ExtensionScope::Aux);
        if self.supports_cuts() {
            extensions.extend(
                ext::elastic_descriptors()
                    .into_iter()
                    .filter(|d| d.name != "profile_activation" && !self.extensions.contains(d)),
            );
        }
        extensions.extend(self.extensions.clone());
        for name in [
            "probe",
            "media",
            "mock_scenario",
            "release_completions",
            "pool_stats",
            "ping",
            "inject_crash_after",
            "inject_fault_next_step",
        ] {
            let scope = match name {
                "probe" => ExtensionScope::Step,
                "media" => ExtensionScope::Aux,
                _ => ExtensionScope::Control,
            };
            extensions.push(ExtensionDescriptor {
                namespace: "vendor.mock".into(),
                name: name.into(),
                scope,
                direction: ExtensionDirection::NodeToEngine,
                cardinality: ExtensionCardinality::Repeated,
                required: true,
                max_bytes: 65536,
                control_mutating: scope == ExtensionScope::Control
                    && !matches!(name, "ping" | "pool_stats"),
                control_fd_arity: (0, 0),
                schema_digest: sha256_hex(name.as_bytes()),
            });
        }
        if self.support_spec
            && !self.fused
            && !self.request_mode
            && !extensions
                .iter()
                .any(|d| d.namespace == "vendor.keel" && d.name == "host_verify")
        {
            extensions.push(keel_engine_protocol::ext::host_verify_descriptor());
        }
        let spec = if !self.support_spec {
            SpeculationSupport::None
        } else if self.fused {
            SpeculationSupport::Fused { max_width: 8 }
        } else {
            SpeculationSupport::SplitDraftVerify {
                max_width: 8,
                uniform_width: true,
            }
        };
        let execution = if self.request_mode {
            ExecutionSpec::Request(RequestExecutionSpec {
                max_active: self.max_seqs,
                max_queued: self.max_seqs,
                max_delta_tokens: 1,
                resume: if self.exact_resume {
                    ResumeSupport::ExactContinuation
                } else {
                    ResumeSupport::None
                },
            })
        } else {
            ExecutionSpec::Step(StepExecutionSpec {
                max_host_verify_width: None,
                scheduling: SpeculationHints {
                    fused_max_members: 8,
                    ..Default::default()
                },
                modes: caps.modes,
                page_tokens: self.page_tokens,
                max_members: self.max_seqs,
                max_rows: self.max_batch_tokens,
                max_tickets: self.max_queue_depth,
                max_chain_depth: self.max_queue_depth.min(u16::MAX.into()) as u16,
                device_cursor_resolution: true,
                speculation: spec,
                shapes: self.shapes.clone(),
                supports_masked_padding: true,
            })
        };
        let handles = vec![
            RegionHandleKind::SharedHostMemfd,
            RegionHandleKind::CudaVmmFd,
        ];
        let free = self.available_kv_bytes.unwrap_or(1 << 30);
        Offer {
            protocol_version: PROTOCOL_VERSION,
            session_id,
            core_schema_digest: CORE_SCHEMA_DIGEST.into(),
            identity: ModelIdentity {
                engine_name: caps.engine_name,
                build_id: caps.build_id,
                model_id: self.model_id.clone(),
                model_revision: "test".into(),
                weights_fingerprint: self.cache_compat.clone(),
                tokenizer_id: "mock".into(),
                control_tokens_digest: "mock".into(),
                vocab_size: self.vocab_size,
                numerical_config: "test".into(),
                active_adapter: None,
                world_size: self.ranks,
                tp_size: self.ranks,
                pp_size: 1,
                synthetic: true,
                prefix_fingerprint: self.cache_compat.clone(),
                handoff_fingerprint: self.cache_compat.clone(),
            },
            limits: LocalLimits {
                max_active_requests: self.max_seqs,
                max_unretired_tickets: self.max_queue_depth,
                max_context_tokens: 1 << 20,
                max_prompt_tokens: 1 << 20,
                ..Default::default()
            },
            execution_options: vec![execution],
            roles: if self.request_mode && !split {
                vec![ExecutionRole::Generate]
            } else {
                vec![
                    ExecutionRole::Generate,
                    ExecutionRole::Produce,
                    ExecutionRole::Consume,
                ]
            },
            cache_options: vec![CacheSpec {
                authority: if leased {
                    CacheAuthority::Leased
                } else if internal {
                    CacheAuthority::Private
                } else {
                    CacheAuthority::Managed
                },
                observation_feed: self.request_mode,
                supports_snapshots: false,
                supports_prefix_reuse: !self.request_mode,
                supports_persistence: !self.request_mode,
                supports_replay: !self.request_mode,
                supports_handoff: !self.request_mode || split,
                tenant_isolation: true,
            }],
            backing_options: vec![BackingSpec {
                ownership: if internal {
                    BackingOwnership::Internal
                } else if self.export_slots.is_some() {
                    BackingOwnership::EngineExport
                } else {
                    BackingOwnership::NodeAllocation
                },
                handle_kinds: if internal { vec![] } else { handles.clone() },
                supports_host_offload: !internal,
            }],
            movement_options: vec![MovementSpec {
                kind: if !internal {
                    MovementKind::Fabric
                } else if leased {
                    MovementKind::NativeConnector {
                        name: "mock".into(),
                    }
                } else {
                    MovementKind::None
                },
                prefix_copy: !internal || leased,
                live_handoff: !self.request_mode || split,
                host_store_load: !internal,
                early_range_copy: false,
            }],
            generation: GenerationCapabilities {
                supports_penalties: self.supports_cuts(),
                supports_min_p: false,
                supports_token_filter: true,
                supports_control_gate: true,
                supports_constraints: vec![],
                max_top_logprobs: 8,
                exact_resume: self.exact_resume,
                rng_algo: "counter-by-output-index-v1".into(),
            },
            aux: if self.disable_vision {
                AuxCapabilities {
                    independent_execution: false,
                    max_concurrency: 0,
                    input_formats: vec![],
                    required_components: vec![],
                }
            } else {
                AuxCapabilities {
                    independent_execution: true,
                    max_concurrency: 8,
                    input_formats: vec!["rgb8".into()],
                    required_components: vec![],
                }
            },
            extensions,
            memory: MemoryOffer {
                host_free_bytes: Some(free),
                pinned_free_bytes: Some(free),
                ranks: (0..self.ranks)
                    .map(|rank| RankMemoryOffer {
                        rank,
                        gpu_uuid: self.device_uuid(rank),
                        gpu_ordinal: self.gpu_ordinals.get(rank as usize).copied(),
                        numa: None,
                        alloc_granularity: 1,
                        supports_gpudirect: false,
                        handle_kinds: handles.clone(),
                        free_bytes: self
                            .gpu_ordinals
                            .get(rank as usize)
                            .and_then(|&gpu| {
                                Device::open(&Driver::load(None).ok()?, gpu)
                                    .ok()?
                                    .free_bytes()
                                    .ok()
                            })
                            .unwrap_or(free),
                        post_attach_live_peak_bytes: 0,
                        resident_weights_bytes: 0,
                        resident_workspace_bytes: 0,
                    })
                    .collect(),
            },
            kv_kinds: if internal { vec![] } else { caps.kv_kinds },
        }
    }
    pub fn binding(&self, kind: KindId, rank: u32, count: u32) -> RegionBinding {
        let caps = self.capabilities();
        let k = &caps.kv_kinds[kind.0 as usize];
        let r = k
            .ranks
            .iter()
            .find(|r| r.rank == rank)
            .expect("declared mock participant");
        let id = RegionId(u32::from(kind.0) + 1);
        let len = self
            .arena_bytes
            .filter(|_| k.schema.storage == CacheStorage::Span)
            .unwrap_or(self.slot_bytes * u64::from(count));
        RegionBinding {
            segmented: None,
            region_id: id,
            region_gen: 1,
            allocation_id: (u64::from(id.0) << 32) | u64::from(rank),
            view_id: 1,
            rank,
            gpu_uuid: r.gpu_uuid,
            kind,
            coverage: k.coverage,
            storage: k.schema.storage,
            part_ids: r.part_ids.clone(),
            dtype: r.dtype.clone(),
            packing: r.packing.clone(),
            slot_count: if k.schema.storage == CacheStorage::Span {
                1
            } else {
                count
            },
            backing_extent: len,
            offset: 0,
            placements: r
                .parts
                .iter()
                .map(|p| PartPlacement {
                    base: p.offset,
                    stride: self.slot_bytes,
                    len: p.len,
                })
                .collect(),
            access: AccessRights::READ_WRITE,
            alignment: k.schema.align,
            handle_kind: RegionHandleKind::SharedHostMemfd,
            backing: RegionBacking::SharedHostMemfd { len, numa: None },
            sharding: k.schema.sharding(),
        }
    }
}
impl MockSlave {
    fn profile_control(&mut self, params: Value) -> Result<Value, StructuredFailure> {
        let plan = self
            .state
            .plan
            .as_ref()
            .ok_or_else(|| failure("missing plan"))?;
        let ExecutionSpec::Step(step) = &plan.execution else {
            return Err(failure("step required"));
        };
        let mut profile = self
            .state
            .profile
            .clone()
            .unwrap_or_else(|| elastic::ResidentProfile {
                version: elastic::VERSION,
                replica: [1; 32],
                profile: "produce+consume".into(),
                profile_generation: 1,
                mapping_generation: 1,
                ready: vec!["text_prefill".into(), "decode".into()],
                receipt: [1; 32],
                limits: elastic::ExecutionLimits {
                    rows: step.max_rows,
                    members: step.max_members,
                    context: plan.limits.max_context_tokens.into(),
                    tickets: step.max_tickets.min(plan.limits.max_unretired_tickets),
                    auxiliary: plan.limits.max_aux_tasks,
                    modes: step.modes.clone(),
                    shapes: step.shapes.clone(),
                    batch_policy: "bounded".into(),
                },
            });
        if params == json!({"profile":{}}) {
            return Ok(json!(profile));
        }
        let body = &params["reconfigure_profile"];
        if params.as_object().is_none_or(|m| m.len() != 1)
            || body["profile_generation"] != profile.profile_generation
            || body["mapping_generation"] != profile.mapping_generation
            || !self.slots.is_empty()
            || !self.state.media.is_empty()
        {
            return Err(failure("stale or busy profile"));
        }
        let decode = match body["role"].as_str() {
            Some("produce") => false,
            Some("consume") => true,
            _ => return Err(failure("invalid role")),
        };
        if let Some(s) = self.scenario.as_mut() {
            std::thread::sleep(s.profile_delay);
            if s.reject_profiles || std::mem::take(&mut s.fail_next_profile) {
                return Err(failure("profile unavailable"));
            }
        }
        profile.profile_generation += 1;
        profile.receipt = sha256(&profile.profile_generation.to_le_bytes());
        profile.profile = body["role"].as_str().unwrap().into();
        let limits = &mut profile.limits;
        limits.rows = body["max_rows"].as_u64().unwrap_or(step.max_rows.into()) as u32;
        limits.members = body["max_members"]
            .as_u64()
            .unwrap_or(step.max_members.into()) as u32;
        limits.modes = step
            .modes
            .iter()
            .copied()
            .filter(|m| {
                if decode {
                    matches!(
                        m,
                        ExecMode::Decode | ExecMode::SpecDraft | ExecMode::SpecVerify
                    )
                } else {
                    matches!(m, ExecMode::Prefill | ExecMode::ChunkedPrefill)
                }
            })
            .collect();
        limits.shapes = step
            .shapes
            .iter()
            .filter(|s| {
                limits.modes.contains(&s.mode)
                    && s.member_count <= limits.members
                    && s.token_rows <= limits.rows
            })
            .cloned()
            .collect();
        profile.ready = vec![if decode { "decode" } else { "text_prefill" }.into()];
        if !decode && !self.cfg.disable_vision {
            profile.ready.push("vision".into());
        }
        if decode && !limits.shapes.is_empty() {
            profile.ready.push("decode_graph".into());
        }
        if body["required_aux_ids"]
            .as_array()
            .is_none_or(|ids| ids.iter().any(|id| !profile.ready.iter().any(|s| id == s)))
            || body["require_graph"] == true && !profile.ready.iter().any(|s| s == "decode_graph")
            || !(1..=step.max_rows).contains(&limits.rows)
            || !(1..=step.max_members).contains(&limits.members)
        {
            return Err(failure("profile outside envelope"));
        }
        let mut reply = json!(profile);
        self.state.profile = Some(profile);
        if let Some(s) = self.scenario.as_mut() {
            if std::mem::take(&mut s.indeterminate_profile) {
                let mut e = failure("profile commit unconfirmed");
                e.mutation_status = MutationStatus::Indeterminate;
                return Err(e);
            }
            if std::mem::take(&mut s.stale_profile_reply) {
                reply["profile_generation"] = body["profile_generation"].clone();
            }
        }
        Ok(reply)
    }

    fn captures(&self) -> Vec<StepShape> {
        let mut shapes = self.cfg.shapes.clone();
        for b in &self.cfg.prepared_buckets {
            for &n in &b.rows {
                shapes.push(StepShape {
                    mode: b.mode,
                    member_count: n,
                    token_rows: n,
                    context_class: b.contexts.last().copied().unwrap_or_default(),
                    spec_width: 0,
                    variant: 0,
                });
            }
        }
        shapes
    }
}
impl EngineHandler for MockSlave {
    fn offer(&self, id: SessionId) -> Offer {
        self.cfg.offer(id)
    }
    fn select(&mut self, plan_id: u64, p: Plan) -> Result<Selected, StructuredFailure> {
        let extension_table = ExtensionRegistry::assign(&p.extensions).map_err(failure)?;
        let effective_limits = p.limits;
        self.state.registry =
            ExtensionRegistry::from_bindings(&extension_table).map_err(failure)?;
        self.state.plan = Some(p);
        Ok(Selected {
            plan_id,
            effective_limits,
            extension_table,
        })
    }
    fn bind_region(
        &mut self,
        b: RegionBinding,
        fds: Vec<OwnedFd>,
    ) -> Result<(RegionId, u32), StructuredFailure> {
        if self.cfg.fail_bind == Some(self.state.bindings.len() as u32) {
            return Err(failure("injected bind failure"));
        }
        if fds.len() != usize::from(b.expected_fd_count()) {
            return Err(failure("wrong region FD count"));
        }
        let mut fds = fds;
        let mut extent = MockExtent::default();
        if let Some(s) = &b.segmented {
            if b.handle_kind != RegionHandleKind::SharedHostMemfd {
                return Err(failure("mock segmented regions require shared host"));
            }
            if s.ext_initially_mapped {
                extent
                    .planes
                    .extend((0u32..).zip(fds.drain(s.planes.len()..)));
            }
            // All base descriptors duplicate the same full host allocation.
            fds.truncate(1);
        }
        let id = self.attach_pool(b.clone(), fds).map_err(failure)?;
        if b.segmented.is_some() {
            self.state.extents.insert((id.0, b.rank), extent);
        }
        let gen_id = b.region_gen;
        self.state.bindings.push(b);
        Ok((id, gen_id))
    }
    fn export_region(
        &mut self,
        id: RegionId,
        g: u32,
        rank: u32,
        kind: KindId,
    ) -> Result<(RegionBinding, Vec<OwnedFd>), StructuredFailure> {
        if !self
            .caps
            .kv_kinds
            .get(usize::from(kind.0))
            .is_some_and(|k| k.ranks.iter().any(|r| r.rank == rank))
        {
            return Err(failure("unknown state rank"));
        }
        let mut b = self.cfg.binding(
            kind,
            rank,
            self.cfg
                .export_slots
                .ok_or_else(|| failure("export disabled"))?,
        );
        b.region_id = id;
        b.region_gen = g;
        let (_, fd) =
            SharedMapping::create(c"mock-export", b.backing_extent as usize).map_err(failure)?;
        self.bind_region(b.clone(), vec![fd.try_clone().map_err(failure)?])?;
        Ok((b, vec![fd]))
    }
    fn unbind_region(&mut self, id: RegionId, g: u32) -> Result<(), StructuredFailure> {
        self.state
            .bindings
            .retain(|b| b.region_id != id || b.region_gen != g);
        self.state.extents.retain(|(rid, _), _| *rid != id.0);
        self.pools.remove(&id);
        Ok(())
    }
    fn attach_buffer(
        &mut self,
        a: AuxBufferAttach,
        fd: OwnedFd,
    ) -> Result<(BufferId, u32), StructuredFailure> {
        let key = (a.buffer_id, a.generation);
        let map = if a.access.write {
            SharedMapping::map(&fd, a.byte_len as usize, true)
        } else {
            SharedMapping::map_readonly(&fd, a.byte_len as usize, true)
        }
        .map_err(failure)?;
        self.state.buffers.insert(key, map);
        Ok(key)
    }
    fn detach_buffer(&mut self, id: BufferId, g: u32) -> Result<(), StructuredFailure> {
        self.state.buffers.remove(&(id, g));
        Ok(())
    }
    fn prepare(
        &mut self,
        plan_id: u64,
        purpose: PreparePurpose,
        binding_digest: String,
    ) -> Result<Prepared, StructuredFailure> {
        if compute_binding_digest(&self.state.bindings) != binding_digest {
            return Err(failure("binding digest mismatch"));
        }
        if self.cfg.fail_prepare {
            return Err(failure("injected capture failure"));
        }
        let p = self
            .state
            .plan
            .as_ref()
            .ok_or_else(|| failure("missing Select"))?;
        if p.backing.ownership != BackingOwnership::Internal {
            validate_state_bindings(&self.caps.kv_kinds, &self.state.bindings).map_err(failure)?;
        }
        self.prepared = true;
        self.prepare_count += 1;
        Ok(Prepared {
            plan_id,
            purpose,
            binding_digest,
            preserved_kv: true,
            effective_limits: p.limits,
            captured_shapes: Some(self.captures()),
            eager_fallback_shapes: vec![],
            mode_workspaces: vec![],
            rank_receipts: (0..self.cfg.ranks)
                .map(|rank| RankPrepareReceipt {
                    rank,
                    gpu_uuid: self.cfg.device_uuid(rank),
                    preserved_kv: self.cfg.deny_preserve_rank != Some(rank),
                    mapped_region_bytes: self
                        .state
                        .bindings
                        .iter()
                        .filter(|b| b.rank == rank)
                        .map(|b| b.backing_extent)
                        .sum(),
                    post_prepare_free_bytes: self.cfg.available_kv_bytes.unwrap_or(1 << 30),
                    captured_shapes: Some(self.captures()),
                })
                .collect(),
        })
    }
    fn activate(
        &mut self,
        plan_id: u64,
        session_id: SessionId,
    ) -> Result<Ready, StructuredFailure> {
        let p = self
            .state
            .plan
            .clone()
            .ok_or_else(|| failure("missing Select"))?;
        if !self.prepared {
            return Err(failure("missing Prepare"));
        }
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
                captured_shapes: Some(self.captures()),
            },
        })
    }
    fn on_shutdown(&mut self, _: bool) {
        if let Some(s) = &self.scenario {
            std::thread::sleep(s.shutdown_delay)
        }
    }
    fn ext_call(
        &mut self,
        id: u16,
        params: Value,
        mut fds: Vec<OwnedFd>,
    ) -> Result<(Value, Vec<OwnedFd>), StructuredFailure> {
        let name = self
            .state
            .plan
            .as_ref()
            .and_then(|p| p.extensions.get(id as usize - 1))
            .ok_or_else(|| failure("bad schema"))?
            .name
            .clone();
        if matches!(name.as_str(), "kv_extent_map" | "kv_extent_unmap")
            && elastic::binding(&self.state.registry, &name) == Some(id)
        {
            let map = name == "kv_extent_map";
            if fds.len() != usize::from(map) {
                return Err(failure("extent FD mismatch"));
            }
            let request = if map {
                Some(serde_json::from_value::<KvExtentMap>(params.clone()).map_err(failure)?)
            } else {
                if params.as_object().is_none_or(|p| p.len() != 4) {
                    return Err(failure("extent payload mismatch"));
                }
                None
            };
            let b = self
                .state
                .bindings
                .iter()
                .find(|b| {
                    params["region_id"] == b.region_id.0
                        && params["rank"] == b.rank
                        && params["region_gen"] == b.region_gen
                })
                .ok_or_else(|| failure("unknown region"))?;
            let spec = b
                .segmented
                .as_ref()
                .ok_or_else(|| failure("fixed region"))?;
            let generation = params["mapping_gen"]
                .as_u64()
                .ok_or_else(|| failure("generation"))?;
            let state = self
                .state
                .extents
                .get_mut(&(b.region_id.0, b.rank))
                .ok_or_else(|| failure("extent"))?;
            if generation < state.generation {
                return Err(failure("stale extent generation"));
            }
            let pool = self
                .pools
                .get_mut(&b.region_id)
                .and_then(|ranks| ranks.iter_mut().find(|r| r.rank == b.rank))
                .ok_or_else(|| failure("unknown rank"))?;
            if let Some(req) = &request {
                let plane = spec
                    .planes
                    .get(req.plane_index as usize)
                    .ok_or_else(|| failure("unknown extent plane"))?;
                // Inject failure on the last plane so rollback must clear partial ranks.
                if req.ext_alloc_len != plane.ext_len
                    || state.planes.contains_key(&req.plane_index)
                    || (!state.planes.is_empty() && generation != state.generation)
                    || (self.cfg.fail_extent_rank == Some(b.rank)
                        && state.planes.len() + 1 == spec.planes.len())
                {
                    return Err(failure("extent map failed"));
                }
                state.planes.insert(req.plane_index, fds.pop().unwrap());
            } else {
                state.planes.clear();
            }
            state.generation = generation;
            let complete = state.planes.len() == spec.planes.len();
            pool.num_slots = if complete {
                spec.total_slots
            } else {
                spec.base_slots
            };
            let mut reply = json!({
                "ok":true, "region_id":b.region_id.0, "rank":b.rank,
                "mapping_gen":generation, "active_slots":pool.num_slots, "ext_mapped":complete,
            });
            if let Some(req) = request {
                reply["plane_index"] = req.plane_index.into();
            }
            return Ok((reply, vec![]));
        }
        if name == "profile_activation" && elastic::binding(&self.state.registry, &name) == Some(id)
        {
            return self.profile_control(params).map(|v| (v, vec![]));
        }
        if self.cfg.supports_cuts() && elastic::binding(&self.state.registry, &name) == Some(id) {
            return self.cut_control(&name, params, fds).map_err(failure);
        }
        let result = match name.as_str() {
            "ping" => json!({"pong":true,"echo":params}),
            "pool_stats" => {
                let mapped = self
                    .state
                    .extents
                    .values()
                    .filter(|extent| !extent.planes.is_empty())
                    .count();
                json!({"mapped_extents":mapped,"pools":self.pools.len(),"bindings":self.state.bindings.len(),"buffers":self.state.buffers.len(),"active_slots":self.slots.len(),"tickets":self.tickets_processed,"prepared":self.prepared,"prepare_count":self.prepare_count})
            }
            "mock_scenario" => {
                let s: MockScenario = serde_json::from_value(params).map_err(failure)?;
                self.inject_next_step_fault = s.fault_next_step;
                self.inject_crash_after_tickets = s.crash_after;
                self.scenario = Some(s);
                Value::Null
            }
            "release_completions" => {
                if let Some(s) = self.scenario.as_mut() {
                    s.hold_completions = false;
                }
                Value::Null
            }
            "inject_crash_after" => {
                self.inject_crash_after_tickets =
                    Some(params["tickets"].as_u64().unwrap_or(1) as u32);
                json!({"armed":true})
            }
            "inject_fault_next_step" => {
                self.inject_next_step_fault = Some(params["code"].as_u64().unwrap_or(99) as u32);
                json!({"armed":true})
            }
            _ => return Err(failure("unknown schema")),
        };
        Ok((result, vec![]))
    }
}

impl MockSlave {
    pub(super) fn apply_op(
        &mut self,
        op: SlotOp,
        op_index: u32,
        writes: &mut Vec<WriteReceipt>,
    ) -> Result<(), u32> {
        let slot_ref = op.slot_ref();
        let slot = slot_ref.slot;
        if !self.state.cuts.is_empty()
            && self.state.cuts.contains_key(&slot_ref)
            && !matches!(op, SlotOp::Release { .. })
        {
            return Err(9);
        }
        if !matches!(op, SlotOp::Acquire { .. }) && self.state.slot_ref(slot) != slot_ref {
            return Err(9);
        }
        match op {
            SlotOp::Acquire { spec, attempt, .. } => {
                if slot >= self.cfg.max_seqs
                    || slot_ref.generation
                        <= self
                            .state
                            .generations
                            .get(&slot)
                            .copied()
                            .unwrap_or_default()
                    || self.slots.contains_key(&slot)
                {
                    return Err(1);
                }
                let mut st = SlotState::new(sampling(&spec), spec.max_new_tokens);
                if self.cfg.supports_cuts() {
                    st.cut_identity = Some((attempt, spec.prompt_len));
                }
                if let Some(gate) =
                    controls(&spec, &self.state.registry, self.cfg.vocab_size, &mut st)
                        .map_err(|_| 1u32)?
                {
                    self.state.gates.insert(slot, gate);
                }
                if self.cfg.reusable_frontier || !self.cfg.page_groups.is_empty() {
                    st.rolling_hash = initial_hash(0);
                }
                self.slots.insert(slot, st);
                self.state.generations.insert(slot, slot_ref.generation);
            }
            SlotOp::Release { .. } => {
                self.state.cuts.remove(&slot_ref);
                self.slots.remove(&slot);
                self.state.gates.remove(&slot);
                self.state.last.remove(&slot_ref);
            }
            SlotOp::MapPages {
                kind,
                region_id,
                region_gen,
                first_page,
                entries,
                ..
            } => {
                if region_gen != 1 {
                    return Err(2);
                }
                match entries {
                    PageMapEntries::ByteArenaSpans(spans) => {
                        self.bind_spans(slot, kind, region_id, first_page, spans)?
                    }
                    PageMapEntries::FixedPages(pages) => {
                        let ranks = self.ranks(region_id, kind)?;
                        let n = u64::from(ranks[0].num_slots)
                            * self.cfg.page_groups.len().max(1) as u64;
                        if ranks[0].arena_bytes.is_some()
                            || u64::from(first_page) + pages.len() as u64 > n
                            || pages.iter().any(|&i| u64::from(i) >= n)
                        {
                            return Err(2);
                        }
                        let table = self
                            .slots
                            .get_mut(&slot)
                            .ok_or(10u32)?
                            .page_tables
                            .entry(kind)
                            .or_default();
                        let start = first_page as usize;
                        table.resize(table.len().max(start + pages.len()), None);
                        for (i, v) in pages.into_iter().enumerate() {
                            table[start + i] = Some((region_id, v));
                        }
                    }
                }
            }
            SlotOp::Save {
                position, targets, ..
            } => {
                let st = self.slots.get(&slot).ok_or(10u32)?;
                for (target_index, t) in targets.iter().enumerate() {
                    if t.region_gen != 1 {
                        return Err(2);
                    }
                    let mut written = None;
                    for pool in self.ranks(RegionId(t.region_id), t.kind)? {
                        if self.caps.reusable(t.kind) || t.capacity != 0 {
                            if st.position != position {
                                return Err(11);
                            }
                            let size =
                                pool.save(t.offset, t.capacity, position, st.rolling_hash)?;
                            if written.replace(size).is_some_and(|v| v != size) {
                                return Err(3);
                            }
                        } else {
                            pool.write_signature(t.offset as u32, st.rolling_hash ^ position)?;
                        }
                    }
                    if t.capacity != 0 {
                        writes.push(WriteReceipt {
                            op_index,
                            slot_ref,
                            target_index: target_index as u32,
                            kind: t.kind,
                            written_bytes: written.ok_or(3u32)?,
                        });
                    }
                }
            }
            SlotOp::Restore {
                prompt_len,
                cursor_c,
                protected_r,
                generated_g,
                original_budget,
                pending_token,
                history_tokens,
                rng_seed,
                handoff,
                snapshots,
                ext,
                ..
            } => {
                let mut source_position = None;
                if !ext.is_empty() {
                    let registry = &self.state.registry;
                    let records = registry
                        .validate_container(
                            &ext,
                            ExtensionScope::Restore,
                            ExtensionDirection::NodeToEngine,
                        )
                        .map_err(|_| 12u32)?;
                    if let Some(hook) = &self.restore_hook {
                        for record in records {
                            let source = hook(RestoreRecord {
                                descriptor: registry.get(record.schema_id).ok_or(12u32)?,
                                record,
                                prompt_len,
                                cursor: cursor_c,
                                protected_end: protected_r,
                                handoff,
                                snapshots: &snapshots,
                            })
                            .map_err(|_| 12u32)?;
                            if let Some(pos) = source
                                && source_position.replace(pos).is_some_and(|old| old != pos)
                            {
                                return Err(12);
                            }
                        }
                    }
                }
                let load_pos = source_position.unwrap_or(cursor_c);
                let mut restored = None;
                for t in snapshots {
                    if t.region_gen != 1 {
                        return Err(2);
                    }
                    let ranks = self.ranks(RegionId(t.region_id), t.kind)?;
                    if self.caps.reusable(t.kind) || t.byte_len != 0 {
                        for pool in ranks {
                            let hash = pool.load(t.offset, t.byte_len, load_pos)?;
                            if restored.replace(hash).is_some_and(|v| v != hash) {
                                return Err(3);
                            }
                        }
                    } else {
                        restored = ranks[0].read_signature(t.offset as u32)?;
                    }
                }
                let st = self.slots.get_mut(&slot).ok_or(10u32)?;
                if restored.is_none() {
                    restored = groups::read_page(&self.cfg, &self.pools, st, cursor_c, false)?;
                }
                if let Some(gate) = self.state.gates.get_mut(&slot) {
                    let start = history_tokens
                        .len()
                        .checked_sub(generated_g as usize)
                        .ok_or(12u32)?;
                    gate.restore(&history_tokens[start..], st);
                }
                if let Some((policy, fingerprint)) = &mut st.penalty {
                    // The generation anchor is retained output but has not
                    // entered KV or the mock's penalty accumulator yet.
                    let prompt = usize::try_from(prompt_len).map_err(|_| 12u32)?;
                    let end = usize::try_from(cursor_c).map_err(|_| 12u32)?;
                    if prompt.checked_add(generated_g as usize) != Some(history_tokens.len())
                        || end > history_tokens.len()
                    {
                        return Err(12);
                    }
                    let start = if policy.history_scope == PenaltyHistoryScope::OutputOnly {
                        prompt.min(end)
                    } else {
                        0
                    };
                    *fingerprint = history_tokens[start..end]
                        .iter()
                        .enumerate()
                        .fold(0, |h, (i, &t)| token_hash(h, t, (start + i) as u64));
                }
                st.position = cursor_c;
                st.rolling_hash = restored.unwrap_or_else(|| hash_u64(&[cursor_c, rng_seed]));
                st.sampling.seed = rng_seed;
                st.generated = generated_g;
                st.max_new_tokens = original_budget;
                st.last_token = pending_token;
                st.finished = false;
                st.draft_tokens.clear();
                self.state.last.remove(&slot_ref);
            }
        }
        Ok(())
    }
    pub(super) fn execute_batch(&mut self, b: StepSubmit) -> Option<StepDone> {
        self.tickets_processed += 1;
        if let Some(rem) = &mut self.inject_crash_after_tickets {
            if *rem <= 1 {
                return None;
            }
            *rem -= 1;
        }
        let mut d = StepDone {
            ticket: b.ticket,
            op_statuses: vec![],
            writes: vec![],
            results: vec![],
            flags: 0,
            ext: vec![],
        };
        let mut failed = HashSet::new();
        for (idx, op) in b.ops.into_iter().enumerate() {
            let slot_ref = op.slot_ref();
            let (status, fault_code) = if failed.contains(&slot_ref) {
                (OpStatusKind::Skipped, 0)
            } else {
                let start = d.writes.len();
                match self.apply_op(op, idx as u32, &mut d.writes) {
                    Ok(()) => (OpStatusKind::Ok, 0),
                    Err(code) => {
                        failed.insert(slot_ref);
                        d.writes.truncate(start);
                        (OpStatusKind::Failed, code)
                    }
                }
            };
            d.op_statuses.push(OpStatus {
                op_index: idx as u32,
                slot_ref,
                status,
                fault_code,
            });
        }
        if let Some(step) = b.step {
            let fault = self.inject_next_step_fault.take();
            for m in &step.members {
                let stale = m.slot_ref != self.state.slot_ref(m.slot_ref.slot)
                    || (!self.state.cuts.is_empty() && self.state.cuts.contains_key(&m.slot_ref));
                let skip = failed.contains(&m.slot_ref)
                    || m.chained.is_some_and(|p| {
                        p.producer_slot_ref != m.slot_ref
                            || self.state.last.get(&m.slot_ref)
                                != Some(&(p.producer_ticket, p.result_kind, true))
                    });
                let res = if stale || skip {
                    Err(19)
                } else if let Some(code) = fault {
                    Err(code)
                } else {
                    self.execute_gated_member(&step, m, &mut d.writes)
                };
                let mut r = res.unwrap_or_else(|code| StepMemberResult {
                    slot_ref: m.slot_ref,
                    committed_pos: self.slots.get(&m.slot_ref.slot).map_or(0, |s| s.position),
                    accepted_proposals: 0,
                    finish_reason: None,
                    status: if skip {
                        MemberStatus::Skipped
                    } else {
                        MemberStatus::Fault
                    },
                    fault_code: if skip { 0 } else { code },
                    tokens: vec![],
                    scores: vec![],
                    ext: vec![],
                });
                let kind = if m.action == StepAction::Draft {
                    ChainResultKind::DraftProposal
                } else {
                    ChainResultKind::LastSampled
                };
                self.state.last.insert(
                    m.slot_ref,
                    (
                        b.ticket,
                        kind,
                        r.status == MemberStatus::Ok && r.finish_reason.is_none(),
                    ),
                );
                if self.cfg.stale_result {
                    r.slot_ref.generation = r.slot_ref.generation.saturating_sub(1);
                }
                d.results.push(r);
            }
        }
        d.writes
            .sort_by_key(|w| (w.op_index, w.slot_ref, w.target_index));
        Some(d)
    }
    fn execute_gated_member(
        &mut self,
        step: &StepBatch,
        member: &StepMember,
        writes: &mut Vec<WriteReceipt>,
    ) -> Result<StepMemberResult, u32> {
        let slot = member.slot_ref.slot;
        if !self.state.gates.contains_key(&slot) || member.action == StepAction::Draft {
            return self.execute_member(step, member, writes);
        }
        let mut single = *member;
        if single.spec_width > 0 && matches!(single.action, StepAction::Decode | StepAction::Verify)
        {
            // The mock can reject all proposals and sample one token under the current mask.
            if single.input_source == InputSource::Tokens {
                if single.tokens_len == 0
                    || single.tokens_offset as usize >= step.tokens.len()
                    || (single.action == StepAction::Verify
                        && (single.tokens_len != u32::from(single.spec_width) + 1
                            || single.chained.is_some()))
                {
                    return Err(13);
                }
                single.tokens_len = 1;
            }
            single.spec_width = 0;
            single.flags |= 1;
        }
        let result = self.execute_member(step, &single, writes)?;
        if let Some(&token) = result.tokens.first() {
            self.state
                .gates
                .get_mut(&slot)
                .unwrap()
                .commit(token, self.slots.get_mut(&slot).unwrap());
        }
        Ok(result)
    }

    pub(super) fn command(&mut self, c: RingCommand) -> io::Result<Option<RingEvent>> {
        Ok(Some(match c {
            RingCommand::StepSubmit(b) => RingEvent::StepDone(
                self.execute_batch(b)
                    .ok_or_else(|| io::Error::other("injected mock disconnect"))?,
            ),
            RingCommand::RequestStart(start) => {
                let stream_id = start.stream_id;
                let mut state = SlotState::new(sampling(&start.spec), start.spec.max_new_tokens);
                let mut gate = controls(
                    &start.spec,
                    &self.state.registry,
                    self.cfg.vocab_size,
                    &mut state,
                )
                .map_err(io::Error::other)?;
                if let TokenInput::Inline(tokens) = &start.tokens {
                    for &t in tokens {
                        state.mix_token(t)
                    }
                }
                if let Some(c) = &start.continuation {
                    let mut policy = vec![];
                    ipc::codec::encode_generation_spec_into(&start.spec, &mut policy)
                        .map_err(io::Error::other)?;
                    if !self.cfg.exact_resume
                        || c.policy_digest != sha256(&policy)
                        || c.seed != start.spec.seed
                        || c.rng_state != u64::from(c.generated_g)
                    {
                        return Err(io::Error::other("invalid continuation"));
                    }
                    let RetainedHistory::Inline(h) = &c.history else {
                        return Err(io::Error::other("missing history"));
                    };
                    for &t in h {
                        state.mix_token(t)
                    }
                    if let Some(gate) = &mut gate {
                        if h.len() != c.generated_g as usize {
                            return Err(io::Error::other("missing control gate history"));
                        }
                        gate.restore(h, &mut state);
                    }
                    state.generated = c.generated_g;
                    if start.role == ExecutionRole::Consume {
                        let transfer = start
                            .transfer_reservation
                            .as_ref()
                            .ok_or_else(|| io::Error::other("missing transfer"))?;
                        let installed = self
                            .state
                            .installed
                            .remove(&transfer.transfer_id)
                            .ok_or_else(|| io::Error::other("not installed"))?;
                        if installed != state.rolling_hash.to_le_bytes() {
                            return Err(io::Error::other("connector KV mismatch"));
                        }
                        state.rolling_hash = u64::from_le_bytes(installed.try_into().unwrap());
                    }
                }
                let score = ExtReader::new(&start.spec.ext).flatten().any(|r| {
                    self.state.plan.as_ref().is_some_and(|p| {
                        p.extensions
                            .get(usize::from(r.schema_id) - 1)
                            .is_some_and(|e| e.name == "scores")
                    })
                });
                if self.state.streams.contains_key(&stream_id) {
                    return Err(io::Error::other("duplicate live stream"));
                }
                self.state.turns.push_back(stream_id);
                self.state.streams.insert(
                    stream_id,
                    Native {
                        state,
                        gate,
                        start,
                        seq: 0,
                        bytes: 0,
                        score,
                        cancel: false,
                    },
                );
                self.state.pressure = Some(PressureSample {
                    incarnation: 1,
                    sequence: {
                        self.state.sequence += 1;
                        self.state.sequence
                    },
                    interval_ms: 1,
                    active_requests: self.state.streams.len() as u32,
                    queued_requests: 0,
                    throttle_state: ThrottleState::Normal,
                    queued_tokens: 0,
                    active_tokens: self
                        .state
                        .streams
                        .values()
                        .map(|s| s.start.spec.prompt_len)
                        .sum(),
                    free_blocks: None,
                    free_bytes: None,
                    ext: vec![],
                });
                RingEvent::RequestDecision(RequestDecision {
                    stream_id,
                    accepted: true,
                    failure: None,
                    ext: vec![],
                })
            }
            RingCommand::Credit(c) => {
                if let Some(s) = self.state.streams.get_mut(&c.stream_id) {
                    s.start.initial_credit_tokens =
                        s.start.initial_credit_tokens.max(c.cumulative_tokens);
                    s.start.initial_credit_bytes =
                        s.start.initial_credit_bytes.max(c.cumulative_bytes);
                }
                return Ok(None);
            }
            RingCommand::RequestCancel(c) => {
                if let Some(s) = self.state.streams.get_mut(&c.stream_id) {
                    s.cancel = true;
                }
                return Ok(None);
            }
            RingCommand::AuxSubmit(a) => {
                let media = self.state.registry.lookup(
                    "vendor.mock",
                    "media",
                    ExtensionScope::Aux,
                    ExtensionDirection::NodeToEngine,
                ) == Some(a.task_schema_id);
                let evict = media && a.input_slices.is_empty();
                if media && self.state.profile.is_some() {
                    for key in &a.artifact_keys {
                        if evict {
                            self.state.media.remove(&key.artifact_id);
                        } else {
                            self.state.media.insert(key.artifact_id);
                        }
                    }
                }
                RingEvent::AuxDone(AuxDone {
                    ticket: a.ticket,
                    readers_released: true,
                    items: a
                        .artifact_keys
                        .iter()
                        .map(|k| AuxItemResult {
                            flags: 0,
                            artifact_id: k.artifact_id,
                            status: if evict {
                                AuxItemStatus::Evicted
                            } else {
                                AuxItemStatus::Ok
                            },
                            fault_code: 0,
                            valid_offset: 0,
                            valid_bytes: 0,
                        })
                        .collect(),
                    ext: vec![],
                })
            }
            RingCommand::AuxCancel(_) => return Ok(None),
            RingCommand::TransferCommand(mut t) => {
                if self.cfg.leased && self.cfg.exact_resume && self.cfg.fail_transfer != Some(t.op)
                {
                    match t.op {
                        TransferOp::ReserveRead | TransferOp::Execute => {
                            t.opaque_handle = self
                                .state
                                .frozen
                                .get(&t.transfer_id)
                                .cloned()
                                .ok_or_else(|| io::Error::other("unavailable connector cut"))?;
                        }
                        TransferOp::Import => {
                            self.state
                                .installed
                                .insert(t.transfer_id, t.opaque_handle.clone());
                        }
                        TransferOp::Abort | TransferOp::Release => {
                            self.state.frozen.remove(&t.transfer_id);
                            self.state.installed.remove(&t.transfer_id);
                        }
                        _ => {}
                    }
                }
                RingEvent::TransferResult(TransferResult {
                    ticket: t.ticket,
                    transfer_id: t.transfer_id,
                    op: t.op,
                    status: if self.cfg.fail_transfer == Some(t.op) {
                        TransferStatus::Failed
                    } else {
                        TransferStatus::Ok
                    },
                    grant_gen: if t.op == TransferOp::ReserveRead {
                        t.src_grant_gen
                    } else {
                        t.dst_grant_gen
                    },
                    manifest_digest: t.manifest_digest,
                    bytes_transferred: t.ranges.iter().map(|r| r.byte_len).sum(),
                    opaque_handle: t.opaque_handle,
                    failure: None,
                    ext: vec![],
                })
            }
            RingCommand::CacheSync(c) => {
                self.state.sequence += 1;
                RingEvent::CacheEvent(CacheEvent {
                    feed_incarnation: 1,
                    sequence: self.state.sequence,
                    kind: CacheEventKind::Reset,
                    medium: CacheMedium::Device,
                    gap_reset: true,
                    group_id: 0,
                    depth: 0,
                    parent_key: None,
                    scope: c.scope,
                    key_space: "mock".into(),
                    block_keys: vec![],
                    ext: vec![],
                })
            }
        }))
    }
    pub(super) fn cancel_streams(&mut self) {
        for stream in self.state.streams.values_mut() {
            stream.cancel = true;
        }
    }

    pub(super) fn generate(&mut self, limit: usize) -> Vec<RingEvent> {
        let mut events = vec![];
        let before = self.state.streams.len();
        if let Some(pressure) = self.state.pressure.take() {
            events.push(RingEvent::Pressure(pressure));
        }
        // Preserve service order across small budgets. A stream without
        // credit gives its turn to the next one without consuming capacity.
        for _ in 0..before {
            if events.len() >= limit {
                break;
            }
            let id = self.state.turns.pop_front().unwrap();
            let n = self.state.streams.get_mut(&id).unwrap();
            let p = n.start.spec.prompt_len;
            let mut reason = None;
            let terminal = n
                .start
                .continuation
                .as_ref()
                .and_then(|cut| cut.pending_token)
                .and_then(|tok| n.state.finish_for(&self.cfg, tok));
            if !n.cancel && n.start.role == ExecutionRole::Produce {
                let (token, _) = n.state.sample_next(&self.cfg);
                n.state.mix_token(token);
                let mut encoded = vec![];
                ipc::codec::encode_generation_spec_into(&n.start.spec, &mut encoded).unwrap();
                let Some(transfer) = n.start.transfer_reservation.as_ref() else {
                    self.state.streams.remove(&id);
                    continue;
                };
                let transfer_id = transfer.transfer_id;
                self.state
                    .frozen
                    .insert(transfer_id, n.state.rolling_hash.to_le_bytes().to_vec());
                events.push(RingEvent::RequestEnd(RequestEnd {
                    stream_id: n.start.stream_id,
                    next_sequence: 0,
                    final_count: 1,
                    outcome: RequestOutcome::ProducedCut,
                    usage: RequestUsage {
                        prompt_tokens: p,
                        generated_tokens: 1,
                        cached_tokens: Some(0),
                        replayed_tokens: Some(0),
                    },
                    failure: None,
                    ext: vec![],
                    cut: Some(Continuation {
                        attempt: n.start.attempt,
                        prompt_len: p,
                        generated_g: 1,
                        cursor_c: p,
                        protected_r: 0,
                        original_budget: n.start.spec.max_new_tokens,
                        pending_token: Some(token),
                        pending_logprob: n.score.then_some(-0.25),
                        seed: n.start.spec.seed,
                        rng_algo: "counter-by-output-index-v1".into(),
                        rng_state: 1,
                        policy_digest: sha256(&encoded),
                        lookback_includes_pending: false,
                        snapshots: vec![],
                        history: RetainedHistory::Inline(vec![token]),
                        ext: vec![],
                    }),
                }));
                self.state.streams.remove(&id);
                continue;
            } else if !n.cancel && terminal.is_some() {
                reason = terminal
            } else if !n.cancel {
                if n.seq >= n.start.initial_credit_tokens {
                    self.state.turns.push_back(id);
                    continue;
                }
                let mut state = n.state.clone();
                let (token, finish) = state.sample_next(&self.cfg);
                state.mix_token(token);
                let scores = if n.score {
                    score_slice(&self.cfg, state.generated, &[token])
                } else {
                    vec![]
                };
                let delta = RequestDelta {
                    stream_id: id,
                    sequence: n.seq,
                    prompt_progress: p,
                    first_index: n.state.generated,
                    tokens: vec![token],
                    scores,
                    cached_tokens: Some(0),
                    ext: vec![],
                };
                let size = ipc::codec::encode_request_delta(&delta).unwrap().len() as u64;
                if n.bytes + size > n.start.initial_credit_bytes {
                    self.state.turns.push_back(id);
                    continue;
                }
                n.bytes += size;
                n.seq += 1;
                if let Some(gate) = &mut n.gate {
                    gate.commit(token, &mut state);
                }
                n.state = state;
                events.push(RingEvent::RequestDelta(delta));
                reason = finish;
                if reason.is_none() {
                    self.state.turns.push_back(id);
                    continue;
                }
            }
            let outcome = match reason {
                None | Some(FinishReason::Abort) => RequestOutcome::Cancelled,
                Some(FinishReason::Length) => RequestOutcome::Length,
                Some(FinishReason::Stop) => RequestOutcome::Stop,
                Some(FinishReason::Eos) => RequestOutcome::Eos,
            };
            events.push(RingEvent::RequestEnd(RequestEnd {
                stream_id: id,
                next_sequence: n.seq,
                final_count: n.state.generated,
                outcome,
                usage: RequestUsage {
                    prompt_tokens: p,
                    generated_tokens: n.state.generated.into(),
                    cached_tokens: Some(0),
                    replayed_tokens: Some(0),
                },
                failure: None,
                cut: None,
                ext: vec![],
            }));
            self.state.streams.remove(&id);
        }
        if self.state.streams.len() != before {
            self.state.sequence += 1;
            self.state.pressure = Some(PressureSample {
                incarnation: 1,
                sequence: self.state.sequence,
                interval_ms: 1,
                active_requests: self.state.streams.len() as u32,
                queued_requests: 0,
                throttle_state: ThrottleState::Normal,
                queued_tokens: 0,
                active_tokens: self
                    .state
                    .streams
                    .values()
                    .map(|s| s.start.spec.prompt_len)
                    .sum(),
                free_blocks: None,
                free_bytes: None,
                ext: vec![],
            });
        }
        events
    }
}

struct Gate {
    spec: StdControlGate,
    state: u8,
    static_bans: usize,
}

impl Gate {
    fn advance(&mut self, token: u32) {
        if let Some(edge) = self.spec.transitions.iter().find(|e| {
            e.from_state == self.state && self.spec.token_ids[e.token_idx as usize] == token
        }) {
            self.state = edge.to_state;
        }
    }

    fn apply(&self, slot: &mut SlotState) {
        slot.banned.truncate(self.static_bans);
        let mask = self.spec.state_ban_masks[self.state as usize];
        for (i, &id) in self.spec.token_ids.iter().enumerate() {
            if mask & (1 << i) != 0 && !slot.banned.contains(&id) {
                slot.banned.push(id);
            }
        }
    }

    fn commit(&mut self, token: u32, slot: &mut SlotState) {
        self.advance(token);
        self.apply(slot);
    }

    fn restore(&mut self, history: &[u32], slot: &mut SlotState) {
        self.state = self.spec.initial_state;
        for &token in history {
            self.advance(token);
        }
        self.apply(slot);
    }
}

fn controls(
    spec: &GenerationSpec,
    registry: &ExtensionRegistry,
    vocab: u32,
    slot: &mut SlotState,
) -> Result<Option<Gate>, &'static str> {
    let records = registry
        .validate_container(
            &spec.ext,
            ExtensionScope::Generation,
            ExtensionDirection::NodeToEngine,
        )
        .map_err(|_| "invalid generation extensions")?;
    let mut policy = None;
    for r in records {
        let d = registry.get(r.schema_id).unwrap();
        if d.namespace != "std" {
            continue;
        }
        match d.name.as_str() {
            "penalties" => {
                let p = StdPenalties::decode(r.payload)?;
                slot.penalty = Some((p, 0));
            }
            "token_filter" => {
                let f = StdTokenFilter::decode(r.payload)?;
                if !f.logit_biases.is_empty()
                    || f.banned_ids.iter().any(|&id| id >= vocab)
                    || f.banned_ids.len() >= vocab as usize
                {
                    return Err("unsupported mock filter");
                }
                slot.banned = f.banned_ids;
            }
            "control_gate" => policy = Some(StdControlGate::decode(r.payload)?),
            "constraint" => return Err("mock does not support constraints"),
            _ => {}
        }
    }
    let Some(spec) = policy else { return Ok(None) };
    if spec.token_ids.iter().any(|&id| id >= vocab) {
        return Err("invalid control gate token");
    }
    let mut gate = Gate {
        state: spec.initial_state,
        spec,
        static_bans: slot.banned.len(),
    };
    for state in 0..gate.spec.state_ban_masks.len() {
        gate.state = state as u8;
        gate.apply(slot);
        if slot.banned.len() >= vocab as usize {
            return Err("control gate excludes the entire vocabulary");
        }
    }
    gate.restore(&[], slot);
    Ok(Some(gate))
}

#[test]
fn control_gate_combines_static_bans_and_restores_only_committed_history() {
    let bindings = ExtensionRegistry::assign(&std_extension_descriptors()).unwrap();
    let registry = ExtensionRegistry::from_bindings(&bindings).unwrap();
    let mut writer = ExtWriter::new(1024);
    let mut spec = GenerationSpec::greedy(1, 10);
    let filter = StdTokenFilter {
        banned_ids: vec![0],
        logit_biases: vec![],
    };
    let id = registry
        .lookup(
            "std",
            "token_filter",
            ExtensionScope::Generation,
            ExtensionDirection::NodeToEngine,
        )
        .unwrap();
    writer.push(id, true, &filter.encode().unwrap()).unwrap();
    let gate = StdControlGate {
        initial_state: 0,
        token_ids: vec![1, 2],
        state_ban_masks: vec![1, 2],
        transitions: vec![ControlGateEdge {
            from_state: 0,
            token_idx: 1,
            to_state: 1,
        }],
    };
    let id = registry
        .lookup(
            "std",
            "control_gate",
            ExtensionScope::Generation,
            ExtensionDirection::NodeToEngine,
        )
        .unwrap();
    writer.push(id, true, &gate.encode().unwrap()).unwrap();
    spec.ext = writer.into_bytes();
    let mut slot = SlotState::new(sampling(&spec), spec.max_new_tokens);
    let mut gate = controls(&spec, &registry, 4, &mut slot).unwrap().unwrap();
    assert_eq!(slot.banned, [0, 1]);
    gate.commit(2, &mut slot);
    assert_eq!(slot.banned, [0, 2]);
    gate.restore(&[], &mut slot);
    assert_eq!(slot.banned, [0, 1]);
    gate.restore(&[3, 2, 3], &mut slot);
    assert_eq!(slot.banned, [0, 2]);
    assert!(controls(&spec, &registry, 2, &mut slot).is_err());
}
