//! Comprehensive WP1 wire, control-plane, schema-parity, and golden-fixture tests
//! for `keel-engine-protocol`.

use std::io::Write;
use std::os::fd::{AsRawFd, OwnedFd};
use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::sync::Mutex;
use std::thread;
use std::time::{Duration, Instant};

static FD_TEST_LOCK: Mutex<()> = Mutex::new(());

use keel_engine_protocol::ipc::codec::*;
use keel_engine_protocol::ipc::control::{
    ControlHeader, ControlMux, ControlReader, MuxError, send_frame,
};
use keel_engine_protocol::ipc::shm::{Mapping, Signal};
use keel_engine_protocol::schema_constants::*;
use keel_engine_protocol::*;

fn count_open_fds() -> usize {
    std::fs::read_dir("/proc/self/fd")
        .expect("read /proc/self/fd")
        .count()
}

fn sample_identity() -> ModelIdentity {
    ModelIdentity {
        engine_name: "mock-engine".into(),
        build_id: "test-build-1".into(),
        model_id: "test-model".into(),
        model_revision: "rev1".into(),
        weights_fingerprint: "0123456789abcdef0123456789abcdef".into(),
        tokenizer_id: "test-tokenizer".into(),
        control_tokens_digest: "fedcba9876543210fedcba9876543210".into(),
        vocab_size: 129280,
        numerical_config: "bf16-fp8".into(),
        active_adapter: None,
        world_size: 1,
        tp_size: 1,
        pp_size: 1,
        synthetic: true,
        prefix_fingerprint: "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa".into(),
        handoff_fingerprint: "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb".into(),
    }
}

fn sample_kv_kinds() -> Vec<KvKindSpec> {
    vec![
        KvKindSpec {
            id: KindId(0),
            name: "mla".into(),
            coverage: Coverage::EveryPage,
            schema: CacheKindSchema::default(),
            ranks: vec![KvRankSpec {
                rank: 0,
                gpu_uuid: None,
                gpu_ordinal: Some(0),
                numa: Some(0),
                slot_bytes: 4096,
                parts: vec![
                    PartSpec {
                        offset: 0,
                        len: 2048,
                    },
                    PartSpec {
                        offset: 2048,
                        len: 2048,
                    },
                ],
                part_ids: vec!["k".into(), "v".into()],
                dtype: "bf16".into(),
                packing: "contiguous".into(),
                layout: KvLayout::SlotMajor,
            }],
        },
        KvKindSpec {
            id: KindId(1),
            name: "swa_arena".into(),
            coverage: Coverage::Handoff,
            schema: CacheKindSchema {
                storage: CacheStorage::Span,
                align: 64,
                max_object_bytes: 1024,
                arena_bytes: Some(16384),
                aligned_payload: true,
                reusable: true,
                independent: true,
                format: "swa_v1".into(),
                layout: String::new(),
                routes: Vec::new(),
                rank_groups: Vec::new(),
                replicated: false,
            },
            ranks: vec![KvRankSpec {
                rank: 0,
                gpu_uuid: None,
                gpu_ordinal: Some(0),
                numa: Some(0),
                slot_bytes: 1024,
                parts: vec![PartSpec {
                    offset: 0,
                    len: 1024,
                }],
                part_ids: vec!["arena".into()],
                dtype: "u8".into(),
                packing: "span".into(),
                layout: KvLayout::SlotMajor,
            }],
        },
    ]
}

fn sample_offer(session_id: SessionId) -> Offer {
    let shape = StepShape {
        mode: ExecMode::Decode,
        member_count: 1,
        token_rows: 1,
        context_class: 4096,
        spec_width: 0,
        variant: 0,
    };
    Offer {
        protocol_version: PROTOCOL_VERSION,
        session_id,
        core_schema_digest: CORE_SCHEMA_DIGEST.to_owned(),
        identity: sample_identity(),
        limits: LocalLimits::default(),
        execution_options: vec![
            ExecutionSpec::Step(StepExecutionSpec {
                max_host_verify_width: None,
                scheduling: Default::default(),
                modes: vec![ExecMode::Prefill, ExecMode::Decode, ExecMode::Mixed],
                page_tokens: 64,
                max_members: 16,
                max_rows: 512,
                max_tickets: 8,
                max_chain_depth: 2,
                device_cursor_resolution: true,
                speculation: SpeculationSupport::SplitDraftVerify {
                    max_width: 4,
                    uniform_width: false,
                },
                shapes: vec![shape],
                supports_masked_padding: true,
            }),
            ExecutionSpec::Request(RequestExecutionSpec {
                max_active: 16,
                max_queued: 64,
                max_delta_tokens: 16,
                resume: ResumeSupport::ExactContinuation,
            }),
        ],
        roles: vec![
            ExecutionRole::Generate,
            ExecutionRole::Produce,
            ExecutionRole::Consume,
        ],
        cache_options: vec![
            CacheSpec {
                authority: CacheAuthority::Managed,
                observation_feed: false,
                supports_snapshots: true,
                supports_prefix_reuse: true,
                supports_persistence: true,
                supports_replay: true,
                supports_handoff: true,
                tenant_isolation: true,
            },
            CacheSpec {
                authority: CacheAuthority::Private,
                observation_feed: true,
                supports_snapshots: false,
                supports_prefix_reuse: false,
                supports_persistence: false,
                supports_replay: false,
                supports_handoff: false,
                tenant_isolation: true,
            },
        ],
        backing_options: vec![
            BackingSpec {
                ownership: BackingOwnership::NodeAllocation,
                handle_kinds: vec![RegionHandleKind::SharedHostMemfd],
                supports_host_offload: true,
            },
            BackingSpec {
                ownership: BackingOwnership::Internal,
                handle_kinds: Vec::new(),
                supports_host_offload: false,
            },
        ],
        movement_options: vec![MovementSpec {
            kind: MovementKind::Fabric,
            prefix_copy: true,
            live_handoff: true,
            host_store_load: true,
            early_range_copy: true,
        }],
        generation: GenerationCapabilities {
            supports_penalties: true,
            supports_min_p: true,
            supports_token_filter: true,
            supports_control_gate: true,
            supports_constraints: vec![
                "json_object".into(),
                "json_schema".into(),
                "regex".into(),
                "grammar".into(),
                "structural_tag".into(),
            ],
            max_top_logprobs: 8,
            exact_resume: true,
            rng_algo: "philox4x32_10".into(),
        },
        aux: AuxCapabilities {
            independent_execution: true,
            max_concurrency: 4,
            input_formats: vec!["rgb8".into()],
            required_components: Vec::new(),
        },
        extensions: std_extension_descriptors(),
        memory: MemoryOffer {
            ranks: vec![RankMemoryOffer {
                rank: 0,
                gpu_uuid: None,
                gpu_ordinal: Some(0),
                numa: Some(0),
                alloc_granularity: 2 << 20,
                supports_gpudirect: false,
                handle_kinds: vec![RegionHandleKind::SharedHostMemfd],
                free_bytes: 16 << 30,
                post_attach_live_peak_bytes: 1 << 30,
                resident_weights_bytes: 8 << 30,
                resident_workspace_bytes: 512 << 20,
            }],
            host_free_bytes: Some(32 << 30),
            pinned_free_bytes: Some(4 << 30),
        },
        kv_kinds: sample_kv_kinds(),
    }
}

#[test]
fn control_capabilities_require_matching_generation_bindings() {
    let session = SessionId([3; 16]);
    let offer = sample_offer(session);
    offer.validate(session).unwrap();
    for name in ["constraint", "control_gate"] {
        let mut plan = sample_step_plan(&offer);
        plan.extensions.retain(|d| d.name != name);
        assert!(plan.validate(&offer).is_err());
        let mut invalid = offer.clone();
        let d = invalid
            .extensions
            .iter_mut()
            .find(|d| d.name == name)
            .unwrap();
        d.max_bytes += 1;
        assert!(invalid.validate(session).is_err());
        invalid.extensions.retain(|d| d.name != name);
        assert!(invalid.validate(session).is_err());
    }
    let mut disabled = offer.clone();
    disabled.generation.supports_control_gate = false;
    assert!(sample_step_plan(&offer).validate(&disabled).is_err());
    disabled.generation.supports_control_gate = true;
    disabled.generation.supports_constraints.pop();
    assert!(sample_step_plan(&offer).validate(&disabled).is_err());
}

#[test]
fn sparse_kind_participants_still_require_a_complete_execution_inventory() {
    let nonce = SessionId::generate();
    let mut offer = sample_offer(nonce);
    offer.identity.world_size = 3;
    let mut m = offer.memory.ranks[0].clone();
    for rank in [2, 1] {
        m.rank = rank;
        offer.memory.ranks.push(m.clone());
    }
    offer.kv_kinds[1].ranks[0].rank = 2;
    offer.validate(nonce).unwrap();
    let plan = sample_step_plan(&offer);
    let purpose = PreparePurpose::Fresh;
    let mut prepared = DummyHandler.prepare(1, purpose, "states".into()).unwrap();
    let mut receipt = prepared.rank_receipts[0].clone();
    receipt.rank = 2;
    prepared.rank_receipts.push(receipt.clone());
    // Rank 1 has no bindings but must have finished private preparation.
    assert!(prepared.validate(&plan, 1, purpose, "states").is_err());
    receipt.mapped_region_bytes = 0;
    prepared.rank_receipts.push(receipt);
    assert!(prepared.validate(&plan, 1, purpose, "states").is_err());
    prepared.rank_receipts[2].rank = 3;
    assert!(prepared.validate(&plan, 1, purpose, "states").is_err());
    prepared.rank_receipts[2].rank = 1;
    prepared.validate(&plan, 1, purpose, "states").unwrap();
    let mut invalid = offer.clone();
    invalid.memory.ranks.pop();
    assert!(invalid.validate(nonce).is_err());
    for rank in [2, 3] {
        let mut invalid = offer.clone();
        invalid.memory.ranks[2].rank = rank;
        assert!(invalid.validate(nonce).is_err());
    }
    offer.kv_kinds[1].ranks[0].gpu_uuid = Some([1; 16]);
    assert!(offer.validate(nonce).is_err());
    offer.memory.ranks[1].gpu_uuid = Some([1; 16]);
    offer.validate(nonce).unwrap();
    offer.kv_kinds[1].ranks[0].rank = 3;
    assert!(offer.validate(nonce).is_err());
}

#[test]
fn negotiated_extensions_bind_one_exact_candidate_per_direction() {
    let nonce = SessionId([8; 16]);
    let mut offer = sample_offer(nonce);
    let mut first = ExtensionDescriptor {
        namespace: "vendor.example".into(),
        name: "observation".into(),
        schema_digest: sha256_hex(b"first"),
        scope: ExtensionScope::Result,
        direction: ExtensionDirection::EngineToNode,
        cardinality: ExtensionCardinality::Repeated,
        required: false,
        max_bytes: 4,
        control_mutating: false,
        control_fd_arity: (0, 0),
    };
    let mut plan = sample_step_plan(&offer);
    offer.extensions.push(first.clone());
    let mut second = first.clone();
    second.schema_digest = sha256_hex(b"second");
    offer.extensions.push(second.clone());
    offer.validate(nonce).unwrap();
    plan.extensions.push(first.clone());
    plan.validate(&offer).unwrap();
    let mut selected = Selected {
        plan_id: 1,
        effective_limits: plan.limits,
        extension_table: ExtensionRegistry::assign(&plan.extensions).unwrap(),
    };
    let registry = selected.validate(1, &plan).unwrap();
    let id = selected.extension_table.last().unwrap().schema_id;
    let mut buf = ExtWriter::new(128);
    for n in [1, 3, 2] {
        buf.push(id, false, &[n]).unwrap();
    }
    let records = registry
        .validate_container(buf.as_bytes(), first.scope, first.direction)
        .unwrap();
    assert_eq!(
        records.iter().map(|r| r.payload[0]).collect::<Vec<_>>(),
        [1, 3, 2]
    );
    buf.push(id, true, &[4]).unwrap();
    assert!(
        registry
            .validate_container(buf.as_bytes(), first.scope, first.direction)
            .is_err()
    );
    selected.effective_limits.max_unconsumed_tokens -= 1;
    assert!(selected.validate(1, &plan).is_err());
    selected.effective_limits = plan.limits;
    selected.extension_table.last_mut().unwrap().descriptor = second.clone();
    assert!(selected.validate(1, &plan).is_err());
    plan.extensions.push(second);
    assert!(plan.validate(&offer).is_err());
    plan.extensions.pop();
    plan.extensions.last_mut().unwrap().max_bytes += 1;
    assert!(plan.validate(&offer).is_err());
    first.direction = ExtensionDirection::NodeToEngine;
    offer.extensions.push(first.clone());
    offer.validate(nonce).unwrap();
    plan.extensions = offer.extensions.clone();
    plan.extensions.remove(plan.extensions.len() - 2);
    plan.validate(&offer).unwrap();
    first.direction = ExtensionDirection::Bidirectional;
    plan.extensions.push(first);
    assert!(ExtensionRegistry::assign(&plan.extensions).is_err());
}

#[test]
fn request_plan_must_be_able_to_run_and_emit() {
    let mut offer = sample_offer(SessionId([1; 16]));
    let mut plan = sample_step_plan(&offer);
    plan.cache = offer.cache_options[1].clone();
    plan.backing = offer.backing_options[1].clone();
    plan.movement.kind = MovementKind::None;
    offer.movement_options.push(plan.movement.clone());
    plan.resources.requires_kv_preservation = false;
    plan.execution = offer.execution_options[1].clone();
    plan.validate(&offer).unwrap();
    for (max_active, max_delta_tokens) in [(0, 1), (1, 0)] {
        let ExecutionSpec::Request(request) = &mut plan.execution else {
            unreachable!()
        };
        request.max_active = max_active;
        request.max_delta_tokens = max_delta_tokens;
        offer.execution_options[1] = plan.execution.clone();
        assert!(plan.validate(&offer).is_err());
    }
}

#[test]
fn explicit_verify_width_roundtrips_beyond_three_bits() {
    let (positive, _) = build_all_16_golden_messages();
    let mut submit = decode_step_submit(&positive[0].2).unwrap();
    submit.ops.clear();
    let batch = submit.step.as_mut().unwrap();
    batch.shape.mode = ExecMode::SpecVerify;
    batch.shape.spec_width = 9;
    batch.shape.token_rows = 20;
    batch.physical_row_budget = 20;
    batch.verify_width = Some(9);
    for member in &mut batch.members {
        member.spec_width = 9;
        member.action = StepAction::Verify;
    }
    let support = SpeculationSupport::SplitDraftVerify {
        max_width: 9,
        uniform_width: true,
    };
    batch.validate_width(&support).unwrap();
    assert!(batch.validate_width(&SpeculationSupport::None).is_err());
    assert!(
        batch
            .validate_width(&SpeculationSupport::SplitDraftVerify {
                max_width: 8,
                uniform_width: true
            })
            .is_err()
    );
    let bytes = encode_step_submit(&submit).unwrap();
    assert_eq!(decode_step_submit(&bytes).unwrap(), submit);
    let hdr = wire_sizes::KEEL_STEP_SUBMIT_HDR;
    assert_eq!(&bytes[hdr + 28..hdr + 32], &[1, 0, 9, 0]);
    let second = hdr + wire_sizes::KEEL_STEP_HDR + wire_sizes::KEEL_STEP_MEMBER;
    for (action, width) in [
        (StepAction::Draft, 9u16),
        (StepAction::Verify, 7),
        (StepAction::Verify, 10),
    ] {
        let mut invalid = submit.clone();
        let member = &mut invalid.step.as_mut().unwrap().members[1];
        member.action = action;
        member.spec_width = width;
        assert!(encode_step_submit(&invalid).is_err());
        let mut malformed = bytes.clone();
        malformed[second + 8] = action.to_wire();
        malformed[second + 12..second + 14].copy_from_slice(&width.to_le_bytes());
        assert!(decode_step_submit(&malformed).is_err());
    }
    for width in [0, 1, 11] {
        submit.step.as_mut().unwrap().verify_width = Some(width);
        assert!(encode_step_submit(&submit).is_err());
    }
}

fn sample_step_plan(offer: &Offer) -> Plan {
    Plan {
        identity: offer.identity.clone(),
        execution: offer.execution_options[0].clone(),
        roles: vec![ExecutionRole::Generate],
        cache: offer.cache_options[0].clone(),
        backing: offer.backing_options[0].clone(),
        movement: offer.movement_options[0].clone(),
        generation: offer.generation.clone(),
        aux: offer.aux.clone(),
        limits: offer.limits,
        extensions: offer.extensions.clone(),
        resources: ResourcesSpec {
            strict_graph_capture: true,
            allow_eager_fallback_shapes: Vec::new(),
            requires_kv_preservation: true,
            reserved_private_peak_bytes: 1 << 30,
        },
    }
}

// ---------------------------------------------------------------------------
// 1. Legal Combination Matrix & RegionBinding Validation
// ---------------------------------------------------------------------------

#[test]
fn legal_combination_validator_accepts_only_the_five_contract_rows() {
    let owners = [SchedulerOwner::Request, SchedulerOwner::Step];
    let caches = [
        CacheAuthority::Private,
        CacheAuthority::Leased,
        CacheAuthority::Managed,
    ];
    let backings = [
        BackingOwnership::Internal,
        BackingOwnership::EngineExport,
        BackingOwnership::NodeAllocation,
    ];
    let movements = [
        MovementKind::None,
        MovementKind::NativeConnector {
            name: "rdma".into(),
        },
        MovementKind::Fabric,
    ];

    let mut legal_count = 0usize;
    for &o in &owners {
        for &c in &caches {
            for &b in &backings {
                for m in &movements {
                    let expected = matches!(
                        (o, c, b, m),
                        (
                            SchedulerOwner::Request,
                            CacheAuthority::Private,
                            BackingOwnership::Internal,
                            MovementKind::None
                        ) | (
                            SchedulerOwner::Request,
                            CacheAuthority::Leased,
                            BackingOwnership::Internal,
                            MovementKind::NativeConnector { .. }
                        ) | (
                            SchedulerOwner::Request,
                            CacheAuthority::Leased,
                            BackingOwnership::EngineExport,
                            MovementKind::Fabric
                        ) | (
                            SchedulerOwner::Step,
                            CacheAuthority::Managed,
                            BackingOwnership::NodeAllocation | BackingOwnership::EngineExport,
                            MovementKind::None | MovementKind::Fabric
                        )
                    );
                    let got = validate_legal_combination(o, c, b, m).is_ok();
                    assert_eq!(got, expected, "mismatch for ({o:?}, {c:?}, {b:?}, {m:?})");
                    if got {
                        legal_count += 1;
                    }
                }
            }
        }
    }
    assert_eq!(legal_count, 7); // 3 request rows + 2 step backings x 2 movements
    // Empty native connector name is also rejected.
    assert!(
        validate_legal_combination(
            SchedulerOwner::Request,
            CacheAuthority::Leased,
            BackingOwnership::Internal,
            &MovementKind::NativeConnector {
                name: String::new()
            }
        )
        .is_err()
    );
}

#[test]
fn region_binding_checks_last_byte_overflow_and_writable_overlap() {
    let valid = RegionBinding {
        segmented: None,
        region_id: RegionId(1),
        region_gen: 1,
        allocation_id: 100,
        view_id: 1,
        rank: 0,
        gpu_uuid: None,
        kind: KindId(0),
        coverage: Coverage::EveryPage,
        storage: CacheStorage::Fixed,
        part_ids: vec!["k".into(), "v".into()],
        dtype: "bf16".into(),
        packing: "contiguous".into(),
        slot_count: 4,
        backing_extent: 4 * 4096,
        offset: 0,
        placements: vec![
            PartPlacement {
                base: 0,
                stride: 4096,
                len: 2048,
            },
            PartPlacement {
                base: 2048,
                stride: 4096,
                len: 2048,
            },
        ],
        access: AccessRights::READ_WRITE,
        alignment: 64,
        handle_kind: RegionHandleKind::SharedHostMemfd,
        backing: RegionBacking::SharedHostMemfd {
            len: 4 * 4096,
            numa: Some(0),
        },
        sharding: ShardingSpec::default(),
    };
    valid.validate().expect("valid RegionBinding");

    let mut declared = sample_kv_kinds();
    declared.truncate(1);
    declared[0].schema.align = 64;
    validate_state_bindings(&declared, [&valid]).unwrap();
    let mut split = valid.clone();
    split.handle_kind = RegionHandleKind::CudaVmmFd;
    split.backing = RegionBacking::CudaDevice {
        desc_hex: "00".into(),
        handle_kind: split.handle_kind,
    };
    split.segmented = Some(SegmentedRegionSpec {
        base_slots: 2,
        total_slots: 4,
        granularity: 4096,
        ext_initially_mapped: false,
        planes: vec![PlaneSpan {
            va_offset: 0,
            base_len: 8192,
            ext_len: 8192,
        }],
        base_alloc_len: 8192,
        ext_alloc_len: 8192,
    });
    validate_state_bindings(&declared, [&split]).unwrap();
    assert_eq!(split.expected_fd_count(), 1);
    split.segmented.as_mut().unwrap().ext_initially_mapped = true;
    assert_eq!(split.expected_fd_count(), 2);
    assert_eq!(
        serde_json::from_slice::<RegionBinding>(&serde_json::to_vec(&split).unwrap()).unwrap(),
        split
    );
    let mut multi = split.clone();
    multi.backing_extent *= 4;
    let spec = multi.segmented.as_mut().unwrap();
    spec.base_alloc_len *= 4;
    spec.ext_alloc_len *= 4;
    spec.planes = (0..4)
        .map(|i| PlaneSpan {
            va_offset: i * 16384,
            base_len: 8192,
            ext_len: 8192,
        })
        .collect();
    for (initial, expected) in [(false, 4), (true, 8)] {
        multi.segmented.as_mut().unwrap().ext_initially_mapped = initial;
        multi.validate().unwrap();
        assert_eq!(multi.expected_fd_count(), expected);
    }
    let req: KvExtentMap = serde_json::from_str(
        r#"{"region_id":1,"region_gen":1,"rank":0,"mapping_gen":2,"ext_alloc_len":8192}"#,
    )
    .unwrap();
    assert_eq!(req.plane_index, 0);
    split.segmented.as_mut().unwrap().planes[0].base_len = 4096;
    assert!(split.validate().is_err());
    declared[0].schema.layout = "allocation".into();
    assert!(validate_state_bindings(&declared, [&valid]).is_err());
    let mut matching = valid.clone();
    matching.sharding = declared[0].schema.sharding();
    validate_state_bindings(&declared, [&matching]).unwrap();
    matching.part_ids.swap(0, 1);
    assert!(validate_state_bindings(&declared, [&matching]).is_err());

    // Overflowing last byte fails.
    let mut bad_extent = valid.clone();
    bad_extent.backing_extent = 4 * 4096 - 1;
    assert!(bad_extent.validate().is_err());

    // The second plane can start several slots into the first one.
    let mut sparse = valid.clone();
    sparse.placements[0].stride = 2048;
    sparse.placements[0].len = 512;
    sparse.placements[1].stride = 2048;
    sparse.placements[1].base = 4096;
    sparse.placements[1].len = 512;
    assert!(sparse.validate().is_err());
    sparse.placements[1].base += 512;
    sparse.validate().unwrap();
    sparse.placements[1].base = 4096 - 64;
    sparse.placements.reverse();
    assert!(sparse.validate().is_err());

    // Internal overlapping parts fail.
    let mut bad_internal = valid.clone();
    bad_internal.placements[1].base = 1024;
    assert!(bad_internal.validate().is_err());

    // Non-overlapping views on same allocation succeed; overlapping writable views fail.
    let mut second = valid.clone();
    second.view_id = 2;
    second.backing_extent = 8 * 4096;
    second.backing = RegionBacking::SharedHostMemfd {
        len: 8 * 4096,
        numa: Some(0),
    };
    second.offset = 4 * 4096;
    assert!(validate_non_overlapping_views(&[valid.clone(), second.clone()]).is_ok());

    second.offset = 3 * 4096;
    assert!(validate_non_overlapping_views(&[valid.clone(), second.clone()]).is_err());

    // Two read-only views MAY overlap.
    let mut ro1 = valid.clone();
    let mut ro2 = second.clone();
    ro1.access = AccessRights::READ_ONLY;
    ro2.access = AccessRights::READ_ONLY;
    assert!(validate_non_overlapping_views(&[ro1, ro2]).is_ok());
}

// ---------------------------------------------------------------------------
// 2. All 16 Ring Message Families + Shared Golden Positive/Negative Fixtures
// ---------------------------------------------------------------------------

type GoldenRecords = Vec<(&'static str, u16, Vec<u8>)>;

fn build_all_16_golden_messages() -> (GoldenRecords, GoldenRecords) {
    let attempt = AttemptId {
        request_id: 0x0102_0304_0506_0708_090a_0b0c_0d0e_0f10,
        dispatch_gen: 2,
        output_epoch: 3,
        replica_incarnation: 4,
        role_gen: 5,
    };

    let mut gen_ext = ExtWriter::new(1024);
    gen_ext
        .push(
            1,
            true,
            &StdPenalties {
                repetition_penalty: 1.1,
                presence_penalty: 0.25,
                frequency_penalty: 0.5,
                history_scope: PenaltyHistoryScope::PromptAndOutput,
            }
            .encode()
            .unwrap(),
        )
        .unwrap();
    gen_ext
        .push(2, true, &StdMinP { min_p: 0.05 }.encode().unwrap())
        .unwrap();

    let gen_spec = GenerationSpec {
        prompt_len: 257,
        seed: 0x1122_3344_5566_7788,
        max_new_tokens: 128,
        temperature: 0.75,
        top_p: 0.95,
        top_k: 40,
        eos_token_ids: vec![2],
        stop_token_ids: vec![100, 200],
        ext: gen_ext.into_bytes(),
    };

    let snapshot_fixed = SnapshotRef {
        kind: KindId(0),
        storage_mode: StorageMode::FixedPages,
        flags: 1,
        region_id: 1,
        region_gen: 2,
        offset: 7,
        byte_len: 0,
    };
    let snapshot_span = SnapshotRef {
        kind: KindId(1),
        storage_mode: StorageMode::ByteArenaSpans,
        flags: 2,
        region_id: 2,
        region_gen: 3,
        offset: 4096,
        byte_len: 512,
    };

    let continuation = Continuation {
        attempt,
        prompt_len: 257,
        generated_g: 1,
        cursor_c: 257,
        protected_r: 256,
        original_budget: 128,
        pending_token: Some(42),
        pending_logprob: Some(-0.25),
        seed: 999,
        rng_algo: "philox4x32_10".into(),
        rng_state: 77,
        policy_digest: [0xab; 32],
        lookback_includes_pending: false,
        snapshots: vec![snapshot_fixed, snapshot_span],
        history: RetainedHistory::Inline(vec![42]),
        ext: Vec::new(),
    };

    // Tag 1: StepSubmit (all 5 SlotOps + StepBatch with disjoint exhaustive step/member exts)
    let mut step_ext_w = ExtWriter::new(1024);
    step_ext_w.push(8, false, &[1, 2, 3, 4]).unwrap(); // [0..16) step ext
    let m0_off = step_ext_w
        .push(
            7,
            true,
            &encode_std_artifact_spans(&[ArtifactSpan {
                artifact_id: [0x55; 16],
                token_offset: 0,
                token_len: 3,
                row_offset: 0,
                row_len: 3,
            }])
            .unwrap(),
        )
        .unwrap(); // [16..64) member 0 ext
    let m0_len = step_ext_w.len() - m0_off;
    let step_ext_bytes = step_ext_w.into_bytes();

    let slot_a = SlotRef {
        slot: 1,
        generation: 3,
    };
    let slot_b = SlotRef {
        slot: 2,
        generation: 4,
    };

    let step_submit = StepSubmit {
        ticket: Ticket(101),
        ops: vec![
            SlotOp::Acquire {
                slot_ref: slot_a,
                stream_id: StreamId(500),
                attempt,
                role: ExecutionRole::Generate,
                flags: 0,
                spec: gen_spec.clone(),
            },
            SlotOp::MapPages {
                slot_ref: slot_a,
                kind: KindId(0),
                region_id: RegionId(1),
                region_gen: 2,
                first_page: 0,
                access: AccessRights::READ_WRITE,
                entries: PageMapEntries::FixedPages(vec![10, 11, 12]),
            },
            SlotOp::MapPages {
                slot_ref: slot_a,
                kind: KindId(1),
                region_id: RegionId(2),
                region_gen: 3,
                first_page: 0,
                access: AccessRights::READ_WRITE,
                entries: PageMapEntries::ByteArenaSpans(vec![SpanEntry {
                    offset: 0,
                    capacity: 1024,
                    len: 0,
                }]),
            },
            SlotOp::Restore {
                slot_ref: slot_b,
                prompt_len: 257,
                cursor_c: 257,
                protected_r: 256,
                generated_g: 1,
                original_budget: 128,
                rng_seed: 999,
                rng_state: 77,
                pending_token: Some(42),
                pending_logprob: Some(-0.5),
                drop_stale_mappings: true,
                handoff: true,
                snapshots: vec![snapshot_span],
                history_tokens: vec![42],
                ext: Vec::new(),
            },
            SlotOp::Save {
                slot_ref: slot_a,
                position: 256,
                handoff: false,
                targets: vec![SaveTarget {
                    kind: KindId(1),
                    storage_mode: StorageMode::ByteArenaSpans,
                    flags: 0,
                    region_id: 2,
                    region_gen: 3,
                    offset: 2048,
                    capacity: 1024,
                }],
                ext: Vec::new(),
            },
            SlotOp::Release {
                slot_ref: SlotRef {
                    slot: 9,
                    generation: 1,
                },
                flags: 0,
            },
        ],
        step: Some(StepBatch {
            shape: StepShape {
                mode: ExecMode::Mixed,
                member_count: 2,
                token_rows: 4,
                context_class: 4096,
                spec_width: 0,
                variant: 1,
            },
            physical_row_budget: 8,
            verify_width: None,
            members: vec![
                StepMember {
                    slot_ref: slot_a,
                    action: StepAction::Prefill,
                    input_source: InputSource::Tokens,
                    chained: None,
                    spec_width: 0,
                    max_output: 1,
                    position: 0,
                    protected_prefix_end: 0,
                    flags: member_flags_wire::SAMPLE | member_flags_wire::SCORES,
                    tokens_offset: 0,
                    tokens_len: 3,
                    ext_offset: m0_off as u32,
                    ext_len: m0_len as u32,
                },
                StepMember {
                    slot_ref: slot_b,
                    action: StepAction::Decode,
                    input_source: InputSource::Chained,
                    chained: Some(ChainedInput {
                        producer_slot_ref: slot_b,
                        producer_ticket: Ticket(100),
                        result_kind: ChainResultKind::LastSampled,
                    }),
                    spec_width: 0,
                    max_output: 1,
                    position: 257,
                    protected_prefix_end: 256,
                    flags: member_flags_wire::SAMPLE,
                    tokens_offset: 3,
                    tokens_len: 0,
                    ext_offset: 0,
                    ext_len: 0,
                },
            ],
            tokens: vec![11, 22, 33],
            step_ext_bytes: 16,
            ext: step_ext_bytes,
        }),
        ext: Vec::new(),
    };

    // Tag 2: StepDone
    let step_done = StepDone {
        ticket: Ticket(101),
        flags: 0,
        op_statuses: vec![
            OpStatus {
                op_index: 0,
                slot_ref: slot_a,
                status: OpStatusKind::Ok,
                fault_code: 0,
            },
            OpStatus {
                op_index: 4,
                slot_ref: slot_a,
                status: OpStatusKind::Ok,
                fault_code: 0,
            },
        ],
        writes: vec![
            WriteReceipt {
                op_index: 4,
                slot_ref: slot_a,
                target_index: 0,
                kind: KindId(1),
                written_bytes: 512,
            },
            WriteReceipt::page(KindId(1), slot_a, 0, 768),
        ],
        results: vec![
            StepMemberResult {
                slot_ref: slot_a,
                committed_pos: 3,
                accepted_proposals: 0,
                finish_reason: None,
                status: MemberStatus::Ok,
                fault_code: 0,
                tokens: vec![55],
                scores: vec![ScoreEntry {
                    chosen_logprob: -0.25,
                    top_scores: vec![(55, -0.25), (56, -1.5)],
                }],
                ext: Vec::new(),
            },
            StepMemberResult {
                slot_ref: slot_b,
                committed_pos: 258,
                accepted_proposals: 0,
                finish_reason: Some(FinishReason::Eos),
                status: MemberStatus::Ok,
                fault_code: 0,
                tokens: vec![2],
                scores: Vec::new(),
                ext: Vec::new(),
            },
        ],
        ext: Vec::new(),
    };

    // Tag 3: RequestStart
    let req_start = RequestStart {
        stream_id: StreamId(700),
        attempt,
        role: ExecutionRole::Consume,
        adapter_id: "lora-1".into(),
        cache_scope: "tenant-a".into(),
        tokens: TokenInput::Inline(vec![10, 20, 30, 40]),
        artifact_spans: vec![ArtifactSpan {
            artifact_id: [0x33; 16],
            token_offset: 1,
            token_len: 2,
            row_offset: 0,
            row_len: 2,
        }],
        spec: gen_spec,
        continuation: Some(continuation.clone()),
        transfer_reservation: Some(TransferReservation {
            transfer_id: TransferId(9001),
            grant_id: 77,
            grant_gen: 2,
            flags: 1,
            handle: vec![0xde, 0xad, 0xbe, 0xef, 0x01],
        }),
        priority: 10,
        remaining_budget_ms: 5000,
        initial_credit_tokens: 64,
        initial_credit_bytes: 65536,
        ext: Vec::new(),
    };

    // Tag 4: RequestDecision
    let req_decision = RequestDecision {
        stream_id: StreamId(700),
        accepted: false,
        failure: Some(StructuredFailure::new(
            FaultDomain::Execution,
            fault_code_wire::BUSY,
            FaultScope::Stream,
            true,
            MutationStatus::Unapplied,
            "native queue full",
        )),
        ext: Vec::new(),
    };

    // Tag 5: RequestCancel
    let req_cancel = RequestCancel {
        stream_id: StreamId(700),
        reason: CancelReason::ValidationStop,
    };

    // Tag 6: RequestDelta
    let req_delta = RequestDelta {
        stream_id: StreamId(700),
        sequence: 0,
        prompt_progress: 257,
        first_index: 0,
        tokens: vec![42, 43],
        scores: vec![
            ScoreEntry {
                chosen_logprob: -0.125,
                top_scores: vec![(42, -0.125)],
            },
            ScoreEntry {
                chosen_logprob: -0.5,
                top_scores: vec![(43, -0.5), (44, -2.0)],
            },
        ],
        cached_tokens: Some(128),
        ext: Vec::new(),
    };

    // Tag 7: Credit
    let credit = Credit {
        stream_id: StreamId(700),
        cumulative_tokens: 128,
        cumulative_bytes: 131072,
    };

    // Tag 8: RequestEnd
    let req_end = RequestEnd {
        stream_id: StreamId(700),
        next_sequence: 1,
        final_count: 1,
        outcome: RequestOutcome::ProducedCut,
        usage: RequestUsage {
            prompt_tokens: 257,
            generated_tokens: 1,
            cached_tokens: Some(128),
            replayed_tokens: None,
        },
        failure: None,
        cut: Some(continuation),
        ext: Vec::new(),
    };

    // Tag 9: AuxSubmit
    let aux_submit = AuxSubmit {
        ticket: Ticket(202),
        task_schema_id: 3,
        flags: 0,
        input_slices: vec![BufferSlice {
            buffer_id: BufferId(1),
            generation: 1,
            offset: 0,
            byte_len: 4096,
        }],
        output_grants: vec![BufferSlice {
            buffer_id: BufferId(2),
            generation: 1,
            offset: 0,
            byte_len: 8192,
        }],
        artifact_keys: vec![ArtifactKey {
            artifact_id: [0x11; 16],
            content_digest: [0x22; 32],
            scope_digest: [0x33; 16],
            encoder_digest: [0x44; 16],
        }],
        dependencies: vec![Ticket(101)],
        metadata: vec![1, 2, 3],
        ext: Vec::new(),
    };

    // Tag 10: AuxDone
    let aux_done = AuxDone {
        ticket: Ticket(202),
        readers_released: true,
        items: vec![AuxItemResult {
            flags: 1,
            artifact_id: [0x11; 16],
            status: AuxItemStatus::Ok,
            fault_code: 0,
            valid_offset: 0,
            valid_bytes: 2048,
        }],
        ext: Vec::new(),
    };

    // Tag 11: TransferCommand
    let xfer_cmd = TransferCommand {
        ticket: Ticket(303),
        transfer_id: TransferId(9001),
        op: TransferOp::Import,
        has_manifest: true,
        src_grant_gen: 1,
        dst_grant_gen: 2,
        flags: 0,
        manifest_digest: [0x77; 32],
        stream_id: StreamId(700),
        ranges: vec![TransferRange {
            kind: KindId(0),
            part_id: 0,
            src_rank: 0,
            dst_rank: 0,
            src_region_gen: 1,
            dst_region_gen: 2,
            logical_start: 0,
            logical_len: 4,
            byte_offset: 0,
            byte_len: 16384,
        }],
        opaque_handle: vec![0xaa, 0xbb, 0xcc],
        ext: Vec::new(),
    };

    // Tag 12: TransferResult
    let xfer_res = TransferResult {
        ticket: Ticket(303),
        transfer_id: TransferId(9001),
        op: TransferOp::Import,
        status: TransferStatus::Ok,
        grant_gen: 2,
        manifest_digest: [0x77; 32],
        bytes_transferred: 16384,
        opaque_handle: vec![0xdd, 0xee],
        failure: None,
        ext: Vec::new(),
    };

    // Tag 13: CacheSync
    let cache_sync = CacheSync {
        feed_incarnation: 5,
        after_sequence: 42,
        op: CacheSyncOp::RequestSnapshot,
        scope: "tenant-a".into(),
        ext: Vec::new(),
    };

    // Tag 14: CacheEvent
    let cache_event = CacheEvent {
        feed_incarnation: 5,
        sequence: 43,
        kind: CacheEventKind::Store,
        medium: CacheMedium::Device,
        gap_reset: false,
        group_id: 0,
        depth: 2,
        parent_key: Some([0x10; 32]),
        scope: "tenant-a".into(),
        key_space: "keel-v1".into(),
        block_keys: vec![[0x20; 32], [0x30; 32]],
        ext: Vec::new(),
    };

    // Tag 15: AuxCancel
    let aux_cancel = AuxCancel {
        ticket: Ticket(202),
        reason: CancelReason::ClientDisconnected,
    };

    // Tag 16: Pressure
    let pressure = PressureSample {
        incarnation: 7,
        sequence: 19,
        interval_ms: 100,
        active_requests: 12,
        queued_requests: 3,
        throttle_state: ThrottleState::Soft,
        queued_tokens: 1500,
        active_tokens: 8000,
        free_blocks: Some(400),
        free_bytes: None,
        ext: Vec::new(),
    };

    let positives: Vec<(&'static str, u16, Vec<u8>)> = vec![
        (
            "step_submit",
            ring_tags::STEP_SUBMIT,
            encode_step_submit(&step_submit).unwrap(),
        ),
        (
            "step_done",
            ring_tags::STEP_DONE,
            encode_step_done(&step_done).unwrap(),
        ),
        (
            "request_start",
            ring_tags::REQUEST_START,
            encode_request_start(&req_start).unwrap(),
        ),
        (
            "request_decision",
            ring_tags::REQUEST_DECISION,
            encode_request_decision(&req_decision).unwrap(),
        ),
        (
            "request_cancel",
            ring_tags::REQUEST_CANCEL,
            encode_request_cancel(&req_cancel).unwrap(),
        ),
        (
            "request_delta",
            ring_tags::REQUEST_DELTA,
            encode_request_delta(&req_delta).unwrap(),
        ),
        ("credit", ring_tags::CREDIT, encode_credit(&credit).unwrap()),
        (
            "request_end",
            ring_tags::REQUEST_END,
            encode_request_end(&req_end).unwrap(),
        ),
        (
            "aux_submit",
            ring_tags::AUX_SUBMIT,
            encode_aux_submit(&aux_submit).unwrap(),
        ),
        (
            "aux_done",
            ring_tags::AUX_DONE,
            encode_aux_done(&aux_done).unwrap(),
        ),
        (
            "transfer_command",
            ring_tags::TRANSFER_COMMAND,
            encode_transfer_command(&xfer_cmd).unwrap(),
        ),
        (
            "transfer_result",
            ring_tags::TRANSFER_RESULT,
            encode_transfer_result(&xfer_res).unwrap(),
        ),
        (
            "cache_sync",
            ring_tags::CACHE_SYNC,
            encode_cache_sync(&cache_sync).unwrap(),
        ),
        (
            "cache_event",
            ring_tags::CACHE_EVENT,
            encode_cache_event(&cache_event).unwrap(),
        ),
        (
            "aux_cancel",
            ring_tags::AUX_CANCEL,
            encode_aux_cancel(&aux_cancel).unwrap(),
        ),
        (
            "pressure",
            ring_tags::PRESSURE,
            encode_pressure(&pressure).unwrap(),
        ),
    ];

    // Verify Rust round-trips all 16 cleanly.
    assert_eq!(decode_step_submit(&positives[0].2).unwrap(), step_submit);
    assert_eq!(decode_step_done(&positives[1].2).unwrap(), step_done);
    assert_eq!(decode_request_start(&positives[2].2).unwrap(), req_start);
    assert_eq!(
        decode_request_decision(&positives[3].2).unwrap(),
        req_decision
    );
    assert_eq!(decode_request_cancel(&positives[4].2).unwrap(), req_cancel);
    assert_eq!(decode_request_delta(&positives[5].2).unwrap(), req_delta);
    assert_eq!(decode_credit(&positives[6].2).unwrap(), credit);
    assert_eq!(decode_request_end(&positives[7].2).unwrap(), req_end);
    assert_eq!(decode_aux_submit(&positives[8].2).unwrap(), aux_submit);
    assert_eq!(decode_aux_done(&positives[9].2).unwrap(), aux_done);
    assert_eq!(decode_transfer_command(&positives[10].2).unwrap(), xfer_cmd);
    assert_eq!(decode_transfer_result(&positives[11].2).unwrap(), xfer_res);
    assert_eq!(decode_cache_sync(&positives[12].2).unwrap(), cache_sync);
    assert_eq!(decode_cache_event(&positives[13].2).unwrap(), cache_event);
    assert_eq!(decode_aux_cancel(&positives[14].2).unwrap(), aux_cancel);
    assert_eq!(decode_pressure(&positives[15].2).unwrap(), pressure);

    // Negative vectors (corrupted bytes that MUST be rejected by Rust, pure Python, and _fast_ipc.c).
    let mut bad_submit_reserved = positives[0].2.clone();
    bad_submit_reserved[20] = 0xff; // non-zero reserved in StepSubmit header

    let mut bad_submit_trunc = positives[0].2.clone();
    bad_submit_trunc.truncate(20);

    let mut bad_done_zero_ticket = positives[1].2.clone();
    bad_done_zero_ticket[0..8].fill(0);

    let mut bad_done_trailing_nonzero = positives[1].2.clone();
    bad_done_trailing_nonzero.push(0x01);

    let mut bad_cancel_enum = positives[4].2.clone();
    bad_cancel_enum[8..12].copy_from_slice(&99u32.to_le_bytes());

    let mut bad_delta_empty = positives[5].2.clone();
    bad_delta_empty[28..32].copy_from_slice(&0u32.to_le_bytes());

    let mut bad_credit_zero_stream = positives[6].2.clone();
    bad_credit_zero_stream[0..8].fill(0);

    let mut bad_pressure_flags = positives[15].2.clone();
    bad_pressure_flags[29] = 0x80; // invalid flag bit

    let negatives = vec![
        (
            "step_submit_nonzero_reserved",
            ring_tags::STEP_SUBMIT,
            bad_submit_reserved,
        ),
        (
            "step_submit_truncated",
            ring_tags::STEP_SUBMIT,
            bad_submit_trunc,
        ),
        (
            "step_done_zero_ticket",
            ring_tags::STEP_DONE,
            bad_done_zero_ticket,
        ),
        (
            "step_done_nonzero_trailing_pad",
            ring_tags::STEP_DONE,
            bad_done_trailing_nonzero,
        ),
        (
            "request_cancel_invalid_reason",
            ring_tags::REQUEST_CANCEL,
            bad_cancel_enum,
        ),
        (
            "request_delta_empty_tokens",
            ring_tags::REQUEST_DELTA,
            bad_delta_empty,
        ),
        (
            "credit_zero_stream_id",
            ring_tags::CREDIT,
            bad_credit_zero_stream,
        ),
        (
            "pressure_invalid_flags",
            ring_tags::PRESSURE,
            bad_pressure_flags,
        ),
    ];

    (positives, negatives)
}

#[test]
fn golden_wire_vectors_roundtrip_and_match_fixture_file() {
    let (positives, negatives) = build_all_16_golden_messages();

    for (name, tag, bytes) in &positives {
        if tag % 2 == 1 {
            let cmd = decode_command(*tag, bytes).unwrap_or_else(|e| panic!("{name}: {e}"));
            let (rt_tag, rt_bytes) = encode_command(&cmd).unwrap();
            assert_eq!(rt_tag, *tag, "{name} tag");
            assert_eq!(rt_bytes, *bytes, "{name} canonical bytes");
        } else {
            let evt = decode_event(*tag, bytes).unwrap_or_else(|e| panic!("{name}: {e}"));
            let (rt_tag, rt_bytes) = encode_event(&evt).unwrap();
            assert_eq!(rt_tag, *tag, "{name} tag");
            assert_eq!(rt_bytes, *bytes, "{name} canonical bytes");
        }
    }

    for (name, tag, bytes) in &negatives {
        let res = if tag % 2 == 1 {
            decode_command(*tag, bytes).map(|_| ())
        } else {
            decode_event(*tag, bytes).map(|_| ())
        };
        assert!(res.is_err(), "negative fixture {name} must fail decoding");
    }

    // Export or verify shared JSON fixture consumed by Python pytest.
    let fixture_json = serde_json::json!({
        "core_schema_digest": CORE_SCHEMA_DIGEST,
        "protocol_version": PROTOCOL_VERSION,
        "positives": positives.iter().map(|(n, t, b)| serde_json::json!({
            "name": n,
            "tag": t,
            "hex": hex_encode(b),
        })).collect::<Vec<_>>(),
        "negatives": negatives.iter().map(|(n, t, b)| serde_json::json!({
            "name": n,
            "tag": t,
            "hex": hex_encode(b),
        })).collect::<Vec<_>>(),
    });
    let fixture_path =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/golden_wire_v1.json");
    let serialized = serde_json::to_string_pretty(&fixture_json).unwrap() + "\n";
    if std::env::var("KEEL_UPDATE_GOLDEN").as_deref() == Ok("1") || !fixture_path.exists() {
        std::fs::create_dir_all(fixture_path.parent().unwrap()).unwrap();
        std::fs::write(&fixture_path, &serialized).unwrap();
    } else {
        let existing = std::fs::read_to_string(&fixture_path).unwrap();
        assert_eq!(
            existing, serialized,
            "golden_wire_v1.json drifted; rerun with KEEL_UPDATE_GOLDEN=1"
        );
    }
}

// ---------------------------------------------------------------------------
// 3. Control Plane Wire Faults, Schema Digest Rejection Before FD Exchange,
//    Split Reads, Probe Tombstones, Mutation Timeout, and Zero FD Leaks
// ---------------------------------------------------------------------------

#[test]
fn schema_digest_mismatch_rejected_before_any_fd_exchange() {
    let _guard = FD_TEST_LOCK.lock().unwrap();
    let fds_before = count_open_fds();
    {
        let (node_sock, eng_sock) = UnixStream::pair().unwrap();
        node_sock.set_nonblocking(true).unwrap();
        eng_sock.set_nonblocking(true).unwrap();

        let srv = thread::spawn(move || {
            let mut conn = SlaveConn::from_stream(eng_sock).unwrap();
            let mut handler = DummyHandler;
            let (rpc_id, req, fds) = conn.recv_control(Duration::from_secs(2)).unwrap();
            assert!(fds.is_empty());
            conn.handle_control(&mut handler, rpc_id, req, fds, Duration::from_secs(2))
                .unwrap();

            // Even if a buggy peer tries to send AttachRing with FDs after mismatch, slave rejects it
            // and closes all FDs cleanly!
            let (rpc_id2, req2, fds2) = conn.recv_control(Duration::from_secs(2)).unwrap();
            conn.handle_control(&mut handler, rpc_id2, req2, fds2, Duration::from_secs(2))
                .unwrap();
        });

        let mut mux = ControlMux::<ControlReply>::new();
        let bad_hello = ControlRequest::Hello {
            protocol_version: PROTOCOL_VERSION,
            session_id: SessionId::generate(),
            core_schema_digest: "0".repeat(64),
            node_name: "test".into(),
            build_id: "b1".into(),
            limits: LocalLimits::default(),
        };
        let dl = Instant::now() + Duration::from_secs(2);
        let id1 = mux
            .send_request(&node_sock, &bad_hello, &[], false, dl)
            .unwrap();
        let (rep1, rfds1) = mux.wait_reply(&node_sock, id1, false, dl).unwrap();
        assert!(rfds1.is_empty());
        match rep1 {
            ControlReply::Error(f) => {
                assert_eq!(f.domain, FaultDomain::Protocol);
                assert_eq!(f.code, fault_code_wire::SCHEMA_MISMATCH);
            }
            other => panic!("expected SchemaMismatch error, got {other:?}"),
        }

        // Send AttachRing with real FDs -> slave rejects and closes them (no FD leak).
        let (_map, mfd) = Mapping::create(c"test-reject", 4096).unwrap();
        let s1 = Signal::new().unwrap();
        let s2 = Signal::new().unwrap();
        let id2 = mux
            .send_request(
                &node_sock,
                &ControlRequest::AttachRing {
                    plan_id: 1,
                    cmd_capacity: 4096,
                    evt_capacity: 4096,
                },
                &[mfd.as_raw_fd(), s1.fd().as_raw_fd(), s2.fd().as_raw_fd()],
                false,
                dl,
            )
            .unwrap();
        let (rep2, _) = mux.wait_reply(&node_sock, id2, false, dl).unwrap();
        assert!(
            matches!(rep2, ControlReply::Error(f) if f.code == fault_code_wire::SCHEMA_MISMATCH)
        );
        srv.join().unwrap();
    }
    assert_eq!(
        count_open_fds(),
        fds_before,
        "zero FD leaks after schema mismatch"
    );
}

#[test]
fn control_reader_handles_1byte_split_header_body_and_fd_marker_and_rejects_bad_fds() {
    let _guard = FD_TEST_LOCK.lock().unwrap();
    let fds_before = count_open_fds();
    {
        // 1. Split 24B header, JSON body, and 0x66 FD marker across individual writes.
        let (mut tx, rx) = UnixStream::pair().unwrap();
        rx.set_nonblocking(true).unwrap();

        let s1 = Signal::new().unwrap();
        let s2 = Signal::new().unwrap();
        let body = serde_json::to_vec(&ControlRequest::Health).unwrap();
        let hdr = ControlHeader {
            body_len: body.len() as u32,
            kind: CTRL_KIND_REQUEST,
            flags: 0,
            rpc_id: 7,
            fd_count: 2,
        }
        .encode();

        let body_tx = body.clone();
        let writer = thread::spawn(move || {
            for &b in &hdr {
                tx.write_all(&[b]).unwrap();
                thread::sleep(Duration::from_millis(1));
            }
            for chunk in body_tx.chunks(3) {
                tx.write_all(chunk).unwrap();
                thread::sleep(Duration::from_millis(1));
            }
            keel_transport::fdpass::send_fds(
                &tx,
                &[CTRL_FD_MARKER],
                &[s1.fd().as_raw_fd(), s2.fd().as_raw_fd()],
            )
            .unwrap();
        });

        let mut reader = ControlReader::new(CTRL_KIND_REQUEST);
        let (rpc_id, req, fds): (u64, ControlRequest, Vec<OwnedFd>) = reader
            .recv_frame(&rx, Instant::now() + Duration::from_secs(5))
            .unwrap();
        assert_eq!(rpc_id, 7);
        assert_eq!(req, ControlRequest::Health);
        assert_eq!(fds.len(), 2);
        drop(fds);
        writer.join().unwrap();

        // 2. Unexpected FD count (header declares 2, marker sends 1) -> error & FD closed!
        let (mut tx2, rx2) = UnixStream::pair().unwrap();
        rx2.set_nonblocking(true).unwrap();
        let sig = Signal::new().unwrap();
        tx2.write_all(&hdr).unwrap();
        tx2.write_all(&body).unwrap();
        keel_transport::fdpass::send_fds(&tx2, &[CTRL_FD_MARKER], &[sig.fd().as_raw_fd()]).unwrap();
        let mut r2 = ControlReader::new(CTRL_KIND_REQUEST);
        let err = r2
            .recv_frame::<ControlRequest>(&rx2, Instant::now() + Duration::from_secs(2))
            .unwrap_err();
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);

        // 3. Unexpected FD attached to header bytes -> error & FD closed!
        let (tx3, rx3) = UnixStream::pair().unwrap();
        rx3.set_nonblocking(true).unwrap();
        keel_transport::fdpass::send_fds(&tx3, &hdr, &[sig.fd().as_raw_fd()]).unwrap();
        let mut r3 = ControlReader::new(CTRL_KIND_REQUEST);
        let err3 = r3
            .recv_frame::<ControlRequest>(&rx3, Instant::now() + Duration::from_secs(2))
            .unwrap_err();
        assert_eq!(err3.kind(), std::io::ErrorKind::InvalidData);

        // 4. Truncated control frame -> UnexpectedEof.
        let (mut tx4, rx4) = UnixStream::pair().unwrap();
        rx4.set_nonblocking(true).unwrap();
        tx4.write_all(&hdr[..10]).unwrap();
        drop(tx4);
        let mut r4 = ControlReader::new(CTRL_KIND_REQUEST);
        let err4 = r4
            .recv_frame::<ControlRequest>(&rx4, Instant::now() + Duration::from_secs(2))
            .unwrap_err();
        assert_eq!(err4.kind(), std::io::ErrorKind::UnexpectedEof);
    }
    assert_eq!(
        count_open_fds(),
        fds_before,
        "zero FD leaks across all control framing faults"
    );
}

#[test]
fn delayed_probe_reply_tombstone_mutation_timeout_and_tombstone_exhaustion() {
    let _guard = FD_TEST_LOCK.lock().unwrap();
    let fds_before = count_open_fds();
    {
        // A. Delayed probe reply: probe 1 times out -> tombstone=1 -> delayed reply arrives ->
        // probe 2 gets its own reply and tombstone drains to 0!
        let (node_sock, eng_sock) = UnixStream::pair().unwrap();
        node_sock.set_nonblocking(true).unwrap();
        eng_sock.set_nonblocking(true).unwrap();
        let mut mux = ControlMux::<ControlReply>::new();

        let id1 = mux
            .send_request(
                &node_sock,
                &ControlRequest::Health,
                &[],
                true,
                Instant::now() + Duration::from_secs(1),
            )
            .unwrap();
        let err = mux
            .wait_reply(
                &node_sock,
                id1,
                true,
                Instant::now() + Duration::from_millis(20),
            )
            .unwrap_err();
        assert!(matches!(err, MuxError::ProbeTimedOut { rpc_id } if rpc_id == id1));
        assert_eq!(mux.tombstone_count(), 1);

        // Engine reads probe 1 and probe 2, replies to both (probe 1 delayed, with an extra FD? no, clean reply).
        let id2 = mux
            .send_request(
                &node_sock,
                &ControlRequest::Health,
                &[],
                true,
                Instant::now() + Duration::from_secs(1),
            )
            .unwrap();
        let mut eng_reader = ControlReader::new(CTRL_KIND_REQUEST);
        let (r1, _, _) = eng_reader
            .recv_frame::<ControlRequest>(&eng_sock, Instant::now() + Duration::from_secs(1))
            .unwrap();
        let (r2, _, _) = eng_reader
            .recv_frame::<ControlRequest>(&eng_sock, Instant::now() + Duration::from_secs(1))
            .unwrap();
        assert_eq!((r1, r2), (id1, id2));

        let dl = Instant::now() + Duration::from_secs(1);
        send_frame(
            &eng_sock,
            CTRL_KIND_REPLY,
            id1,
            &ControlReply::HealthOk {
                ready: true,
                session_state: SessionState::Active,
                detail: "stale-probe-1".into(),
            },
            &[],
            dl,
        )
        .unwrap();
        send_frame(
            &eng_sock,
            CTRL_KIND_REPLY,
            id2,
            &ControlReply::HealthOk {
                ready: true,
                session_state: SessionState::Active,
                detail: "fresh-probe-2".into(),
            },
            &[],
            dl,
        )
        .unwrap();

        let (reply2, _) = mux.wait_reply(&node_sock, id2, true, dl).unwrap();
        assert_eq!(mux.tombstone_count(), 0);
        assert!(
            matches!(reply2, ControlReply::HealthOk { detail, .. } if detail == "fresh-probe-2")
        );

        // B. Unknown rpc_id reply -> SessionFatal!
        send_frame(
            &eng_sock,
            CTRL_KIND_REPLY,
            99999,
            &ControlReply::ShutdownAck,
            &[],
            dl,
        )
        .unwrap();
        assert!(matches!(
            mux.pump_readable(&node_sock),
            Err(MuxError::SessionFatal(_))
        ));

        // C. Mutation timeout -> SessionFatal!
        let (n2, _e2) = UnixStream::pair().unwrap();
        n2.set_nonblocking(true).unwrap();
        let mut mux2 = ControlMux::<ControlReply>::new();
        let mid = mux2
            .send_request(
                &n2,
                &ControlRequest::Shutdown { drain: true },
                &[],
                false,
                Instant::now() + Duration::from_secs(1),
            )
            .unwrap();
        assert!(matches!(
            mux2.wait_reply(&n2, mid, false, Instant::now() + Duration::from_millis(15)),
            Err(MuxError::SessionFatal(_))
        ));

        // D. Tombstone exhaustion (> CTRL_MAX_TOMBSTONES) -> SessionFatal!
        let (n3, _e3) = UnixStream::pair().unwrap();
        n3.set_nonblocking(true).unwrap();
        let mut mux3 = ControlMux::<ControlReply>::new();
        for i in 0..=CTRL_MAX_TOMBSTONES {
            let pid = mux3
                .send_request(
                    &n3,
                    &ControlRequest::Health,
                    &[],
                    true,
                    Instant::now() + Duration::from_secs(1),
                )
                .unwrap();
            let res = mux3.wait_reply(&n3, pid, true, Instant::now() + Duration::from_millis(1));
            if i < CTRL_MAX_TOMBSTONES {
                assert!(matches!(res, Err(MuxError::ProbeTimedOut { .. })));
            } else {
                assert!(matches!(res, Err(MuxError::SessionFatal(_))));
            }
        }
    }
    assert_eq!(
        count_open_fds(),
        fds_before,
        "zero FD leaks in probe/tombstone/mutation tests"
    );
}

// ---------------------------------------------------------------------------
// 4. Full End-to-End Session Lifecycle + Full Rings in Both Directions
// ---------------------------------------------------------------------------

fn mixed_verify(host: u16, neural: u16) -> StepSubmit {
    let (positive, _) = build_all_16_golden_messages();
    let mut submit = decode_step_submit(&positive[0].2).unwrap();
    submit.ticket = Ticket(2);
    submit.ops.clear();
    let batch = submit.step.as_mut().unwrap();
    batch.shape.mode = ExecMode::SpecVerify;
    batch.shape.spec_width = host.max(neural);
    batch.shape.token_rows = u32::from(host + neural + 2);
    batch.physical_row_budget = batch.shape.token_rows;
    batch.verify_width = Some(host.min(neural) + 1);
    batch.tokens = vec![1; usize::from(host) + 1];
    for (i, m) in batch.members.iter_mut().enumerate() {
        m.action = StepAction::Verify;
        m.spec_width = if i == 0 { host } else { neural };
        m.max_output = m.spec_width + 1;
        m.tokens_offset = 0;
        m.flags = 1;
        m.tokens_len = if i == 0 { u32::from(host) + 1 } else { 0 };
        m.input_source = if i == 0 {
            InputSource::Tokens
        } else {
            InputSource::Chained
        };
        m.chained = (i != 0).then_some(ChainedInput {
            producer_slot_ref: m.slot_ref,
            producer_ticket: Ticket(1),
            result_kind: ChainResultKind::DraftProposal,
        });
    }
    submit
}

#[test]
fn verify_charges_full_input_spans_even_for_a_shorter_target() {
    let support = SpeculationSupport::SplitDraftVerify {
        max_width: 5,
        uniform_width: true,
    };
    let mut submit = mixed_verify(7, 5);
    for (shape, budget, valid) in [
        (12, 12, false),
        (12, 14, false),
        (14, 12, false),
        (15, 14, false),
        (14, 14, true),
        (16, 16, true),
    ] {
        let batch = submit.step.as_mut().unwrap();
        batch.shape.token_rows = shape;
        batch.physical_row_budget = budget;
        assert_eq!(
            batch.validate_selected_width(&support, Some(7)).is_ok(),
            valid,
            "shape={shape}, budget={budget}"
        );
        assert_eq!(encode_step_submit(&submit).is_ok(), valid);
    }
}

#[test]
fn verify_limits_follow_the_source_and_selected_marker() {
    let support = SpeculationSupport::SplitDraftVerify {
        max_width: 5,
        uniform_width: true,
    };
    for k in [6, 7] {
        let mut batch = mixed_verify(k, 5).step.unwrap();
        batch.validate_selected_width(&support, Some(k)).unwrap();
        assert!(batch.validate_selected_width(&support, Some(5)).is_err());
        assert!(batch.validate_selected_width(&support, None).is_err());
        batch.verify_width = Some(7);
        assert!(batch.validate_selected_width(&support, Some(k)).is_err());
        batch.verify_width = None;
        assert!(batch.validate_selected_width(&support, Some(k)).is_err());
        batch.members.truncate(1);
        batch.shape.member_count = 1;
        batch.validate_selected_width(&support, Some(k)).unwrap();
        batch.members[0].tokens_len -= 1;
        assert!(batch.validate_selected_width(&support, Some(k)).is_err());
    }
    let mut batch = mixed_verify(7, 6).step.unwrap();
    assert!(batch.validate_selected_width(&support, Some(7)).is_err());
    batch.shape.mode = ExecMode::SpecDraft;
    batch.verify_width = None;
    batch.members.remove(0);
    batch.members[0].action = StepAction::Draft;
    batch.shape.spec_width = 6;
    assert!(batch.validate_selected_width(&support, Some(7)).is_err());
    let mut offer = DummyHandler.offer(SessionId([1; 16]));
    let mut plan = sample_step_plan(&offer);
    plan.extensions.pop();
    assert!(plan.validate(&offer).is_err());
    let ExecutionSpec::Step(step) = &mut offer.execution_options[0] else {
        unreachable!()
    };
    step.max_host_verify_width = None;
    let json = serde_json::to_value(&offer.execution_options[0]).unwrap();
    assert!(json.get("max_host_verify_width").is_none());
    assert_eq!(
        serde_json::from_value::<ExecutionSpec>(json).unwrap(),
        offer.execution_options[0]
    );
    sample_step_plan(&offer).validate(&offer).unwrap();
}

struct DummyHandler;

impl EngineHandler for DummyHandler {
    fn offer(&self, session_id: SessionId) -> Offer {
        let mut offer = sample_offer(session_id);
        let ExecutionSpec::Step(spec) = &mut offer.execution_options[0] else {
            unreachable!()
        };
        spec.modes
            .extend([ExecMode::SpecDraft, ExecMode::SpecVerify]);
        spec.speculation = SpeculationSupport::SplitDraftVerify {
            max_width: 5,
            uniform_width: true,
        };
        spec.max_host_verify_width = Some(7);
        offer
            .extensions
            .push(keel_engine_protocol::ext::host_verify_descriptor());
        offer
    }

    fn prepare(
        &mut self,
        plan_id: u64,
        purpose: PreparePurpose,
        binding_digest: String,
    ) -> Result<Prepared, StructuredFailure> {
        let shape = StepShape {
            mode: ExecMode::Decode,
            member_count: 1,
            token_rows: 1,
            context_class: 4096,
            spec_width: 0,
            variant: 0,
        };
        Ok(Prepared {
            plan_id,
            purpose,
            binding_digest,
            preserved_kv: true,
            effective_limits: LocalLimits::default(),
            captured_shapes: Some(vec![shape]),
            eager_fallback_shapes: Vec::new(),
            mode_workspaces: vec![ModeWorkspace {
                mode: ExecMode::Decode,
                bytes: 4096,
            }],
            rank_receipts: vec![RankPrepareReceipt {
                rank: 0,
                gpu_uuid: None,
                preserved_kv: true,
                mapped_region_bytes: 16384,
                post_prepare_free_bytes: 14 << 30,
                captured_shapes: Some(vec![shape]),
            }],
        })
    }

    fn activate(
        &mut self,
        plan_id: u64,
        session_id: SessionId,
    ) -> Result<Ready, StructuredFailure> {
        let offer = self.offer(session_id);
        let plan = sample_step_plan(&offer);
        Ok(Ready {
            plan_id,
            session_id,
            registration: Registration {
                identity: plan.identity,
                execution: plan.execution,
                roles: plan.roles,
                cache: plan.cache,
                backing: plan.backing.ownership,
                movement: plan.movement,
                generation: plan.generation,
                aux: plan.aux,
                limits: plan.limits,
                kv_kinds: offer.kv_kinds,
                captured_shapes: Some(vec![StepShape {
                    mode: ExecMode::Decode,
                    member_count: 1,
                    token_rows: 1,
                    context_class: 4096,
                    spec_width: 0,
                    variant: 0,
                }]),
            },
        })
    }
}

#[test]
fn full_session_lifecycle_and_bidirectional_ring_backpressure() {
    let _guard = FD_TEST_LOCK.lock().unwrap();
    let fds_before = count_open_fds();
    {
        let (node_sock, eng_sock) = UnixStream::pair().unwrap();

        // Hold each reader until its writer has actually encountered Full.
        let (cmd_full, allow_commands) = std::sync::mpsc::channel();
        let (evt_full, allow_events) = std::sync::mpsc::channel();
        let eng_thread = thread::spawn(move || {
            let mut conn = SlaveConn::from_stream(eng_sock).unwrap();
            let mut handler = DummyHandler;
            // Control setup loop until Activate + Health
            for _ in 0..7 {
                let (rpc_id, req, fds) = conn.recv_control(Duration::from_secs(5)).unwrap();
                let keep = conn
                    .handle_control(&mut handler, rpc_id, req, fds, Duration::from_secs(5))
                    .unwrap();
                assert!(keep);
            }
            // Drain commands from full cmd ring, then fill evt ring until full and let node drain!
            allow_commands.recv_timeout(Duration::from_secs(5)).unwrap();
            assert_eq!(
                conn.try_pop_command().unwrap(),
                Some(RingCommand::StepSubmit(mixed_verify(7, 5)))
            );
            let mut seen_cmds = 0usize;
            while seen_cmds < 300 {
                if let Some(cmd) = conn.try_pop_command().unwrap() {
                    if let RingCommand::Credit(c) = cmd {
                        assert_eq!(c.stream_id.0, (seen_cmds + 1) as u64);
                        seen_cmds += 1;
                    }
                } else {
                    let _ = conn.wait_any(Duration::from_millis(5));
                }
            }
            let done = StepDone {
                ticket: Ticket(2),
                flags: 0,
                op_statuses: vec![],
                writes: vec![],
                ext: vec![],
                results: mixed_verify(7, 5)
                    .step
                    .unwrap()
                    .members
                    .into_iter()
                    .map(|m| StepMemberResult {
                        slot_ref: m.slot_ref,
                        committed_pos: m.position + 1,
                        accepted_proposals: 0,
                        finish_reason: None,
                        status: MemberStatus::Ok,
                        fault_code: 0,
                        tokens: vec![1],
                        scores: vec![],
                        ext: vec![],
                    })
                    .collect(),
            };
            assert!(conn.try_push_event(&RingEvent::StepDone(done)).unwrap());
            let mut pushed_evts = 0usize;
            let mut saw_evt_full = false;
            while pushed_evts < 300 {
                let evt = RingEvent::Pressure(PressureSample {
                    incarnation: 1,
                    sequence: pushed_evts as u64,
                    interval_ms: 50,
                    active_requests: 1,
                    queued_requests: 0,
                    throttle_state: ThrottleState::Normal,
                    queued_tokens: 0,
                    active_tokens: 10,
                    free_blocks: Some(100),
                    free_bytes: None,
                    ext: Vec::new(),
                });
                if conn.try_push_event(&evt).unwrap() {
                    pushed_evts += 1;
                } else {
                    if !saw_evt_full {
                        evt_full.send(()).unwrap();
                        saw_evt_full = true;
                    }
                    assert!(conn.wait_any(Duration::from_secs(5)).unwrap().1);
                }
            }
            assert!(saw_evt_full, "event ring backpressure must be exercised");

            // Receive Shutdown
            let (rpc_id, req, fds) = conn.recv_control(Duration::from_secs(5)).unwrap();
            let keep = conn
                .handle_control(&mut handler, rpc_id, req, fds, Duration::from_secs(5))
                .unwrap();
            assert!(!keep);
        });

        let cfg = ClientConfig {
            cmd_ring_bytes: 4096,
            evt_ring_bytes: 4096,
            ..ClientConfig::default()
        };
        let mut client = EngineClient::from_stream(node_sock, cfg).unwrap();
        let plan = sample_step_plan(client.offer());
        let sel = client.select(1, plan).unwrap();
        assert!(!sel.extension_table.is_empty());
        client.attach_rings().unwrap();

        let (_map, reg_fd) = Mapping::create(c"test-region", 16384).unwrap();
        let binding = RegionBinding {
            segmented: None,
            region_id: RegionId(1),
            region_gen: 1,
            allocation_id: 1,
            view_id: 1,
            rank: 0,
            gpu_uuid: None,
            kind: KindId(0),
            coverage: Coverage::EveryPage,
            storage: CacheStorage::Fixed,
            part_ids: vec!["k".into(), "v".into()],
            dtype: "bf16".into(),
            packing: "contiguous".into(),
            slot_count: 4,
            backing_extent: 16384,
            offset: 0,
            placements: vec![
                PartPlacement {
                    base: 0,
                    stride: 4096,
                    len: 2048,
                },
                PartPlacement {
                    base: 2048,
                    stride: 4096,
                    len: 2048,
                },
            ],
            access: AccessRights::READ_WRITE,
            alignment: 64,
            handle_kind: RegionHandleKind::SharedHostMemfd,
            backing: RegionBacking::SharedHostMemfd {
                len: 16384,
                numa: Some(0),
            },
            sharding: ShardingSpec::default(),
        };
        let digest = compute_binding_digest(std::slice::from_ref(&binding));
        client.bind_region(binding, &[reg_fd.as_raw_fd()]).unwrap();
        drop(reg_fd);

        let prepared = client.prepare(PreparePurpose::Fresh, digest).unwrap();
        assert!(prepared.preserved_kv);
        let ready = client.activate().unwrap();
        assert_eq!(ready.session_id, client.session_id());
        let (ok, st, _) = client.health().unwrap();
        assert!(ok && st == SessionState::Active);

        assert!(matches!(
            client.submit_command(&RingCommand::StepSubmit(mixed_verify(7, 6))),
            Err(SubmitError::Invalid(_))
        ));
        let cmd = RingCommand::StepSubmit(mixed_verify(7, 5));
        assert_eq!(
            client.submit_counted(&cmd).unwrap(),
            encode_command(&cmd).unwrap().1.len() + RING_REC_HDR_BYTES
        );

        // Push 300 credits into 4096-byte cmd ring (must hit SubmitError::Full & wraparound).
        let mut saw_cmd_full = false;
        let mut sent = 0usize;
        while sent < 300 {
            let cmd = RingCommand::Credit(Credit {
                stream_id: StreamId((sent + 1) as u64),
                cumulative_tokens: 100,
                cumulative_bytes: 1024,
            });
            match client.submit_command(&cmd) {
                Ok(()) => sent += 1,
                Err(SubmitError::Full) => {
                    if !saw_cmd_full {
                        cmd_full.send(()).unwrap();
                        saw_cmd_full = true;
                    }
                    let mut fd = libc::pollfd {
                        fd: client.wait_fd().as_raw_fd(),
                        events: libc::POLLIN,
                        revents: 0,
                    };
                    // SAFETY: fd remains borrowed from the live client.
                    assert_eq!(unsafe { libc::poll(&mut fd, 1, 5000) }, 1);
                    let mut early = Vec::new();
                    client.poll_events(&mut early, 1).unwrap();
                    assert!(early.is_empty());
                }
                Err(e) => panic!("unexpected submit error: {e}"),
            }
        }
        assert!(saw_cmd_full, "command ring backpressure must be exercised");

        allow_events.recv_timeout(Duration::from_secs(5)).unwrap();
        let mut evts = Vec::new();
        let (more, bytes) = client.poll_one_counted(&mut evts).unwrap();
        assert!(more);
        assert_eq!(
            bytes,
            encode_event(&evts[0]).unwrap().1.len() + RING_REC_HDR_BYTES
        );
        while evts.len() < 301 {
            if !client.poll_events(&mut evts, 32).unwrap() && evts.len() < 301 {
                let mut fd = libc::pollfd {
                    fd: client.wait_fd().as_raw_fd(),
                    events: libc::POLLIN,
                    revents: 0,
                };
                // SAFETY: fd remains borrowed from the live client.
                assert_eq!(unsafe { libc::poll(&mut fd, 1, 5000) }, 1);
            }
        }
        assert!(matches!(&evts[0], RingEvent::StepDone(done) if done.ticket == Ticket(2)));
        for (i, e) in evts[1..].iter().enumerate() {
            match e {
                RingEvent::Pressure(p) => assert_eq!(p.sequence, i as u64),
                other => panic!("unexpected event {other:?}"),
            }
        }

        client.shutdown(true).unwrap();
        eng_thread.join().unwrap();
    }
    assert_eq!(
        count_open_fds(),
        fds_before,
        "zero FD leaks across full session"
    );
}

#[test]
fn slave_listener_rejects_an_active_socket_path() {
    let _guard = FD_TEST_LOCK.lock().unwrap();
    let path = std::env::temp_dir().join(format!("keel-live-{}.sock", std::process::id()));
    drop(SlaveListener::bind(&path).unwrap());
    let listener = SlaveListener::bind(&path).unwrap();
    let Err(err) = SlaveListener::bind(&path) else {
        panic!("listener unexpectedly replaced an active socket");
    };
    assert_eq!(err.kind(), std::io::ErrorKind::AddrInUse);
    let _client = UnixStream::connect(&path).unwrap();
    let conn = listener.accept().unwrap();
    assert!(!conn.master_closed().unwrap());
    drop(listener);
    std::fs::remove_file(path).unwrap();
}

#[test]
fn idle_ring_poll_consumes_late_probe_and_rejects_unknown_reply() {
    let _guard = FD_TEST_LOCK.lock().unwrap();
    let (node, engine) = UnixStream::pair().unwrap();
    let (tx, rx) = std::sync::mpsc::channel();
    let (ack, ready) = std::sync::mpsc::channel();
    let worker = thread::spawn(move || {
        let mut conn = SlaveConn::from_stream(engine).unwrap();
        let timeout = Duration::from_secs(3);
        let (id, req, fds) = conn.recv_control(timeout).unwrap();
        conn.handle_control(&mut DummyHandler, id, req, fds, timeout)
            .unwrap();
        let (id, req, fds) = conn.recv_control(timeout).unwrap();
        rx.recv_timeout(timeout).unwrap();
        conn.handle_control(&mut DummyHandler, id, req, fds, timeout)
            .unwrap();
        ack.send(()).unwrap();
        rx.recv_timeout(timeout).unwrap();
        conn.send_reply(id, &ControlReply::ShutdownAck, &[], timeout)
            .unwrap();
        ack.send(()).unwrap();
        let _ = rx.recv_timeout(timeout);
    });
    let mut client = EngineClient::from_stream(node, ClientConfig::default()).unwrap();
    assert!(matches!(
        client.health_with_timeout(Duration::from_millis(30)),
        Err(OpenError::ProbeTimedOut { .. })
    ));
    tx.send(()).unwrap();
    ready.recv().unwrap();
    assert!(!client.poll_events(&mut vec![], 1).unwrap());
    assert_eq!(client.tombstone_count(), 0);
    tx.send(()).unwrap();
    ready.recv().unwrap();
    assert!(client.poll_events(&mut vec![], 1).is_err());
    drop(tx);
    worker.join().unwrap();
}

#[test]
fn replicated_kv_kind_schema_encoding_and_validation() {
    // The default sharding descriptor encodes an empty byte string.
    let default_spec = ShardingSpec::default();
    assert!(default_spec.encode().is_empty());
    let default_json = serde_json::to_string(&default_spec).unwrap();
    assert_eq!(
        default_json,
        r#"{"layout":"","routes":[],"rank_groups":[]}"#
    );

    // Replicated ShardingSpec roundtrips and serializes `replicated: true` after rank_groups.
    let rep_spec = ShardingSpec {
        replicated: true,
        ..ShardingSpec::default()
    };
    let rep_bytes = rep_spec.encode();
    assert_eq!(
        std::str::from_utf8(&rep_bytes).unwrap(),
        r#"{"layout":"","routes":[],"rank_groups":[],"replicated":true}"#
    );
    assert_eq!(ShardingSpec::decode(&rep_bytes).unwrap(), rep_spec);

    // A conversion can select one canonical source. Concatenating copies
    // would count the same logical bytes once for each materialized rank.
    let mut named = ShardingSpec {
        layout: "whole".into(),
        routes: vec![keel_engine_protocol::Route {
            from: "whole".into(),
            to: "sharded".into(),
            planner: "scatter".into(),
        }],
        replicated: true,
        ..ShardingSpec::default()
    };
    assert_eq!(ShardingSpec::decode(&named.encode()).unwrap(), named);
    named.routes[0].planner = "contiguous_shards".into();
    assert!(named.validate().is_err());
    assert!(
        ShardingSpec {
            rank_groups: vec![vec![0, 1]],
            replicated: true,
            ..ShardingSpec::default()
        }
        .validate()
        .is_err()
    );

    let mk_kind = |coverage: Coverage, replicated: bool, ranks: Vec<u32>, len: u64| KvKindSpec {
        id: KindId(0),
        name: "mla_latent".into(),
        coverage,
        schema: CacheKindSchema {
            replicated,
            ..CacheKindSchema::default()
        },
        ranks: ranks
            .into_iter()
            .map(|rank| KvRankSpec {
                rank,
                gpu_uuid: None,
                gpu_ordinal: Some(rank),
                numa: Some(0),
                slot_bytes: len,
                parts: vec![PartSpec { offset: 0, len }],
                part_ids: vec!["mla.2".into()],
                dtype: "uint8".into(),
                packing: "fixture-planar".into(),
                layout: KvLayout::LayerMajor,
            })
            .collect(),
    };

    // Valid TP4 replicated EveryPage kind; persistent_ranks picks canonical rank 0 even if unordered.
    let tp4_rep = mk_kind(Coverage::EveryPage, true, vec![2, 0, 3, 1], 46_080);
    tp4_rep.validate().unwrap();
    assert!(tp4_rep.is_replicated());
    let pranks = tp4_rep.persistent_ranks();
    assert_eq!(pranks.len(), 1);
    assert_eq!(pranks[0].rank, 0);

    // Non-replicated keeps all 4 ranks.
    let tp4_sharded = mk_kind(Coverage::EveryPage, false, vec![0, 1, 2, 3], 46_080);
    tp4_sharded.validate().unwrap();
    assert_eq!(tp4_sharded.persistent_ranks().len(), 4);

    // Cross-TP replicated transfer is valid; replicated <-> non-replicated is rejected.
    let tp1_rep = mk_kind(Coverage::EveryPage, true, vec![0], 46_080);
    let tp2_rep = mk_kind(Coverage::EveryPage, true, vec![0, 1], 46_080);
    assert!(tp4_rep.can_transfer_to(&tp1_rep));
    assert!(tp1_rep.can_transfer_to(&tp4_rep));
    assert!(tp4_rep.can_transfer_to(&tp2_rep));
    assert!(!tp4_rep.can_transfer_to(&tp4_sharded));
    assert!(!tp4_sharded.can_transfer_to(&tp4_rep));

    // Replicated rejected on Handoff, Boundary, Span, or mismatched per-rank part lengths.
    assert!(
        mk_kind(Coverage::Handoff, true, vec![0, 1], 46_080)
            .validate()
            .is_err()
    );
    assert!(
        mk_kind(Coverage::Boundary, true, vec![0, 1], 46_080)
            .validate()
            .is_err()
    );
    let mut bad_span = mk_kind(Coverage::EveryPage, true, vec![0, 1], 4096);
    bad_span.schema.storage = CacheStorage::Span;
    bad_span.schema.max_object_bytes = 4096;
    assert!(bad_span.validate().is_err());

    let mut bad_rank_len = mk_kind(Coverage::EveryPage, true, vec![0, 1], 46_080);
    bad_rank_len.ranks[1].parts[0].len = 23_040;
    assert!(bad_rank_len.validate().is_err());
}

#[test]
fn allocation_groups_preserve_payload_meaning_when_slots_change_owner() {
    let mut k = sample_kv_kinds().remove(0);
    k.schema.layout = "striped".into();
    k.schema.rank_groups = vec![vec![0], vec![1]];
    let mut other = k.ranks[0].clone();
    other.rank = 1;
    k.ranks.push(other);
    k.validate().unwrap();
    k.ranks[1].part_ids.swap(0, 1);
    assert!(k.validate().is_err());
    k.ranks[1].part_ids.swap(0, 1);
    k.ranks[1].dtype = "fp16".into();
    assert!(k.validate().is_err());
}
