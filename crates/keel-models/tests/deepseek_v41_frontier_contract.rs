//! Contract and mock engine verification for `vendor.deepseek_v41.frontier_restore`
//! and `deepseek_v41::Replay` chunked `L` + restore extension encoding.

#[path = "common/frontier.rs"]
mod frontier;
use keel_engine::ReplayAdapter;
use keel_engine_mock::{MockConfig, mock_binary_path};
use keel_engine_protocol::{
    ExtReader, ExtWriter, ExtensionCardinality, ExtensionDescriptor, ExtensionDirection,
    ExtensionRegistry, ExtensionScope, GenerationSpec, KindId, OpStatusKind, PreparePurpose,
    RingCommand, RingEvent, SaveTarget, SlotOp, SlotRef, SnapshotRef, StepSubmit, StorageMode,
    StreamId, Ticket, compute_binding_digest, sha256_hex,
};
use keel_models::deepseek_v41::replay::{
    DEEPSEEK_V41_DEFAULT_FULL_C2_MASK, FEATURE_DEEPSEEK_V41_FRONTIER_RESTORE,
};
use keel_models::deepseek_v41::replay::{Replay, encode_frontier_restore};
use keel_models::deepseek_v41::wire::{
    DEEPSEEK_V41_FRONTIER_FLAG_DROP_LATE_DRAFT, DEEPSEEK_V41_FRONTIER_FLAG_HAS_PENDING_C2_MASK,
    DEEPSEEK_V41_FRONTIER_FLAG_HAS_PRIVATE_TAIL, DEEPSEEK_V41_FRONTIER_FLAG_IS_HANDOFF,
    DEEPSEEK_V41_FRONTIER_GROUP_DRAFT, DEEPSEEK_V41_FRONTIER_GROUP_EARLY,
    DEEPSEEK_V41_FRONTIER_GROUP_LATE, DEEPSEEK_V41_FRONTIER_RESTORE_BYTES,
    DEEPSEEK_V41_FRONTIER_RESTORE_DIGEST, DEEPSEEK_V41_FRONTIER_RESTORE_VERSION,
    DeepSeekV41FrontierRestore, FrontierLimits, deepseek_v41_frontier_restore_descriptor,
    mock_restore_validator,
};
use keel_scheduling::kv::{
    FrontierCandidate, GroupRange, GroupRanges, RestorePolicy, TailCopyDescriptor, TailCopySource,
    plan_restore,
};

fn fixture_policy(page_tokens: u32, support_spec: bool) -> RestorePolicy {
    use keel_engine::ReplayAdapter;
    let mut caps = keel_engine_mock::MockConfig {
        page_tokens,
        support_spec,
        ..Default::default()
    }
    .capabilities();
    caps.replay = Some(keel_models::deepseek_v41::replay::Replay::default().requirements(&caps));
    RestorePolicy::from_caps(&caps)
}

fn build_deepseek_v41_registry(with_frontier_restore: bool) -> ExtensionRegistry {
    let descs = frontier::descriptors(with_frontier_restore);
    let bindings = ExtensionRegistry::assign(&descs).unwrap();
    ExtensionRegistry::from_bindings(&bindings).unwrap()
}

#[test]
fn retry_requires_text_only_in_the_aligned_reconstruction_interval() {
    let replay = Replay {
        window: 128,
        late_tail: 140,
    };
    let descriptor = ExtensionDescriptor {
        namespace: "vendor.deepseek_v41".into(),
        name: "retry_window".into(),
        schema_digest: sha256_hex(
            b"vendor.deepseek_v41.retry_window:restore:<QII;u32[]:start,lookback,media,ids",
        ),
        scope: ExtensionScope::Restore,
        direction: ExtensionDirection::NodeToEngine,
        cardinality: ExtensionCardinality::Singleton,
        required: true,
        max_bytes: 608,
        control_mutating: false,
        control_fd_arity: (0, 0),
    };
    let bind =
        |d| ExtensionRegistry::from_bindings(&ExtensionRegistry::assign(&[d]).unwrap()).unwrap();
    for change in [
        |d: &mut ExtensionDescriptor| d.schema_digest = sha256_hex(b"another layout"),
        |d: &mut ExtensionDescriptor| d.max_bytes = 16,
        |d: &mut ExtensionDescriptor| d.required = false,
        |d: &mut ExtensionDescriptor| d.cardinality = ExtensionCardinality::Repeated,
    ] {
        let mut incompatible = descriptor.clone();
        change(&mut incompatible);
        assert!(!replay.supports_retry(&bind(incompatible), &[], 301));
    }
    let registry = bind(descriptor);
    let image = |span| keel_engine::MediaInput {
        span,
        digest: [1; 16],
    };
    // Cursor 301 rounds the first consumed row down to 160. Lookback IDs
    // are context only and do not require vision embeddings.
    assert!(replay.supports_retry(&registry, &[image((90, 160)), image((301, 400))], 301));
    assert!(!replay.supports_retry(&registry, &[image((90, 161))], 301));
    assert!(!replay.supports_retry(&registry, &[image((300, 401))], 301));
    assert!(replay.supports_retry(&registry, &[image((90, 161))], 302));
    assert!(replay.supports_retry(&registry, &[image((0, 16))], 0));
    assert!(replay.supports_retry(
        &build_deepseek_v41_registry(false),
        &[image((90, 161))],
        301
    ));
}

#[test]
fn replay_adapter_emits_fixed_l_and_frontier_restore_tlv() {
    let replay = Replay {
        window: 128,
        late_tail: 140,
    };
    let reg = build_deepseek_v41_registry(true);

    // N=141: F=C=8192, P=8333 -> L=8193 fixed across every chunk, including final chunk < 140.
    let policy = fixture_policy(64, true);
    let cand = FrontierCandidate {
        generation: 1,
        source_position: 8192,
        common_prefix_end: 8192,
        anchor_incarnation_matches: true,
        fragment: None,
        saved_groups: GroupRanges::from([GroupRange::new(8064, 8192); 3]),
        residual_mask_at_f: 0,
        residual_complete_at_f: false,
        transfer_cost: 0,
    };
    let plan = plan_restore(&policy, 8333, 8192, &[], &[cand]);
    assert_eq!(plan.anchor(1), 8193);
    assert!(plan.anchor(1) > plan.cursor);

    // Every chunk receives exact L=8193 (including final chunk [8300, 8333) of len 33 < 140).
    for (s, e) in [(8192, 8256), (8256, 8300), (8300, 8333)] {
        let (_, bytes) = replay
            .prefill(&reg, 8333, s, e, 8192, Some(&plan))
            .unwrap()
            .expect("prefill ext");
        let presence = u32::from_le_bytes(bytes[0..4].try_into().unwrap());
        let late_from = u64::from_le_bytes(bytes[8..16].try_into().unwrap());
        let seed_from = u64::from_le_bytes(bytes[16..24].try_into().unwrap());
        assert_eq!(presence, 3);
        assert_eq!(late_from, 8193);
        assert_eq!(seed_from, 8193);
    }

    // Restore emits both engram_lookback and frontier_restore records.
    let prompt: Vec<u32> = (0..8333).map(|i| (i % 200) as u32 + 1).collect();
    let ext = replay
        .restore(&reg, &prompt, &[], plan.cursor, Some(&plan))
        .unwrap();
    let recs: Vec<_> = ExtReader::new(&ext).map(|r| r.unwrap()).collect();
    assert_eq!(recs.len(), 2);
    let fr = DeepSeekV41FrontierRestore::decode(recs[1].payload).unwrap();
    assert_eq!(fr.version, DEEPSEEK_V41_FRONTIER_RESTORE_VERSION);
    assert_eq!(fr.flags, DEEPSEEK_V41_FRONTIER_FLAG_DROP_LATE_DRAFT);
    assert_eq!(fr.source_position, 8192);
    assert_eq!(fr.restore_cursor, 8192);
    assert_eq!(fr.protected_end, 8192);
    assert_eq!(fr.late_from, 8193);
    assert_eq!((fr.early_begin, fr.early_end), (8064, 8192));
    assert_eq!((fr.late_begin, fr.late_end), (8193, 8193));
    assert_eq!((fr.draft_begin, fr.draft_end), (8193, 8193));
    assert_eq!(fr.selected_groups_mask, DEEPSEEK_V41_FRONTIER_GROUP_EARLY);

    // Peer that did NOT negotiate vendor.deepseek_v41.frontier_restore rejects clipped/dropped plan!
    let legacy_reg = build_deepseek_v41_registry(false);
    assert!(
        replay
            .restore(&legacy_reg, &prompt, &[], plan.cursor, Some(&plan))
            .is_err()
    );
}

#[test]
fn mock_engine_negotiates_validates_and_rejects_malformed_frontier_restore() {
    let bin = mock_binary_path();
    assert!(
        bin.exists(),
        "keel-engine-mock binary missing at {}",
        bin.display()
    );

    let cfg = MockConfig {
        page_tokens: 64,
        max_seqs: 4,
        max_batch_tokens: 256,
        has_boundary: false,
        has_handoff: true,
        reusable_frontier: true,
        extensions: vec![deepseek_v41_frontier_restore_descriptor()],
        ..MockConfig::default()
    };
    // 1. Verify SessionDriver capabilities feature projection for vendor.deepseek_v41.frontier_restore.
    let mut session = keel_engine::SessionDriver::spawn({
        let mut sc = keel_engine_protocol::SpawnConfig::new(&bin);
        sc.args.push("--config-json".into());
        sc.args.push(serde_json::to_string(&cfg).unwrap());
        sc
    })
    .expect("spawn SessionDriver");
    assert!(
        session
            .capabilities()
            .has_feature(FEATURE_DEEPSEEK_V41_FRONTIER_RESTORE)
    );
    let _ = session.shutdown(false);

    // 2. Drive raw StepSubmit over EngineClient to test valid & malformed frontier_restore.
    let (host, engine) = std::os::unix::net::UnixStream::pair().unwrap();
    let limits = FrontierLimits {
        sliding_window: 128,
        expected_c2_mask: DEEPSEEK_V41_DEFAULT_FULL_C2_MASK,
        has_draft: cfg.support_spec,
    };
    let mock = cfg.clone();
    let worker = std::thread::spawn(move || {
        let conn = keel_engine_protocol::SlaveConn::from_stream(engine).unwrap();
        keel_engine_mock::run_slave_with_restore_hook(mock, conn, mock_restore_validator(limits))
    });
    let mut client = keel_engine_protocol::EngineClient::from_stream(host, Default::default())
        .expect("open mock EngineClient");
    let o = client.offer().clone();
    let plan = keel_engine_protocol::Plan {
        identity: o.identity.clone(),
        execution: o.execution_options[0].clone(),
        roles: o.roles.clone(),
        cache: o.cache_options[0].clone(),
        backing: o.backing_options[0].clone(),
        movement: o.movement_options[0].clone(),
        generation: o.generation.clone(),
        aux: o.aux.clone(),
        limits: o.limits,
        extensions: o.extensions.clone(),
        resources: keel_engine_protocol::ResourcesSpec {
            strict_graph_capture: false,
            allow_eager_fallback_shapes: vec![],
            requires_kv_preservation: false,
            reserved_private_peak_bytes: 0,
        },
    };
    let selected = client.select(1, plan).expect("select");
    let reg = ExtensionRegistry::from_bindings(&selected.extension_table).unwrap();
    let fr_id = reg
        .lookup(
            "vendor.deepseek_v41",
            "frontier_restore",
            ExtensionScope::Restore,
            ExtensionDirection::NodeToEngine,
        )
        .expect("vendor.deepseek_v41.frontier_restore negotiated");
    let desc = reg.get(fr_id).unwrap();
    assert_eq!(desc.schema_digest, DEEPSEEK_V41_FRONTIER_RESTORE_DIGEST);
    assert_eq!(desc.max_bytes, DEEPSEEK_V41_FRONTIER_RESTORE_BYTES as u32);
    client.attach_rings().expect("attach rings");

    // Bind host shared memfds for EveryPage (KindId(0)) and Handoff (KindId(1)).
    let mut bindings = Vec::new();
    let mut _maps = Vec::new();
    for i in 0..2u16 {
        let b = cfg.binding(KindId(i), 0, 8);
        let (map, fd) =
            keel_engine_protocol::SharedMapping::create(c"mock-fr-test", b.backing_extent as usize)
                .unwrap();
        client
            .bind_region(b.clone(), &[std::os::fd::AsRawFd::as_raw_fd(&fd)])
            .unwrap();
        bindings.push(b);
        _maps.push(map);
    }
    let digest = compute_binding_digest(&bindings);
    client
        .prepare(PreparePurpose::Fresh, digest)
        .expect("prepare");
    client.activate().expect("activate");
    let handoff_pool_id = bindings[1].region_id.0;

    // Acquire slot 0, set position 130, and save a frontier at F=130.
    let slot0 = SlotRef {
        slot: 0,
        generation: 1,
    };
    let acq0 = SlotOp::Acquire {
        slot_ref: slot0,
        stream_id: StreamId(1),
        attempt: Default::default(),
        role: keel_engine_protocol::ExecutionRole::Generate,
        flags: 0,
        spec: GenerationSpec {
            prompt_len: 140,
            max_new_tokens: 16,
            seed: 7,
            temperature: 0.0,
            top_p: 1.0,
            top_k: -1,
            eos_token_ids: vec![],
            stop_token_ids: vec![],
            ext: vec![],
        },
    };
    let set_pos = SlotOp::Restore {
        slot_ref: slot0,
        prompt_len: 140,
        cursor_c: 130,
        protected_r: 128,
        generated_g: 0,
        original_budget: 16,
        rng_seed: 7,
        rng_state: 0,
        pending_token: None,
        pending_logprob: None,
        drop_stale_mappings: false,
        handoff: false,
        snapshots: vec![],
        history_tokens: vec![],
        ext: vec![],
    };
    let save0 = SlotOp::Save {
        slot_ref: slot0,
        position: 130,
        handoff: false,
        targets: vec![SaveTarget {
            kind: KindId(1),
            storage_mode: StorageMode::FixedPages,
            flags: 0,
            region_id: handoff_pool_id,
            region_gen: 1,
            offset: 0,
            capacity: 0,
        }],
        ext: vec![],
    };
    let submit = |cli: &mut keel_engine_protocol::EngineClient, ticket: u64, ops: Vec<SlotOp>| {
        cli.submit_command(&RingCommand::StepSubmit(StepSubmit {
            ticket: Ticket(ticket),
            ops,
            step: None,
            ext: vec![],
        }))
        .unwrap();
        let mut evs = vec![];
        loop {
            cli.poll_events(&mut evs, 1).unwrap();
            if let Some(RingEvent::StepDone(d)) = evs.pop() {
                return d;
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    };
    let d1 = submit(&mut client, 1, vec![acq0, set_pos, save0]);
    assert!(d1.op_statuses.iter().all(|s| s.status == OpStatusKind::Ok));

    // Acquire slot 1 and restore with valid clipped vendor.deepseek_v41.frontier_restore (F=130, C=128).
    let slot1 = SlotRef {
        slot: 1,
        generation: 1,
    };
    let acq1 = SlotOp::Acquire {
        slot_ref: slot1,
        stream_id: StreamId(2),
        attempt: Default::default(),
        role: keel_engine_protocol::ExecutionRole::Generate,
        flags: 0,
        spec: GenerationSpec {
            prompt_len: 160,
            max_new_tokens: 16,
            seed: 9,
            temperature: 0.0,
            top_p: 1.0,
            top_k: -1,
            eos_token_ids: vec![],
            stop_token_ids: vec![],
            ext: vec![],
        },
    };
    let valid_fr = DeepSeekV41FrontierRestore {
        version: 1,
        flags: 0,
        source_position: 130,
        restore_cursor: 128,
        protected_end: 128,
        late_from: 128,
        early_begin: 2,
        early_end: 128,
        late_begin: 2,
        late_end: 128,
        draft_begin: 2,
        draft_end: 128,
        pending_c2_mask: 0,
        selected_groups_mask: DEEPSEEK_V41_FRONTIER_GROUP_EARLY
            | DEEPSEEK_V41_FRONTIER_GROUP_LATE
            | DEEPSEEK_V41_FRONTIER_GROUP_DRAFT,
    };
    let mut w = ExtWriter::new(128);
    w.push(fr_id, true, &valid_fr.encode().unwrap()).unwrap();
    let valid_restore = SlotOp::Restore {
        slot_ref: slot1,
        prompt_len: 160,
        cursor_c: 128,
        protected_r: 128,
        generated_g: 0,
        original_budget: 16,
        rng_seed: 9,
        rng_state: 0,
        pending_token: None,
        pending_logprob: None,
        drop_stale_mappings: false,
        handoff: false,
        snapshots: vec![SnapshotRef {
            kind: KindId(1),
            storage_mode: StorageMode::FixedPages,
            flags: 0,
            region_id: handoff_pool_id,
            region_gen: 1,
            offset: 0,
            byte_len: 0,
        }],
        history_tokens: vec![],
        ext: w.into_bytes(),
    };
    let d2 = submit(&mut client, 2, vec![acq1, valid_restore]);
    assert!(d2.op_statuses.iter().all(|s| s.status == OpStatusKind::Ok));

    // Reject malformed/incompatible frontier_restore payloads BEFORE mutating slot state.
    let mut bad_payloads: Vec<Vec<u8>> = Vec::new();
    let mut bad_ver = valid_fr.encode().unwrap();
    bad_ver[0..4].copy_from_slice(&99u32.to_le_bytes());
    bad_payloads.push(bad_ver.to_vec());

    let mut bad_c_gt_f = valid_fr.encode().unwrap();
    bad_c_gt_f[8..16].copy_from_slice(&100u64.to_le_bytes()); // F=100 < C=128
    bad_payloads.push(bad_c_gt_f.to_vec());

    let mut bad_drop = valid_fr.encode().unwrap();
    bad_drop[4..8].copy_from_slice(&DEEPSEEK_V41_FRONTIER_FLAG_DROP_LATE_DRAFT.to_le_bytes());
    bad_payloads.push(bad_drop.to_vec());

    bad_payloads.push(vec![0u8; 32]); // truncated payload

    let mut malformed = bad_payloads
        .into_iter()
        .map(|payload| {
            let mut writer = ExtWriter::new(128);
            writer.push(fr_id, true, &payload).unwrap();
            writer.into_bytes()
        })
        .collect::<Vec<_>>();
    let payload = valid_fr.encode().unwrap();
    let mut duplicate = ExtWriter::new(256);
    duplicate.push(fr_id, true, &payload).unwrap();
    duplicate.push(fr_id, true, &payload).unwrap();
    malformed.push(duplicate.into_bytes());
    let mut optional = ExtWriter::new(128);
    optional.push(fr_id, false, &payload).unwrap();
    malformed.push(optional.into_bytes());

    for (i, ext) in malformed.into_iter().enumerate() {
        let bad_restore = SlotOp::Restore {
            slot_ref: slot1,
            prompt_len: 160,
            cursor_c: 128,
            protected_r: 128,
            generated_g: 0,
            original_budget: 16,
            rng_seed: 9,
            rng_state: 0,
            pending_token: None,
            pending_logprob: None,
            drop_stale_mappings: false,
            handoff: false,
            snapshots: vec![SnapshotRef {
                kind: KindId(1),
                storage_mode: StorageMode::FixedPages,
                flags: 0,
                region_id: handoff_pool_id,
                region_gen: 1,
                offset: 0,
                byte_len: 0,
            }],
            history_tokens: vec![],
            ext,
        };
        let d_bad = submit(&mut client, 10 + i as u64, vec![bad_restore]);
        assert_eq!(
            d_bad.op_statuses[0].status,
            OpStatusKind::Failed,
            "malformed payload #{i} must be rejected"
        );
        assert_eq!(d_bad.op_statuses[0].fault_code, 12);
    }

    // Also test encode_frontier_restore for odd F=8255 with private tail & handoff.
    let policy = fixture_policy(64, true);
    let cand_odd = FrontierCandidate {
        generation: 3,
        source_position: 8255,
        common_prefix_end: 8255,
        anchor_incarnation_matches: true,
        fragment: Some(TailCopyDescriptor {
            page_index: 128,
            valid_tokens: 63,
            source: TailCopySource::FrontierPrivateTail {
                frontier_generation: 3,
                source_tail_tokens: 63,
            },
        }),
        saved_groups: GroupRanges::from([GroupRange::new(8127, 8255); 3]),
        residual_mask_at_f: DEEPSEEK_V41_DEFAULT_FULL_C2_MASK,
        residual_complete_at_f: true,
        transfer_cost: 0,
    };
    let odd_plan = plan_restore(&policy, 8287, 8192, &[], &[cand_odd]);
    let odd_wire = encode_frontier_restore(&odd_plan).unwrap();
    assert_eq!(
        odd_wire.flags,
        DEEPSEEK_V41_FRONTIER_FLAG_HAS_PENDING_C2_MASK
            | DEEPSEEK_V41_FRONTIER_FLAG_HAS_PRIVATE_TAIL
    );
    assert_eq!(odd_wire.pending_c2_mask, DEEPSEEK_V41_DEFAULT_FULL_C2_MASK);
    assert_eq!(odd_wire.flags & DEEPSEEK_V41_FRONTIER_FLAG_IS_HANDOFF, 0);
    let mut handoff = odd_wire;
    handoff.flags |= DEEPSEEK_V41_FRONTIER_FLAG_IS_HANDOFF;
    let validate = |wire: &DeepSeekV41FrontierRestore| {
        wire.validate_for_restore(8255, 8255, 8192, true, true, limits)
    };
    validate(&handoff).unwrap();
    assert!(
        handoff
            .validate_for_restore(
                8255,
                8255,
                8192,
                true,
                true,
                FrontierLimits {
                    has_draft: false,
                    ..limits
                },
            )
            .is_err()
    );
    handoff.pending_c2_mask |= 1 << 12;
    assert!(validate(&handoff).is_err());
    handoff.pending_c2_mask = 0;
    handoff.flags &= !DEEPSEEK_V41_FRONTIER_FLAG_HAS_PENDING_C2_MASK;
    assert!(validate(&handoff).is_err());

    client.shutdown(false).unwrap();
    worker.join().unwrap().unwrap();
}
