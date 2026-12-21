use std::time::{Duration, Instant};

use keel_engine_mock::{MockConfig, MockScenario};
use keel_engine_protocol::*;
fn select(client: &mut EngineClient) {
    let o = client.offer();
    let p = Plan {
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
        resources: ResourcesSpec {
            strict_graph_capture: false,
            allow_eager_fallback_shapes: vec![],
            requires_kv_preservation: false,
            reserved_private_peak_bytes: 0,
        },
    };
    client.select(1, p).unwrap();
    client.attach_rings().unwrap();
}

fn activate(mut client: EngineClient) -> EngineClient {
    let cfg = MockConfig::default();
    select(&mut client);
    for i in 0..3 {
        let b = cfg.binding(KindId(i), 0, 2);
        let (_, fd) = SharedMapping::create(c"test", 256).unwrap();
        client
            .bind_region(b, &[std::os::fd::AsRawFd::as_raw_fd(&fd)])
            .unwrap();
    }
    client
        .prepare(
            PreparePurpose::Fresh,
            compute_binding_digest(
                &(0..3)
                    .map(|i| cfg.binding(KindId(i), 0, 2))
                    .collect::<Vec<_>>(),
            ),
        )
        .unwrap();
    client.activate().unwrap();
    client
}

#[test]
fn four_plane_extent_partial_rollback_and_retry() {
    use std::os::fd::AsRawFd;

    let cfg = MockConfig {
        layout: KvLayout::LayerMajor,
        layer_planes: 4,
        has_boundary: false,
        has_handoff: false,
        extensions: ext::elastic_descriptors()
            .into_iter()
            .filter(|d| d.name.starts_with("kv_extent"))
            .collect(),
        ..Default::default()
    };
    for initial in [false, true] {
        let mut client = cfg.spawn(env!("CARGO_BIN_EXE_keel-engine-mock")).unwrap();
        select(&mut client);
        let mut binding = cfg.binding(KindId(0), 0, 8);
        let mut planes = vec![];
        for (i, part) in binding.placements.iter_mut().enumerate() {
            part.base = i as u64 * 256;
            part.stride = 32;
            planes.push(PlaneSpan {
                va_offset: part.base,
                base_len: 128,
                ext_len: 128,
            });
        }
        binding.segmented = Some(SegmentedRegionSpec {
            base_slots: 4,
            total_slots: 8,
            granularity: 32,
            ext_initially_mapped: initial,
            planes,
            base_alloc_len: 512,
            ext_alloc_len: 512,
        });
        let (_, fd) = SharedMapping::create(c"planes", 1024).unwrap();
        let fd = fd.as_raw_fd();
        let count = if initial { 8 } else { 4 };
        assert!(client.bind_region(binding.clone(), &[fd]).is_err());
        client
            .bind_region(binding.clone(), &vec![fd; count])
            .unwrap();
        client
            .prepare(PreparePurpose::Fresh, compute_binding_digest(&[binding]))
            .unwrap();
        client.activate().unwrap();
        if initial {
            assert!(client.kv_extent_map(1, 1, 0, 1, 0, 128, fd).is_err());
            assert_eq!(client.kv_extent_unmap(1, 1, 0, 1).unwrap().active_slots, 4);
        }
        for i in [2, 0] {
            let r = client.kv_extent_map(1, 1, 0, 2, i, 128, fd).unwrap();
            assert_eq!((r.plane_index, r.active_slots, r.ext_mapped), (i, 4, false));
        }
        for (i, len) in [(2, 128), (4, 128), (1, 512)] {
            assert!(client.kv_extent_map(1, 1, 0, 2, i, len, fd).is_err());
        }
        let r = client.kv_extent_unmap(1, 1, 0, 2).unwrap();
        assert_eq!((r.active_slots, r.ext_mapped), (4, false));
        for i in [0, 3, 2, 1] {
            let r = client.kv_extent_map(1, 1, 0, 3, i, 128, fd).unwrap();
            assert_eq!(r.plane_index, i);
            assert_eq!(r.ext_mapped, i == 1);
            assert_eq!(r.active_slots, if i == 1 { 8 } else { 4 });
        }
        assert_eq!(client.kv_extent_unmap(1, 1, 0, 4).unwrap().active_slots, 4);
        client.shutdown(false).unwrap();
    }
}

const LIMIT: Duration = Duration::from_secs(4);

fn connected() -> EngineClient {
    activate(
        MockConfig {
            max_queue_depth: 2,
            ..Default::default()
        }
        .spawn(env!("CARGO_BIN_EXE_keel-engine-mock"))
        .unwrap(),
    )
}

fn step(n: u64) -> RingCommand {
    let slot_ref = SlotRef {
        slot: n as u32,
        generation: 1,
    };
    RingCommand::StepSubmit(StepSubmit {
        ticket: Ticket(n),
        ops: vec![SlotOp::Acquire {
            slot_ref,
            stream_id: StreamId(n),
            attempt: AttemptId::default(),
            role: ExecutionRole::Generate,
            flags: 0,
            spec: GenerationSpec::greedy(1, 8),
        }],
        ext: vec![],
        step: Some(StepBatch {
            shape: StepShape {
                mode: ExecMode::Prefill,
                member_count: 1,
                token_rows: 1,
                context_class: 1,
                variant: 0,
                spec_width: 0,
            },
            physical_row_budget: 1,
            step_ext_bytes: 0,
            verify_width: None,
            tokens: vec![1],
            ext: vec![],
            members: vec![StepMember {
                slot_ref,
                action: StepAction::Prefill,
                input_source: InputSource::Tokens,
                chained: None,
                spec_width: 0,
                max_output: 1,
                position: 0,
                protected_prefix_end: 0,
                flags: 1,
                tokens_offset: 0,
                tokens_len: 1,
                ext_offset: 0,
                ext_len: 0,
            }],
        }),
    })
}

fn collect(client: &mut EngineClient, count: usize) -> Vec<StepDone> {
    let mut out = Vec::new();
    let until = Instant::now() + LIMIT;
    while out.len() < count {
        client.poll_events(&mut out, 512).unwrap();
        assert!(
            Instant::now() < until,
            "timed out collecting {count} replies"
        );
        std::thread::yield_now();
    }
    out.into_iter()
        .map(|e| match e {
            RingEvent::StepDone(d) => d,
            _ => panic!(),
        })
        .collect()
}

#[test]
fn frozen_probe_timeout_is_retryable_and_thaw_checks_epoch() {
    use keel_engine_protocol::elastic::{SlotControl, SlotReply};
    let cfg = MockConfig {
        exact_resume: true,
        ..Default::default()
    };
    let mut spawn = SpawnConfig::new(env!("CARGO_BIN_EXE_keel-engine-mock"));
    spawn.args = vec!["--config-json".into(), serde_json::to_string(&cfg).unwrap()];
    spawn.client.control_timeout = Duration::from_millis(500);
    let mut client = activate(EngineClient::spawn(spawn, false).unwrap());
    let slot = SlotRef {
        slot: 1,
        generation: 1,
    };
    let mut cmd = step(1);
    let RingCommand::StepSubmit(b) = &mut cmd else {
        unreachable!()
    };
    b.ops.push(SlotOp::MapPages {
        slot_ref: slot,
        kind: KindId(0),
        region_id: RegionId(1),
        region_gen: 1,
        first_page: 0,
        access: AccessRights::READ_WRITE,
        entries: PageMapEntries::FixedPages(vec![0]),
    });
    client.submit_command(&cmd).unwrap();
    let token = collect(&mut client, 1)[0].results[0].tokens[0];
    let freeze = SlotControl::FreezeSlot {
        media: Vec::new(),
        slot,
        attempt: AttemptId::default(),
        owner_epoch: 5,
        prompt_len: 1,
        generated_count: 1,
        kv_cursor: 1,
        protected_end: 0,
        pending: Some(token),
        scores: false,
    };
    client.start_slot_freeze(&freeze).unwrap();
    assert!(client.start_slot_freeze(&freeze).is_err());
    assert!(MockScenario::default().apply(&mut client).is_err());
    let schema_id = elastic::binding(client.extensions(), "slot_freeze").unwrap();
    let forged = ControlRequest::ExtCall {
        schema_id,
        mutating: false,
        params: serde_json::to_value(&freeze).unwrap(),
    };
    assert!(matches!(
        client.control_rpc(&forged, &[], Instant::now() + LIMIT),
        Err(OpenError::Invalid(_))
    ));
    client.health().unwrap();
    let end = Instant::now() + LIMIT;
    let receipt = loop {
        if let Some(SlotReply::Frozen { receipt, .. }) = client.poll_slot_freeze().unwrap() {
            break receipt;
        }
        assert!(Instant::now() < end);
        std::thread::yield_now();
    };
    assert_eq!(receipt.owner_epoch, 5);
    MockScenario {
        drop_next_export: true,
        ..Default::default()
    }
    .apply(&mut client)
    .unwrap();
    let export = SlotControl::ExportSlotState { slot };
    assert!(matches!(
        client.slot_control(&export),
        Err(OpenError::ProbeTimedOut { .. })
    ));
    assert_eq!(client.tombstone_count(), 1);
    let SlotReply::Exported { state, .. } = client.slot_control(&export).unwrap() else {
        panic!("missing checkpoint")
    };
    assert_eq!(sha256(&state), receipt.cut.state_digest);
    assert_eq!(state.len(), 16 + cfg.slot_bytes as usize);
    assert!(
        client
            .slot_control(&SlotControl::ThawSlot {
                slot,
                owner_epoch: 4
            })
            .is_err()
    );
    client
        .slot_control(&SlotControl::ThawSlot {
            slot,
            owner_epoch: 5,
        })
        .unwrap();
    assert!(client.slot_control(&export).is_err());
    client.shutdown(false).unwrap();
}

#[test]
fn held_burst_preserves_control_progress_order_and_step_credit() {
    let mut client = connected();
    MockScenario {
        hold_completions: true,
        fault_next_step: Some(42),
        ..Default::default()
    }
    .apply(&mut client)
    .unwrap();
    client.submit_command(&step(1)).unwrap();
    client.submit_command(&step(2)).unwrap();
    let until = Instant::now() + LIMIT;
    while client
        .ext_call(
            client
                .extensions()
                .lookup(
                    "vendor.mock",
                    "pool_stats",
                    ExtensionScope::Control,
                    ExtensionDirection::NodeToEngine,
                )
                .unwrap(),
            serde_json::Value::Null,
            &[],
        )
        .unwrap()
        .0["tickets"]
        != 2
    {
        assert!(Instant::now() < until);
    }
    let mut out = Vec::new();
    client.poll_events(&mut out, 512).unwrap();
    assert!(out.is_empty());
    assert!(matches!(
        client.submit_command(&step(3)),
        Err(SubmitError::Full)
    ));
    MockScenario::release(&mut client).unwrap();
    let burst = collect(&mut client, 2);
    assert_eq!(burst[0].ticket, Ticket(1));
    assert_eq!(burst[0].results[0].fault_code, 42);
    assert_eq!(burst[0].results[0].committed_pos, 0);
    assert_eq!(burst[1].ticket, Ticket(2));
    assert_eq!(burst[1].results[0].status, MemberStatus::Ok);
    client.submit_command(&step(3)).unwrap();
    assert_eq!(collect(&mut client, 1)[0].ticket, Ticket(3));
    client.shutdown(true).unwrap();
}

#[test]
fn delay_is_a_lower_bound_and_shutdown_ignores_a_closed_gate() {
    let mut client = connected();
    let delay = Duration::from_millis(12);
    let mut scenario = MockScenario {
        completion_delay: delay,
        shutdown_delay: delay,
        ..Default::default()
    };
    scenario.apply(&mut client).unwrap();
    let start = Instant::now();
    client.submit_command(&step(1)).unwrap();
    collect(&mut client, 1);
    assert!(start.elapsed() >= delay);
    scenario.hold_completions = true;
    scenario.apply(&mut client).unwrap();
    client.submit_command(&step(2)).unwrap();
    let start = Instant::now();
    client.shutdown(false).unwrap();
    assert!(start.elapsed() >= delay && start.elapsed() < LIMIT);
}

#[test]
fn losing_the_slave_after_one_completion_is_reported_once() {
    let mut client = connected();
    MockScenario {
        crash_after: Some(2),
        ..Default::default()
    }
    .apply(&mut client)
    .unwrap();
    client.submit_command(&step(1)).unwrap();
    collect(&mut client, 1);
    client.submit_command(&step(2)).unwrap();
    let mut out = Vec::new();
    let until = Instant::now() + LIMIT;
    while client.poll_events(&mut out, 512).is_ok() {
        assert!(Instant::now() < until);
        std::thread::yield_now();
    }
    assert!(out.is_empty());
    client.poll_events(&mut out, 512).unwrap();
    assert!(matches!(
        client.submit_command(&step(3)),
        Err(SubmitError::Lost(_))
    ));
    client.shutdown(false).unwrap();
}

#[test]
fn full_event_ring_preserves_control_and_fifo() {
    let mut spawn = keel_engine_protocol::SpawnConfig::new(env!("CARGO_BIN_EXE_keel-engine-mock"));
    spawn.client.evt_ring_bytes = 4096;
    // A release-only reply contains the ring record and completion headers.
    let capacity = (spawn.client.evt_ring_bytes / (8 + 24)) as u64;
    spawn.client.control_timeout = LIMIT;
    spawn.args = vec![
        "--config-json".into(),
        serde_json::to_string(&MockConfig {
            max_queue_depth: 512,
            ..Default::default()
        })
        .unwrap(),
    ];
    let mut client = activate(EngineClient::spawn(spawn, false).unwrap());
    for n in 1..=512 {
        client
            .submit_command(&RingCommand::StepSubmit(StepSubmit {
                ext: vec![],
                ticket: Ticket(n),
                ops: vec![SlotOp::Release {
                    slot_ref: SlotRef {
                        slot: 0,
                        generation: 1,
                    },
                    flags: 0,
                }],
                step: None,
            }))
            .unwrap();
    }
    // Observe a staged reply while the event ring is still full.
    let until = Instant::now() + LIMIT;
    loop {
        let (stats, _) = client
            .ext_call(
                client
                    .extensions()
                    .lookup(
                        "vendor.mock",
                        "pool_stats",
                        ExtensionScope::Control,
                        ExtensionDirection::NodeToEngine,
                    )
                    .unwrap(),
                serde_json::Value::Null,
                &[],
            )
            .unwrap();
        if stats["tickets"].as_u64().unwrap() > capacity {
            break;
        }
        assert!(Instant::now() < until);
    }
    assert!(client.health().unwrap().0);
    for (index, reply) in collect(&mut client, 512).iter().enumerate() {
        assert_eq!(reply.ticket, Ticket(index as u64 + 1));
    }
}

#[test]
fn mixed_one_row_prompt_and_chained_decode_ignore_padding_and_failed_input() {
    for fail in [false, true] {
        let mut c = connected();
        if fail {
            MockScenario {
                fault_next_step: Some(72),
                ..Default::default()
            }
            .apply(&mut c)
            .unwrap();
        }
        let mut first = step(1);
        if let RingCommand::StepSubmit(b) = &mut first {
            b.step.as_mut().unwrap().members[0].flags = 1;
        }
        c.submit_command(&first).unwrap();
        let mut second = step(2);
        let RingCommand::StepSubmit(b) = &mut second else {
            unreachable!()
        };
        let batch = b.step.as_mut().unwrap();
        batch.shape.mode = ExecMode::Mixed;
        batch.shape.member_count = 2;
        batch.shape.token_rows = 8;
        batch.physical_row_budget = 8;
        let prev = SlotRef {
            slot: 1,
            generation: 1,
        };
        batch.members.push(StepMember {
            slot_ref: prev,
            action: StepAction::Decode,
            input_source: InputSource::Chained,
            chained: Some(ChainedInput {
                producer_slot_ref: prev,
                producer_ticket: Ticket(1),
                result_kind: ChainResultKind::LastSampled,
            }),
            spec_width: 0,
            max_output: 1,
            position: 1,
            protected_prefix_end: 0,
            flags: 1,
            tokens_offset: 0,
            tokens_len: 0,
            ext_offset: 0,
            ext_len: 0,
        });
        c.submit_command(&second).unwrap();
        let results = collect(&mut c, 2);
        let mixed = &results[1].results;
        assert_eq!(mixed.len(), 2);
        assert_eq!((mixed[0].committed_pos, mixed[0].tokens.len()), (1, 1));
        if fail {
            assert_eq!(mixed[1].status, MemberStatus::Skipped);
            assert!(mixed[1].tokens.is_empty());
            assert_eq!(mixed[1].committed_pos, 0);
        } else {
            assert_eq!((mixed[1].committed_pos, mixed[1].tokens.len()), (2, 1));
        }
        c.shutdown(true).unwrap();
    }
}

#[test]
fn draining_shutdown_preserves_delayed_step_and_closes_submission() {
    let mut client = connected();
    MockScenario {
        completion_delay: Duration::from_millis(60),
        ..Default::default()
    }
    .apply(&mut client)
    .unwrap();
    client.submit_command(&step(1)).unwrap();
    client.shutdown(true).unwrap();
    let mut events = Vec::new();
    client.poll_events(&mut events, 8).unwrap();
    assert!(matches!(events.as_slice(), [RingEvent::StepDone(d)] if d.ticket == Ticket(1)));
    assert!(!client.has_pending_tickets());
    assert!(client.submit_command(&step(2)).is_err());
}

mod distributed {
    use super::*;
    use keel_engine_mock::DistributedConfig;
    use std::{
        net::TcpListener,
        process::{Child, Command},
        sync::mpsc,
        thread,
    };

    struct Member(Child);
    impl Drop for Member {
        fn drop(&mut self) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }
    fn config(members: u32) -> DistributedConfig {
        let addr = TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap();
        DistributedConfig {
            group: "test".into(),
            epoch: 2,
            rendezvous: addr.to_string(),
            member: 0,
            members,
            timeout_ms: 4000,
        }
    }
    fn member(cfg: &DistributedConfig, id: u32) -> Member {
        let mut m = cfg.clone();
        m.member = id;
        Member(
            Command::new(env!("CARGO_BIN_EXE_keel-engine-mock"))
                .args(["--member-json", &serde_json::to_string(&m).unwrap()])
                .spawn()
                .unwrap(),
        )
    }
    fn leader(cfg: &DistributedConfig) -> EngineClient {
        let mut spawn = SpawnConfig::new(env!("CARGO_BIN_EXE_keel-engine-mock"));
        spawn.args = vec!["--member-json".into(), serde_json::to_string(cfg).unwrap()];
        spawn.client.startup_timeout = LIMIT;
        spawn.client.control_timeout = LIMIT;
        activate(EngineClient::spawn(spawn, false).unwrap())
    }

    #[test]
    fn three_process_step_matches_local_with_chained_input_and_padding() {
        let cfg = config(3);
        let mut peers = [member(&cfg, 2), member(&cfg, 1)];
        let mut local = connected();
        let mut remote = leader(&cfg);
        let mut second = step(2);
        let RingCommand::StepSubmit(cmd) = &mut second else {
            unreachable!()
        };
        let batch = cmd.step.as_mut().unwrap();
        batch.shape.mode = ExecMode::Mixed;
        batch.shape.member_count = 2;
        batch.shape.token_rows = 8;
        batch.physical_row_budget = 8;
        batch.tokens = vec![2, 3, 4, 5];
        batch.members[0].tokens_len = 4;
        let prev = SlotRef {
            slot: 1,
            generation: 1,
        };
        batch.members.push(StepMember {
            slot_ref: prev,
            action: StepAction::Decode,
            input_source: InputSource::Chained,
            chained: Some(ChainedInput {
                producer_slot_ref: prev,
                producer_ticket: Ticket(1),
                result_kind: ChainResultKind::LastSampled,
            }),
            position: 1,
            tokens_len: 0,
            ..batch.members[0]
        });
        for c in [&mut local, &mut remote] {
            c.submit_command(&step(1)).unwrap();
            c.submit_command(&second).unwrap();
        }
        let expected = collect(&mut local, 2);
        assert_eq!(expected[1].results[0].committed_pos, 4);
        assert_eq!(expected[1].results[1].committed_pos, 2);
        assert_eq!(collect(&mut remote, 2), expected);
        remote.submit_command(&step(3)).unwrap();
        remote.shutdown(true).unwrap();
        assert_eq!(collect(&mut remote, 1)[0].ticket, Ticket(3));
        local.shutdown(true).unwrap();
        for peer in &mut peers {
            let until = Instant::now() + LIMIT;
            loop {
                if let Some(status) = peer.0.try_wait().unwrap() {
                    assert!(status.success());
                    break;
                }
                assert!(Instant::now() < until);
                thread::sleep(Duration::from_millis(1));
            }
        }
    }

    #[test]
    fn peer_exit_fences_the_whole_step() {
        let cfg = config(2);
        let mut peer = member(&cfg, 1);
        let mut client = leader(&cfg);
        client.submit_command(&step(1)).unwrap();
        collect(&mut client, 1);
        peer.0.kill().unwrap();
        peer.0.wait().unwrap();
        client.submit_command(&step(2)).unwrap();
        let until = Instant::now() + LIMIT;
        let mut events = vec![];
        while client.poll_events(&mut events, 16).is_ok() {
            assert!(Instant::now() < until);
            thread::yield_now();
        }
        assert!(events.is_empty());
        assert!(client.is_lost());
        client.shutdown(false).unwrap();
    }

    #[test]
    fn stalled_member_does_not_starve_health_or_immediate_shutdown() {
        let cfg = config(2);
        let mut follower = cfg.clone();
        follower.member = 1;
        let (started_tx, started_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let peer = thread::spawn(move || {
            keel_engine_protocol::distributed::run_step_member(&follower, |s, _, _| {
                started_tx.send(s.ticket).unwrap();
                release_rx.recv_timeout(LIMIT).unwrap();
                Ok(())
            })
        });
        let mut client = leader(&cfg);
        client.submit_command(&step(1)).unwrap();
        assert_eq!(started_rx.recv_timeout(LIMIT).unwrap(), Ticket(1));
        let start = Instant::now();
        assert!(client.health().unwrap().0);
        client.shutdown(false).unwrap();
        assert!(start.elapsed() < LIMIT / 2);
        release_tx.send(()).unwrap();
        assert!(peer.join().unwrap().is_err());
    }
}
