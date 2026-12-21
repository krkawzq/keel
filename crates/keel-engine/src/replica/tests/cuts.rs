use super::*;
use crate::{Admission, CutReceipt, CutRequest, RejectReason, SlotRequest};
use keel_engine_mock::MockScenario;
use keel_engine_protocol::{CheckpointManifest, CutPhase};

fn config() -> MockConfig {
    MockConfig {
        exact_resume: true,
        has_handoff: false,
        has_boundary: false,
        ..Default::default()
    }
}

fn session(cfg: &MockConfig, width: u16) -> Replica {
    open_unit_replica_with(
        cfg.clone(),
        DefaultPolicy {
            lookahead: width != 0,
            spec_width: width,
            dynamic_spec_width: false,
            prefill_coalesce_window: Duration::ZERO,
            ..Default::default()
        },
    )
}

fn target(req: &Request) -> SlotRequest {
    SlotRequest {
        admission: Admission::local(req.clone()),
        owner_epoch: 1,
        output_ack: None,
    }
}

fn baseline(cfg: &MockConfig, width: u16, req: &Request) -> Vec<u32> {
    let mut r = session(cfg, width);
    let mut reference = req.clone();
    reference.output = Arc::new(TestOutput::default());
    r.submit(reference).unwrap();
    let tokens = kv_finish(&mut r, req.id);
    r.shutdown(false);
    tokens
}

fn frozen(r: &mut Replica) -> CutReceipt {
    let until = Instant::now() + Duration::from_secs(5);
    loop {
        if let Some(receipt) = r.poll_frozen().unwrap() {
            return receipt;
        }
        assert!(Instant::now() < until, "freeze did not settle");
        r.poll();
        std::thread::yield_now();
    }
}

fn chunk(r: &mut Replica, id: u64, rows: u32) {
    assert!(r.set_prefill_directive(
        id,
        PrefillRequestDirective {
            min_chunk_tokens: Some(rows),
            max_chunk_tokens: Some(rows),
            ..Default::default()
        }
    ));
}

#[test]
fn unnegotiated_constraint_blocks_freeze_before_any_output_or_device_mutation() {
    for asynchronous in [false, true] {
        let mut cfg = config();
        if asynchronous {
            cfg.extensions = constraint_extensions();
        }
        let mut src = session(&cfg, 0);
        let mut req = kv_request(11, 24, 17);
        req.extra = string_constraint_extra();
        src.submit(req).unwrap();
        src.admit_queued();
        assert!(src.active[&11].constrained);
        if asynchronous {
            assert_eq!(src.active[&11].phase, Phase::Loading);
            assert_eq!(
                src.begin_freeze(11, CutRequest::default()),
                Err(RejectReason::Busy)
            );
            let seq = src.active.get_mut(&11).unwrap();
            seq.constraint_compile_done = true;
            seq.constraint_host_cursor = true;
            src.poll_loads();
        }
        assert_eq!(
            src.begin_freeze(11, CutRequest::default()),
            Err(RejectReason::Unsupported)
        );
        assert!(!src.active[&11].held());
        assert!(src.pending_cut.is_none());
        assert!(!src.quiescent());
        src.cancel(11);
        src.shutdown(false);
    }
}

#[test]
fn prompt_private_tail_and_depth_two_keep_shared_peer_running() {
    for depth in [1usize, 2] {
        for end in 7..=9u32 {
            let cfg = config();
            let mut source = open_unit_replica_with(
                cfg.clone(),
                DefaultPolicy {
                    lookahead: true,
                    prefill_coalesce_window: Duration::ZERO,
                    ..Default::default()
                },
            );
            let mut dest = session(&cfg, 0);
            let mut req = kv_request(11, 24, 17);
            let sink = Arc::new(TestOutput::default());
            req.output = sink.clone();
            let expected = baseline(&cfg, 0, &req);
            source.set_prefill_depth_two(false);
            for id in [11, 12] {
                let mut member = req.clone();
                member.id = id;
                if id == 12 {
                    member.tenant = b"peer".to_vec();
                    member.output = Arc::new(TestOutput::default());
                }
                source.submit(member).unwrap();
                chunk(&mut source, id, if depth == 2 { 4 } else { end });
            }
            source.poll();
            if depth == 2 {
                source.set_prefill_depth_two(true);
                for id in [11, 12] {
                    chunk(&mut source, id, end - 4);
                }
                source.drive_steps();
            }
            assert_eq!(source.in_flight.len(), depth);
            assert!(source.in_flight.iter().all(|t| t.members.len() == 2));
            source.begin_freeze(11, CutRequest::default()).unwrap();
            for _ in 0..depth {
                assert_eq!(source.poll_frozen().unwrap(), None);
                retire_one(&mut source);
            }
            MockScenario {
                hold_completions: true,
                ..Default::default()
            }
            .apply(source.engine_client_mut().unwrap())
            .unwrap();
            source.drive_steps();
            assert!(!source.in_flight.is_empty());
            let receipt = frozen(&mut source);
            assert!(!source.in_flight.is_empty());
            MockScenario::release(source.engine_client_mut().unwrap()).unwrap();
            assert_eq!(receipt.cut.phase, CutPhase::Prompt);
            assert_eq!(receipt.cut.kv_cursor, u64::from(end));
            assert_eq!(receipt.cut.pending_sample, None);
            assert_eq!(source.active[&11].upper, u64::from(end));
            source.drive_steps();
            assert!(
                source
                    .in_flight
                    .iter()
                    .flat_map(|t| &t.members)
                    .all(|m| m.req_id == 12)
            );
            let x = source.export_cut(11).unwrap();
            assert_eq!(x.manifest.memory.tail_tokens, end % 4);
            assert_eq!(
                x.state_bytes.len(),
                16 + end.div_ceil(4) as usize * cfg.slot_bytes as usize
            );
            // Occupy the first physical slot on the destination.
            dest.submit(kv_request(44, 5, 9)).unwrap();
            dest.admit_queued();
            dest.cancel(44);
            let encoded = serde_json::to_vec(&x.manifest).unwrap();
            let portable = CheckpointManifest::decode(&encoded, &x.state_bytes).unwrap();
            portable.continuation().validate().unwrap();
            dest.import_inactive(target(&req), &portable, &x.state_bytes)
                .unwrap();
            assert_ne!(source.active[&11].slot, dest.active[&11].slot);
            dest.poll();
            assert_eq!(dest.active[&11].in_flight, 0);
            assert!(sink.tokens.lock().is_empty());
            dest.activate_imported(11, 1).unwrap();
            assert_eq!(kv_finish(&mut dest, 11), expected);
            assert_eq!(*sink.tokens.lock(), expected);
            assert_eq!(kv_finish(&mut source, 12), expected);
            assert_eq!(source.active[&11].committed, u64::from(end));
            source.shutdown(false);
            dest.shutdown(false);
        }
    }
}

#[test]
fn decode_first_sample_and_ordinary_draws_keep_penalty_history_and_score() {
    for n in [1, 4] {
        let cfg = MockConfig {
            script_scores: (1..=12)
                .map(|i| keel_engine_protocol::ScoreEntry {
                    chosen_logprob: -(i as f32),
                    top_scores: vec![(i, -0.25)],
                })
                .collect(),
            ..config()
        };
        let mut req = kv_request(1, 7, 912);
        req.max_new_tokens = 12;
        req.sampling.presence_penalty = 0.25;
        req.top_logprobs = Some(1);
        let sink = Arc::new(TestOutput::default());
        req.output = sink.clone();
        let expected = baseline(&cfg, 0, &req);
        let mut src = session(&cfg, 0);
        let mut dst = session(&cfg, 0);
        src.submit(req.clone()).unwrap();
        src.poll();
        for _ in 1..n {
            retire_one(&mut src);
            src.drive_steps();
        }
        src.begin_freeze(1, CutRequest::default()).unwrap();
        let receipt = frozen(&mut src);
        assert_eq!(receipt.cut.phase, CutPhase::Generation);
        assert_eq!(receipt.cut.generated_count, n);
        assert_eq!(receipt.cut.kv_cursor, 6 + u64::from(n));
        assert_eq!(receipt.rng_state, u64::from(n));
        let pending = receipt.cut.pending_sample.unwrap();
        assert_eq!(pending.token, expected[n as usize - 1]);
        assert_eq!(
            pending.score.as_ref(),
            cfg.script_scores.get(n as usize - 1)
        );
        let x = src.export_cut(1).unwrap();
        assert_eq!(x.state_bytes[8..16] == [0; 8], n == 1);
        dst.import_inactive(target(&req), &x.manifest, &x.state_bytes)
            .unwrap();
        for _ in 0..3 {
            dst.poll();
        }
        assert!(dst.in_flight.is_empty());
        assert_eq!(sink.tokens.lock().as_slice(), &expected[..n as usize]);
        assert_eq!(dst.activate_imported(1, 2), Err(RejectReason::Invalid));
        dst.drive_steps();
        assert!(dst.in_flight.is_empty());
        dst.activate_imported(1, 1).unwrap();
        assert_eq!(dst.abort_import(1), Err(RejectReason::Invalid));
        assert_eq!(kv_finish(&mut dst, 1), expected);
        assert_eq!(*sink.tokens.lock(), expected);
        dst.shutdown(false);
        src.shutdown(false);
    }
}

#[test]
fn freeze_settles_the_dependent_draft_without_opening_another_chain() {
    for accepted in [0, 1, 3] {
        let cfg = MockConfig {
            accept_proposals: Some(accepted),
            extensions: vec![crate::sched::spec_depth2_marker()],
            ..config()
        };
        let mut req = kv_request(1, 7, 1);
        req.max_new_tokens = 18;
        let sink = Arc::new(TestOutput::default());
        req.output = sink.clone();
        let expected = baseline(&cfg, 3, &req);
        let mut src = session(&cfg, 3);
        let mut dst = session(&cfg, 3);
        src.set_speculation(crate::SpeculationOptions {
            chain_max_members: 16,
            ..Default::default()
        });
        src.submit(req.clone()).unwrap();
        queue_verify(&mut src);
        assert_eq!(src.in_flight[1].mode, Some(ExecMode::SpecDraft));
        src.begin_freeze(1, CutRequest::default()).unwrap();
        retire_one(&mut src);
        assert_eq!(src.poll_frozen().unwrap(), None);
        retire_one(&mut src);
        assert!(src.active[&1].drafted);
        assert_eq!(src.poll_frozen().unwrap(), None);
        assert!(src.pending_cut.is_none());
        src.drive_steps();
        assert_eq!(src.in_flight.len(), 1);
        assert_eq!(src.in_flight[0].mode, Some(ExecMode::SpecVerify));
        let receipt = frozen(&mut src);
        let g = 3 + 2 * u32::from(accepted);
        assert_eq!(receipt.cut.generated_count, g);
        assert_eq!(receipt.cut.kv_cursor, 6 + u64::from(g));
        assert_eq!(src.active[&1].upper, receipt.cut.kv_cursor);
        assert!(!src.active[&1].drafted && src.active[&1].draft_tokens.is_empty());
        let x = src.export_cut(1).unwrap();
        dst.import_inactive(target(&req), &x.manifest, &x.state_bytes)
            .unwrap();
        dst.drive_steps();
        assert!(dst.in_flight.is_empty());
        assert!(!dst.active[&1].draft_queued);
        dst.activate_imported(1, 1).unwrap();
        dst.drive_steps();
        assert_eq!(dst.in_flight[0].mode, Some(ExecMode::SpecDraft));
        retire_one(&mut dst);
        assert!(dst.active[&1].resumed_priority());
        retire_one(&mut dst);
        assert!(!dst.active[&1].resumed_priority());
        assert_eq!(kv_finish(&mut dst, 1), expected);
        assert_eq!(*sink.tokens.lock(), expected);
        dst.shutdown(false);
        src.shutdown(false);
    }
}

#[test]
fn unapplied_freeze_reopens_the_member_without_a_device_thaw() {
    let cfg = config();
    let req = kv_request(3, 9, 71);
    let expected = baseline(&cfg, 0, &req);
    let mut src = session(&cfg, 0);
    src.submit(req).unwrap();
    src.poll();
    retire_one(&mut src);
    MockScenario {
        fail_next_freeze: true,
        ..Default::default()
    }
    .apply(src.engine_client_mut().unwrap())
    .unwrap();
    src.begin_freeze(3, CutRequest::default()).unwrap();
    let until = Instant::now() + Duration::from_secs(3);
    loop {
        match src.poll_frozen_member(3) {
            Err(RejectReason::Unsupported) => break,
            Ok(None) => {}
            other => panic!("unexpected freeze outcome {other:?}"),
        }
        assert!(Instant::now() < until);
        src.poll();
        std::thread::yield_now();
    }
    assert!(!src.active[&3].held());
    assert_eq!(kv_finish(&mut src, 3), expected);
    src.shutdown(false);
}

#[test]
fn faults_rollback_private_grants_and_thaw_preserves_source() {
    let cfg = config();
    let req = kv_request(3, 9, 71);
    let expected = baseline(&cfg, 0, &req);
    let mut src = session(&cfg, 0);
    let mut dst = session(&cfg, 0);
    src.submit(req.clone()).unwrap();
    src.poll();
    src.begin_freeze(3, CutRequest::default()).unwrap();
    frozen(&mut src);
    MockScenario {
        fail_next_export: true,
        ..Default::default()
    }
    .apply(src.engine_client_mut().unwrap())
    .unwrap();
    assert!(src.export_cut(3).is_err());
    let mut x = src.export_cut(3).unwrap();
    let slots = dst.free_seq_slots();
    x.state_bytes[0] ^= 1;
    assert!(
        dst.import_inactive(target(&req), &x.manifest, &x.state_bytes)
            .is_err()
    );
    x.state_bytes[0] ^= 1;
    let mut invalid = x.manifest.clone();
    invalid.execution.receipt.cut.kv_cursor += 1;
    assert!(invalid.seal(&x.state_bytes).is_err());
    invalid = x.manifest.clone();
    invalid.version += 1;
    assert!(invalid.validate(&x.state_bytes).is_err());
    let mut wrong = req.clone();
    wrong.sampling.seed += 1;
    assert!(
        dst.import_inactive(target(&wrong), &x.manifest, &x.state_bytes)
            .is_err()
    );
    MockScenario {
        fail_next_import: true,
        ..Default::default()
    }
    .apply(dst.engine_client_mut().unwrap())
    .unwrap();
    assert!(
        dst.import_inactive(target(&req), &x.manifest, &x.state_bytes)
            .is_err()
    );
    assert_eq!(dst.free_seq_slots(), slots);
    for generation in 1..=2 {
        dst.import_inactive(target(&req), &x.manifest, &x.state_bytes)
            .unwrap();
        let seq = &dst.active[&3];
        let lease = seq.lease;
        assert_eq!(
            dst.client.as_ref().unwrap().journal.generations[&seq.slot],
            generation
        );
        MockScenario {
            fail_next_abort: true,
            ..Default::default()
        }
        .apply(dst.engine_client_mut().unwrap())
        .unwrap();
        assert_eq!(dst.abort_import(3), Err(RejectReason::Invalid));
        assert!(dst.cache.lease_usage(lease).is_some());
        assert_eq!(dst.free_seq_slots(), slots - 1);
        dst.drive_steps();
        assert!(dst.in_flight.is_empty());
        dst.abort_import(3).unwrap();
        dst.abort_import(3).unwrap();
        assert!(dst.cache.lease_usage(lease).is_none());
        assert_eq!(dst.free_seq_slots(), slots);
    }
    src.thaw(3).unwrap();
    assert_eq!(kv_finish(&mut src, 3), expected);
    src.shutdown(false);
    dst.shutdown(false);
}

#[test]
fn import_waits_for_handoff_release_and_reuses_only_a_new_generation() {
    let cfg = MockConfig {
        max_seqs: 1,
        ..config()
    };
    let mut src = session(&cfg, 0);
    let mut dst = session(&cfg, 0);
    let req = kv_request(1, 7, 13);
    src.submit(req.clone()).unwrap();
    src.poll();
    src.begin_freeze(1, CutRequest::default()).unwrap();
    frozen(&mut src);
    let x = src.export_cut(1).unwrap();
    dst.prefill(kv_request(2, 3, 8)).unwrap();
    dst.poll();
    retire_one(&mut dst);
    assert_eq!(dst.pending_slot_releases, [0]);
    assert_eq!(
        dst.import_inactive(target(&req), &x.manifest, &x.state_bytes),
        Err(RejectReason::Busy)
    );
    dst.drive_steps();
    assert!(dst.pending_slot_releases.is_empty());
    assert_eq!(
        dst.import_inactive(target(&req), &x.manifest, &x.state_bytes),
        Err(RejectReason::Busy)
    );
    retire_one(&mut dst);
    dst.import_inactive(target(&req), &x.manifest, &x.state_bytes)
        .unwrap();
    assert_eq!(dst.client.as_ref().unwrap().journal.generations[&0], 2);
    dst.abort_import(1).unwrap();
    dst.shutdown(false);
    src.shutdown(false);
}

#[test]
fn priority_survives_ring_full_and_ops_only_then_expires_on_progress() {
    let cfg = MockConfig {
        max_queue_depth: 1,
        ..config()
    };
    let mut src = session(&cfg, 0);
    let mut dst = open_unit_replica_with(
        cfg.clone(),
        DefaultPolicy {
            max_batch_members: 1,
            lookahead: false,
            prefill_chunk: 4,
            ..Default::default()
        },
    );
    let req = kv_request(20, 16, 1);
    src.submit(req.clone()).unwrap();
    src.admit_queued();
    src.begin_freeze(20, CutRequest::default()).unwrap();
    let receipt = frozen(&mut src);
    assert_eq!(receipt.cut.kv_cursor, 0);
    let x = src.export_cut(20).unwrap();
    dst.import_inactive(target(&req), &x.manifest, &x.state_bytes)
        .unwrap();
    dst.submit(kv_request(2, 8, 2)).unwrap();
    dst.poll();
    retire_one(&mut dst);
    dst.cancel(2);
    dst.drive_steps();
    assert!(dst.in_flight[0].members.is_empty());
    dst.activate_imported(20, 1).unwrap();
    retire_one(&mut dst);
    assert!(dst.active[&20].resumed_priority());
    dst.submit(kv_request(1, 5, 1)).unwrap();
    dst.admit_queued();
    dst.client.as_mut().unwrap().journal.full_before_publish = true;
    dst.drive_steps();
    assert!(dst.in_flight.is_empty());
    assert!(dst.active[&20].resumed_priority());
    dst.drive_steps();
    assert_eq!(dst.in_flight[0].members[0].req_id, 20);
    assert!(dst.active[&20].resumed_priority());
    retire_one(&mut dst);
    assert!(!dst.active[&20].resumed_priority());
    src.shutdown(false);
    dst.shutdown(false);
}

#[test]
fn eos_and_cancellation_win_without_freeze_receipt() {
    for outcome in ["eos", "cancel", "length", "stop"] {
        let cfg = MockConfig {
            scripted_tokens: Some(vec![5, 6]),
            ..config()
        };
        let mut src = session(&cfg, 0);
        let mut req = kv_request(1, 3, 42);
        match outcome {
            "eos" => req.sampling.eos_token = Some(5),
            "length" => req.max_new_tokens = 1,
            "stop" => req.sampling.stop_token_ids = vec![5],
            _ => {}
        }
        MockScenario {
            hold_completions: true,
            ..Default::default()
        }
        .apply(src.engine_client_mut().unwrap())
        .unwrap();
        src.submit(req).unwrap();
        src.poll();
        src.begin_freeze(1, CutRequest::default()).unwrap();
        assert_eq!(src.poll_frozen().unwrap(), None);
        if outcome == "cancel" {
            src.cancel(1);
        }
        MockScenario::release(src.engine_client_mut().unwrap()).unwrap();
        let (reason, tokens) = drive_replica_until(&mut src, Duration::from_secs(5), |notices| {
            notices.into_iter().find_map(|n| match n {
                Notice::Finished {
                    id: 1,
                    reason,
                    tokens,
                    ..
                } => Some((reason, tokens)),
                Notice::Failed { error, .. } => panic!("{error}"),
                Notice::Dead { reason, .. } => panic!("{reason:?}"),
                _ => None,
            })
        });
        assert_eq!(
            reason,
            match outcome {
                "cancel" => StreamFinish::Abort,
                "eos" => StreamFinish::Eos,
                "stop" => StreamFinish::Stop,
                _ => StreamFinish::Length,
            }
        );
        assert_eq!(tokens, if outcome == "cancel" { vec![] } else { vec![5] });
        assert_eq!(src.poll_frozen().unwrap(), None);
        assert!(src.export_cut(1).is_err());
        src.shutdown(false);
    }
}

#[test]
fn optional_ports_require_negotiated_support() {
    let mut r = session(
        &MockConfig {
            exact_resume: false,
            ..config()
        },
        0,
    );
    let req = kv_request(5, 8, 8);
    r.submit(req).unwrap();
    r.poll();
    assert_eq!(
        r.begin_freeze(5, CutRequest::default()),
        Err(RejectReason::Unsupported)
    );
    assert_eq!(r.poll_frozen(), Err(RejectReason::Unsupported));
    assert!(!r.active[&5].held());
    assert_eq!(kv_finish(&mut r, 5).len(), 5);
    r.shutdown(false);
}

#[test]
fn unpaired_draft_is_verified_before_freeze_and_thaw() {
    let cfg = MockConfig {
        max_queue_depth: 1,
        accept_proposals: Some(1),
        ..config()
    };
    let mut src = session(&cfg, 3);
    let mut req = kv_request(1, 7, 824);
    req.max_new_tokens = 12;
    let expected = baseline(&cfg, 3, &req);
    src.submit(req).unwrap();
    src.poll();
    retire_one(&mut src);
    src.drive_steps();
    assert_eq!(src.in_flight[0].mode, Some(ExecMode::SpecDraft));
    src.begin_freeze(1, CutRequest::default()).unwrap();
    let cut = frozen(&mut src);
    assert_eq!(cut.cut.generated_count, 3);
    assert_eq!(cut.cut.kv_cursor, 9);
    assert!(src.in_flight.is_empty());
    src.thaw(1).unwrap();
    assert_eq!(kv_finish(&mut src, 1), expected);
    src.shutdown(false);
}

#[test]
fn terminal_paired_verify_wins_over_freeze() {
    let cfg = MockConfig {
        max_queue_depth: 1,
        accept_proposals: Some(3),
        ..config()
    };
    let mut src = session(&cfg, 3);
    let mut req = kv_request(1, 7, 824);
    req.max_new_tokens = 5;
    let expected = baseline(&cfg, 3, &req);
    src.submit(req).unwrap();
    src.poll();
    retire_one(&mut src);
    src.drive_steps();
    assert_eq!(src.in_flight[0].mode, Some(ExecMode::SpecDraft));
    retire_one(&mut src);
    src.begin_freeze(1, CutRequest::default()).unwrap();
    assert_eq!(src.poll_frozen().unwrap(), None);
    assert!(src.pending_cut.is_none());
    src.drive_steps();
    assert_eq!(src.in_flight[0].mode, Some(ExecMode::SpecVerify));
    assert_eq!(kv_finish(&mut src, 1), expected);
    assert!(src.poll_frozen().unwrap().is_none());
    src.shutdown(false);
}

#[test]
fn feedback_rewinds_a_frozen_owner_and_revokes_old_export() {
    let cfg = config();
    let mut src = session(&cfg, 0);
    src.submit(kv_request(7, 7, 31)).unwrap();
    src.poll();
    src.begin_freeze(7, CutRequest::default()).unwrap();
    frozen(&mut src);
    src.feedback(
        7,
        keel_stream::Feedback::Retry {
            req: 7,
            epoch: 1,
            from: 0,
        },
    );
    assert!(src.export_cut(7).is_err());
    assert_eq!(src.active[&7].epoch, 1);
    assert!(!src.active[&7].held());
    assert_eq!(kv_finish(&mut src, 7).len(), 5);
    src.shutdown(false);
}

#[test]
fn retry_while_freeze_rpc_is_outstanding_fences_epoch_and_preserves_peer_receipt() {
    for retry_id in [1u64, 2] {
        let mut src = session(&config(), 0);
        for id in 1..=2 {
            src.submit(kv_request(id, 7, id)).unwrap();
        }
        src.poll();
        for id in 1..=2 {
            src.begin_freeze(id, CutRequest::default()).unwrap();
        }
        assert_eq!(frozen(&mut src).attempt.request_id, 1);
        assert!(src.poll_frozen().unwrap().is_none());
        assert_eq!(src.pending_cut.as_ref().unwrap().id, 2);
        src.feedback(
            retry_id,
            keel_stream::Feedback::Retry {
                req: retry_id,
                epoch: 1,
                from: 0,
            },
        );
        assert_eq!(src.active[&retry_id].epoch, 1);
        assert!(src.export_cut(retry_id).is_err());
        src.poll();
        if retry_id == 1 {
            assert_eq!(frozen(&mut src).attempt.request_id, 2);
        }
        assert_eq!(kv_finish(&mut src, retry_id).len(), 5);
        let peer = 3 - retry_id;
        assert_eq!(src.export_cut(peer).unwrap().manifest.logical.job, peer);
        assert!(src.poll_frozen().unwrap().is_none());
        src.shutdown(false);
    }
}

#[test]
fn cancellation_waits_for_freeze_mutation_before_release() {
    let mut src = session(&config(), 0);
    let free = src.free_seq_slots();
    src.submit(kv_request(1, 7, 4)).unwrap();
    src.poll();
    retire_one(&mut src);
    src.begin_freeze(1, CutRequest::default()).unwrap();
    assert!(src.poll_frozen().unwrap().is_none());
    assert!(src.pending_cut.is_some());
    src.cancel(1);
    src.drive_steps();
    assert!(src.in_flight.is_empty());
    assert_eq!(src.free_seq_slots(), free - 1);
    assert_eq!(kv_finish(&mut src, 1).len(), 1);
    assert_eq!(src.free_seq_slots(), free);
    assert!(src.poll_frozen().unwrap().is_none());
    src.shutdown(false);
}

#[test]
fn ambiguous_abort_quarantines_destination_without_closing_incumbent_writer() {
    use crate::{PollBudget, ReplicaRuntime, StepReplica};
    #[derive(Default)]
    struct Sink(Mutex<Vec<StreamFinish>>);
    impl Output for Sink {
        fn append(&self, _: u32, _: &[u32]) -> bool {
            true
        }
        fn finish(&self, _: u32, reason: StreamFinish) -> bool {
            self.0.lock().push(reason);
            true
        }
    }
    let cfg = config();
    let mut src = session(&cfg, 0);
    let mut dst = StepReplica::new(session(&cfg, 0)).unwrap();
    let mut req = kv_request(9, 7, 13);
    let sink = Arc::new(Sink::default());
    req.output = sink.clone();
    src.submit(req.clone()).unwrap();
    src.poll();
    src.begin_freeze(9, CutRequest::default()).unwrap();
    frozen(&mut src);
    let x = src.export_cut(9).unwrap();
    dst.import_inactive(target(&req), &x.manifest, &x.state_bytes)
        .unwrap();
    MockScenario {
        corrupt_next_abort_receipt: true,
        ..Default::default()
    }
    .apply(dst.inner.engine_client_mut().unwrap())
    .unwrap();
    assert_eq!(dst.abort_import(9), Err(RejectReason::Lost));
    assert!(dst.inner.kv_pool.has_quarantined_region());
    dst.poll(PollBudget::default(), &mut Vec::new());
    assert!(sink.0.lock().is_empty());
    src.thaw(9).unwrap();
    assert_eq!(kv_finish(&mut src, 9).len(), 5);
    assert_eq!(*sink.0.lock(), [StreamFinish::Length]);
    dst.inner.shutdown(false);
    src.shutdown(false);
}

#[test]
fn imported_private_replay_preserves_the_protected_prefix_above_cursor() {
    let cfg = config();
    let mut src = session(&cfg, 0);
    let mut dst = session(&cfg, 0);
    let req = kv_request(7, 13, 19);
    let expected = baseline(&cfg, 0, &req);
    src.submit(kv_request(6, 13, 19)).unwrap();
    assert_eq!(kv_finish(&mut src, 6), expected);
    src.submit(req.clone()).unwrap();
    chunk(&mut src, 7, 3);
    src.poll();
    src.begin_freeze(7, CutRequest::default()).unwrap();
    let cut = frozen(&mut src).cut;
    assert!(cut.kv_cursor < cut.protected_end);
    let x = src.export_cut(7).unwrap();
    dst.import_inactive(target(&req), &x.manifest, &x.state_bytes)
        .unwrap();
    dst.activate_imported(7, 1).unwrap();
    dst.drive_steps();
    let member = &dst.client.as_ref().unwrap().journal.last_members()[0];
    assert_eq!(member.position, cut.kv_cursor);
    assert_eq!(member.protected_prefix_end, cut.protected_end);
    retire_one(&mut dst);
    dst.begin_freeze(
        7,
        CutRequest {
            owner_epoch: 1,
            ..Default::default()
        },
    )
    .unwrap();
    frozen(&mut dst);
    let after = dst.export_cut(7).unwrap();
    // The two leading accumulators advance. All restored protected planes
    // must survive bit-for-bit even when the mock sampler only reads its hash.
    assert!(x.state_bytes[16..].iter().any(|&b| b != 0));
    assert_eq!(
        after.state_bytes[16..x.state_bytes.len()],
        x.state_bytes[16..]
    );
    dst.thaw(7).unwrap();
    assert_eq!(kv_finish(&mut dst, 7), expected);
    src.shutdown(false);
    dst.shutdown(false);
}

#[test]
fn writer_rejection_during_drain_cannot_be_exported() {
    struct Reject;
    impl Output for Reject {
        fn append(&self, _: u32, _: &[u32]) -> bool {
            false
        }
        fn finish(&self, _: u32, _: StreamFinish) -> bool {
            true
        }
    }
    let mut src = session(&config(), 0);
    let mut req = kv_request(1, 7, 17);
    req.output = Arc::new(Reject);
    src.submit(req).unwrap();
    src.poll();
    src.begin_freeze(1, CutRequest::default()).unwrap();
    retire_one(&mut src);
    assert_eq!(src.poll_frozen(), Err(RejectReason::Invalid));
    assert!(src.pending_cut.is_none());
    assert!(src.export_cut(1).is_err());
    src.cancel(1);
    kv_finish(&mut src, 1);
    src.shutdown(false);
}

#[test]
fn loss_reported_by_ring_poll_while_freezing_requires_a_cold_fence() {
    let mut src = session(&config(), 0);
    src.submit(kv_request(1, 7, 91)).unwrap();
    src.poll();
    retire_one(&mut src);
    src.begin_freeze(1, CutRequest::default()).unwrap();
    assert!(src.poll_frozen().unwrap().is_none());
    assert!(src.pending_cut.is_some());
    src.handle_dead(keel_engine_protocol::Lost {
        reason: "control EOF".into(),
    });
    assert!(src.kv_pool.has_quarantined_region());
    assert!(src.pending_cut.is_none());
    assert!(src.queued.is_empty());
    assert!(matches!(src.export_cut(1), Err(RejectReason::Lost)));
    src.shutdown(false);
}

#[derive(Default)]
struct Participant {
    portable: bool,
    waiting: bool,
    fail_restore: bool,
    snapshots: usize,
    restored: Vec<u8>,
}

impl crate::ReplicaComponent for Participant {
    fn name(&self) -> &'static str {
        "counter"
    }
    fn attach(&mut self, _: &mut dyn crate::ComponentHost) -> Result<(), crate::ComponentError> {
        Ok(())
    }
    fn state_provider(&mut self) -> Option<&mut dyn crate::component::StateProvider> {
        if self.portable { Some(self) } else { None }
    }
    fn on_seq_end(&mut self, _: u64, _: crate::SeqEnd) {
        self.restored.clear();
    }
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
}

impl crate::component::StateProvider for Participant {
    fn contract(&self, _: CutPhase) -> crate::component::Movability {
        crate::component::Movability::Portable(keel_engine_protocol::elastic::StateCodec {
            name: "counter".into(),
            version: 1,
            schema_digest: [4; 32],
            max_bytes: 8,
        })
    }
    fn settle(&mut self, _: u64) -> Result<bool, RejectReason> {
        Ok(!std::mem::take(&mut self.waiting))
    }
    fn estimate(&self, _: u64) -> u64 {
        8
    }
    fn freeze(&mut self, seq: u64) -> Result<Vec<u8>, RejectReason> {
        self.snapshots += 1;
        Ok(seq.to_le_bytes().to_vec())
    }
    fn restore(&mut self, _: &CheckpointManifest, bytes: &[u8]) -> Result<(), RejectReason> {
        self.restored = bytes.to_vec();
        if self.fail_restore {
            return Err(RejectReason::Invalid);
        }
        Ok(())
    }
}

#[test]
fn providers_must_settle_and_restore_in_order_before_activation() {
    let cfg = config();
    let mut src = session(&cfg, 0);
    let mut dst = session(&cfg, 0);
    src.install_component(Box::new(Participant::default()), false)
        .unwrap();
    let req = kv_request(42, 9, 17);
    src.submit(req.clone()).unwrap();
    src.poll();
    assert_eq!(
        src.begin_freeze(42, CutRequest::default()),
        Err(RejectReason::Unsupported)
    );
    let p = src.component_mut::<Participant>().unwrap();
    p.portable = true;
    p.waiting = true;
    src.begin_freeze(42, CutRequest::default()).unwrap();
    retire_one(&mut src);
    assert_eq!(src.poll_frozen().unwrap(), None);
    assert!(src.pending_cut.is_none());
    frozen(&mut src);
    let x = src.export_cut(42).unwrap();
    assert_eq!(
        dst.import_inactive(target(&req), &x.manifest, &x.state_bytes),
        Err(RejectReason::Unsupported)
    );
    dst.install_component(
        Box::new(Participant {
            portable: true,
            fail_restore: true,
            ..Default::default()
        }),
        false,
    )
    .unwrap();
    let free = dst.free_seq_slots();
    assert_eq!(
        dst.import_inactive(target(&req), &x.manifest, &x.state_bytes),
        Err(RejectReason::Invalid)
    );
    assert_eq!(dst.free_seq_slots(), free);
    let p = dst.component_mut::<Participant>().unwrap();
    assert!(p.restored.is_empty());
    p.fail_restore = false;
    dst.import_inactive(target(&req), &x.manifest, &x.state_bytes)
        .unwrap();
    assert_eq!(
        dst.component_mut::<Participant>().unwrap().restored,
        42u64.to_le_bytes()
    );
    dst.abort_import(42).unwrap();
    assert!(
        dst.component_mut::<Participant>()
            .unwrap()
            .restored
            .is_empty()
    );
    src.shutdown(false);
    dst.shutdown(false);
}

#[test]
fn boxed_runtime_preserves_output_epoch_and_waits_for_writer() {
    use crate::{Command, PollBudget, ReplicaRuntime, StepReplica};
    use keel_engine_protocol::{AttemptId, elastic::Output as Checkpoint};
    struct Writer(Mutex<bool>);
    impl crate::OutputFence for Writer {
        fn poll_sealed(
            &self,
            attempt: AttemptId,
            generated: u32,
        ) -> Result<Option<Checkpoint>, RejectReason> {
            Ok((*self.0.lock()).then_some(Checkpoint {
                epoch: attempt.output_epoch,
                retained: generated,
                sealed: true,
                checkpoint: vec![7],
                ..Default::default()
            }))
        }
        fn thaw(&self, _: AttemptId) {
            *self.0.lock() = false;
        }
    }
    let cfg = config();
    let mut src: Box<dyn ReplicaRuntime> = Box::new(StepReplica::new(session(&cfg, 0)).unwrap());
    let mut dst = StepReplica::new(session(&cfg, 0)).unwrap();
    for replica in [src.managed_mut().unwrap(), &mut dst.inner] {
        replica
            .install_component(
                Box::new(Participant {
                    portable: true,
                    ..Default::default()
                }),
                false,
            )
            .unwrap();
    }
    let req = kv_request(11, 8, 12);
    let mut a = Admission::local(req.clone());
    a.attempt.output_epoch = 3;
    let mut t = target(&req);
    t.admission.attempt = a.attempt;
    src.try_accept(Command::Admit(Box::new(a))).unwrap();
    let writer = Arc::new(Writer(Mutex::new(false)));
    let mut notices = vec![];
    src.poll(
        PollBudget {
            elapsed: Duration::from_secs(2),
            ..Default::default()
        },
        &mut notices,
    );
    src.begin_freeze(
        11,
        CutRequest {
            owner_epoch: 0,
            output: Some(writer.clone()),
        },
    )
    .unwrap();
    retire_one(src.managed_mut().unwrap());
    for _ in 0..256 {
        assert_eq!(src.poll_frozen().unwrap(), None);
    }
    assert_eq!(
        src.managed_mut()
            .unwrap()
            .component_mut::<Participant>()
            .unwrap()
            .snapshots,
        0
    );
    *writer.0.lock() = true;
    let end = Instant::now() + Duration::from_secs(5);
    while src.poll_frozen().unwrap().is_none() {
        assert!(Instant::now() < end);
        src.poll(PollBudget::default(), &mut notices);
    }
    let x = src.export_cut(11).unwrap();
    assert_eq!(
        src.managed_mut()
            .unwrap()
            .component_mut::<Participant>()
            .unwrap()
            .snapshots,
        1
    );
    assert_eq!(x.manifest.output.epoch, 3);
    assert_eq!(
        dst.import_inactive(
            SlotRequest {
                admission: t.admission.clone(),
                owner_epoch: 1,
                output_ack: None
            },
            &x.manifest,
            &x.state_bytes
        ),
        Err(RejectReason::Unsupported)
    );
    t.output_ack = Some(x.manifest.integrity.id);
    dst.import_inactive(t, &x.manifest, &x.state_bytes).unwrap();
    assert_eq!(dst.attempt(11), src.attempt(11));
    dst.abort_import(11).unwrap();
    assert!(dst.is_quiescent());
    src.thaw(11).unwrap();
    assert!(!*writer.0.lock());
    src.managed_mut().unwrap().shutdown(false);
    dst.inner.shutdown(false);
}

#[test]
fn mixed_boundary_and_handoff_replay_resume_from_a_private_tail() {
    let cfg = MockConfig {
        has_handoff: true,
        has_boundary: true,
        ..config()
    };
    let req = kv_request(37, 17, 92);
    let expected = baseline(&cfg, 0, &req);
    let mut src = session(&cfg, 0);
    let mut dst = session(&cfg, 0);
    let replay = keel_engine_protocol::ReplayRequirements {
        alignment: 2,
        replay_tokens: 3,
        ..Default::default()
    };
    src.set_replay_adapter(replay.clone()).unwrap();
    src.submit(req.clone()).unwrap();
    chunk(&mut src, 37, 7);
    src.poll();
    src.begin_freeze(37, CutRequest::default()).unwrap();
    let receipt = frozen(&mut src);
    assert_eq!(receipt.cut.kv_cursor, 7);
    let x = src.export_cut(37).unwrap();
    assert_eq!(x.manifest.memory.kinds, src.every_kinds);
    assert_eq!(x.manifest.memory.pages_per_kind, 2);
    let saved_plan = src.active[&37].restore_plan.clone().unwrap();
    let seats = dst.free_slots.len();
    assert_eq!(
        dst.import_inactive(target(&req), &x.manifest, &x.state_bytes),
        Err(RejectReason::Invalid)
    );
    dst.set_replay_adapter(replay).unwrap();
    let mut other = req.clone();
    other.media.push(crate::MediaInput {
        span: (1, 4),
        digest: [8; 16],
    });
    assert_eq!(
        dst.import_inactive(target(&other), &x.manifest, &x.state_bytes),
        Err(RejectReason::Invalid)
    );
    assert_eq!(dst.free_slots.len(), seats);
    dst.import_inactive(target(&req), &x.manifest, &x.state_bytes)
        .unwrap();
    dst.poll();
    assert!(dst.in_flight.is_empty());
    assert_eq!(dst.active[&37].restore_plan.as_ref(), Some(&saved_plan));
    dst.activate_imported(37, 1).unwrap();
    assert_eq!(kv_finish(&mut dst, 37), expected);
    src.shutdown(false);
    dst.shutdown(false);
}

#[test]
fn busy_target_opens_cut_windows_for_import_activation_and_abort() {
    fn drain(r: &mut Replica) {
        assert!(!r.in_flight.is_empty());
        assert_eq!(r.poll_cut_window(), Ok(false));
        let until = r.cut_window_until.unwrap();
        assert!(r.next_deadline().is_some_and(|at| at <= until));
        assert_eq!(r.poll_cut_window(), Ok(false));
        assert_eq!(r.cut_window_until, Some(until));
        loop {
            r.poll();
            if r.poll_cut_window().unwrap() {
                break;
            }
            assert!(Instant::now() < until);
            std::thread::yield_now();
        }
        assert!(r.in_flight.is_empty());
        assert!(r.cut_window_until.is_none());
    }

    let cfg = config();
    let mut src = session(&cfg, 0);
    let req = kv_request(1, 13, 23);
    let expected = baseline(&cfg, 0, &req);
    src.submit(req.clone()).unwrap();
    chunk(&mut src, 1, 7);
    src.poll();
    src.begin_freeze(1, CutRequest::default()).unwrap();
    frozen(&mut src);
    let x = src.export_cut(1).unwrap();
    for abort in [true, false] {
        let mut dst = session(&cfg, 0);
        dst.submit(kv_request(2, 25, 44)).unwrap();
        chunk(&mut dst, 2, 2);
        dst.poll();
        drain(&mut dst);
        let before = dst.active[&2].committed;
        dst.import_inactive(target(&req), &x.manifest, &x.state_bytes)
            .unwrap();
        dst.poll();
        drain(&mut dst);
        assert!(dst.active[&2].committed > before);
        assert!(dst.inactive_import(1));
        if abort {
            dst.abort_import(1).unwrap();
            assert!(!dst.active.contains_key(&1));
            assert_eq!(kv_finish(&mut dst, 2).len(), 5);
        } else {
            dst.activate_imported(1, 1).unwrap();
            assert_eq!(kv_finish(&mut dst, 1), expected);
        }
        dst.shutdown(false);
    }
    src.shutdown(false);
}

#[test]
fn abandoned_cut_window_releases_ordinary_decode_without_an_external_wake() {
    let mut r = session(&config(), 0);
    r.submit(kv_request(9, 13, 27)).unwrap();
    r.poll();
    assert_eq!(r.poll_cut_window(), Ok(false));
    retire_one(&mut r);
    assert!(r.in_flight.is_empty());
    r.cut_window_until = Some(Instant::now());
    r.poll();
    assert!(r.cut_window_until.is_none());
    assert!(!r.in_flight.is_empty());
    assert_eq!(r.poll_cut_window(), Ok(false));
    r.cancel_cut_window();
    r.cancel_cut_window();
    assert_eq!(kv_finish(&mut r, 9).len(), 5);
    r.shutdown(false);
}

#[test]
fn held_growth_retry_sleeps_until_thaw_for_both_phases() {
    for prompt in [false, true] {
        let mut src = session(&config(), 0);
        src.submit(kv_request(7, 11, 31)).unwrap();
        if prompt {
            chunk(&mut src, 7, 3);
        }
        src.poll();
        retire_one(&mut src);
        let past = Instant::now() - Duration::from_secs(1);
        src.active.get_mut(&7).unwrap().grow_retry_after = Some(past);
        assert_eq!(src.next_memory_deadline(), Some(past));
        src.begin_freeze(7, CutRequest::default()).unwrap();
        assert_eq!(src.next_memory_deadline(), None);
        let receipt = frozen(&mut src);
        assert_eq!(receipt.cut.phase == CutPhase::Prompt, prompt);
        assert_eq!(src.next_memory_deadline(), None);
        src.thaw(7).unwrap();
        assert_eq!(src.next_memory_deadline(), Some(past));
        assert_eq!(kv_finish(&mut src, 7).len(), 5);
        src.shutdown(false);
    }
}

#[test]
fn extent_publication_and_freeze_serialize_on_the_mutation_lane() {
    let mut src = open_replica_with_extent(
        config(),
        DefaultPolicy {
            lookahead: false,
            ..Default::default()
        },
        128,
        Some(64),
    );
    let mover = crate::KvMover::new(src.fabric.clone(), src.layouts.clone()).unwrap();
    src.submit(kv_request(7, 11, 31)).unwrap();
    src.poll();
    retire_one(&mut src);
    src.start_kv_expansion(3, 2, 7).unwrap();
    wait_prepared(&src);
    let until = Instant::now() + Duration::from_secs(5);
    while src.client.as_ref().unwrap().control_deadline().is_none() {
        assert!(!src.poll_kv_expansion(2, 7, &mover).unwrap());
        assert!(Instant::now() < until);
    }
    assert_eq!(
        src.begin_freeze(7, CutRequest::default()),
        Err(RejectReason::Busy)
    );
    while !src.poll_kv_expansion(2, 7, &mover).unwrap() {
        assert!(Instant::now() < until);
    }
    src.begin_freeze(7, CutRequest::default()).unwrap();
    frozen(&mut src);
    src.thaw(7).unwrap();
    assert_eq!(kv_finish(&mut src, 7).len(), 5);
    src.shutdown(false);
}

#[test]
fn inactive_peer_does_not_delay_the_next_import_behind_a_deferred_release() {
    let cfg = MockConfig {
        max_seqs: 2,
        ..config()
    };
    let mut src = session(&cfg, 0);
    let mut dst = session(&cfg, 0);
    let req = kv_request(1, 7, 13);
    let second = kv_request(3, 7, 19);
    src.submit(req.clone()).unwrap();
    src.submit(second.clone()).unwrap();
    src.poll();
    src.begin_freeze(1, CutRequest::default()).unwrap();
    src.begin_freeze(3, CutRequest::default()).unwrap();
    frozen(&mut src);
    frozen(&mut src);
    let a = src.export_cut(1).unwrap();
    let b = src.export_cut(3).unwrap();
    dst.import_inactive(target(&req), &a.manifest, &a.state_bytes)
        .unwrap();
    dst.prefill(kv_request(2, 3, 8)).unwrap();
    dst.poll();
    retire_one(&mut dst);
    assert_eq!(dst.pending_slot_releases.len(), 1);
    assert_eq!(
        dst.import_inactive(target(&second), &b.manifest, &b.state_bytes),
        Err(RejectReason::Busy)
    );
    dst.poll();
    assert!(dst.pending_slot_releases.is_empty());
    retire_one(&mut dst);
    dst.import_inactive(target(&second), &b.manifest, &b.state_bytes)
        .unwrap();
    assert!(dst.inactive_import(1) && dst.inactive_import(3));
    dst.abort_import(3).unwrap();
    dst.abort_import(1).unwrap();
    assert_eq!(dst.free_seq_slots(), 2);
    src.shutdown(false);
    dst.shutdown(false);
}

#[test]
fn handoff_can_move_before_the_first_decode_step() {
    fn prepare(src: &mut Replica, req: &Request) {
        let prompt = req.tokens.len() as u32;
        src.prefill(kv_request(1, prompt, 13)).unwrap();
        let ho = drive_replica_until(src, Duration::from_secs(5), |notices| {
            notices.into_iter().find_map(|n| match n {
                Notice::Handoff { handoff, .. } => Some(handoff),
                Notice::Failed { error, .. } => panic!("{error}"),
                Notice::Dead { reason, .. } => panic!("{reason:?}"),
                _ => None,
            })
        });
        src.resume(ho, req.clone()).unwrap();
    }
    for (handoff, prompt) in [(false, 8), (true, 7), (true, 9)] {
        let cfg = MockConfig {
            has_handoff: handoff,
            ..config()
        };
        let mut src = session(&cfg, 0);
        let mut dst = session(&cfg, 0);
        let mut req = kv_request(2, prompt, 13);
        let sink = Arc::new(TestOutput::default());
        req.output = sink.clone();
        let mut reference = session(&cfg, 0);
        prepare(&mut reference, &kv_request(2, prompt, 13));
        let expected = kv_finish(&mut reference, 2);
        reference.shutdown(false);
        prepare(&mut src, &req);
        src.admit_queued();
        let until = Instant::now() + Duration::from_secs(5);
        while src.active[&2].phase == Phase::Loading {
            src.poll_loads();
            std::thread::yield_now();
            assert!(Instant::now() < until);
        }
        assert_eq!(src.active[&2].phase, Phase::Running);
        assert!(!src.active[&2].acquired_on_engine);
        assert_eq!(*sink.tokens.lock(), expected[..1]);
        src.begin_freeze(2, CutRequest::default()).unwrap();
        src.client.as_mut().unwrap().journal.full_before_publish = true;
        assert_eq!(src.poll_frozen(), Ok(None));
        assert!(!src.active[&2].acquired_on_engine);
        let cut = frozen(&mut src).cut;
        assert_eq!(cut.generated_count, 1);
        assert_eq!(cut.kv_cursor, u64::from(prompt));
        let x = src.export_cut(2).unwrap();
        dst.import_inactive(target(&req), &x.manifest, &x.state_bytes)
            .unwrap();
        assert_eq!(*sink.tokens.lock(), expected[..1]);
        dst.activate_imported(2, 1).unwrap();
        assert_eq!(kv_finish(&mut dst, 2), expected);
        assert_eq!(*sink.tokens.lock(), expected);
        dst.shutdown(false);
        src.shutdown(false);
    }
}

#[test]
fn backend_cancelled_mask_blocks_sampling_and_invalidates_a_pending_cut() {
    use keel_engine_protocol::{AuxItemStatus, RingEvent};
    let cfg = MockConfig {
        extensions: constraint_extensions(),
        ..config()
    };
    let mut src = session(&cfg, 0);
    for id in 1..=2 {
        src.submit(kv_request(id, 7, id)).unwrap();
    }
    src.poll();
    retire_one(&mut src);
    let seq = src.active.get_mut(&1).unwrap();
    seq.constraint_host_cursor = true;
    seq.constraint_pending = true;
    assert!(
        src.constraint_async
            .enqueue_prepare(keel_constraints::runtime::PrepareTarget {
                req_id: 1,
                slot: seq.slot,
                slot_gen: src.client.as_ref().unwrap().journal.generations[&seq.slot],
                committed_pos: seq.committed,
                epoch: seq.epoch,
            })
    );
    src.drive_constraint_aux();
    src.begin_freeze(1, CutRequest::default()).unwrap();
    assert_eq!(src.poll_frozen_member(1), Ok(None));
    let client = src.client.as_mut().unwrap();
    let until = Instant::now() + Duration::from_secs(5);
    loop {
        client.poll_budgeted(&mut Vec::new(), 1).unwrap();
        if let Some(RingEvent::AuxDone(done)) = client.events.last_mut() {
            done.items[0].status = AuxItemStatus::Cancelled;
            break;
        }
        assert!(Instant::now() < until);
        std::thread::yield_now();
    }
    src.poll_engine(1);
    assert!(src.active[&1].failed);
    assert!(!src.active[&1].constraint_pending);
    assert_eq!(src.movement_cursor(1), None);
    assert_eq!(src.poll_frozen_member(1), Ok(None));
    assert!(src.pending_cut.is_none());
    let mut saw_error = false;
    let tokens = drive_replica_until(&mut src, Duration::from_secs(5), |notices| {
        let mut tokens = None;
        for notice in notices {
            match notice {
                Notice::Failed {
                    id: 1,
                    error: ReplicaError::Aux(_),
                    ..
                } => saw_error = true,
                Notice::Finished {
                    id: 2, tokens: t, ..
                } => tokens = Some(t),
                Notice::Failed { error, .. } => panic!("{error}"),
                Notice::Dead { reason, .. } => panic!("{reason:?}"),
                _ => (),
            }
        }
        tokens
    });
    assert!(saw_error);
    assert_eq!(tokens.len(), 5);
    src.shutdown(false);
}

#[test]
fn managed_handoff_retires_after_its_release_ticket_while_a_peer_stays_live() {
    use crate::{Command, PollBudget, ReplicaRuntime, ResourceGrant, StepReplica};
    let cfg = MockConfig {
        max_seqs: 2,
        ..config()
    };
    let mut r = StepReplica::new(session(&cfg, 0)).unwrap();
    let mut other = kv_request(5, 7, 9);
    other.max_new_tokens = 50;
    r.try_accept(Command::Admit(Box::new(Admission::local(other))))
        .unwrap();
    let mut notices = vec![];
    let budget = PollBudget {
        elapsed: Duration::from_secs(2),
        ..Default::default()
    };
    r.poll(budget, &mut notices);
    retire_one(&mut r.inner);
    r.begin_freeze(5, CutRequest::default()).unwrap();
    frozen(&mut r.inner);
    let mut grant = Admission::local(kv_request(6, 4, 8));
    grant.role = keel_engine_protocol::ExecutionRole::Produce;
    let region = r.inner.kv_pool.workspace().regions[0];
    grant.grant = ResourceGrant::Managed(Box::new(crate::ExternalAdmit {
        lease: LeaseId(333),
        matched_pages: 0,
        page_tables: vec![(
            r.inner.every_kinds[0],
            vec![crate::SlotRef {
                region,
                index: 61,
                span: None,
            }],
        )],
        boundary_slots: vec![],
        private_slots: vec![],
        loads: vec![],
        handoff_loads: vec![],
        restore_pos: None,
        restore_plan: None,
        load_ticket: None,
        shared_tickets: vec![],
        first_token: None,
        first_token_logprob: None,
        snapshots: None,
    }));
    let attempt = grant.attempt;
    r.try_accept(Command::Admit(Box::new(grant.clone())))
        .unwrap();
    r.poll(budget, &mut notices);
    retire_one(&mut r.inner);
    r.poll(budget, &mut notices);
    assert!(
        notices
            .iter()
            .any(|n| matches!(n, Notice::Terminal { attempt: a, .. } if *a == attempt))
    );
    assert!(
        !notices
            .iter()
            .any(|n| matches!(n, Notice::Retired(a) if *a == attempt))
    );
    assert!(
        r.try_accept(Command::Admit(Box::new(grant.clone())))
            .is_err()
    );
    r.thaw(5).unwrap();
    r.poll(budget, &mut notices);
    assert!(r.inner.pending_slot_releases.is_empty());
    assert!(
        r.try_accept(Command::Admit(Box::new(grant.clone())))
            .is_err()
    );
    retire_one(&mut r.inner);
    r.poll(budget, &mut notices);
    assert!(r.inner.active.contains_key(&5));
    assert_eq!(
        notices
            .iter()
            .filter(|n| matches!(n, Notice::Retired(a) if *a == attempt))
            .count(),
        1
    );
    grant.attempt.dispatch_gen += 1;
    r.try_accept(Command::Admit(Box::new(grant))).unwrap();
    r.inner.shutdown(false);
}

#[test]
fn repeated_abort_and_reimport_keep_one_output_and_one_live_generation() {
    let cfg = MockConfig {
        max_seqs: 1,
        ..config()
    };
    let mut src = session(&cfg, 0);
    let mut dst = session(&cfg, 0);
    let mut req = kv_request(8, 9, 42);
    let sink = Arc::new(TestOutput::default());
    req.output = sink.clone();
    let expected = baseline(&cfg, 0, &req);
    src.submit(req.clone()).unwrap();
    src.poll();
    src.begin_freeze(8, CutRequest::default()).unwrap();
    frozen(&mut src);
    let x = src.export_cut(8).unwrap();
    for generation in 1u32..=128 {
        let mut candidate = target(&req);
        candidate.owner_epoch = u64::from(generation);
        dst.import_inactive(candidate, &x.manifest, &x.state_bytes)
            .unwrap();
        assert_eq!(
            dst.client.as_ref().unwrap().journal.generations[&0],
            generation
        );
        assert_eq!(
            dst.activate_imported(8, u64::from(generation - 1)),
            Err(RejectReason::Invalid)
        );
        assert!(dst.inactive_import(8));
        let lease = dst.active[&8].lease;
        dst.abort_import(8).unwrap();
        assert!(dst.cache.lease_usage(lease).is_none());
        assert!(dst.client.as_ref().unwrap().journal.attempts.is_empty());
        assert_eq!(dst.free_seq_slots(), 1);
        assert_eq!(*sink.tokens.lock(), expected[..1]);
    }
    let mut candidate = target(&req);
    candidate.owner_epoch = 129;
    dst.import_inactive(candidate, &x.manifest, &x.state_bytes)
        .unwrap();
    dst.activate_imported(8, 129).unwrap();
    assert_eq!(kv_finish(&mut dst, 8), expected);
    assert_eq!(*sink.tokens.lock(), expected);
    dst.shutdown(false);
    src.shutdown(false);
}
