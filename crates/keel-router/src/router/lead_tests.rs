use super::handoff_tests::{fixtures, register};
use super::*;
use crate::policy::defaults::{DefaultRouterPolicy, default_policy};
use crate::wire::CancelJobMsg;

const ID: ReqId = ReqId(99);

#[test]
fn cancelled_preparation_cannot_fail_another_decoders_prefix() {
    let mut r = Router::new(default_policy(), RouterConfig::default());
    let p = register(&mut r, "p", ReplicaRole::Prefill);
    register(&mut r, "d", ReplicaRole::Decode);
    let src = r.cluster.replica(p).unwrap();
    let seed = r
        .cache
        .admit(
            &r.cluster,
            &AdmitParams {
                domain: &src.domain,
                workspace: src.workspace_pool,
                dst_node: src.node_id,
                keys: &[],
                max_use_pages: 0,
                total_pages: 1,
                need_boundary: &[],
                private_slots: &[],
                snapshots: None,
                accounted_pages: 0,
            },
            |_, _| None,
        )
        .unwrap();
    r.cache.seal(seed.lease, PageKey(17), &[]).unwrap();
    r.cache.release(seed.lease).unwrap();
    let trigger = |r: &mut Router<DefaultRouterPolicy>, id: ReqId| {
        assert!(
            r.submit_job(fixtures::make_job(id.0, "model", vec![1; 17], vec![17]))
                .accepted
        );
        r.step();
        let RouterAction::RunPrefill { cmd, .. } = r.take_actions().remove(0) else {
            panic!()
        };
        r.on_prefill_lead_trigger(PrefillLeadTriggerMsg {
            req_id: id,
            replica_id: p,
            prefill_lease: cmd.lease,
            computed_tokens: 16,
            remaining_tokens: 1,
            ready_full_pages: 1,
            remaining_steps_est: 1,
        });
        r.take_actions()
    };
    let first = trigger(&mut r, ID);
    let RouterAction::PrepareDecode { cmd, .. } = &first[0] else {
        panic!()
    };
    let ticket = cmd.load_ticket.unwrap();
    let other = ReqId(100);
    let second = trigger(&mut r, other);
    assert!(
        second.is_empty(),
        "a speculative transfer acquired a dependent"
    );
    assert!(r.pending_lead_binds.contains(&other));
    r.cancel_request(ID);
    let cancelled = r.take_actions();
    assert!(
        !cancelled
            .iter()
            .any(|a| matches!(a, RouterAction::SharedLoadDone { .. }))
    );
    r.step();
    let next = r.take_actions();
    let RouterAction::PrepareDecode { cmd, .. } = &next[0] else {
        panic!()
    };
    assert_eq!(cmd.job.req_id, other);
    assert_ne!(cmd.load_ticket.unwrap(), ticket);
    assert!(cmd.shared_tickets.is_empty());
}

struct Harness {
    svc: RouterEndpoint<DefaultRouterPolicy>,
    producer: Endpoint,
    decoder: Endpoint,
    trigger: PrefillLeadTriggerMsg,
    done: PrefillDoneMsg,
}

impl Harness {
    fn new() -> Self {
        let link = keel_link::Link::new(Default::default()).unwrap();
        let ep = link.endpoint("router", Default::default()).unwrap();
        let producer = link.endpoint("p", Default::default()).unwrap();
        let decoder = link.endpoint("d", Default::default()).unwrap();
        let mut router = Router::new(default_policy(), RouterConfig::default());
        let p = register(&mut router, "p", ReplicaRole::Prefill);
        let d = register(&mut router, "d", ReplicaRole::Decode);
        for (id, addr) in [(p, producer.addr()), (d, decoder.addr())] {
            let node = router.cluster.replica(id).unwrap().node_id;
            router.cluster.node_mut(node).unwrap().control_addr = Some(addr);
        }
        assert!(
            router
                .submit_job(fixtures::make_job(ID.0, "model", vec![1; 17], vec![17]))
                .accepted
        );
        router.step();
        let RouterAction::RunPrefill { cmd, node_id } = router.take_actions().remove(0) else {
            panic!()
        };
        let trigger = PrefillLeadTriggerMsg {
            req_id: ID,
            replica_id: p,
            prefill_lease: cmd.lease,
            computed_tokens: 0,
            remaining_tokens: 17,
            ready_full_pages: 0,
            remaining_steps_est: 1,
        };
        let done = PrefillDoneMsg {
            handoff: crate::HandoffDesc {
                req_id: ID,
                prefill_node: node_id,
                prefill_replica: p,
                prefill_lease: cmd.lease,
                first_token: 7,
                first_token_logprob: None,
                sealed_pages: 1,
                tail_pages: vec![(KindId(0), cmd.page_tables[0].1[1])],
                state_slots: vec![],
                prompt_usage: Default::default(),
            },
            sealed: vec![(PageKey(17), vec![])],
            error: None,
        };
        Self {
            svc: RouterEndpoint::new(router, link, ep),
            producer,
            decoder,
            trigger,
            done,
        }
    }

    fn lead(&self) {
        self.producer
            .send(
                self.svc.endpoint.addr(),
                &PREFILL_LEAD_TRIGGER,
                self.trigger,
                SendOpts::default(),
            )
            .unwrap();
    }

    fn cancel(&self, id: ReqId) {
        self.producer
            .send(
                self.svc.endpoint.addr(),
                &CANCEL_JOB,
                CancelJobMsg { req_id: id },
                SendOpts::default(),
            )
            .unwrap();
    }

    fn one(&mut self) {
        let p = self.svc.poll_budgeted(RouterBudget {
            incoming: 1,
            ..Default::default()
        });
        assert_eq!(p.received, 1);
        assert!(p.more);
    }
}

#[test]
fn queued_completion_avoids_a_speculative_decoder_and_its_cancel_fence() {
    check_completion(false);
}

#[test]
fn queued_completion_survives_a_receive_budget_boundary() {
    check_completion(true);
}

fn check_completion(split: bool) {
    let mut h = Harness::new();
    h.lead();
    h.producer
        .send(
            h.svc.endpoint.addr(),
            &PREFILL_DONE,
            h.done.clone(),
            SendOpts::default(),
        )
        .unwrap();
    if split {
        h.one();
        assert_eq!(h.svc.router.bound_decode_leases.reservations, 0);
        assert_eq!(h.svc.router.cache.live_lease_count(), 1);
        assert!(h.decoder.poll().is_none());
    }
    while h.svc.endpoint.pending() > 0 {
        h.svc.poll();
    }
    assert_eq!(h.svc.router.bound_decode_leases.reservations, 0);
    let Some(Incoming::Message(env)) = h.decoder.poll() else {
        panic!("pull handoff expected")
    };
    let start = env.take(&START_DECODE).unwrap();
    assert_eq!(start.handoff.first_token, 7);
    assert_eq!(start.handoff.prefill_lease, h.trigger.prefill_lease);
    assert!(h.decoder.poll().is_none());
    assert!(h.svc.router.retiring.is_empty());
    assert!(h.svc.router.pending_lead_binds.is_empty());
}

#[test]
fn queued_cancel_keeps_an_unbound_request_off_the_decoder() {
    let mut h = Harness::new();
    h.lead();
    h.cancel(ID);
    h.one();
    h.one();
    h.svc.poll();
    assert_eq!(h.svc.router.bound_decode_leases.reservations, 0);
    assert!(h.decoder.poll().is_none());
    assert!(h.svc.router.pending_lead_binds.is_empty());
}

#[test]
fn later_arrivals_do_not_postpone_a_live_lead() {
    let mut h = Harness::new();
    h.lead();
    h.lead();
    h.cancel(ReqId(50));
    h.one();
    assert!(h.decoder.poll().is_none());
    h.lead();
    h.one();
    assert!(h.decoder.poll().is_none());
    h.cancel(ReqId(51));
    h.one();
    let Some(Incoming::Message(env)) = h.decoder.poll() else {
        panic!("live lead lost")
    };
    let prep = env.take(&PREPARE_DECODE).unwrap();
    assert_eq!(prep.prefill_lease, h.trigger.prefill_lease);
    assert_eq!(h.svc.endpoint.pending(), 2);
    h.svc.poll();
    assert_eq!(h.svc.router.bound_decode_leases.reservations, 1);
    assert!(h.decoder.poll().is_none());
}

#[test]
fn repeated_progress_at_the_tail_keeps_the_first_binding_opportunity() {
    let mut h = Harness::new();
    h.lead();
    h.lead();
    h.one();
    h.lead();
    h.one();
    let Some(Incoming::Message(env)) = h.decoder.poll() else {
        panic!("lead starved by its own updates")
    };
    assert_eq!(
        env.take(&PREPARE_DECODE).unwrap().prefill_lease,
        h.trigger.prefill_lease
    );
    assert_eq!(h.svc.endpoint.pending(), 1);
}

#[test]
fn filtered_mailbox_items_do_not_require_another_wakeup() {
    let mut h = Harness::new();
    // Model the endpoint consuming invalidated stream items internally.
    h.svc.router.receive_lead(h.trigger, 4);
    assert!(!h.svc.router.drive_pending_lead_binds(&mut || false));
    assert!(h.svc.router.actions.is_empty());
    let pass = h.svc.poll_budgeted(Default::default());
    assert_eq!(pass.received, 0);
    assert!(!pass.more);
    let Some(Incoming::Message(env)) = h.decoder.poll() else {
        panic!("lead stuck on filtered input")
    };
    assert_eq!(
        env.take(&PREPARE_DECODE).unwrap().prefill_lease,
        h.trigger.prefill_lease
    );
}

#[test]
fn stale_completion_preserves_the_current_producer() {
    let mut h = Harness::new();
    h.lead();
    h.done.handoff.prefill_lease = LeaseId(h.trigger.prefill_lease.0 + 1);
    h.producer
        .send(
            h.svc.endpoint.addr(),
            &PREFILL_DONE,
            h.done.clone(),
            SendOpts::default(),
        )
        .unwrap();
    h.one();
    h.one();
    let Some(Incoming::Message(env)) = h.decoder.poll() else {
        panic!("stale result dropped a live producer")
    };
    assert_eq!(
        env.take(&PREPARE_DECODE).unwrap().prefill_lease,
        h.trigger.prefill_lease
    );
}

#[test]
fn unsent_preparation_rollback_wakes_the_waiting_pull() {
    let mut h = Harness::new();
    h.svc.router.on_prefill_lead_trigger(h.trigger);
    assert!(h.svc.flush_actions(0, &mut || false));
    assert!(h.decoder.poll().is_none());

    // A completed prompt overtakes a preparation still in the local outbox.
    h.svc.router.on_prefill_done(h.done);
    assert!(h.svc.router.retiring.contains_key(&ID));
    let progress = h.svc.poll_budgeted(RouterBudget::default());
    assert!(h.svc.router.retiring.is_empty());
    assert_eq!(h.svc.router.decode_queue_len(), 1);
    assert!(progress.more, "pull would sleep until an unrelated event");

    let next = h.svc.poll_budgeted(RouterBudget::default());
    assert_eq!(next.received, 0);
    assert_eq!(h.svc.router.decode_queue_len(), 0);
    let mut starts = 0;
    while let Some(Incoming::Message(env)) = h.decoder.poll() {
        if env.take(&START_DECODE).is_ok() {
            starts += 1;
        }
    }
    assert_eq!(starts, 1);
}
