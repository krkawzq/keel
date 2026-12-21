//! Passive router work image. A single field list keeps capture and replacement
//! symmetric. Rebuild private indexes before publishing any imported field.
use super::*;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::cell::Cell;

thread_local! {
    // The serde call is synchronous. A nested owner call restores its caller's reference.
    static ORIGIN: Cell<Option<Instant>> = const { Cell::new(None) };
}

fn relative_to<T>(now: Instant, action: impl FnOnce() -> T) -> T {
    struct Restore(Option<Instant>);
    impl Drop for Restore {
        fn drop(&mut self) {
            ORIGIN.set(self.0);
        }
    }
    let _restore = Restore(ORIGIN.replace(Some(now)));
    action()
}

#[derive(Serialize, Deserialize)]
struct Offset(bool, Duration);

impl Offset {
    fn at<E: serde::ser::Error>(t: Instant) -> Result<Self, E> {
        let origin = ORIGIN
            .get()
            .ok_or_else(|| E::custom("missing migration origin"))?;
        Ok(if t < origin {
            Self(true, origin - t)
        } else {
            Self(false, t - origin)
        })
    }

    fn resolve<E: serde::de::Error>(self) -> Result<Instant, E> {
        let origin = ORIGIN
            .get()
            .ok_or_else(|| E::custom("missing migration origin"))?;
        if self.0 {
            origin.checked_sub(self.1)
        } else {
            origin.checked_add(self.1)
        }
        .ok_or_else(|| E::custom("migration timestamp overflow"))
    }
}

pub(crate) mod clock {
    use super::*;
    pub(crate) fn serialize<S: Serializer>(t: &Instant, s: S) -> Result<S::Ok, S::Error> {
        Offset::at::<S::Error>(*t)?.serialize(s)
    }
    pub(crate) fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Instant, D::Error> {
        Offset::deserialize(d)?.resolve()
    }
}

pub(crate) mod optional_clock {
    use super::*;
    pub(crate) fn serialize<S: Serializer>(t: &Option<Instant>, s: S) -> Result<S::Ok, S::Error> {
        t.map(Offset::at::<S::Error>).transpose()?.serialize(s)
    }
    pub(crate) fn deserialize<'de, D: Deserializer<'de>>(
        d: D,
    ) -> Result<Option<Instant>, D::Error> {
        Option::<Offset>::deserialize(d)?
            .map(Offset::resolve)
            .transpose()
    }
}

pub(super) mod counter {
    use super::*;
    use keel_scheduling::metrics::ServiceCounter;
    pub(in crate::router) fn serialize<S: Serializer>(
        c: &ServiceCounter<10>,
        s: S,
    ) -> Result<S::Ok, S::Error> {
        let (start, sec, open, closed, total) = c.migration_export();
        (Offset::at::<S::Error>(start)?, sec, open, closed, total).serialize(s)
    }
    pub(in crate::router) fn deserialize<'de, D: Deserializer<'de>>(
        d: D,
    ) -> Result<ServiceCounter<10>, D::Error> {
        let (start, sec, open, closed, total) =
            <(Offset, u64, u64, [u64; 10], u64)>::deserialize(d)?;
        Ok(ServiceCounter::migration_import((
            start.resolve::<D::Error>()?,
            sec,
            open,
            closed,
            total,
        )))
    }
}

pub(super) mod pending_finish {
    use super::*;
    type Finish = Option<(Box<FinishLeaseMsg>, Instant)>;
    pub(in crate::router) fn serialize<S: Serializer>(v: &Finish, s: S) -> Result<S::Ok, S::Error> {
        v.as_ref()
            .map(|(m, t)| Offset::at::<S::Error>(*t).map(|at| (m, at)))
            .transpose()?
            .serialize(s)
    }
    pub(in crate::router) fn deserialize<'de, D: Deserializer<'de>>(
        d: D,
    ) -> Result<Finish, D::Error> {
        Option::<(Box<FinishLeaseMsg>, Offset)>::deserialize(d)?
            .map(|(m, at)| at.resolve().map(|t| (m, t)))
            .transpose()
    }
}

pub(super) mod bound_owners {
    use super::*;
    type Owners = HashMap<LeaseId, (ReqId, Option<Instant>)>;
    #[derive(Serialize, Deserialize)]
    struct Owner(ReqId, #[serde(with = "optional_clock")] Option<Instant>);
    pub(in crate::router) fn serialize<S: Serializer>(v: &Owners, s: S) -> Result<S::Ok, S::Error> {
        v.iter()
            .map(|(&k, &(req, t))| (k, Owner(req, t)))
            .collect::<BTreeMap<_, _>>()
            .serialize(s)
    }
    pub(in crate::router) fn deserialize<'de, D: Deserializer<'de>>(
        d: D,
    ) -> Result<Owners, D::Error> {
        Ok(HashMap::<LeaseId, Owner>::deserialize(d)?
            .into_iter()
            .map(|(k, Owner(req, t))| (k, (req, t)))
            .collect())
    }
}

impl Serialize for ReclaimBackoff {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        (
            self.score,
            self.until.map(Offset::at::<S::Error>).transpose()?,
        )
            .serialize(s)
    }
}
impl<'de> Deserialize<'de> for ReclaimBackoff {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let (score, until) = <(u8, Option<Offset>)>::deserialize(d)?;
        if score > RECLAIM_BACKOFF_MAX_SCORE {
            return Err(serde::de::Error::custom("invalid reclaim score"));
        }
        Ok(Self {
            score,
            until: until.map(Offset::resolve::<D::Error>).transpose()?,
        })
    }
}

pub(crate) fn sorted_map<K: Ord + Serialize, V: Serialize, S: Serializer>(
    v: &HashMap<K, V>,
    s: S,
) -> Result<S::Ok, S::Error> {
    let mut entries = v.iter().collect::<Vec<_>>();
    entries.sort_unstable_by_key(|&(k, _)| k);
    s.collect_map(entries)
}

pub(super) fn sorted_set<K: Ord + Serialize, S: Serializer>(
    v: &HashSet<K>,
    s: S,
) -> Result<S::Ok, S::Error> {
    let mut entries = v.iter().collect::<Vec<_>>();
    entries.sort_unstable();
    s.collect_seq(entries)
}

// Compare the canonical stream without allocating another copy of the work image.
struct Verify<'a>(&'a [u8]);
impl std::io::Write for Verify<'_> {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.0 = self
            .0
            .strip_prefix(bytes)
            .ok_or(std::io::ErrorKind::InvalidData)?;
        Ok(bytes.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

macro_rules! work_image {
    ($( $(#[$attr:meta])* $name:ident : $ty:ty, )*) => {
        #[derive(Serialize)]
        struct Capture<'a> {
            $( $(#[$attr])* $name: &'a $ty, )*
        }
        #[derive(Serialize, Deserialize)]
        struct WorkImage {
            $( $(#[$attr])* $name: $ty, )*
        }
        impl<P: RouterPolicy> Router<P> {
            pub(super) fn export_work(&self, now: Instant) -> Result<Vec<u8>, String> {
                let image = Capture { $( $name: &self.$name, )* };
                relative_to(now, || postcard::to_stdvec(&(1u8, image)))
                    .map_err(|e| format!("router work capture: {e}"))
            }

            pub(super) fn import_work(&mut self, data: &[u8], now: Instant) -> Result<(), String> {
                let image = relative_to(now, || {
                    let Some((&1, body)) = data.split_first() else {
                        return Err("unknown router work schema".to_string());
                    };
                    let (mut image, rest) = postcard::take_from_bytes::<WorkImage>(body)
                        .map_err(|e| format!("router work restore: {e}"))?;
                    if !rest.is_empty() {
                        return Err("trailing router work data".to_string());
                    }
                    // Reject duplicate keys, unordered maps and noncanonical encodings.
                    if !postcard::to_io(&image, Verify(body)).is_ok_and(|v| v.0.is_empty()) {
                        return Err("noncanonical router work data".to_string());
                    }
                    image.rebuild()?;
                    Ok(image)
                })?;
                $( self.$name = image.$name; )*
                Ok(())
            }
        }
    }
}

work_image! {
    io_fences: io_fence::IoFences,
    #[serde(serialize_with = "sorted_map")]
    vision: HashMap<ReqId, Placement>,
    next_vision_attempt: u64,
    vision_budget: crate::vision::VisionLedger,
    #[serde(serialize_with = "sorted_set")]
    deferred_prefills: HashSet<ReqId>,
    prefill_cutoff: Option<u64>,
    #[serde(with = "optional_clock")]
    prefill_expiry_cutoff: Option<Instant>,
    #[serde(with = "optional_clock")]
    prefix_retry_at: Option<Instant>,
    #[serde(serialize_with = "sorted_map")]
    prefix_waiters: HashMap<LeaseId, Vec<ReqId>>,
    prefill_changed: bool,
    prefill_queue: PrefillQueue,
    decode_queue: DecodeQueue,
    #[serde(serialize_with = "sorted_map")]
    active: HashMap<ReqId, RequestState>,
    bound_decode_leases: request::BoundDecodes,
    received_events: u64,
    lead_tail: u64,
    pending_lead_binds: BTreeSet<ReqId>,
    lead_cursor: Option<(ReqId, ReqId)>,
    lead_changed: bool,
    workspace: workspace::Workspace,
    #[serde(with = "optional_clock")]
    next_seal_expiry: Option<Instant>,
    #[serde(serialize_with = "sorted_map")]
    checkpoint_scopes: HashMap<ReqId, u128>,
    #[serde(serialize_with = "sorted_map")]
    retiring: HashMap<ReqId, Allocation>,
    #[serde(serialize_with = "sorted_map")]
    blocked_waiters: HashMap<crate::ids::PoolId, Vec<(ReclaimPlan, Option<u64>)>>,
    #[serde(serialize_with = "sorted_map")]
    reclaim_backoff: HashMap<crate::ids::PoolId, ReclaimBackoff>,
    #[serde(serialize_with = "sorted_map")]
    shared_waiters: HashMap<TicketId, Vec<(NodeId, ReplicaId)>>,
    next_offload_ticket: u64,
    #[serde(with = "optional_clock")]
    next_offload: Option<Instant>,
    accounting: Accounting,
    #[serde(serialize_with = "sorted_map")]
    resources: HashMap<ReplicaId, ReplicaResource>,
    #[serde(serialize_with = "sorted_map")]
    next_tier_slot: HashMap<(String, TierId), usize>,
    #[serde(serialize_with = "sorted_map")]
    group_tiers: HashMap<(String, u32), TierId>,
    #[serde(with = "clock")]
    accounting_start: Instant,
    #[serde(serialize_with = "sorted_map")]
    group_history: HashMap<(String, TierId), capacity::GroupHistory>,
    #[serde(with = "optional_clock")]
    next_role_sample: Option<Instant>,
    #[serde(serialize_with = "sorted_map")]
    prefill_retries: HashMap<ReqId, u8>,
    #[serde(serialize_with = "sorted_map")]
    replica_crash_retries: HashMap<ReqId, u8>,
    #[serde(with = "clock")]
    last_reclaim: Instant,
    #[serde(with = "optional_clock")]
    heartbeat_check: Option<Instant>,
    decode_sweep: VecDeque<crate::queue::DecodeLane>,
    decode_changed: bool,
}

impl WorkImage {
    fn rebuild(&mut self) -> Result<(), String> {
        self.accounting.rebuild()?;
        self.prefill_queue.rebuild()?;
        self.decode_queue.rebuild(self.next_offload_ticket)?;
        let mut pending = HashMap::new();
        for (id, placement) in &self.vision {
            if self
                .prefill_queue
                .get(*id)
                .is_none_or(|entry| entry.vision.is_none())
                || placement.attempt == 0
                || placement.attempt > self.next_vision_attempt
            {
                return Err("invalid vision placement".into());
            }
            *pending.entry(placement.replica).or_default() += 1;
        }
        self.vision_budget.validate_placements(pending)?;
        self.bound_decode_leases.rebuild(&self.active)?;
        resources::validate_charges(&self.active, &self.retiring, &self.resources, None)?;
        self.io_fences.validate_held()?;
        for (id, state) in &self.active {
            if self.prefill_queue.get(*id).is_some() || self.decode_queue.get(*id).is_some() {
                return Err("active request still queued".into());
            }
            match state {
                RequestState::Prefill(p)
                    if p.job.req_id != *id
                        || p.binding.as_ref().is_some_and(|b| {
                            self.bound_decode_leases.get(&b.lease) != Some(id)
                                || b.d.as_ref().is_some_and(|d| d.lease != b.lease)
                        }) =>
                {
                    return Err("invalid prefill owner".into());
                }
                RequestState::Generation(g)
                    if g.pending_job.as_ref().is_some_and(|job| job.req_id != *id)
                        || g.pending_finish.as_ref().is_some_and(|(msg, _)| {
                            msg.req_id != *id || msg.lease != g.d.lease
                        }) =>
                {
                    return Err("invalid generation owner".into());
                }
                _ => {}
            }
        }
        if self
            .prefill_queue
            .iter_fifo()
            .any(|e| self.decode_queue.get(e.job.req_id).is_some())
        {
            return Err("request in both phase queues".into());
        }
        Ok(())
    }
}

impl<P: RouterPolicy> Router<P> {
    /// An unconsumed prefix in A's mailbox cannot be satisfied by unrelated B traffic.
    pub fn validate_work_cut(&self) -> Result<(), String> {
        resources::validate_charges(
            &self.active,
            &self.retiring,
            &self.resources,
            Some(&self.cache),
        )?;
        if self.received_events < self.lead_tail || self.active.values().any(|s| {
            matches!(s, RequestState::Prefill(p) if p.pending_lead.is_some_and(|t| t.after_receive > self.received_events))
        }) {
            return Err("pending lead awaits a source input ordinal".into());
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::policy::defaults::{DefaultRouterPolicy, default_policy};
    use crate::router::handoff_tests::{fixtures, register};
    use keel_engine_protocol::TransferId;

    fn pair() -> (Router<DefaultRouterPolicy>, ReplicaId, ReplicaId) {
        let mut r = Router::new(default_policy(), RouterConfig::default());
        let p = register(&mut r, "p", ReplicaRole::Prefill);
        let d = register(&mut r, "d", ReplicaRole::Decode);
        (r, p, d)
    }

    #[test]
    fn restores_fifo_pins_wait_budget_and_opaque_inputs() {
        let (mut a, _, _) = pair();
        for id in [8, 4, 6] {
            let mut job = fixtures::make_job(id, "model", vec![1; 17], vec![17]);
            job.output_init = vec![255, 0, 1];
            job.policy_meta = vec![3, 20];
            assert!(a.submit_job(job).accepted);
        }
        a.cancel_job(ReqId(4));
        let before = Instant::now();
        let id = ReqId(6);
        a.prefill_queue.set_pin(id, crate::PinId(9), 1, before);
        a.prefill_queue.waits.enter(
            id,
            before,
            Duration::from_secs(4),
            Some(Duration::from_secs(10)),
        );
        a.prefill_queue.observe_block(id, QueueBlock::Workspace);
        a.prefill_retries.insert(id, 1);
        a.replica_crash_retries.insert(id, 2);
        let source = before + Duration::from_secs(1);
        let target = source + Duration::from_secs(3600);
        let data = a.export_work(source).unwrap();
        let (mut b, _, _) = pair();
        b.import_work(&data, target).unwrap();
        assert_eq!(b.export_work(target).unwrap(), data);
        let q = &mut b.prefill_queue;
        assert_eq!(
            q.iter_fifo().map(|e| e.job.req_id.0).collect::<Vec<_>>(),
            [8, 6]
        );
        assert_eq!(q.total_bytes(), a.prefill_queue.total_bytes());
        assert_eq!(q.waits.deadline(id), Some(target + Duration::from_secs(5)));
        assert_eq!(q.get(id).unwrap().job.output_init, [255, 0, 1]);
        assert_eq!(q.get(id).unwrap().job.policy_meta, [3, 20]);
        assert!(q.pop_expired_pin(target, Duration::from_secs(2)).is_none());
        assert_eq!(
            q.pop_expired_pin(target + Duration::from_secs(1), Duration::from_secs(2)),
            Some(crate::PinId(9))
        );
        assert_eq!(b.prefill_retries[&id], 1);
        assert_eq!(b.replica_crash_retries[&id], 2);
    }

    #[test]
    fn inherited_binding_resolves_once_after_rebase() {
        let (mut a, p, d) = pair();
        let id = ReqId(99);
        assert!(
            a.submit_job(fixtures::make_job(id.0, "model", vec![1; 17], vec![17]))
                .accepted
        );
        a.step();
        let RouterAction::RunPrefill { cmd, .. } = a.take_actions().remove(0) else {
            panic!()
        };
        a.receive_lead(
            PrefillLeadTriggerMsg {
                req_id: id,
                replica_id: p,
                prefill_lease: cmd.lease,
                computed_tokens: 0,
                remaining_tokens: 17,
                ready_full_pages: 0,
                remaining_steps_est: 1,
            },
            1,
        );
        assert!(a.validate_work_cut().is_err());
        a.received_events += 1;
        a.validate_work_cut().unwrap();
        a.step();
        let RouterAction::PrepareDecode { cmd: prepare, .. } = a.take_actions().remove(0) else {
            panic!()
        };
        let Some(RequestState::Prefill(s)) = a.active.get_mut(&id) else {
            panic!()
        };
        s.binding.as_mut().unwrap().require_receipt = true;
        let sent = PrefillHandoffSentMsg {
            req_id: id,
            prefill_lease: cmd.lease,
            decode_lease: prepare.lease,
            sealed: vec![],
            sealed_pages: 0,
            ok: true,
            error: None,
            relay_commit: None,
            manifest: [4; 32],
        };
        a.on_prefill_handoff_sent(sent.clone());
        let deadline = a.bound_decode_leases.next_deadline().unwrap();
        let now = Instant::now();
        let offset = Duration::from_secs(300);
        let data = a.export_work(now).unwrap();
        let (mut b, _, _) = pair();
        // Exercise work independently of the topology and page codecs.
        b.cluster = a.cluster;
        b.cache = a.cache;
        b.movement = a.movement;
        b.import_work(&data, now + offset).unwrap();
        assert_eq!(b.export_work(now + offset).unwrap(), data);
        assert_eq!(
            b.bound_decode_leases.next_deadline(),
            Some(deadline + offset)
        );
        b.on_prefill_handoff_sent(sent.clone());
        b.activated(d, id, TransferId(prepare.lease.0), sent.manifest);
        assert!(matches!(
            b.active.get(&id),
            Some(RequestState::Generation(_))
        ));
        assert_eq!(b.resources[&d].active_decodes, 1);
        assert!(b.bound_decode_leases.next_deadline().is_none());
        let msg = FinishLeaseMsg {
            req_id: id,
            lease: prepare.lease,
            outputs: 2,
            output_keys: vec![],
            error: None,
            physical_depth: 0,
            confirmed_tokens: 0,
        };
        b.on_finish_lease(msg.clone());
        b.on_finish_lease(msg);
        assert!(!b.contains_request(id));
        assert_eq!(b.resources[&d].active_decodes, 0);
        assert!(b.accounting.is_empty());
        assert!(b.cache.lease_depth(prepare.lease).is_none());
        assert!(b.cache.lease_depth(cmd.lease).is_none());
    }

    #[test]
    fn failed_import_keeps_previous_owner_state() {
        let (mut a, _, _) = pair();
        let now = Instant::now();
        let original = a.export_work(now).unwrap();
        assert!(
            a.submit_job(fixtures::make_job(8, "model", vec![1; 17], vec![17]))
                .accepted
        );
        let expected = a.export_work(now).unwrap();
        let (mut corrupt, _, d) = pair();
        corrupt.resources.get_mut(&d).unwrap().active_decodes += 1;
        assert!(
            a.import_work(&corrupt.export_work(now).unwrap(), now)
                .is_err()
        );
        assert_eq!(a.export_work(now).unwrap(), expected);
        let mut extra = original.clone();
        extra.push(0);
        for invalid in [&original[..original.len() - 1], &extra[..], &[2][..]] {
            assert!(a.import_work(invalid, now).is_err());
            assert_eq!(a.export_work(now).unwrap(), expected);
        }
    }
}
