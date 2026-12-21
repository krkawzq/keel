//! The gateway keeps its own HTTP and response plane while the router changes.
use super::*;
use std::sync::atomic::AtomicBool;

#[derive(Default, Clone, Copy, PartialEq, Eq)]
enum Phase {
    #[default]
    Serving,
    Standby,
    Paused,
    Draining(Addr, SessionId),
}

#[derive(Default)]
pub(super) struct Gate {
    phase: Phase,
    started: bool,
    ready: Option<Arc<AtomicBool>>,
    probe_requested: bool,
    probe_waker: Option<std::task::Waker>,
    successor: Option<(Addr, SessionId, keel_link::Incarnation)>,
    forwarding: bool,
    proxy: Option<std::net::SocketAddr>,
    waiting: std::collections::BTreeMap<u64, Option<Waker>>,
    next_waiter: u64,
    preparing: usize,
    active: usize,
    cancel_epoch: u64,
    // Only disconnects from already admitted requests can accumulate here.
    held: VecDeque<ReqId>,
}

/// Per-endpoint control shared by the HTTP handler, route probe and mux.
/// The host owns the commit decision and the lifetime of the old endpoint.
#[derive(Clone)]
pub struct GatewayHandoff {
    mux: ResponseStreamMux,
    original: Addr,
}

impl RouterBridge {
    pub fn handoff(&self) -> GatewayHandoff {
        GatewayHandoff {
            mux: self.mux.clone(),
            original: self.router_addr,
        }
    }

    pub(crate) fn attach_probe(&self, ready: Arc<AtomicBool>) {
        let mut gate = self.mux.inner.gate.lock();
        ready.store(false, Ordering::Release);
        gate.ready = Some(ready);
    }

    pub(crate) fn publish_readiness(&self, ready: &AtomicBool, available: bool) -> bool {
        let gate = self.mux.inner.gate.lock();
        let available = available && gate.phase == Phase::Serving;
        ready.store(available, Ordering::Release);
        available
    }

    pub(crate) async fn wait_for_probe(&self, delay: std::time::Duration) {
        let mut sleep = std::pin::pin!(keel_runtime::sleep(delay));
        std::future::poll_fn(|cx| {
            let due = std::future::Future::poll(sleep.as_mut(), cx).is_ready();
            let waker = cx.waker().clone();
            let mut gate = self.mux.inner.gate.lock();
            let ready = std::mem::take(&mut gate.probe_requested) || due;
            let previous = if ready {
                gate.probe_waker.take()
            } else {
                gate.probe_waker.replace(waker)
            };
            drop(gate);
            drop(previous);
            if ready {
                std::task::Poll::Ready(())
            } else {
                std::task::Poll::Pending
            }
        })
        .await
    }

    pub(crate) fn detach_probe(&self) {
        let waker = self.mux.inner.gate.lock().probe_waker.take();
        drop(waker);
    }

    pub(crate) fn begin_preparation(&self) -> Result<Preparation, ApiError> {
        let gate = &self.mux.inner.gate;
        let mut state = gate.lock();
        if state.phase != Phase::Serving {
            return Err(unavailable());
        }
        state.started = true;
        state.preparing += 1;
        Ok(Preparation(self.mux.clone()))
    }
}

pub(crate) fn unavailable() -> ApiError {
    ApiError::unavailable("gateway_handoff", "gateway is not accepting new requests")
}

pub(crate) struct Preparation(ResponseStreamMux);

impl std::fmt::Debug for Preparation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Preparation")
    }
}
impl Drop for Preparation {
    fn drop(&mut self) {
        self.0.inner.gate.lock().preparing -= 1;
    }
}

pub(crate) enum HttpRoute {
    Local(Option<Preparation>),
    Forward(std::net::SocketAddr),
}

struct Waiter<'a> {
    gate: &'a Mutex<Gate>,
    id: Option<u64>,
}

impl Drop for Waiter<'_> {
    fn drop(&mut self) {
        if let Some(id) = self.id {
            // A waker can own the last reference to a task with gate guards.
            let removed = self.gate.lock().waiting.remove(&id);
            drop(removed);
        }
    }
}

pub(crate) struct HttpRequest<'a>(&'a Mutex<Gate>);

impl Drop for HttpRequest<'_> {
    fn drop(&mut self) {
        self.0.lock().active -= 1;
    }
}

impl GatewayHandoff {
    /// Enable bounded waiting on embedded HTTP connections. The host must
    /// provide the successor endpoint only after a durable decision.
    pub fn enable_forwarding(&self) {
        self.mux.inner.gate.lock().forwarding = true;
    }

    pub fn forwarding(&self) -> bool {
        self.mux.inner.gate.lock().proxy.is_some()
    }

    pub fn queued(&self) -> usize {
        self.mux.inner.gate.lock().waiting.len()
    }

    pub fn forward_to(&self, target: std::net::SocketAddr) -> Result<(), String> {
        let mut gate = self.mux.inner.gate.lock();
        if !gate.forwarding
            || !matches!(gate.phase, Phase::Draining(..))
            || target.port() == 0
            || target.ip().is_unspecified()
            || gate.proxy.is_some_and(|p| p != target)
        {
            return Err("invalid forwarding transition".into());
        }
        gate.proxy = Some(target);
        let wake = gate.take_wakers();
        drop(gate);
        for w in wake {
            w.wake();
        }
        Ok(())
    }

    pub(crate) fn queueing(&self) -> bool {
        let g = self.mux.inner.gate.lock();
        g.forwarding && matches!(g.phase, Phase::Paused | Phase::Draining(..))
    }

    pub(crate) fn forwarding_enabled(&self) -> bool {
        self.mux.inner.gate.lock().forwarding
    }

    // A suspended connection owns its request bytes and one slot. Drop
    // removes a waiter on disconnect, deadline or server termination.
    pub(crate) async fn http_route(&self, pin: bool, limit: usize) -> Result<HttpRoute, ApiError> {
        let mut waiter = Waiter {
            gate: &self.mux.inner.gate,
            id: None,
        };
        std::future::poll_fn(|cx| {
            use std::task::Poll;
            let waker = cx.waker().clone();
            let mut g = waiter.gate.lock();
            if !g.forwarding || g.phase == Phase::Serving {
                let prep = (pin && g.forwarding).then(|| {
                    g.preparing += 1;
                    Preparation(self.mux.clone())
                });
                return Poll::Ready(Ok(HttpRoute::Local(prep)));
            }
            if let Some(target) = g.proxy {
                return Poll::Ready(Ok(HttpRoute::Forward(target)));
            }
            if g.phase == Phase::Standby {
                return Poll::Ready(Err(unavailable()));
            }
            if waiter.id.is_none() && g.waiting.len() >= limit {
                return Poll::Ready(Err(ApiError::rate_limited(
                    "handoff_queue_full",
                    "gateway handoff queue full",
                )));
            }
            let id = *waiter.id.get_or_insert_with(|| {
                g.next_waiter = g.next_waiter.wrapping_add(1);
                g.next_waiter
            });
            let replaced = g.waiting.insert(id, Some(waker));
            drop(g);
            drop(replaced);
            Poll::Pending
        })
        .await
    }

    pub fn addr(&self) -> Addr {
        Addr {
            peer: Peer::LOCAL,
            ep: self.mux.inner.ep_id,
        }
    }

    /// Enter standby before starting any HTTP worker or route probe.
    pub fn standby(&self) -> Result<(), String> {
        let mut gate = self.mux.inner.gate.lock();
        if gate.started || gate.phase != Phase::Serving {
            return Err("standby requires a fresh gateway".into());
        }
        gate.phase = Phase::Standby;
        Ok(())
    }

    /// Allow a fresh, disjoint gateway ID to claim its first block after commit.
    pub fn activate(&self) -> Result<(), String> {
        let mut gate = self.mux.inner.gate.lock();
        if gate.phase != Phase::Standby {
            return Err("gateway is not in standby".into());
        }
        gate.started = true;
        Self::reopen(gate);
        Ok(())
    }

    // Wake the route probe immediately after changing authority. It still
    // checks the new request block and model route before publishing ready.
    fn reopen(mut gate: parking_lot::MutexGuard<'_, Gate>) {
        gate.phase = Phase::Serving;
        gate.probe_requested = true;
        let wake = gate.probe_waker.take();
        let waiters = gate.take_wakers();
        drop(gate);
        for w in waiters {
            w.wake();
        }
        if let Some(waker) = wake {
            waker.wake();
        }
    }

    /// Close admission and buffer cancellations until the host settles the decision.
    pub fn pause(&self) -> Result<(), String> {
        let mut gate = self.mux.inner.gate.lock();
        if self.original.peer != Peer::LOCAL || gate.phase != Phase::Serving {
            return Err("pause requires a serving, embedded gateway".into());
        }
        gate.started = true;
        gate.phase = Phase::Paused;
        if let Some(ready) = &gate.ready {
            ready.store(false, Ordering::Release);
        }
        Ok(())
    }

    /// The router owner must still consume its input through the gateway cut.
    pub fn quiescent(&self) -> bool {
        let gate = self.mux.inner.gate.lock();
        gate.phase == Phase::Paused
            && gate.preparing == 0
            && self.mux.inner.source_checks.lock().is_empty()
    }

    /// Admitted HTTP requests including uploads and response writes.
    pub fn active(&self) -> usize {
        self.mux.inner.gate.lock().active
    }

    /// The former gateway can detach its control lane only after every
    /// admitted exchange and all held cancellations have left this process.
    pub fn drained(&self) -> bool {
        let inner = &self.mux.inner;
        let Some((router, session, epoch)) = inner.gate.lock().drain_candidate() else {
            return false;
        };
        if self.mux.pending_count() != 0
            || self.mux.active_stream_count() != 0
            || !inner.source_checks.lock().is_empty()
            || !inner.cancellations.lock().order.is_empty()
        {
            return false;
        }
        // A successful local enqueue can still be buffered behind socket
        // backpressure. Check outside all mux locks and revalidate the
        // cancellation boundary before allowing the host to close the lane.
        if self
            .mux
            .link()
            .stats()
            .sessions
            .iter()
            .any(|s| s.peer == router.peer && s.session == session && s.normal_queued != 0)
        {
            return false;
        }
        let gate = inner.gate.lock();
        gate.drain_candidate() == Some((router, session, epoch))
            && inner.cancelling.load(Ordering::Acquire) == 0
    }

    /// A FIFO receipt prevents B from placing work ahead of held cancels.
    /// Retry under backpressure while the prepared session remains pinned.
    pub fn report_handoff_cut(&self, attempt: u128) -> Result<bool, String> {
        let inner = &self.mux.inner;
        let gate = inner.gate.lock();
        let Phase::Draining(router, session) = gate.phase else {
            return Err("gateway not redirected".into());
        };
        let cancels = inner.cancellations.lock();
        if !gate.held.is_empty()
            || cancels.queues.contains_key(&router.peer)
            || inner.cancelling.load(Ordering::Acquire) != 0
        {
            return Ok(false);
        }
        match inner.endpoint.lock().send_notify(
            Target::Session(router, session),
            &keel_router::wire::handoff::GATEWAY_CAUGHT_UP,
            attempt,
            SendOpts::default(),
        ) {
            Ok(_) => Ok(true),
            Err(keel_link::Error::Full) => Ok(false),
            Err(e) => Err(e.to_string()),
        }
    }

    pub fn accepting(&self) -> bool {
        self.mux.inner.gate.lock().phase == Phase::Serving
    }

    pub(crate) fn admit_http(&self) -> Result<HttpRequest<'_>, ApiError> {
        let gate = &self.mux.inner.gate;
        let mut state = gate.lock();
        if state.phase != Phase::Serving && (!state.forwarding || state.phase == Phase::Standby) {
            return Err(unavailable());
        }
        state.started = true;
        state.active += 1;
        Ok(HttpRequest(gate))
    }

    /// Reopen the source only after an explicit abort.
    pub fn resume(&self) -> Result<(), String> {
        let mut gate = self.mux.inner.gate.lock();
        if gate.phase != Phase::Paused {
            return Err("gateway is not paused".into());
        }
        self.mux
            .inner
            .release_held(&mut gate, self.original, None)?;
        gate.successor = None;
        Self::reopen(gate);
        Ok(())
    }

    /// Pin the prepared Link lane before committing. A reconnect invalidates it.
    pub fn prepare_redirect(&self, router: Addr) -> Result<(), String> {
        let mut gate = self.mux.inner.gate.lock();
        if gate.phase != Phase::Paused || router.peer == Peer::LOCAL {
            return Err("expected a paused gateway and a remote successor".into());
        }
        let Some((session, incarnation)) = self.mux.link().session(router.peer) else {
            return Err("successor router is not connected".into());
        };
        let next = (router, session, incarnation);
        if gate.successor.is_some_and(|p| p != next) {
            return Err("gateway successor changed during handoff".into());
        }
        gate.successor = Some(next);
        Ok(())
    }

    /// Bind existing requests to the successor. Admission stays closed forever.
    /// The caller must verify the prepared session before committing authority.
    pub fn redirect(&self, router: Addr) -> Result<(), String> {
        let inner = &self.mux.inner;
        let mut gate = inner.gate.lock();
        let Some((prepared, session, incarnation)) = gate.successor else {
            return Err("gateway successor is not prepared".into());
        };
        if prepared != router || inner.link.session(router.peer) != Some((session, incarnation)) {
            return Err("gateway successor changed during handoff".into());
        }
        let target = Phase::Draining(router, session);
        if gate.phase == Phase::Paused {
            if gate.preparing != 0 || !inner.source_checks.lock().is_empty() {
                return Err("gateway still has pre-submit or writer RPCs".into());
            }
            self.mux.register_router_peer(router.peer);
            let mut pending = inner.pending.lock();
            if inner.link.session(router.peer).map(|s| s.0) != Some(session) {
                return Err("successor router session changed".into());
            }
            for p in pending
                .values_mut()
                .filter(|p| p.router_peer == Some(self.original.peer))
            {
                p.router_peer = Some(router.peer);
                p.router_session = Some(session);
            }
            *inner.writer_router.lock() = Some(router);
            gate.phase = target;
        } else if gate.phase != target {
            return Err("gateway is not paused or has a different successor".into());
        }
        inner.release_held(&mut gate, router, Some(session))
    }
}

impl MuxInner {
    pub(super) fn cancel_job(&self, to: Addr, id: ReqId) -> &'static str {
        // Serialize the local enqueue with pause. No old-lane cancel can race
        // the host's subsequent drain of the local router mailbox.
        let mut gate = self.gate.lock();
        gate.cancel_epoch = gate.cancel_epoch.wrapping_add(1);
        match gate.phase {
            Phase::Paused => {
                gate.held.push_back(id);
                "held"
            }
            Phase::Draining(router, session) => self
                .send_cancel(router, Some(session), id)
                .unwrap_or_else(|e| e),
            Phase::Serving => self
                .send_cancel(to, self.link.session(to.peer).map(|s| s.0), id)
                .unwrap_or_else(|e| e),
            Phase::Standby => "no_session",
        }
    }

    fn release_held(
        &self,
        gate: &mut Gate,
        router: Addr,
        session: Option<SessionId>,
    ) -> Result<(), String> {
        while let Some(&req) = gate.held.front() {
            self.send_cancel(router, session, req)
                .map_err(|e| format!("gateway cancellation replay: {e}"))?;
            gate.held.pop_front();
        }
        Ok(())
    }
}

impl Gate {
    // An abort may be followed by another pause before a woken task gets
    // scheduled. Reserve its slot until it returns or drops, even across cuts.
    fn take_wakers(&mut self) -> Vec<Waker> {
        self.waiting.values_mut().filter_map(Option::take).collect()
    }

    fn drain_candidate(&self) -> Option<(Addr, SessionId, u64)> {
        let Phase::Draining(router, session) = self.phase else {
            return None;
        };
        (self.active == 0 && self.preparing == 0 && self.held.is_empty()).then_some((
            router,
            session,
            self.cancel_epoch,
        ))
    }

    pub(super) fn accepts_grant(
        &self,
        addr: Addr,
        session: Option<(SessionId, keel_link::Incarnation)>,
    ) -> bool {
        match self.phase {
            Phase::Draining(..) => self.successor == session.map(|(s, i)| (addr, s, i)),
            Phase::Standby => false,
            Phase::Serving | Phase::Paused => true,
        }
    }

    pub(super) fn writer_allowed(&self) -> bool {
        matches!(self.phase, Phase::Serving | Phase::Draining(..))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use keel_link::{DialSpec, Flush, LinkAddr, LinkConfig, Retry};
    use std::task::{Context, Poll};

    fn bridge(link: Link) -> RouterBridge {
        let ep = link.endpoint("gateway", Default::default()).unwrap();
        let router = link.endpoint("router", Default::default()).unwrap();
        let (mux, _source) = ResponseStreamMux::new(link, ep);
        RouterBridge::new(mux, router.addr(), Duration::from_secs(1))
    }

    struct WakeProbe {
        gate: GatewayHandoff,
        notifications: Arc<AtomicUsize>,
    }

    impl Wake for WakeProbe {
        fn wake(self: Arc<Self>) {
            assert!(self.gate.mux.inner.gate.try_lock().is_some());
            self.notifications.fetch_add(1, Ordering::Relaxed);
        }
    }

    impl Drop for WakeProbe {
        fn drop(&mut self) {
            // Task destructors can release their own in-flight admission guards.
            assert!(self.gate.mux.inner.gate.try_lock().is_some());
        }
    }

    #[test]
    fn wake_replacement_and_disconnect_release_task_references_without_holding_the_gate() {
        let gate = bridge(Link::new(Default::default()).unwrap()).handoff();
        gate.enable_forwarding();
        gate.pause().unwrap();
        let mut f = Box::pin(gate.http_route(false, 1));
        for _ in 0..64 {
            let waker = Waker::from(Arc::new(WakeProbe {
                gate: gate.clone(),
                notifications: Arc::default(),
            }));
            assert!(
                f.as_mut()
                    .poll(&mut Context::from_waker(&waker))
                    .is_pending()
            );
        }
        drop(f);
        assert_eq!(gate.queued(), 0);
    }

    #[test]
    fn successive_pauses_keep_capacity_reserved_for_waiters_that_have_not_run() {
        const N: usize = 4096;
        let gate = bridge(Link::new(Default::default()).unwrap()).handoff();
        gate.enable_forwarding();
        gate.pause().unwrap();
        let notifications = Arc::new(AtomicUsize::new(0));
        let waker = Waker::from(Arc::new(WakeProbe {
            gate: gate.clone(),
            notifications: notifications.clone(),
        }));
        let mut cx = Context::from_waker(&waker);
        let mut waiting: Vec<_> = (0..N).map(|_| Box::pin(gate.http_route(true, N))).collect();
        for f in &mut waiting {
            assert!(f.as_mut().poll(&mut cx).is_pending());
        }
        waiting.truncate(N / 2);
        for round in 1..=16 {
            gate.resume().unwrap();
            assert_eq!(notifications.load(Ordering::Relaxed), round * N / 2);
            gate.pause().unwrap();
            // Update the limit between cuts while all surviving waiters still own slots.
            assert!(matches!(
                Box::pin(gate.http_route(true, N / 2))
                    .as_mut()
                    .poll(&mut cx),
                Poll::Ready(Err(_))
            ));
            for f in &mut waiting {
                assert!(f.as_mut().poll(&mut cx).is_pending());
            }
            assert_eq!(gate.queued(), N / 2);
        }
        gate.resume().unwrap();
        for mut f in waiting {
            assert!(matches!(
                f.as_mut().poll(&mut cx),
                Poll::Ready(Ok(HttpRoute::Local(Some(_))))
            ));
        }
        assert_eq!(gate.queued(), 0);
        gate.pause().unwrap();
        assert!(gate.quiescent());
    }

    fn connected() -> (Link, Link, Endpoint, RouterBridge, Addr) {
        let a = Link::new(LinkConfig {
            name: "a".into(),
            ..Default::default()
        })
        .unwrap();
        let b = Link::new(LinkConfig {
            name: "b".into(),
            listen: Some(LinkAddr::Tcp("127.0.0.1:0".parse().unwrap())),
            ..Default::default()
        })
        .unwrap();
        let remote = b.endpoint("router", Default::default()).unwrap();
        let peer = a
            .dial(DialSpec {
                name: "b".into(),
                addr: b.local_addr().unwrap(),
                retry: Retry::Never,
            })
            .unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        while a.session(peer).is_none() || b.session(b.peer("a")).is_none() {
            a.poll();
            b.poll();
            assert!(Instant::now() < deadline);
        }
        let bridge = bridge(a.clone());
        let target = Addr {
            peer,
            ep: remote.id(),
        };
        (a, b, remote, bridge, target)
    }

    #[test]
    fn concurrent_cancellations_straddle_redirect_and_precede_the_marker() {
        use keel_router::wire::handoff::GATEWAY_CAUGHT_UP;
        let (a, b, mut remote, bridge, target) = connected();
        let gate = bridge.handoff();
        gate.pause().unwrap();
        gate.prepare_redirect(target).unwrap();
        const CLIENTS: usize = 4;
        const EACH: usize = 512;
        let barrier = std::sync::Barrier::new(CLIENTS + 1);
        std::thread::scope(|scope| {
            for index in 0..CLIENTS {
                let (bridge, barrier) = (&bridge, &barrier);
                scope.spawn(move || {
                    for i in 0..EACH {
                        if i == EACH / 2 {
                            barrier.wait();
                        }
                        bridge.cancel_job(ReqId((index * EACH + i) as u64));
                    }
                });
            }
            barrier.wait();
            gate.redirect(target).unwrap();
        });
        assert!(gate.report_handoff_cut(11).unwrap());
        let mut seen = [0; CLIENTS];
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            a.poll();
            b.poll();
            if let Some(Incoming::Message(env)) = remote.poll() {
                if env.method() == GATEWAY_CAUGHT_UP.id() {
                    assert_eq!(env.take(&GATEWAY_CAUGHT_UP).unwrap(), 11);
                    break;
                }
                let id = env.take(&CANCEL_JOB).unwrap().req_id.0 as usize;
                assert_eq!(seen[id / EACH], id % EACH);
                seen[id / EACH] += 1;
            }
            assert!(Instant::now() < deadline);
        }
        assert_eq!(seen, [EACH; CLIENTS]);
        assert!(gate.drained());
    }

    #[test]
    fn drain_waits_for_cancellation_publication_and_link_writes() {
        let (a, b, mut remote, bridge, target) = connected();
        let gate = bridge.handoff();
        let deadline = Instant::now() + Duration::from_secs(5);
        gate.pause().unwrap();
        gate.prepare_redirect(target).unwrap();
        gate.redirect(target).unwrap();
        assert!(gate.drained());
        let guard = gate.mux.inner.begin_cancel();
        assert!(!gate.drained());
        assert!(!gate.report_handoff_cut(1).unwrap());
        gate.mux
            .send(
                target,
                &CANCEL_JOB,
                CancelJobMsg { req_id: ReqId(99) },
                SendOpts {
                    flush: Flush::Defer,
                    ..Default::default()
                },
            )
            .unwrap();
        drop(guard);
        assert!(!gate.drained());
        a.flush();
        loop {
            a.poll();
            b.poll();
            if let Some(Incoming::Message(env)) = remote.poll() {
                assert_eq!(env.take(&CANCEL_JOB).unwrap().req_id, ReqId(99));
                break;
            }
            assert!(Instant::now() < deadline);
        }
        assert!(gate.drained());
    }
}
