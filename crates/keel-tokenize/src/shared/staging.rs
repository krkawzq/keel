//! Memory permits cover both active transfers and timed-out work until it settles.
use super::*;
use std::sync::mpsc;

const REAPER_POLL_INTERVAL: Duration = Duration::from_millis(5);

#[derive(Default)]
pub(super) struct PoolState {
    pub(super) free: Vec<Region>,
    pub(super) created: usize,
    pub(super) allocated: u64,
    pub(super) inflight: u64,
    pub(super) retired: u64,
    peers: HashMap<String, u64>,
}

pub(super) struct StagingPool {
    max_slots: usize,
    slot_bytes: u64,
    pub(super) state: Mutex<PoolState>,
    pub(super) allocs: AtomicU64,
    pub(super) reuses: AtomicU64,
    pub(super) fallbacks: AtomicU64,
}

impl StagingPool {
    pub(super) fn new(max_slots: usize, slot_bytes: u64) -> Self {
        Self {
            max_slots,
            slot_bytes,
            state: Mutex::default(),
            allocs: AtomicU64::new(0),
            reuses: AtomicU64::new(0),
            fallbacks: AtomicU64::new(0),
        }
    }
    pub(super) fn acquire(
        self: &Arc<Self>,
        fabric: &Fabric,
        peer: &str,
        requested: u64,
        limits: &RemoteCacheLimits,
    ) -> Option<StagingLease> {
        let mut st = self.state.lock();
        let peer_bytes = st.peers.get(peer).copied().unwrap_or_default();
        let room = limits
            .max_inflight_bytes
            .saturating_sub(st.inflight)
            .min(limits.max_peer_inflight_bytes.saturating_sub(peer_bytes));
        if requested > room {
            return None;
        }
        let remaining = limits.max_staging_bytes.saturating_sub(st.allocated);
        let pooled = requested <= self.slot_bytes
            && self.slot_bytes <= room
            && (!st.free.is_empty()
                || (st.created < self.max_slots && self.slot_bytes <= remaining));
        let bytes = if pooled { self.slot_bytes } else { requested };
        let region = if pooled { st.free.pop() } else { None };
        if region.is_none() {
            if bytes > remaining {
                return None;
            }
            st.allocated += bytes;
            st.created += usize::from(pooled);
        }
        st.inflight += bytes;
        *st.peers.entry(peer.into()).or_default() += bytes;
        drop(st);
        let mut lease = StagingLease {
            region,
            pool: Arc::clone(self),
            bytes,
            pooled,
            peer: peer.into(),
            retired: false,
            validated: false,
        };
        if lease.region.is_some() {
            self.reuses.fetch_add(1, Ordering::Relaxed);
        } else {
            lease.region = Some(
                fabric
                    .alloc_host(
                        bytes,
                        HostOpts {
                            shareable: true,
                            ..HostOpts::default()
                        },
                    )
                    .ok()?,
            );
            if pooled {
                self.allocs.fetch_add(1, Ordering::Relaxed);
            } else {
                self.fallbacks.fetch_add(1, Ordering::Relaxed);
            }
        }
        Some(lease)
    }
}

pub(super) struct StagingLease {
    region: Option<Region>,
    pool: Arc<StagingPool>,
    bytes: u64,
    pooled: bool,
    peer: String,
    retired: bool,
    pub(super) validated: bool,
}

impl StagingLease {
    pub(super) fn region(&self) -> &Region {
        self.region.as_ref().unwrap()
    }
}

impl Drop for StagingLease {
    fn drop(&mut self) {
        let mut st = self.pool.state.lock();
        st.inflight -= self.bytes;
        if self.retired {
            st.retired -= self.bytes;
        }
        let outstanding = st.peers.get_mut(&self.peer).unwrap();
        *outstanding -= self.bytes;
        if *outstanding == 0 {
            st.peers.remove(&self.peer);
        }
        // A disconnected writer may not have acknowledged completion. Never put
        // the corresponding memfd back in circulation after an error.
        if self.pooled && self.validated {
            st.free.push(self.region.take().unwrap());
        } else {
            st.allocated -= self.bytes;
            st.created -= usize::from(self.pooled);
        }
    }
}

/// Single lazily-started background thread that holds cancelled/timed-out `(Ticket, StagingLease)`
/// pairs until the transport completes them, bounding OS thread usage to at most one thread per
/// store while returning staging buffers to [`StagingPool`] as soon as each transfer settles.
#[derive(Default)]
pub(super) struct StaleReaper {
    tx: std::sync::OnceLock<Option<mpsc::Sender<(Ticket, StagingLease)>>>,
    pub(super) spawns: AtomicU64,
}

impl StaleReaper {
    /// Reserve a path to retire before allowing a submission. A thread creation
    /// failure must not turn a bounded lookup into a blocking cancellation.
    pub(super) fn ready(&self) -> bool {
        self.tx
            .get_or_init(|| {
                let (tx, rx) = mpsc::channel();
                std::thread::Builder::new()
                    .name("keel-chunk-reaper".into())
                    .spawn(move || reaper_loop(rx))
                    .ok()?;
                self.spawns.fetch_add(1, Ordering::Relaxed);
                Some(tx)
            })
            .is_some()
    }

    pub(super) fn retire(&self, ticket: Ticket, mut staging: StagingLease) {
        ticket.cancel();
        if let Some(done) = ticket.try_get() {
            staging.validated = done.is_ok();
            return;
        }
        staging.retired = true;
        staging.pool.state.lock().retired += staging.bytes;
        // The receiver exits only on disconnection. Transfer descriptors own
        // the mapping independently of the permit, including on worker panic.
        let sender = self
            .tx
            .get()
            .and_then(Option::as_ref)
            .expect("submitted gather has reaper");
        let _ = sender.send((ticket, staging));
    }
}

fn reaper_loop(rx: mpsc::Receiver<(Ticket, StagingLease)>) {
    let mut pending: Vec<(Ticket, StagingLease)> = Vec::new();
    let mut disconnected = false;
    loop {
        if pending.is_empty() {
            if disconnected {
                break;
            }
            match rx.recv() {
                Ok(item) => pending.push(item),
                Err(_) => break,
            }
        } else {
            while !disconnected {
                match rx.try_recv() {
                    Ok(item) => pending.push(item),
                    Err(mpsc::TryRecvError::Empty) => break,
                    Err(mpsc::TryRecvError::Disconnected) => disconnected = true,
                }
            }
            pending.retain_mut(|(ticket, staging)| {
                let Some(done) = ticket.try_get() else {
                    return true;
                };
                staging.validated = done.is_ok();
                false
            });
            if pending.is_empty() {
                continue;
            }
            if !disconnected {
                match rx.recv_timeout(REAPER_POLL_INTERVAL) {
                    Ok(item) => pending.push(item),
                    Err(mpsc::RecvTimeoutError::Timeout) => {}
                    Err(mpsc::RecvTimeoutError::Disconnected) => disconnected = true,
                }
            } else {
                for (ticket, _) in &pending {
                    ticket.cancel();
                }
                std::thread::sleep(REAPER_POLL_INTERVAL);
            }
        }
    }
}
