//! A bounded dial queue keeps network setup and DNS off tokenization and control loops.
use super::*;
use std::sync::{
    Weak,
    mpsc::{self, SyncSender},
};

pub(super) struct Link {
    pub(super) peer: Peer,
    pub(super) remote: RemoteRegion,
}

#[derive(Default)]
struct Connection {
    link: Option<Arc<Link>>,
    retry_at: Option<Instant>,
    failures: u32,
    connecting: bool,
    /// Set when the peer lacks a transport data path (e.g. TCP control-only peer with RDMA
    /// disabled on either side). Cleared automatically if `apply_peers` installs a new `PeerInfo`.
    unsupported: bool,
}

impl Connection {
    fn backoff(&mut self) {
        self.link = None;
        self.failures = self.failures.saturating_add(1);
        let delay = (50u64 << self.failures.min(5))
            + u64::from(
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap_or_default()
                    .subsec_nanos()
                    % 47,
            );
        self.retry_at = Some(Instant::now() + Duration::from_millis(delay));
    }
}

pub(super) struct PeerEntry {
    pub(super) info: PeerInfo,
    conn: Mutex<Connection>,
}

impl PeerEntry {
    pub(super) fn new(info: PeerInfo) -> Self {
        Self {
            info,
            conn: Mutex::default(),
        }
    }
    fn dial(&self, fabric: &Fabric) {
        enum DialOutcome {
            Ready(Arc<Link>),
            Unsupported,
            Retry,
        }
        let outcome = (|| {
            let Ok(addr) = self.info.fabric_addr.parse::<PeerAddr>() else {
                return DialOutcome::Retry;
            };
            let Ok(desc) = RegionDesc::from_bytes(&self.info.arena) else {
                return DialOutcome::Retry;
            };
            let Ok(peer) = fabric.connect(&addr) else {
                return DialOutcome::Retry;
            };
            if !peer.has_data_path() {
                return DialOutcome::Unsupported;
            }
            match fabric.import(&peer, &desc) {
                Ok(remote) => DialOutcome::Ready(Arc::new(Link { peer, remote })),
                Err(keel_transport::Error::Unsupported(_)) => DialOutcome::Unsupported,
                Err(_) => DialOutcome::Retry,
            }
        })();
        let mut state = self.conn.lock();
        state.connecting = false;
        match outcome {
            DialOutcome::Ready(link) => {
                state.link = Some(link);
                state.failures = 0;
                state.retry_at = None;
                state.unsupported = false;
            }
            DialOutcome::Unsupported => {
                state.link = None;
                state.failures = 0;
                state.retry_at = None;
                state.unsupported = true;
            }
            DialOutcome::Retry => {
                state.backoff();
            }
        }
    }
    pub(super) fn invalidate(&self, failed: &Arc<Link>) {
        let mut state = self.conn.lock();
        if state.link.as_ref().is_some_and(|l| Arc::ptr_eq(l, failed)) {
            state.backoff();
        }
    }
    pub(super) fn mark_unsupported(&self, failed: &Arc<Link>) {
        let mut state = self.conn.lock();
        if state.link.as_ref().is_some_and(|l| Arc::ptr_eq(l, failed)) {
            state.link = None;
            state.retry_at = None;
            state.unsupported = true;
        }
    }
}

#[derive(Default)]
pub(super) struct Connector {
    tx: Mutex<Option<SyncSender<Weak<PeerEntry>>>>,
}

impl Connector {
    pub(super) fn ready(&self, fabric: &Arc<Fabric>, peer: &Arc<PeerEntry>) -> Option<Arc<Link>> {
        let mut state = peer.conn.lock();
        if let Some(link) = &state.link {
            return Some(link.clone());
        }
        if state.unsupported
            || state.connecting
            || state.retry_at.is_some_and(|t| t > Instant::now())
        {
            return None;
        }
        state.connecting = true;
        drop(state);
        // Loopback import performs only a local registry lookup.
        if peer.info.fabric_addr.starts_with("loopback:") {
            peer.dial(fabric);
            return peer.conn.lock().link.clone();
        }
        if !self.enqueue(fabric, peer) {
            peer.conn.lock().connecting = false;
        }
        None
    }

    fn enqueue(&self, fabric: &Arc<Fabric>, peer: &Arc<PeerEntry>) -> bool {
        let mut slot = self.tx.lock();
        if slot.is_none() {
            let (tx, rx) = mpsc::sync_channel::<Weak<PeerEntry>>(256);
            // One stalled handshake must not keep all healthy peers cold.
            let rx = Arc::new(Mutex::new(rx));
            for i in 0..2 {
                let rx = rx.clone();
                let fabric = Arc::downgrade(fabric);
                if std::thread::Builder::new()
                    .name("keel-chunk-connect".into())
                    .spawn(move || {
                        loop {
                            let Ok(entry) = rx.lock().recv() else { break };
                            let Some(fabric) = fabric.upgrade() else {
                                break;
                            };
                            if let Some(entry) = entry.upgrade() {
                                entry.dial(&fabric);
                            }
                        }
                    })
                    .is_err()
                {
                    if i == 0 {
                        return false;
                    }
                    break;
                }
            }
            *slot = Some(tx);
        }
        slot.as_ref()
            .unwrap()
            .try_send(Arc::downgrade(peer))
            .is_ok()
    }
}
