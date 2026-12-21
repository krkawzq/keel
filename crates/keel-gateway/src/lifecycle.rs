//! Request identity generation and RAII client-disconnect cancellation guards.

use std::hash::{BuildHasher, RandomState};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use keel_link::{Addr, Incarnation, SessionId};
use keel_router::ReqId;
use keel_router::wire::{GatewayClaim, REGISTERED_REQUEST, REQUEST_BLOCK_BITS};
use parking_lot::Mutex;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Route {
    router: Addr,
    session: Option<(SessionId, Incarnation)>,
    local: Incarnation,
}

struct Block {
    route: Route,
    prefix: u64,
    used: u64,
}

/// Stage of the request lifecycle at the moment cancellation fires.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CancelStage {
    /// Request is currently executing on a local or remote `PreprocessWorker`.
    Preprocessing,
    /// Request has been submitted to `keel-router` (queued, prefilling, or decoding).
    Submitted,
}

/// Callback notified when a request is cancelled due to client disconnect or timeout.
pub trait CancelSink: Send + Sync {
    fn on_cancel(&self, req_id: ReqId, stage: CancelStage);
}

/// Local and session-bound IDs occupy disjoint ranges. One generator
/// belongs to one gateway endpoint for the lifetime of the process.
pub struct ReqIdGenerator {
    prefix: u64,
    next: AtomicU64,
    instance: u64,
    block: Mutex<Option<Block>>,
}

impl ReqIdGenerator {
    pub fn new(gateway_id: u16) -> Self {
        Self {
            prefix: u64::from(gateway_id) << 48,
            next: AtomicU64::new(RandomState::new().hash_one(gateway_id)),
            instance: RandomState::new().hash_one(gateway_id),
            block: Mutex::new(None),
        }
    }

    pub async fn ensure_registered(
        &self,
        router: &crate::RouterBridge,
    ) -> Result<(), crate::ApiError> {
        let link = router.mux().link();
        let addr = router.router_addr();
        let route = Route {
            router: addr,
            session: link.session(addr.peer),
            local: link.incarnation(),
        };
        if self
            .block
            .lock()
            .as_ref()
            .is_some_and(|b| b.route == route && b.used < 1 << REQUEST_BLOCK_BITS)
        {
            return Ok(());
        }
        self.allocate(router).await.map(|_| ())
    }

    /// Allocate a registered ID before writing anything into a shared media stash.
    pub async fn allocate(&self, router: &crate::RouterBridge) -> Result<ReqId, crate::ApiError> {
        let _permit = router.begin_preparation()?;
        self.allocate_prepared(router).await
    }

    pub(crate) async fn allocate_prepared(
        &self,
        router: &crate::RouterBridge,
    ) -> Result<ReqId, crate::ApiError> {
        let link = router.mux().link();
        let addr = router.router_addr();
        let route = Route {
            router: addr,
            session: link.session(addr.peer),
            local: link.incarnation(),
        };
        let previous = {
            let mut state = self.block.lock();
            if let Some(b) = state.as_mut().filter(|b| b.route == route) {
                if b.used < 1 << REQUEST_BLOCK_BITS {
                    let id = b.prefix | b.used;
                    b.used += 1;
                    return Ok(ReqId(id));
                }
                Some(b.prefix >> REQUEST_BLOCK_BITS)
            } else {
                None
            }
        };
        let claim = GatewayClaim {
            gateway_id: (self.prefix >> 48) as u16,
            instance: self.instance,
            previous,
        };
        let grant = router.claim_gateway(claim).await?;
        if link.session(addr.peer) != route.session
            || grant >> (48 - REQUEST_BLOCK_BITS) != self.prefix >> 48
            || grant & (REGISTERED_REQUEST >> REQUEST_BLOCK_BITS) == 0
        {
            return Err(crate::ApiError::unavailable(
                "gateway_session_changed",
                "gateway session changed during registration",
            ));
        }
        let mut state = self.block.lock();
        let prefix = grant << REQUEST_BLOCK_BITS;
        // A late reply may race a renewal. Never rewind an installed block.
        if state.as_ref().is_none_or(|b| {
            b.route != route
                || (b.prefix != prefix && previous == Some(b.prefix >> REQUEST_BLOCK_BITS))
        }) {
            *state = Some(Block {
                route,
                prefix,
                used: 0,
            });
        }
        let b = state.as_mut().expect("installed block");
        if b.used >= 1 << REQUEST_BLOCK_BITS {
            return Err(crate::ApiError::unavailable(
                "gateway_exhausted",
                "request block exhausted",
            ));
        }
        let id = b.prefix | b.used;
        b.used += 1;
        Ok(ReqId(id))
    }

    /// Standalone callers without Router registration use the lower half of the ID space.
    pub fn next(&self) -> ReqId {
        let seq = self.next.fetch_add(1, Ordering::Relaxed) & (REGISTERED_REQUEST - 1);
        ReqId(self.prefix | seq)
    }
}

/// RAII cancellation guard owned by an active HTTP request handler.
/// Dropping the guard without calling [`CancelGuard::disarm`] fires `CancelSink::on_cancel`,
/// immediately reclaiming queued buffers, staged media blobs, and cluster leases.
pub struct CancelGuard {
    req_id: ReqId,
    stage: parking_lot::Mutex<CancelStage>,
    armed: AtomicBool,
    sink: Arc<dyn CancelSink>,
    on_finish: Option<Box<dyn Fn() + Send + Sync>>,
}

impl CancelGuard {
    pub fn new(req_id: ReqId, sink: Arc<dyn CancelSink>) -> Self {
        Self {
            req_id,
            stage: parking_lot::Mutex::new(CancelStage::Preprocessing),
            armed: AtomicBool::new(true),
            sink,
            on_finish: None,
        }
    }

    /// Run an ownership release on either completion or cancellation, exactly once.
    pub(crate) fn with_finish(mut self, release: impl Fn() + Send + Sync + 'static) -> Self {
        self.on_finish = Some(Box::new(release));
        self
    }

    pub fn req_id(&self) -> ReqId {
        self.req_id
    }

    /// Advances the cancellation stage once the request enters `keel-router`.
    pub fn mark_submitted(&self) {
        *self.stage.lock() = CancelStage::Submitted;
    }

    /// Disarms the guard after the response completes normally.
    pub fn disarm(&self) {
        self.finish(false);
    }

    /// Triggers cancellation immediately (idempotent with `Drop`).
    pub fn cancel_now(&self) {
        self.finish(true);
    }

    fn finish(&self, cancel: bool) {
        if !self.armed.swap(false, Ordering::AcqRel) {
            return;
        }
        if cancel {
            let stage = *self.stage.lock();
            self.sink.on_cancel(self.req_id, stage);
        }
        if let Some(release) = &self.on_finish {
            release();
        }
    }
}

impl Drop for CancelGuard {
    fn drop(&mut self) {
        if *self.armed.get_mut() {
            self.cancel_now();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn concurrent_disconnect_and_completion_share_one_release() {
        #[derive(Default)]
        struct Sink(AtomicU64);
        impl CancelSink for Sink {
            fn on_cancel(&self, _: ReqId, _: CancelStage) {
                self.0.fetch_add(1, Ordering::Relaxed);
            }
        }
        let sink = Arc::new(Sink::default());
        let releases = Arc::new(AtomicU64::new(0));
        let guards: Vec<_> = (0..4096)
            .map(|i| {
                let count = releases.clone();
                CancelGuard::new(ReqId(i), sink.clone()).with_finish(move || {
                    count.fetch_add(1, Ordering::Relaxed);
                })
            })
            .collect();
        let start = std::sync::Barrier::new(2);
        std::thread::scope(|s| {
            s.spawn(|| {
                start.wait();
                guards.iter().for_each(CancelGuard::cancel_now);
            });
            start.wait();
            guards.iter().rev().for_each(CancelGuard::disarm);
        });
        drop(guards);
        assert_eq!(releases.load(Ordering::Relaxed), 4096);
        assert!(sink.0.load(Ordering::Relaxed) <= 4096);
    }

    #[test]
    fn request_sequence_carries_the_gateway_prefix_across_wrap() {
        let generator = ReqIdGenerator::new(17);
        generator.next.store(u64::MAX, Ordering::Relaxed);
        assert_eq!(generator.next().0, (17_u64 << 48) + REGISTERED_REQUEST - 1);
        assert_eq!(generator.next().0, 17_u64 << 48);
        assert_eq!(generator.next().0, (17_u64 << 48) + 1);
    }
}
