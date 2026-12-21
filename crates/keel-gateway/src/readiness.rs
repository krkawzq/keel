//! Readiness is scoped to a routable model, tier and gateway session.
use crate::{ReqIdGenerator, RouterBridge};
use keel_router::{CacheDomain, TierId};
use keel_runtime::{LoopHandle, sync::oneshot};
use std::future::Future;
use std::pin::{Pin, pin};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc as std_mpsc};
use std::task::Poll;
use std::time::Duration;

async fn cancelable<F: Future>(fut: F, stop: &mut oneshot::Receiver<()>) -> Option<F::Output> {
    let mut fut = pin!(fut);
    std::future::poll_fn(|cx| {
        if Pin::new(&mut *stop).poll(cx).is_ready() {
            return Poll::Ready(None);
        }
        match fut.as_mut().poll(cx) {
            Poll::Ready(val) => Poll::Ready(Some(val)),
            Poll::Pending => Poll::Pending,
        }
    })
    .await
}

pub struct ClusterProbeHandle {
    stop_tx: oneshot::Sender<()>,
    done_rx: std_mpsc::Receiver<()>,
}

impl ClusterProbeHandle {
    pub fn stop(self, timeout: Duration) {
        let _ = self.stop_tx.send(());
        let _ = self.done_rx.recv_timeout(timeout);
    }
}

pub struct RouteProbe {
    pub model: String,
    pub tier: TierId,
    pub fixed_preprocess: bool,
    pub ready: Arc<AtomicBool>,
}

impl RouteProbe {
    /// Publish readiness only after applying the matching cache domain.
    pub fn spawn(
        self,
        handle: &LoopHandle,
        bridge: Arc<RouterBridge>,
        ids: Arc<ReqIdGenerator>,
        on_domain: impl FnMut(&CacheDomain) + Send + 'static,
    ) -> ClusterProbeHandle {
        self.spawn_with_tier(handle, bridge, ids, None, on_domain)
    }

    pub fn spawn_with_tier(
        self,
        handle: &LoopHandle,
        bridge: Arc<RouterBridge>,
        ids: Arc<ReqIdGenerator>,
        tier: Option<Arc<parking_lot::RwLock<TierId>>>,
        mut on_domain: impl FnMut(&CacheDomain) + Send + 'static,
    ) -> ClusterProbeHandle {
        let (stop_tx, mut stop_rx) = oneshot::channel::<()>();
        let (done_tx, done_rx) = std_mpsc::channel::<()>();
        bridge.attach_probe(self.ready.clone());
        let _task = handle.spawn_local(move || async move {
            let mut previous = None;
            loop {
                let permit = bridge.begin_preparation();
                let sample = async {
                    if let Err(error) = &permit {
                        return Err(error.clone());
                    }
                    ids.ensure_registered(&bridge).await?;
                    bridge.cluster_info().await
                };
                let Some(result) = cancelable(
                    keel_runtime::timeout(Duration::from_secs(2), sample),
                    &mut stop_rx,
                )
                .await
                else {
                    break;
                };
                let current = tier.as_ref().map(|t| t.read());
                let target = current.as_deref().unwrap_or(&self.tier);
                let route = result.ok().and_then(Result::ok).and_then(|info| {
                    let local = info.local_routes.iter().any(|(model, tier, worker)| {
                        model == &self.model && tier == target && (*worker || self.fixed_preprocess)
                    });
                    info.routes
                        .into_iter()
                        .find(|(model, tier, _, worker)| {
                            model == &self.model
                                && tier == target
                                && (*worker || self.fixed_preprocess)
                        })
                        .map(|(_, _, domain, _)| Some(domain))
                        .or_else(|| local.then_some(None))
                });
                if let Some(Some(domain)) = &route
                    && Some(domain) != previous.as_ref()
                {
                    on_domain(domain);
                }
                let available = bridge.publish_readiness(&self.ready, route.is_some());
                previous = route.flatten();
                drop(permit);
                drop(current);
                let delay = if available {
                    Duration::from_secs(1)
                } else {
                    Duration::from_millis(150)
                };
                if cancelable(bridge.wait_for_probe(delay), &mut stop_rx)
                    .await
                    .is_none()
                {
                    break;
                }
            }
            bridge.detach_probe();
            self.ready.store(false, Ordering::Release);
            let _ = done_tx.send(());
        });
        ClusterProbeHandle { stop_tx, done_rx }
    }
}
