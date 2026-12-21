//! Blocking controller for nodes driven by a separate runtime loop.
use crate::{NodeMaster, NodeMasterSource};
use keel_runtime::{Cx, Flow, LoopHandle, Registrar, Source, SourceHandle};
use std::{
    io,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc as std_mpsc,
    },
    time::Duration,
};
/// The synchronous service owner outlives the loop's node. Returning the entire
/// node keeps memory registrations alive until its engine processes have exited.
pub struct NodeControl {
    handle: SourceHandle,
    registered: Arc<AtomicBool>,
    drain_requested: Arc<AtomicBool>,
    drained: std_mpsc::Receiver<()>,
    retired: Option<std_mpsc::Receiver<NodeMaster>>,
}

impl NodeControl {
    pub fn handle(&self) -> &SourceHandle {
        &self.handle
    }
    pub fn is_registered(&self) -> bool {
        self.registered.load(Ordering::Acquire)
    }
    /// A read-only registration probe that remains usable after this control drops.
    pub fn registration_probe(&self) -> impl Fn() -> bool + Send + Sync + 'static + use<> {
        let flag = self.registered.clone();
        move || flag.load(Ordering::Acquire)
    }
    pub fn attach(lp: &LoopHandle, master: NodeMaster) -> Result<Self, String> {
        let registered = Arc::new(AtomicBool::new(false));
        let drain_requested = Arc::new(AtomicBool::new(false));
        let (drain_tx, drained) = std_mpsc::channel();
        let (return_tx, retired) = std_mpsc::channel();
        let handle = attach_service(
            lp,
            ManagedNodeSource {
                inner: Some(NodeMasterSource::new(master)),
                registered: registered.clone(),
                drain_requested: drain_requested.clone(),
                drain_initiated: false,
                drain_tx: Some(drain_tx),
                return_tx,
            },
        )?;
        Ok(Self {
            handle,
            registered,
            drain_requested,
            drained,
            retired: Some(retired),
        })
    }

    /// Initiate drain. Only callers outside the runtime can wait synchronously.
    pub fn drain_and_wait(&self, timeout: Duration) {
        self.try_drain_and_wait(timeout);
    }
    /// Returns true only on an explicit completion receipt.
    pub fn try_drain_and_wait(&self, timeout: Duration) -> bool {
        self.drain_requested.store(true, Ordering::Release);
        self.handle.wake();
        if keel_runtime::on_loop() {
            return false;
        }
        if let Err(e) = self.drained.recv_timeout(timeout) {
            eprintln!("keel-node: node drain incomplete ({e}), continuing shutdown");
            return false;
        }
        true
    }
}

impl Drop for NodeControl {
    fn drop(&mut self) {
        self.handle.detach();
        let retired = self.retired.take().unwrap();
        let retire = move || {
            if let Ok(mut master) = retired.recv() {
                master.shutdown(false);
            }
        };
        // Source destruction runs on the loop. Waiting here from a loop
        // callback would prevent that destruction, including on cross-loop cycles.
        if keel_runtime::on_loop() {
            if let Err(err) = std::thread::Builder::new()
                .name("keel-node-retire".into())
                .spawn(retire)
            {
                eprintln!("keel-node: failed to start shutdown worker: {err}");
            }
        } else {
            retire();
        }
    }
}

struct ManagedNodeSource {
    inner: Option<NodeMasterSource>,
    registered: Arc<AtomicBool>,
    drain_requested: Arc<AtomicBool>,
    drain_initiated: bool,
    drain_tx: Option<std_mpsc::Sender<()>>,
    return_tx: std_mpsc::Sender<NodeMaster>,
}

impl Source for ManagedNodeSource {
    fn name(&self) -> &str {
        "keel-node-master"
    }

    fn attach(&mut self, reg: &mut Registrar<'_>) -> io::Result<()> {
        self.inner.as_mut().unwrap().attach(reg)
    }

    fn drive(&mut self, cx: &mut Cx<'_>) -> Flow {
        let inner = self.inner.as_mut().unwrap();
        if !self.drain_initiated && self.drain_requested.load(Ordering::Acquire) {
            self.drain_initiated = true;
            inner.inner_mut().drain_all();
        }
        let flow = inner.drive(cx);
        let master = inner.inner();
        self.registered
            .store(master.is_registered(), Ordering::Release);
        if self.drain_initiated && self.drain_tx.is_some() {
            if master.is_drained() {
                let _ = self.drain_tx.take().unwrap().send(());
            } else {
                let check = cx.now() + Duration::from_millis(20);
                cx.set_earlier_deadline(check);
            }
        }
        flow
    }

    fn detach(&mut self, reg: &mut Registrar<'_>) {
        let inner = self.inner.as_mut().unwrap();
        if !self.drain_initiated {
            inner.inner_mut().drain_all();
        }
        inner.detach(reg);
    }
}

impl Drop for ManagedNodeSource {
    fn drop(&mut self) {
        self.registered.store(false, Ordering::Release);
        if let Some(inner) = self.inner.take()
            && let Err(mut err) = self.return_tx.send(inner.into_inner())
        {
            err.0.shutdown(false);
        }
    }
}

fn attach_service(lp: &LoopHandle, source: impl Source + Send) -> Result<SourceHandle, String> {
    let name = source.name().to_owned();
    lp.attach_blocking(source)
        .map_err(|e| format!("attach {name} on {}: {e}", lp.name()))
}
