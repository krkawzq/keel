//! Loopback peers: fabrics of this process reached through the remote
//! interface (export, import, one-sided read and write, `RemoteCopy`,
//! `Notify`). One-sided access resolves the peer's exported region when the
//! step is created and copies on the copy threads, so remote semantics
//! (peer gone, region deregistered, file regions not one-sided) are the same
//! as over a network.

use std::sync::{Arc, Weak};

use super::{Backend, Side, Step};
use crate::batch::{Batch, Op};
use crate::completion::Completion;
use crate::exec::{self, Ctl, OpFailures, Sink, Submit};
use crate::fabric::{Core, Notification};
use crate::loc::{Loc, Source, Transfer};
use crate::metrics;
use crate::region::{Link, Peer, Region, RegionRef, RemoteRegion};
use crate::{Error, Result};

/// The live core of a peer.
pub(crate) fn peer_core(peer: &Peer) -> Result<Arc<Core>> {
    let Link::Loopback(w) = &peer.0.link else {
        return Err(Error::invalid(format!(
            "{} is not a loopback peer",
            peer.name()
        )));
    };
    w.upgrade()
        .filter(|c| !c.is_closed())
        .ok_or_else(|| Error::PeerUnreachable(format!("{} is gone", peer.name())))
}

/// The peer's region behind `rr`, if still exported.
fn resolve(rr: &RemoteRegion) -> Result<Region> {
    let pc = peer_core(&rr.peer)?;
    let region = pc.exported(rr.desc.id).ok_or_else(|| {
        Error::RegistrationInvalid(format!(
            "region {} of {} is no longer registered",
            rr.desc.id,
            rr.peer.name()
        ))
    })?;
    if region.read_guard().is_some() || region.kind() != rr.desc.kind || region.len() != rr.desc.len
    {
        return Err(Error::RegistrationInvalid(format!(
            "region {} of {} changed",
            rr.desc.id,
            rr.peer.name()
        )));
    }
    Ok(region)
}

/// The loopback backend of one fabric.
pub(crate) struct Loopback {
    pub core: Weak<Core>,
}

impl Backend for Loopback {
    /// Runs a step with a remote side as a copy into or out of the peer's
    /// memory. The peer region stays alive until the step is done.
    fn submit(&self, step: Step) {
        match self.core.upgrade() {
            Some(core) => submit(&core, step),
            None => step.finish(Err(Error::invalid("fabric is closed"))),
        }
    }
}

fn submit(core: &Arc<Core>, mut step: Step) {
    let keep = match localize(&mut step.src).and_then(|a| {
        Ok(a.into_iter()
            .chain(localize(&mut step.dst)?)
            .collect::<Vec<_>>())
    }) {
        Ok(keep) => keep,
        Err(e) => return step.finish(Err(e)),
    };
    metrics::add(&core.metrics.loopback_bytes, step.len);
    let done = std::mem::replace(&mut step.done, Box::new(|_| {}));
    step.done = Box::new(move |r| {
        drop(keep);
        done(r)
    });
    core.copy.submit(step);
}

/// Turns a remote side into the peer's host addresses; returns the region
/// that must stay alive meanwhile.
fn localize(side: &mut Side) -> Result<Option<Region>> {
    let Side::Remote(rr, ext) = side else {
        return Ok(None);
    };
    let region = resolve(rr)?;
    let base = region
        .host_ptr()
        .ok_or_else(|| Error::invalid("one-sided access reaches host regions only"))?
        as usize;
    *side = Side::Mem(
        ext.iter()
            .map(|&(o, l)| (base + o as usize, l as usize))
            .collect(),
    );
    Ok(Some(region))
}

/// Receives a `RemoteCopy`'s failures: `(transfer, destination, error)`.
pub(crate) type RemoteDone = Box<dyn FnOnce(OpFailures) + Send>;

/// Collects the translated ends of a `RemoteCopy` transfer, each with
/// whether it lives on the side that asked (`true`) rather than the side
/// that runs the copy; at least one end must be on the latter.
pub(crate) fn split_ends<L>(
    src: Option<Result<(L, bool)>>,
    dsts: impl Iterator<Item = Result<(L, bool)>>,
) -> Result<(Option<L>, Vec<L>)> {
    let src = src.transpose()?;
    let mut on_runner = src.as_ref().is_some_and(|(_, asked)| !asked);
    let mut out = Vec::new();
    for d in dsts {
        let (l, asked) = d?;
        on_runner |= !asked;
        out.push(l);
    }
    if !on_runner {
        return Err(Error::invalid(
            "a RemoteCopy transfer needs an end on the peer",
        ));
    }
    Ok((src.map(|(l, _)| l), out))
}

/// Has the peer run `transfers` as its own batch. Ends on the peer become
/// its local regions; ends here are exported and become its remote ones.
/// `done` receives the failures.
pub(crate) fn remote_copy(
    core: &Arc<Core>,
    peer: &Peer,
    transfers: Vec<Transfer>,
    ctl: Arc<Ctl>,
    done: RemoteDone,
) {
    let n = transfers.len() as u32;
    let all = |e: Error| (0..n).map(|i| (i, None, e.clone())).collect::<Vec<_>>();
    let pc = match peer_core(peer) {
        Ok(pc) => pc,
        Err(e) => return done(all(e)),
    };
    // The peer's handle on us.
    let back = match pc.connect(&crate::PeerAddr::Loopback(core.name.clone())) {
        Ok(p) => p,
        Err(e) => return done(all(e)),
    };
    metrics::add(&core.metrics.remote_copies, 1);
    let translate = |loc: &Loc| -> Result<(Loc, bool)> {
        match loc.region() {
            RegionRef::Remote(rr) => {
                if !rr.peer.same(peer) {
                    return Err(Error::invalid(
                        "a RemoteCopy end names a region of another peer",
                    ));
                }
                let region = pc.exported(rr.desc.id).ok_or_else(|| {
                    Error::RegistrationInvalid(format!(
                        "region {} of {} is no longer registered",
                        rr.desc.id,
                        peer.name()
                    ))
                })?;
                Ok((loc.with_region(RegionRef::Local(region)), false))
            }
            RegionRef::Local(r) => {
                let desc = core.export_region(r)?;
                Ok((
                    loc.with_region(RegionRef::Remote(RemoteRegion {
                        peer: back.clone(),
                        desc,
                    })),
                    true,
                ))
            }
        }
    };
    let mut hold = Vec::new();
    let (mut fails, mut moved, mut index) = (Vec::new(), Vec::new(), Vec::new());
    for (i, t) in transfers.iter().enumerate() {
        let r = split_ends(t.src.loc().map(&translate), t.dsts.iter().map(&translate)).map(
            |(src, dsts)| Transfer {
                src: src.map_or_else(|| t.src.clone(), Source::Loc),
                dsts,
            },
        );
        match r.and_then(|t| t.pin_source(&mut hold)) {
            Ok(t) => {
                moved.push(t);
                index.push(i as u32);
            }
            Err(e) => fails.push((i as u32, None, e)),
        }
    }
    if moved.is_empty() {
        return done(fails);
    }
    // The peer submits a separate batch with its own operation indices.
    // A shared GPU tracker would let this child finish the caller's ticket.
    let child = Arc::new(Ctl::new(ctl.deadline, ctl.prio, pc.cuda.batch()));
    let weak = Arc::downgrade(&child);
    ctl.on_cancel(Box::new(move || {
        if let Some(child) = weak.upgrade() {
            child.cancel();
        }
    }));
    let sink = Sink::Callback(Box::new(move |c: Completion| {
        // The translated remote handles resolve weak exports at each hop.
        drop(transfers);
        fails.extend(
            c.failed
                .into_iter()
                .map(|f| (index[f.transfer as usize], f.dst, f.error)),
        );
        done(fails);
    }));
    exec::submit(
        &pc,
        Batch {
            hold,
            ..Batch::new(vec![Op::moves(moved)])
        },
        Submit {
            ctl: child,
            gpu_after: None,
            after: Vec::new(),
            sink,
        },
    );
}

/// Delivers a notification to the peer.
pub(crate) fn notify(core: &Core, peer: &Peer, payload: Vec<u8>) -> Result<()> {
    let pc = peer_core(peer)?;
    pc.deliver(Notification {
        from: core.name.clone(),
        payload,
    })?;
    metrics::add(&core.metrics.notifications_sent, 1);
    Ok(())
}
