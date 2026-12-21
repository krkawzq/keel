//! The managed control endpoint follows the workload between standby and
//! active service. Its authority history has the same lifetime as the endpoint.
use crate::agent::RegistrationProbe;
use keel_link::{
    Addr, Endpoint, Envelope, Flush, Incarnation, Link, Prio, SendOpts, SessionId, Target,
};
use keel_router::wire::handoff::{Action, BIND, BOUND, HANDOFF, Key, Phase, RECEIPT, Receipt};
use keel_router::{IncarnationId, NodeId};
use std::collections::{HashMap, HashSet};

pub(crate) type Session = (SessionId, Incarnation);

pub(crate) type ChunkControl = dyn Fn(Option<Addr>) -> Result<(), String> + Send;

const OPTS: SendOpts = SendOpts {
    prio: Prio::Normal,
    flush: Flush::Now,
};

#[derive(Clone, Copy, PartialEq, Eq)]
struct Route {
    addr: Addr,
    session: Session,
}

struct Candidate {
    key: Key,
    source: Route,
    dial: Action,
    target: Addr,
    binding: Option<Session>,
    bound: bool,
    sealing: bool,
    sealed: bool,
    activating: bool,
}

#[derive(Default)]
pub(crate) struct Handoff {
    pub marker: Option<Receipt>,
    authority: Option<(u128, u64, u64)>,
    pending: Option<Candidate>,
    activated: Option<(Key, Route, Route)>,
    aborted: HashMap<u128, Key>,
    fenced: HashSet<Addr>,
    pub(crate) registration: Option<RegistrationProbe>,
    pub(crate) router_change: Option<Box<dyn Fn(Addr) + Send + Sync>>,
}

pub(crate) struct Lane<'a> {
    pub link: &'a Link,
    pub endpoint: &'a Endpoint,
    pub router: &'a mut Addr,
    pub session: &'a mut Option<Session>,
    pub workload: (NodeId, IncarnationId, u64),
    pub ready: bool,
    pub settled: bool,
    pub chunk_migration: Option<&'a ChunkControl>,
}

impl Handoff {
    pub fn handles(env: &Envelope) -> bool {
        env.method() == HANDOFF.id() || env.method() == BOUND.id()
    }

    // Stop issuing fresh router RPCs as soon as a valid Seal arrives.
    // Reports keep flowing on A until prior RPCs settle and Seal repeats.
    pub fn sealing(&self) -> bool {
        self.pending.as_ref().is_some_and(|c| c.sealing)
    }
    pub fn sealed(&self) -> bool {
        self.pending.as_ref().is_some_and(|c| c.sealed)
    }

    pub fn fenced(&self, addr: Addr) -> bool {
        self.pending.as_ref().is_some_and(|c| addr == c.target)
            || (!self.fenced.is_empty() && self.fenced.contains(&addr))
    }

    /// A new hello invalidates pending messages and retries from the old
    /// incarnation. Keep the successor term across normal workload changes.
    pub fn new_incarnation(&mut self, link: &Link) {
        if let Some(c) = self.pending.take() {
            link.undial(c.target.peer);
        }
        self.activated = None;
        self.marker = None;
        self.aborted.clear();
    }

    pub fn standby_receipt(&mut self, endpoint: &Endpoint, router: Addr, session: Option<Session>) {
        if let Some(marker) = self.marker
            && let Some((id, _)) = session
            && endpoint
                .send(Target::Session(router, id), &RECEIPT, marker, OPTS)
                .is_ok()
        {
            self.marker = None;
        }
    }

    pub fn bind(&mut self, link: &Link, endpoint: &Endpoint) {
        if let Some(c) = &mut self.pending
            && !c.bound
            && let Some(session) = link.session(c.target.peer)
            && c.binding.is_none_or(|previous| previous == session)
            && endpoint
                .send(Target::Session(c.target, session.0), &BIND, c.key, OPTS)
                .is_ok()
        {
            c.binding = Some(session);
        }
    }

    pub fn handle(&mut self, env: Envelope, lane: Lane<'_>) {
        let Lane {
            link,
            endpoint,
            router,
            session,
            workload,
            ready,
            settled,
            chunk_migration,
        } = lane;
        let Some(incoming) = env.source_session() else {
            return;
        };
        let from = Route {
            addr: env.from(),
            session: incoming,
        };
        if link.session(from.addr.peer) != Some(incoming) {
            return;
        }
        let receipt = |to: Route, key, phase| {
            endpoint.send(
                Target::Session(to.addr, to.session.0),
                &RECEIPT,
                Receipt { key, phase },
                OPTS,
            )
        };
        if env.method() == BOUND.id() {
            if let Ok(key) = env.take(&BOUND)
                && let Some(c) = &mut self.pending
                && key == c.key
                && from.addr == c.target
                && c.binding == Some(incoming)
                && c.source.addr == *router
                && Some(c.source.session) == *session
                && link.session(router.peer) == *session
                && !c.sealed
            {
                c.bound = true;
                let _ = receipt(c.source, key, Phase::Prepared);
            }
            return;
        }
        let Ok(command) = env.take(&HANDOFF) else {
            return;
        };
        let key = command.key;
        if (key.node_id, key.incarnation, key.generation) != workload {
            return;
        }
        if let Some((active, source, target)) = self.activated
            && key == active
            && matches!(command.action, Action::Activate)
            && from == source
            && *router == target.addr
            && *session == Some(target.session)
            && link.session(target.addr.peer) == Some(target.session)
        {
            let _ = receipt(target, key, Phase::Active);
            let _ = receipt(from, key, Phase::Active);
            return;
        }
        if from.addr != *router || *session != Some(from.session) {
            return;
        }

        let reject = || {
            let _ = receipt(from, key, Phase::Rejected);
        };
        let authority = (key.cluster, key.source_epoch, key.term);
        if key.cluster == 0
            || key.attempt == 0
            || key.source_epoch == 0
            || key.target_epoch == 0
            || key.source_epoch == key.target_epoch
            || key.term == 0
            || key.term == u64::MAX
            || self.authority.is_some_and(|current| authority != current)
        {
            return reject();
        }
        if self
            .pending
            .as_ref()
            .is_some_and(|c| c.key != key || c.source != from)
        {
            return reject();
        }
        if let Some(old) = self.aborted.get(&key.attempt) {
            if key == *old && matches!(command.action, Action::Abort) {
                self.marker = Some(Receipt {
                    key,
                    phase: Phase::Resumed,
                });
                return;
            }
            return reject();
        }
        match command.action {
            Action::Prepare {
                ref target_peer,
                ref target_ep,
            } => {
                if let Some(c) = &self.pending {
                    if c.dial != command.action
                        || c.binding.is_some() && c.binding != link.session(c.target.peer)
                    {
                        return reject();
                    }
                    if c.bound {
                        let _ = receipt(c.source, key, Phase::Prepared);
                        return;
                    }
                } else {
                    let Some((name, _)) = target_peer.split_once('@') else {
                        return reject();
                    };
                    if !ready
                        || name.is_empty()
                        || name == link.name()
                        || target_ep.is_empty()
                        || link.peer_name(router.peer).as_deref() == Some(name)
                        || self.aborted.len() >= 4096
                    {
                        return reject();
                    }
                    let Ok(target) = crate::connect::dial_router(link, target_peer, target_ep)
                    else {
                        return reject();
                    };
                    self.authority = Some(authority);
                    self.pending = Some(Candidate {
                        key,
                        source: from,
                        dial: command.action,
                        target,
                        binding: None,
                        bound: false,
                        sealing: false,
                        sealed: false,
                        activating: false,
                    });
                }
                self.bind(link, endpoint);
            }
            Action::Seal => {
                let Some(c) = &mut self.pending else {
                    return reject();
                };
                if !c.bound || link.session(c.target.peer) != c.binding || (!c.sealed && !ready) {
                    return reject();
                }
                // A keeps polling reports and retries Seal within its barrier
                // deadline. Keep this lane open until earlier RPCs and outbound
                // reports settle, so the marker cannot overtake them.
                c.sealing = true;
                if !c.sealed && !settled {
                    return;
                }
                if !c.sealed
                    && let Some(control) = chunk_migration
                    && control(None).is_err()
                {
                    return reject();
                }
                c.sealed = true;
                let _ = receipt(from, key, Phase::Sealed);
            }
            Action::Abort => {
                if let Some(c) = &self.pending {
                    if c.activating {
                        return reject();
                    }
                    if let Some(control) = chunk_migration
                        && control(Some(*router)).is_err()
                    {
                        return reject();
                    }
                }
                if let Some(c) = self.pending.take() {
                    link.undial(c.target.peer);
                }
                if self.aborted.len() < 4096 {
                    self.aborted.insert(key.attempt, key);
                }
                self.marker = Some(Receipt {
                    key,
                    phase: Phase::Resumed,
                });
            }
            Action::Activate => {
                let Some(c) = &mut self.pending else {
                    return reject();
                };
                let Some(bound) = c.binding else {
                    return reject();
                };
                if !c.sealed || link.session(c.target.peer) != Some(bound) {
                    return reject();
                }
                let target = Route {
                    addr: c.target,
                    session: bound,
                };
                c.activating = true;
                if let Some(control) = chunk_migration
                    && control(Some(target.addr)).is_err()
                {
                    return reject();
                }
                // Reserve B's place in the report FIFO before allowing a
                // single retained report to escape. A retries on pressure.
                if receipt(target, key, Phase::Active).is_err() {
                    return;
                }
                self.marker = Some(Receipt {
                    key,
                    phase: Phase::CaughtUp,
                });
                self.fenced.insert(from.addr);
                self.fenced.remove(&target.addr);
                self.activated = Some((key, from, target));
                self.authority = Some((key.cluster, key.target_epoch, key.term + 1));
                self.pending = None;
                self.aborted.clear();
                *router = target.addr;
                *session = Some(bound);
                // The old gateway still owns its streams. Retire the reconnect
                // policy while leaving its established session intact.
                link.undial(from.addr.peer);
                if let Some(update) = &self.router_change {
                    update(*router);
                }
                if let Some(probe) = &self.registration {
                    *probe.lock() = Some(Box::new(link.session_probe(router.peer, *session)));
                }
                let _ = receipt(from, key, Phase::Active);
            }
        }
    }
}
