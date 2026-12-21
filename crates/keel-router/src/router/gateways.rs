//! A request block identifies one live Gateway session. Disconnected
//! generations are never reused during the lifetime of the Router.
use super::{Addr, HashMap, Peer, ReqId};
use crate::wire::{GatewayClaim, REGISTERED_REQUEST, REQUEST_BLOCK_BITS};
use keel_link::{Incarnation, Link, SessionId};
use keel_protocol::ApiError;

type Session = Option<(SessionId, Incarnation)>;

#[derive(Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
struct Owner {
    source: Addr,
    session: Session,
    instance: u64,
}

#[derive(serde::Serialize, serde::Deserialize)]
struct Binding {
    owner: Owner,
    first: u32,
    last: u32,
}

#[derive(Default, serde::Serialize, serde::Deserialize)]
struct Issuer {
    issued: u32,
    live: Option<Binding>,
}

#[derive(Default, serde::Serialize, serde::Deserialize)]
pub(super) struct Gateways {
    issuers: HashMap<u16, Issuer>,
    seed: u32,
}

const EPOCHS: u32 = 1 << (47 - REQUEST_BLOCK_BITS);

impl Gateways {
    pub(super) fn bindings(&self) -> impl Iterator<Item = (Addr, Session)> + '_ {
        self.issuers.values().filter_map(|issuer| {
            let owner = &issuer.live.as_ref()?.owner;
            Some((owner.source, owner.session))
        })
    }

    pub(super) fn validate(&self) -> Result<(), String> {
        if self.seed >= EPOCHS
            || self.issuers.values().any(|issuer| {
                issuer.issued > EPOCHS
                    || issuer.live.as_ref().is_some_and(|live| {
                        live.first > live.last || live.last.checked_add(1) != Some(issuer.issued)
                    })
            })
        {
            return Err("invalid gateway request block range".into());
        }
        Ok(())
    }

    pub(super) fn rebind(&mut self, routes: &HashMap<Addr, (Addr, Session)>) {
        for binding in self.issuers.values_mut().filter_map(|v| v.live.as_mut()) {
            let owner = &mut binding.owner;
            (owner.source, owner.session) = routes[&owner.source];
        }
    }

    pub(super) fn new(link: &Link) -> Self {
        Self {
            seed: link.incarnation().0 as u32 & (EPOCHS - 1),
            ..Self::default()
        }
    }

    pub(super) fn claim(
        &mut self,
        source: Addr,
        session: Session,
        claim: GatewayClaim,
    ) -> Result<u64, ApiError> {
        let owner = Owner {
            source,
            session,
            instance: claim.instance,
        };
        let state = self.issuers.entry(claim.gateway_id).or_default();
        let block = |epoch: u32| {
            ((u64::from(claim.gateway_id) << 48) | REGISTERED_REQUEST) >> REQUEST_BLOCK_BITS
                | u64::from(epoch ^ self.seed)
        };
        if let Some(live) = &state.live {
            if live.owner != owner {
                return Err(ApiError::unavailable(
                    "gateway_in_use",
                    "another live endpoint owns this gateway_id",
                ));
            }
            if claim.previous != Some(block(live.last)) {
                return Ok(block(live.last));
            }
        }
        if state.issued >= EPOCHS {
            return Err(ApiError::unavailable(
                "gateway_exhausted",
                "gateway request space exhausted",
            ));
        }
        let epoch = state.issued;
        state.issued += 1;
        let live = state.live.get_or_insert(Binding {
            owner,
            first: epoch,
            last: epoch,
        });
        live.last = epoch;
        Ok(block(epoch))
    }

    pub(super) fn accepts(&self, source: Addr, session: Session, id: ReqId) -> bool {
        if id.0 & REGISTERED_REQUEST == 0 {
            return true;
        }
        let gateway = (id.0 >> 48) as u16;
        let epoch = (((id.0 >> REQUEST_BLOCK_BITS) as u32) & (EPOCHS - 1)) ^ self.seed;
        self.issuers
            .get(&gateway)
            .and_then(|s| s.live.as_ref())
            .is_some_and(|binding| {
                binding.owner.source == source
                    && binding.owner.session == session
                    && (binding.first..=binding.last).contains(&epoch)
            })
    }

    pub(super) fn disconnect(&mut self, peer: Peer, session: SessionId) -> Vec<(u64, u64, u64)> {
        let mut retired = Vec::new();
        for (&id, state) in &mut self.issuers {
            if let Some(b) = &state.live
                && b.owner.source.peer == peer
                && b.owner.session.is_some_and(|(sid, _)| sid == session)
            {
                let prefix = ((u64::from(id) << 48) | REGISTERED_REQUEST) >> REQUEST_BLOCK_BITS;
                retired.push((
                    prefix | u64::from(b.first),
                    prefix | u64::from(b.last),
                    u64::from(self.seed),
                ));
                state.live = None;
            }
        }
        retired
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use keel_link::EpId;

    #[test]
    fn claims_are_idempotent_and_old_sessions_cannot_submit_or_cancel() {
        let mut registry = Gateways::default();
        let from = Addr {
            peer: Peer(3),
            ep: EpId(9),
        };
        let s = Some((SessionId(77), Incarnation(45)));
        let claim = GatewayClaim {
            gateway_id: 18,
            instance: 11,
            previous: None,
        };
        let first = registry.claim(from, s, claim).unwrap();
        let id = ReqId((first << REQUEST_BLOCK_BITS) | 123);
        assert_eq!(registry.claim(from, s, claim).unwrap(), first);
        assert!(registry.accepts(from, s, id));
        let stranger = Addr {
            peer: Peer(4),
            ..from
        };
        assert!(!registry.accepts(stranger, s, id));
        assert!(registry.claim(stranger, s, claim).is_err());
        let renewal = GatewayClaim {
            previous: Some(first),
            ..claim
        };
        let next = registry.claim(from, s, renewal).unwrap();
        assert_eq!(registry.claim(from, s, renewal).unwrap(), next);
        assert_ne!(first, next);
        assert!(registry.accepts(from, s, id));
        assert_eq!(
            registry.disconnect(from.peer, SessionId(77)),
            vec![(first, next, 0)]
        );
        let fresh = Some((SessionId(78), Incarnation(46)));
        let new_block = registry.claim(from, fresh, claim).unwrap();
        assert_ne!(new_block, first);
        assert!(!registry.accepts(from, fresh, id));
        assert!(registry.disconnect(from.peer, SessionId(77)).is_empty());
        assert!(registry.accepts(from, fresh, ReqId(new_block << REQUEST_BLOCK_BITS)));
    }
}
