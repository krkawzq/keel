//! Eligibility and cache evidence do not confer memory rights.
use keel_engine_protocol::*;
use std::{
    collections::HashMap,
    time::{Duration, Instant},
};

pub fn same_model(a: &ModelIdentity, b: &ModelIdentity) -> bool {
    a.model_id == b.model_id
        && a.model_revision == b.model_revision
        && a.weights_fingerprint == b.weights_fingerprint
        && a.tokenizer_id == b.tokenizer_id
        && a.control_tokens_digest == b.control_tokens_digest
        && a.vocab_size == b.vocab_size
        && a.active_adapter == b.active_adapter
        && a.synthetic == b.synthetic
}
pub fn locality(a: &ModelIdentity, b: &ModelIdentity) -> bool {
    same_model(a, b)
        && a.numerical_config == b.numerical_config
        && a.prefix_fingerprint.len() == 32
        && a.prefix_fingerprint == b.prefix_fingerprint
}
/// Embedded executions share an adapter-certified prefix namespace.
/// A negotiated identity cannot be substituted by an unverified tag.
pub fn same_prefix_identity(a: Option<&ModelIdentity>, b: Option<&ModelIdentity>) -> bool {
    match (a, b) {
        (Some(a), Some(b)) => locality(a, b),
        (None, None) => true,
        _ => false,
    }
}

/// A peer can advertise only the rank subset that actually owns each kind.
/// Check descriptors once at registration, outside the placement loop.
pub fn valid_transfer_inventory(r: &Registration) -> bool {
    let world = r.identity.world_size;
    world != 0
        && r.kv_kinds.len() <= 64
        && r.kv_kinds.iter().enumerate().all(|(i, k)| {
            usize::from(k.id.0) == i
                && k.validate().is_ok()
                && k.ranks.iter().all(|rank| {
                    rank.rank < world
                        && !rank.dtype.trim().is_empty()
                        && !rank.packing.trim().is_empty()
                        && rank.part_ids.len() == rank.parts.len()
                })
        })
}

/// Route for a complete state transfer, without granting access to any bytes.
pub fn copy_route(a: &Registration, b: &Registration) -> bool {
    valid_transfer_inventory(a) && valid_transfer_inventory(b) && inventory_route(a, b)
}

fn inventory_route(a: &Registration, b: &Registration) -> bool {
    if !locality(&a.identity, &b.identity)
        || a.cache.authority == CacheAuthority::Private
        || b.cache.authority == CacheAuthority::Private
        || a.movement.kind != b.movement.kind
    {
        return false;
    }
    let topology = |r: &Registration| {
        (
            r.identity.tp_size,
            r.identity.pp_size,
            r.identity.world_size,
        )
    };
    let same_topology = topology(a) == topology(b);
    match &a.movement.kind {
        MovementKind::None => false,
        // An opaque connector has no per-kind conversion declarations.
        MovementKind::NativeConnector { name } => {
            same_topology
                && !name.is_empty()
                && a.cache.authority == CacheAuthority::Leased
                && b.cache.authority == CacheAuthority::Leased
        }
        MovementKind::Fabric => {
            if let (ExecutionSpec::Step(x), ExecutionSpec::Step(y)) = (&a.execution, &b.execution)
                && x.page_tokens != y.page_tokens
            {
                return false;
            }
            !a.kv_kinds.is_empty()
                && a.kv_kinds.len() == b.kv_kinds.len()
                && a.kv_kinds.iter().zip(&b.kv_kinds).all(|(src, dst)| {
                    // Across topologies, a rank ordinal alone does not identify a
                    // semantic shard. A named layout or replication must attest it.
                    (same_topology || src.is_replicated() || !src.schema.layout.is_empty())
                        && src.can_transfer_to(dst)
                })
        }
    }
}

pub fn continuation(a: &Registration, b: &Registration) -> bool {
    valid_transfer_inventory(a) && valid_transfer_inventory(b) && registered_continuation(a, b)
}

/// Compare all facts consulted by [registered_continuation]. Device UUIDs,
/// strides, capacities and capture sets do not change the directed edges.
pub fn same_route_class(a: &Registration, b: &Registration) -> bool {
    a.identity == b.identity
        && a.cache == b.cache
        && a.movement == b.movement
        && a.roles == b.roles
        && a.generation == b.generation
        && match (&a.execution, &b.execution) {
            (ExecutionSpec::Step(x), ExecutionSpec::Step(y)) => x.page_tokens == y.page_tokens,
            (ExecutionSpec::Request(x), ExecutionSpec::Request(y)) => x.resume == y.resume,
            _ => false,
        }
        && a.kv_kinds.len() == b.kv_kinds.len()
        && a.kv_kinds
            .iter()
            .zip(&b.kv_kinds)
            .all(|(x, y)| x.schema == y.schema && x.can_direct_copy_to(y))
}

/// Both inventories must have passed [valid_transfer_inventory] at publication.
/// The directed comparison is allocation-free, even for model-defined layouts.
pub fn registered_continuation(a: &Registration, b: &Registration) -> bool {
    a.roles.contains(&ExecutionRole::Produce)
        && b.roles.contains(&ExecutionRole::Consume)
        && a.cache.supports_handoff
        && b.cache.supports_handoff
        && a.movement.live_handoff
        && b.movement.live_handoff
        && a.identity.handoff_fingerprint.len() == 32
        && a.identity.handoff_fingerprint == b.identity.handoff_fingerprint
        && !a.generation.rng_algo.is_empty()
        && a.generation == b.generation
        && match &b.execution {
            ExecutionSpec::Request(req) => {
                req.resume == ResumeSupport::ExactContinuation && b.generation.exact_resume
            }
            ExecutionSpec::Step(_) => true,
        }
        && inventory_route(a, b)
}

pub fn capacity(r: &Registration) -> u32 {
    r.limits.max_active_requests.min(match &r.execution {
        ExecutionSpec::Request(x) => {
            let seats = x.max_active.saturating_add(x.max_queued);
            if matches!(r.movement.kind, MovementKind::NativeConnector { .. }) {
                seats
                    .min(r.limits.max_transfer_grants)
                    .min(r.limits.max_unretired_tickets)
            } else {
                seats
            }
        }
        ExecutionSpec::Step(x) => x.max_members,
    })
}

type EdgeKey = (String, String, u32, CacheMedium, [u8; 32]);
type Edge = (Option<[u8; 32]>, u32, Instant);

/// Each hint represents one edge of an authenticated chain. An eviction or
/// missing ancestor breaks traversal even when a descendant is still present.
#[derive(Default)]
pub struct Observations {
    feed: Option<(u64, u64)>,
    edges: HashMap<EdgeKey, Edge>,
}
impl Observations {
    const MAX: usize = 16384;
    pub fn apply(&mut self, e: &CacheEvent, now: Instant) -> bool {
        let next = (e.feed_incarnation, e.sequence);
        if self.feed.is_some_and(|f| next <= f) {
            return false;
        }
        let gap = self
            .feed
            .is_some_and(|(inc, n)| inc != next.0 || n.checked_add(1) != Some(next.1));
        self.feed = Some(next);
        if gap || e.gap_reset || e.kind == CacheEventKind::Reset {
            self.edges.clear();
            return false;
        }
        if e.scope.len() > 256
            || e.key_space.len() > 256
            || e.block_keys.len() > Self::MAX.saturating_sub(self.edges.len())
        {
            self.edges.clear();
            return false;
        }
        let key = |k| {
            (
                e.scope.clone(),
                e.key_space.clone(),
                e.group_id,
                e.medium,
                k,
            )
        };
        let mut parent = e.parent_key;
        let mut depth = e.depth;
        if depth.checked_add(e.block_keys.len() as u32).is_none() {
            return false;
        }
        if e.kind == CacheEventKind::Store
            && !match parent {
                None => depth == 0,
                Some(k) => self
                    .edges
                    .get(&key(k))
                    .is_some_and(|(_, d, _)| d.checked_add(1) == Some(depth)),
            }
        {
            return false;
        }
        for &block in &e.block_keys {
            if e.kind == CacheEventKind::Remove {
                self.edges.remove(&key(block));
                continue;
            }
            if self
                .edges
                .get(&key(block))
                .is_some_and(|&(p, d, _)| p != parent || d != depth)
            {
                self.edges.clear();
                return false;
            }
            self.edges.insert(key(block), (parent, depth, now));
            parent = Some(block);
            depth += 1;
        }
        true
    }
    pub fn predict(
        &self,
        scope: &str,
        space: &str,
        groups: &[u32],
        medium: CacheMedium,
        keys: &[[u8; 32]],
        now: Instant,
    ) -> usize {
        if groups.is_empty() || !space.starts_with("keel.page.v1/") {
            return 0;
        }
        keys.iter()
            .enumerate()
            .take_while(|&(i, k)| {
                groups.iter().all(|&g| {
                    self.edges
                        .get(&(scope.into(), space.into(), g, medium, *k))
                        .is_some_and(|&(p, d, t)| {
                            p == i.checked_sub(1).map(|j| keys[j])
                                && d as usize == i
                                && now.saturating_duration_since(t) < Duration::from_secs(60)
                        })
                })
            })
            .count()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prefix::{CacheDomain, KeySalt, MediaInput, page_keys};
    fn event(seq: u64, group: u32) -> CacheEvent {
        CacheEvent {
            feed_incarnation: 2,
            sequence: seq,
            kind: CacheEventKind::Store,
            medium: CacheMedium::Device,
            gap_reset: false,
            group_id: group,
            depth: 0,
            parent_key: None,
            scope: "red".into(),
            key_space: "keel.page.v1/mock/4".into(),
            block_keys: vec![[1; 32], [2; 32]],
            ext: vec![],
        }
    }
    #[test]
    fn gaps_resets_expiry_and_group_coverage() {
        let now = Instant::now();
        let mut hints = Observations::default();
        let mut e = event(1, 0);
        let hit = |index: &Observations, e: &CacheEvent, at| {
            index.predict(&e.scope, &e.key_space, &[0, 1], e.medium, &e.block_keys, at)
        };
        assert!(hints.apply(&e, now));
        assert_eq!(hit(&hints, &e, now), 0);
        assert!(hints.apply(&event(2, 1), now));
        assert_eq!(hit(&hints, &e, now), 2);
        assert_eq!(hit(&hints, &e, now + Duration::from_secs(60)), 0);
        assert_eq!(
            hit(
                &hints,
                &CacheEvent {
                    scope: "blue".into(),
                    ..e.clone()
                },
                now
            ),
            0
        );
        assert_eq!(
            hit(
                &hints,
                &CacheEvent {
                    key_space: "native".into(),
                    ..e.clone()
                },
                now
            ),
            0
        );
        assert_eq!(
            hit(
                &hints,
                &CacheEvent {
                    medium: CacheMedium::Host,
                    ..e.clone()
                },
                now
            ),
            0
        );
        let remove = CacheEvent {
            kind: CacheEventKind::Remove,
            block_keys: vec![[2; 32]],
            ..event(3, 1)
        };
        assert!(hints.apply(&remove, now));
        assert_eq!(hit(&hints, &e, now), 1);
        assert!(!hints.apply(&event(5, 0), now));
        assert!(!hints.apply(&event(4, 1), now));
        assert_eq!(hit(&hints, &e, now), 0);
        e.sequence = 6;
        assert!(!hints.apply(
            &CacheEvent {
                parent_key: Some([8; 32]),
                depth: 1,
                ..e.clone()
            },
            now
        ));
        assert!(hints.apply(&event(7, 0), now));
        assert!(hints.apply(&event(8, 1), now));
        assert!(!hints.apply(
            &CacheEvent {
                kind: CacheEventKind::Reset,
                ..event(9, 1)
            },
            now
        ));
        assert_eq!(hit(&hints, &e, now), 0);
        assert!(!hints.apply(
            &CacheEvent {
                feed_incarnation: 1,
                ..event(10, 0)
            },
            now
        ));
        assert!(!hints.apply(
            &CacheEvent {
                block_keys: vec![[7; 32]; Observations::MAX + 1],
                ..event(10, 1)
            },
            now
        ));
    }

    #[test]
    fn locality_binds_artifacts_and_their_spans() {
        let domain = CacheDomain {
            cache_compat: 1,
            page_tokens: 4,
            kinds: vec![],
        };
        let derive = |start, hash| {
            let mut keys = vec![];
            page_keys(
                &KeySalt::new(&domain, b"scope"),
                &[9; 12],
                &[MediaInput {
                    span: (start, 7),
                    digest: [hash; 16],
                }],
                &mut keys,
            );
            keys
        };
        let a = derive(5, 1);
        for b in [derive(4, 1), derive(5, 2)] {
            assert_eq!(a[0], b[0]);
            assert_ne!(a[1], b[1]);
            assert_ne!(a[2], b[2]);
        }
    }
}
