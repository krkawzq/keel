//! Transactional startup of local replicas with negotiated cache partitions.
use crate::ManagedReplicaSpec;
use keel_engine::{Domain, LocalCache};
use keel_engine_protocol::{Capabilities, client::inherit_startup_cancel};
use std::{collections::HashSet, sync::Arc};

pub struct ReplicaGroup {
    pub specs: Vec<ManagedReplicaSpec>,
    pub caches: CachePartitions,
}

#[derive(Clone)]
struct Partition {
    cache: Arc<LocalCache>,
    members: Vec<Capabilities>,
}

/// Bind-time cache selection. A hit can originate at any member, so membership
/// requires a direct, bidirectional prefix route with every existing member.
#[derive(Clone, Default)]
pub struct CachePartitions {
    partitions: Vec<Partition>,
}

impl CachePartitions {
    /// Compare both the negotiated contracts and the directories that own
    /// tentative allocations. Equal geometry alone cannot establish ownership.
    pub fn same_bindings(&self, other: &Self) -> bool {
        self.partitions.len() == other.partitions.len()
            && self
                .partitions
                .iter()
                .zip(&other.partitions)
                .all(|(a, b)| Arc::ptr_eq(&a.cache, &b.cache) && a.members == b.members)
    }

    pub fn resolve(&mut self, caps: &Capabilities) -> Arc<LocalCache> {
        for p in &mut self.partitions {
            if p.members
                .iter()
                .all(|peer| peer.prefix_compatible(caps) && caps.prefix_compatible(peer))
            {
                p.members.push(caps.clone());
                return p.cache.clone();
            }
        }
        let cache = Arc::new(LocalCache::new(Domain::of(caps)));
        self.partitions.push(Partition {
            cache: cache.clone(),
            members: vec![caps.clone()],
        });
        cache
    }

    /// Validate a custom bind or replacement before exposing its workspace.
    pub fn owns(&self, spec: &ManagedReplicaSpec) -> bool {
        self.partitions.iter().any(|p| {
            let bound = spec.replica.capabilities();
            // The adapter may install execution policy after selecting the
            // session. Only the negotiated cache contract fixes its partition.
            spec.replica.uses_cache(p.cache.as_ref())
                && p.members.iter().any(|m| {
                    m.model_id == bound.model_id
                        && m.vocab_size == bound.vocab_size
                        && m.prefix_tag() == bound.prefix_tag()
                        && m.handoff_tag() == bound.handoff_tag()
                        && m.page_tokens == bound.page_tokens
                        && m.kv_kinds == bound.kv_kinds
                })
        })
    }

    /// At most one physical pool hierarchy per logical domain. The cluster
    /// directory checks directed reachability from each individual workspace.
    pub fn domains(&self) -> impl Iterator<Item = (&LocalCache, &Capabilities)> {
        let mut seen = HashSet::new();
        self.partitions.iter().filter_map(move |p| {
            let caps = &p.members[0];
            seen.insert(Domain::of(caps))
                .then_some((p.cache.as_ref(), caps))
        })
    }

    pub fn preprocess_domain(&self) -> Option<Domain> {
        let mut domains = self.domains();
        let first = domains.next()?;
        domains.next().is_none().then(|| Domain::of(first.1))
    }

    pub fn validate_shared_staging(&self) -> Result<(), String> {
        for (_, caps) in self.domains() {
            let domain = Domain::of(caps);
            if self.partitions.iter().flat_map(|p| &p.members).any(|peer| {
                Domain::of(peer) == domain
                    && (!caps.compatible_geometry(peer)
                        || caps
                            .kv_kinds
                            .iter()
                            .any(|k| caps.span_spec(k.id) != peer.span_spec(k.id)))
            }) {
                return Err("shared handoff staging and frontier pools require uniform geometry within each cache domain".into());
            }
        }
        Ok(())
    }
}

impl ReplicaGroup {
    fn validate_names<T>(plans: &[T], endpoint: &impl Fn(&T) -> &str) -> Result<(), String> {
        if plans.is_empty() {
            return Err("no replicas launched".into());
        }
        let mut names = HashSet::new();
        for p in plans {
            let name = endpoint(p).trim();
            if name.is_empty() || !names.insert(name) {
                return Err(format!("empty or duplicate replica endpoint {name:?}"));
            }
        }
        Ok(())
    }

    /// Resolve the cache after negotiating the session, before allocating its workspace.
    pub fn launch<T>(
        plans: &[T],
        endpoint: impl Fn(&T) -> &str,
        mut launch: impl FnMut(&T, &mut CachePartitions) -> Result<ManagedReplicaSpec, String>,
    ) -> Result<Self, String> {
        Self::validate_names(plans, &endpoint)?;
        let mut specs: Vec<ManagedReplicaSpec> = Vec::with_capacity(plans.len());
        let mut caches = CachePartitions::default();
        for plan in plans {
            let name = endpoint(plan);
            let member = launch(plan, &mut caches).and_then(|mut spec| {
                if spec.ep_name != name || !caches.owns(&spec) {
                    spec.replica.shutdown(false);
                    return Err("inconsistent endpoint, cache or prefix layout".into());
                }
                Ok(spec)
            });
            match member {
                Ok(spec) => specs.push(spec),
                Err(err) => {
                    for spec in specs.iter_mut().rev() {
                        spec.replica.shutdown(false);
                    }
                    return Err(format!("launch {name} replica: {err}"));
                }
            }
        }
        Ok(Self { specs, caches })
    }

    /// Spawn all processes first, then partition the negotiated sessions and
    /// bind their workspaces concurrently. Both phases complete before publication.
    pub fn launch_parallel<T: Sync, P: Send>(
        plans: &[T],
        endpoint: impl Fn(&T) -> &str + Sync,
        spawn_one: impl Fn(&T) -> Result<(P, Capabilities), String> + Sync,
        bind_one: impl Fn(P, Arc<LocalCache>) -> Result<ManagedReplicaSpec, String> + Sync,
        abort_spawned: impl Fn(P) + Sync,
    ) -> Result<Self, String> {
        Self::launch_parallel_with_partitions(
            plans,
            endpoint,
            spawn_one,
            |p, cache, _| bind_one(p, cache),
            abort_spawned,
            |_| {},
        )
    }

    /// Notify the host once every workspace has been materialized. Each binder
    /// signals once before Prepare or drops its sender to skip early allocation.
    /// A binder must never retain its sender in the returned replica.
    pub fn launch_parallel_with_partitions<T: Sync, P: Send>(
        plans: &[T],
        endpoint: impl Fn(&T) -> &str + Sync,
        spawn_one: impl Fn(&T) -> Result<(P, Capabilities), String> + Sync,
        bind_one: impl Fn(
            P,
            Arc<LocalCache>,
            std::sync::mpsc::Sender<()>,
        ) -> Result<ManagedReplicaSpec, String>
        + Sync,
        abort_spawned: impl Fn(P) + Sync,
        negotiated: impl FnOnce(&CachePartitions),
    ) -> Result<Self, String> {
        Self::validate_names(plans, &endpoint)?;

        // Phase 1: spawn all engine slaves concurrently.
        let spawned_results: Vec<Result<(P, Capabilities), String>> = if plans.len() == 1 {
            vec![
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| spawn_one(&plans[0])))
                    .unwrap_or_else(|_| Err("replica spawn thread panicked".into())),
            ]
        } else {
            let spawn_ref = &spawn_one;
            std::thread::scope(|s| {
                let handles: Vec<_> = plans
                    .iter()
                    .map(|p| s.spawn(inherit_startup_cancel(move || spawn_ref(p))))
                    .collect();
                handles
                    .into_iter()
                    .map(|h| {
                        h.join()
                            .unwrap_or_else(|_| Err("replica spawn thread panicked".into()))
                    })
                    .collect()
            })
        };

        let mut spawned: Vec<Option<(P, Capabilities)>> = Vec::with_capacity(plans.len());
        let mut first_err: Option<(String, String)> = None;
        for (plan, res) in plans.iter().zip(spawned_results) {
            match res {
                Ok(pair) => spawned.push(Some(pair)),
                Err(err) => {
                    if first_err.is_none() {
                        first_err = Some((endpoint(plan).to_owned(), err));
                    }
                    spawned.push(None);
                }
            }
        }
        if let Some((name, err)) = first_err {
            for item in spawned.into_iter().flatten() {
                abort_spawned(item.0);
            }
            return Err(format!("launch {name} replica: {err}"));
        }

        let mut caches = CachePartitions::default();
        let ready_spawned: Vec<_> = spawned
            .into_iter()
            .flatten()
            .map(|(p, caps)| (p, caches.resolve(&caps)))
            .collect();
        // Bindings and initial device opens must not queue behind the long
        // host registration calls. Prepare itself can overlap tier allocation.
        let bound_results = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(plans.len());
            let mut signals = Vec::with_capacity(plans.len());
            let bind = &bind_one;
            for (p, cache) in ready_spawned {
                let (tx, rx) = std::sync::mpsc::channel();
                signals.push(rx);
                handles.push(scope.spawn(inherit_startup_cancel(move || bind(p, cache, tx))));
            }
            if signals.into_iter().all(|rx| rx.recv().is_ok()) {
                negotiated(&caches);
            }
            handles
                .into_iter()
                .map(|h| {
                    h.join()
                        .unwrap_or_else(|_| Err("replica bind thread panicked".into()))
                })
                .collect::<Vec<_>>()
        });

        let mut specs: Vec<ManagedReplicaSpec> = Vec::with_capacity(plans.len());
        let mut bind_err: Option<(String, String)> = None;
        for (plan, res) in plans.iter().zip(bound_results) {
            let name = endpoint(plan);
            match res {
                Ok(mut spec) => {
                    if spec.ep_name != name || !caches.owns(&spec) {
                        spec.replica.shutdown(false);
                        if bind_err.is_none() {
                            bind_err = Some((
                                name.to_owned(),
                                "inconsistent endpoint, cache or prefix layout".into(),
                            ));
                        }
                    } else {
                        specs.push(spec);
                    }
                }
                Err(err) => {
                    if bind_err.is_none() {
                        bind_err = Some((name.to_owned(), err));
                    }
                }
            }
        }
        if let Some((name, err)) = bind_err {
            for spec in specs.iter_mut().rev() {
                spec.replica.shutdown(false);
            }
            return Err(format!("launch {name} replica: {err}"));
        }

        Ok(Self { specs, caches })
    }
}

/// An activated engine with its own scheduler and allocator.
pub struct RequestReplicaSpec {
    pub runtime: Box<dyn keel_engine::ReplicaRuntime>,
    pub ep_name: String,
    pub role: keel_router::ReplicaRole,
    pub tier: Option<keel_router::TierId>,
}

impl crate::NodeMaster {
    pub fn add_request_group(
        &mut self,
        group: Vec<RequestReplicaSpec>,
    ) -> Result<(), crate::NodeError> {
        for r in group {
            self.add_request_runtime(r.ep_name, r.role, r.tier, r.runtime)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use keel_engine_mock::MockConfig;
    use std::sync::Barrier;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn shared_cache_requires_bidirectional_routes_between_every_pair() {
        use keel_engine_protocol::profile::Route;
        let mut partitions = CachePartitions::default();
        let mut caps = MockConfig::default().capabilities();
        let layout = |from: &str, to: &str| Route {
            from: from.into(),
            to: to.into(),
            planner: "mapped".into(),
        };
        caps.kv_kinds[0].schema.layout = "a".into();
        caps.kv_kinds[0].schema.routes = vec![
            layout("a", "b"),
            layout("b", "a"),
            layout("a", "c"),
            layout("c", "a"),
            layout("a", "d"),
        ];
        let a = partitions.resolve(&caps);
        let mut resolve = |name: &str, reverse: bool| {
            let schema = &mut caps.kv_kinds[0].schema;
            schema.layout = name.to_owned();
            schema.routes = vec![layout("a", name)];
            if reverse {
                schema.routes.push(layout(name, "a"));
            }
            partitions.resolve(&caps)
        };
        let b = resolve("b", true);
        let c = resolve("c", true);
        let d = resolve("d", false);
        assert!(Arc::ptr_eq(&a, &b));
        assert!(!Arc::ptr_eq(&a, &c));
        assert!(!Arc::ptr_eq(&a, &d));
        assert!(!Arc::ptr_eq(&c, &d));
        assert_eq!(partitions.domains().count(), 1);
        assert!(partitions.validate_shared_staging().is_err());
    }

    #[test]
    fn single_member_launch_reports_adapter_panics() {
        for fail_bind in [false, true] {
            let err = ReplicaGroup::launch_parallel(
                &["p"],
                |name| name,
                |_| {
                    assert!(fail_bind);
                    Ok(((), MockConfig::default().capabilities()))
                },
                |_, _| panic!("bind"),
                |_| {},
            )
            .err()
            .unwrap();
            assert!(err.contains(if fail_bind {
                "bind thread panicked"
            } else {
                "spawn thread panicked"
            }));
        }
    }

    #[test]
    fn launch_parallel_rejects_empty_and_duplicate_endpoints() {
        let empty: [&str; 0] = [];
        let err = ReplicaGroup::launch_parallel(
            &empty,
            |s| s,
            |_| -> Result<((), Capabilities), String> { unreachable!() },
            |(), _| unreachable!(),
            |()| {},
        )
        .err()
        .unwrap();
        assert!(err.contains("no replicas launched"), "{err}");

        let dup = ["d0", "d0"];
        let err = ReplicaGroup::launch_parallel(
            &dup,
            |s| s,
            |_| -> Result<((), Capabilities), String> { unreachable!() },
            |(), _| unreachable!(),
            |()| {},
        )
        .err()
        .unwrap();
        assert!(err.contains("duplicate"), "{err}");
    }

    #[test]
    fn launch_parallel_spawns_concurrently_and_aborts_peers_on_phase1_error() {
        let plans = ["d0", "d1"];
        let barrier = Barrier::new(2);
        let aborted = AtomicUsize::new(0);
        let err = ReplicaGroup::launch_parallel(
            &plans,
            |s| s,
            |p| {
                // Barrier proves both spawn closures execute concurrently on separate threads.
                barrier.wait();
                if *p == "d1" {
                    return Err("boom".into());
                }
                Ok(((*p).to_owned(), MockConfig::default().capabilities()))
            },
            |_handle, _cache| unreachable!("phase 2 must not run after phase 1 error"),
            |_handle| {
                aborted.fetch_add(1, Ordering::Relaxed);
            },
        )
        .err()
        .unwrap();
        assert!(err.contains("launch d1 replica: boom"), "{err}");
        assert_eq!(aborted.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn both_parallel_launch_phases_observe_the_agents_startup_cancellation() {
        use keel_engine_protocol::{
            EngineClient, OpenError, SpawnConfig, client::with_startup_cancel,
        };
        let cancelled = Arc::new(std::sync::atomic::AtomicBool::new(true));
        let check = || matches!(EngineClient::spawn(SpawnConfig::new(""),false),Err(OpenError::Io(ref e)) if e.kind()==std::io::ErrorKind::ConnectionAborted);
        let hits = AtomicUsize::new(0);
        let failure = with_startup_cancel(cancelled, || {
            ReplicaGroup::launch_parallel(
                &["a", "b"],
                |s| s,
                |_| {
                    hits.fetch_add(usize::from(check()), Ordering::Relaxed);
                    Ok(((), MockConfig::default().capabilities()))
                },
                |_, _| {
                    hits.fetch_add(usize::from(check()), Ordering::Relaxed);
                    Err("cancelled".into())
                },
                |_| {},
            )
        });
        assert!(failure.is_err());
        assert_eq!(hits.load(Ordering::Relaxed), 4);
        assert!(!check());
    }

    #[test]
    fn failed_workspace_does_not_start_tiers_for_a_partial_group() {
        let result = ReplicaGroup::launch_parallel_with_partitions(
            &["p", "d"],
            |s| s,
            |name| Ok((name.to_string(), MockConfig::default().capabilities())),
            |name, _, ready| {
                if name == "p" {
                    ready.send(()).unwrap();
                }
                Err("workspace failed".into())
            },
            |_| panic!("all engines negotiated"),
            |_| panic!("a workspace was never materialized"),
        );
        assert!(result.err().unwrap().contains("workspace failed"));
    }

    #[test]
    fn parallel_bind_receives_one_cache_per_compatible_partition() {
        let plans = ["p", "d", "other"];
        let binds = std::sync::Mutex::new(std::collections::HashMap::new());
        let snapshot = std::sync::OnceLock::new();
        let err = ReplicaGroup::launch_parallel_with_partitions(
            &plans,
            |s| s,
            |p| {
                let cfg = MockConfig {
                    page_tokens: if *p == "other" { 128 } else { 64 },
                    ..Default::default()
                };
                Ok(((*p).to_owned(), cfg.capabilities()))
            },
            |name, cache, ready| {
                binds.lock().unwrap().insert(name, cache);
                ready.send(()).unwrap();
                Err("stop after negotiation".into())
            },
            |_| panic!("spawn succeeded"),
            |partitions| {
                assert_eq!(partitions.domains().count(), 2);
                let bound = binds.lock().unwrap();
                assert_eq!(bound.len(), plans.len());
                for cache in bound.values() {
                    assert!(
                        partitions
                            .domains()
                            .any(|(owner, _)| std::ptr::eq(owner, cache.as_ref()))
                    );
                }
                let copy = partitions.clone();
                assert!(copy.same_bindings(partitions));
                let mut other = CachePartitions::default();
                for p in &partitions.partitions {
                    for member in &p.members {
                        other.resolve(member);
                    }
                }
                assert!(!copy.same_bindings(&other));
                assert!(snapshot.set(copy).is_ok());
            },
        )
        .err()
        .unwrap();
        assert!(err.contains("stop after negotiation"), "{err}");
        let binds = binds.into_inner().unwrap();
        assert!(Arc::ptr_eq(&binds["p"], &binds["d"]));
        assert!(!Arc::ptr_eq(&binds["p"], &binds["other"]));
    }
}
