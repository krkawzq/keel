//! Fixed configuration image. The owner gates writes before export and
//! restores the endpoint's tuning stamps separately from this settings view.
use super::*;

const VERSION: u8 = 1;
const MAX_VIEW: usize = 4 << 20;

// Model options and generation controls have a deployment-specific JSON
// schema. Borrow the encoded views so lengths are checked before decoding.
#[derive(Serialize, Deserialize)]
struct Image<'a> {
    version: u8,
    revision: u64,
    current: &'a [u8],
    startup: &'a [u8],
    #[serde(borrow)]
    previous: Option<&'a [u8]>,
}

impl<'a> Image<'a> {
    fn decode(bytes: &'a [u8]) -> Result<Self, String> {
        let (image, rest) = postcard::take_from_bytes::<Self>(bytes)
            .map_err(|_| "invalid live configuration image")?;
        if !rest.is_empty() || image.version != VERSION {
            return Err("unsupported live configuration encoding".into());
        }
        if [image.current, image.startup]
            .into_iter()
            .chain(image.previous)
            .any(|v| v.is_empty() || v.len() > MAX_VIEW)
        {
            return Err("invalid live configuration view size".into());
        }
        if (image.revision == 0) != image.previous.is_none()
            || (image.revision == 0 && image.current != image.startup)
            || (image.revision == 1 && image.previous != Some(image.startup))
            || image.previous == Some(image.current)
        {
            return Err("inconsistent live configuration history".into());
        }
        Ok(image)
    }
}

impl<D: Deployment> Live<D> {
    pub(in crate::serving) fn migration_export(&self) -> Result<Vec<u8>, String> {
        let (revision, current, startup, previous) = {
            let state = self.state.read();
            (
                state.revision,
                state.current.clone(),
                state.startup.clone(),
                state.previous.clone(),
            )
        };
        let current = current.migration_view()?;
        let startup = startup.migration_view()?;
        let previous = previous
            .as_deref()
            .map(Settings::migration_view)
            .transpose()?;
        postcard::to_stdvec(&Image {
            version: VERSION,
            revision,
            current: &current,
            startup: &startup,
            previous: previous.as_deref(),
        })
        .map_err(|_| "cannot encode live configuration image".into())
    }

    /// Only called on a private, unused router before installing its topology.
    /// Discard the shadow if any section fails to import.
    pub(in crate::serving) fn migration_import(
        &self,
        source: &mut RouterSource<QosPolicy>,
        data: &[u8],
    ) -> Result<(), String> {
        let image = Image::decode(data)?;
        let router = source.inner().router();
        let local = {
            let state = self.state.read();
            // Only a fresh owner shares a single startup and current Arc.
            // Even a revision-zero import installs two distinct images.
            if state.revision != 0
                || state.previous.is_some()
                || !Arc::ptr_eq(&state.current, &state.startup)
                || router.active_count() != 0
                || router.prefill_queue_len() != 0
                || router.decode_queue_len() != 0
                || router.cluster().all_nodes().next().is_some()
            {
                return Err("live configuration requires a fresh migration target".into());
            }
            state.current.clone()
        };

        // Check every candidate before touching any local runtime handle.
        let restore = |view| -> Result<_, String> {
            let settings = local.migration_restore(view)?;
            let plan = self
                .prepare(&local, &settings)
                .map_err(|_| "incompatible live configuration")?;
            Ok((Arc::new(settings), plan))
        };
        let startup = restore(image.startup)?.0;
        let previous = image
            .previous
            .map(|v| restore(v).map(|(s, _)| s))
            .transpose()?;
        let (current, plan) = restore(image.current)?;
        if let Some(planner) = plan.routing.as_ref().and_then(|r| r.planner.as_ref()) {
            router
                .validate_resource_policy(planner)
                .map_err(|_| "incompatible live resource policy")?;
        }
        self.install(source, &local, &current, plan, None)
            .map_err(|_| "cannot install live configuration")?;
        *self.state.write() = State {
            revision: image.revision,
            current,
            previous,
            startup,
        };
        Ok(())
    }
}

impl<D: Deployment> Settings<D> {
    fn migration_view(&self) -> Result<Vec<u8>, String> {
        let mut value = self.view().map_err(|_| "invalid live configuration")?;
        value.sort_all_objects();
        let bytes = serde_json::to_vec(&value).map_err(|_| "cannot encode live configuration")?;
        if bytes.len() > MAX_VIEW {
            return Err("live configuration view exceeds migration limit".into());
        }
        Ok(bytes)
    }

    fn migration_restore(&self, bytes: &[u8]) -> Result<Self, String> {
        // A full image replaces named maps, whereas an admin patch merges
        // entries. Express removals explicitly and check the exact result.
        fn removals(local: &Value, incoming: &mut Value) {
            if let (Value::Object(local), Value::Object(incoming)) = (local, incoming) {
                for (key, old) in local {
                    removals(old, incoming.entry(key).or_insert(Value::Null));
                }
            }
        }
        let mut patch: Value =
            serde_json::from_slice(bytes).map_err(|_| "invalid live configuration JSON")?;
        removals(
            &self.view().map_err(|_| "invalid local configuration")?,
            &mut patch,
        );
        let restored = self
            .patch(&patch)
            .map_err(|_| "incompatible configuration schema")?;
        if restored.migration_view()? != bytes {
            return Err("noncanonical or incomplete live configuration".into());
        }
        Ok(restored)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hooks::{LocalHooks, ServiceRole};
    use crate::serving::tests::Fixture;
    use keel_runtime::{LoopConfig, LoopId, Runtime};

    fn master(runtime: &Runtime, cfg: MasterConfig<Fixture>) -> (SourceHandle, Arc<Live<Fixture>>) {
        let link = Link::new_runtime(LinkConfig::default()).unwrap();
        let ep = link.endpoint("router", EndpointOpts::default()).unwrap();
        let router = Routing::prepare(&cfg).unwrap().build(&cfg).unwrap();
        let hooks = LocalHooks::new(
            ServiceRole::Master,
            &[],
            Duration::from_secs(1),
            Duration::ZERO,
            Arc::default(),
            |_| unreachable!(),
        )
        .unwrap();
        let (handle, _, live) = attach(
            &runtime.loop_handle(LoopId(1)),
            RouterEndpoint::new(router, link, ep),
            false,
            &cfg,
            Default::default(),
            Arc::default(),
            Arc::new(hooks),
        )
        .unwrap();
        (handle, Arc::new(live))
    }

    fn import(live: &Arc<Live<Fixture>>, data: Vec<u8>) -> Result<(), String> {
        let (tx, rx) = std_mpsc::channel();
        let owner = live.clone();
        live.sender
            .try_send(Box::new(move |source| {
                tx.send(owner.migration_import(source, &data)).unwrap();
            }))
            .unwrap();
        live.wake.wake_by_ref();
        rx.recv_timeout(Duration::from_secs(5)).unwrap()
    }

    #[test]
    fn saturated_admin_cannot_starve_handoff_and_expired_work_never_runs() {
        let rt = Runtime::builder()
            .add_loop(LoopConfig::current("admin"))
            .add_loop(LoopConfig::thread("router"))
            .build()
            .unwrap();
        let mut cfg = MasterConfig::<Fixture>::default();
        cfg.gateway.with_preprocess = false;
        let (_handle, owner) = master(&rt, cfg);
        let (entered, blocked) = std_mpsc::channel();
        let (resume, wait) = std_mpsc::channel();
        owner
            .sender
            .try_send(Box::new(move |_| {
                entered.send(()).unwrap();
                wait.recv_timeout(Duration::from_secs(3)).unwrap();
            }))
            .unwrap();
        owner.wake.wake_by_ref();
        blocked.recv_timeout(Duration::from_secs(3)).unwrap();
        let writes = Arc::new(AtomicU64::new(0));
        let (finished, acked) = std_mpsc::channel();
        for _ in 0..8 {
            let writes = writes.clone();
            let finished = finished.clone();
            owner
                .sender
                .try_send(Box::new(move |_| {
                    writes.fetch_add(1, Ordering::AcqRel);
                    finished.send(()).unwrap();
                }))
                .unwrap();
        }
        assert!(owner.sender.try_send(Box::new(|_| {})).is_err());
        let late = Arc::new(AtomicBool::new(false));
        let flag = late.clone();
        let result =
            owner.migration_call_until(Instant::now() + Duration::from_millis(25), move |_, _| {
                flag.store(true, Ordering::Release);
                Ok(())
            });
        assert_eq!(
            result.unwrap_err(),
            "router handoff expired before dispatch"
        );
        let (seen, report) = std_mpsc::channel();
        let ops = writes.clone();
        owner
            .handoff_tx
            .try_send(Box::new(move |_| {
                seen.send(ops.load(Ordering::Acquire)).unwrap();
            }))
            .unwrap();
        resume.send(()).unwrap();
        owner.wake.wake_by_ref();
        assert!(report.recv_timeout(Duration::from_secs(3)).unwrap() <= 1);
        for _ in 0..8 {
            acked.recv_timeout(Duration::from_secs(3)).unwrap();
        }
        assert!(!late.load(Ordering::Acquire));
        assert_eq!(owner.migration_call(|_, _| Ok(42)).unwrap(), 42);
    }

    #[test]
    fn migrated_settings_drive_admin_writes_rollback_and_reset() {
        let rt = Runtime::builder()
            .add_loop(LoopConfig::current("admin"))
            .add_loop(LoopConfig::thread("router"))
            .build()
            .unwrap();
        let request = |live: &Arc<Live<Fixture>>, method, action, body: Value| {
            let bytes = serde_json::to_vec(&body).unwrap();
            rt.block_on(LoopId(0), live.clone().request(method, action, &bytes))
                .unwrap()
        };
        let mut a = MasterConfig::<Fixture>::default();
        a.gateway.with_preprocess = false;
        a.cluster.drain_timeout_secs = 9;
        let mut b = a.clone();
        b.cluster.drain_timeout_secs = 15;
        b.cluster.admin_bind = "127.0.0.1:18081".into();
        b.gateway.gateway_id = 7;
        b.gateway.bind = "127.0.0.1:18082".into();
        b.model.model_path = Some("/private/b".into());
        let (_a, a) = master(&rt, a);
        let (_b, b) = master(&rt, b);
        for (revision, timeout) in [(0, 7), (1, 5)] {
            let response = request(
                &a,
                "PATCH",
                "",
                json!({
                    "expected_revision": revision,
                    "changes": {
                        "cluster":{"drain_timeout_secs":timeout},
                        "router":{"qos":{"groups":[{"tier":"priority"}]}},
                        "gateway":{"default_tier":"priority"},
                        "gateway_timeouts":{"router_ms":timeout * 1000},
                        "node_overrides":{"node-a":{"heartbeat_ms":350}},
                        "http":{"max_connections":123},
                        "input":{"max_context_length":4096},
                        "polling":{"tick_ms":timeout}
                    }
                }),
            );
            assert_eq!(response.0, 200, "{response:?}");
        }
        let data = a.migration_export().unwrap();
        let mut image = Image::decode(&data).unwrap();
        let mut previous: Value = serde_json::from_slice(image.previous.unwrap()).unwrap();
        previous["polling"]["tick_ms"] = json!(0);
        let invalid = serde_json::to_vec(&previous).unwrap();
        image.previous = Some(&invalid);
        let initial = b.migration_export().unwrap();
        assert!(import(&b, postcard::to_stdvec(&image).unwrap()).is_err());
        assert_eq!(b.migration_export().unwrap(), initial);
        import(&b, data.clone()).unwrap();
        assert_eq!(b.migration_export().unwrap(), data);
        assert!(import(&b, data).is_err());
        assert_eq!(b.timeouts.read().router_ms, 5000);
        assert_eq!(b.tier.read().as_str(), "priority");
        assert_eq!(b.drain_timeout(), Duration::from_secs(5));
        assert_eq!(
            request(&b, "POST", "/reset", json!({"expected_revision":0})).0,
            409
        );
        for (action, revision, timeout) in [("/rollback", 2, 7), ("/reset", 3, 9)] {
            let response = request(&b, "POST", action, json!({"expected_revision":revision}));
            assert_eq!(response.0, 200, "{response:?}");
            assert_eq!(response.1["revision"], revision + 1);
            assert_eq!(b.drain_timeout(), Duration::from_secs(timeout));
            let state = b.state.read();
            let cfg = &state.current.cfg;
            assert_eq!(cfg.cluster.admin_bind, "127.0.0.1:18081");
            assert_eq!(cfg.gateway.gateway_id, 7);
            assert_eq!(b.tier.read().as_str(), cfg.gateway.default_tier);
            assert_eq!(cfg.gateway.bind, "127.0.0.1:18082");
            assert_eq!(
                cfg.model.model_path.as_deref(),
                Some(Path::new("/private/b"))
            );
        }
    }

    #[test]
    fn complete_images_replace_named_entries_and_reject_private_keys() {
        let settings = Settings::new(MasterConfig::<Fixture>::default());
        let local = settings
            .patch(&json!({"roles":{"nodes":{"local-only":{}}}}))
            .unwrap();
        let image = settings.migration_view().unwrap();
        let restored = local.migration_restore(&image).unwrap();
        assert!(restored.cfg.roles.nodes.is_empty());
        let mut invalid = settings.view().unwrap();
        invalid["gateway"]["gateway_id"] = json!(5);
        assert!(
            local
                .migration_restore(&serde_json::to_vec(&invalid).unwrap())
                .is_err()
        );
    }

    #[test]
    fn invalid_envelopes_and_inconsistent_history_fail_before_installation() {
        let image = b"{}";
        let mut config = Image {
            version: VERSION,
            revision: 0,
            current: image,
            startup: image,
            previous: None,
        };
        let mut bytes = postcard::to_stdvec(&config).unwrap();
        assert!(Image::decode(&bytes).is_ok());
        let rejected = |config: &Image| {
            assert!(Image::decode(&postcard::to_stdvec(config).unwrap()).is_err());
        };
        config.version += 1;
        rejected(&config);
        config.version = VERSION;
        config.revision = 1;
        rejected(&config);
        config.previous = Some(image);
        rejected(&config);
        let oversized = vec![0u8; MAX_VIEW + 1];
        config.current = &oversized;
        rejected(&config);
        bytes.push(0);
        assert!(Image::decode(&bytes).is_err());
    }

    #[test]
    fn runtime_toggle_of_prefill_share_barrier_updates_and_migrates() {
        let rt = Runtime::builder()
            .add_loop(LoopConfig::current("admin"))
            .add_loop(LoopConfig::thread("router"))
            .build()
            .unwrap();
        let request = |live: &Arc<Live<Fixture>>, method, action, body: Value| {
            let bytes = serde_json::to_vec(&body).unwrap();
            rt.block_on(LoopId(0), live.clone().request(method, action, &bytes))
                .unwrap()
        };
        let mut a = MasterConfig::<Fixture>::default();
        a.gateway.with_preprocess = false;
        a.gateway.default_tier = "fast".into();
        a.router.qos.scheduling.groups = vec![
            keel_qos::GroupConfig {
                tier: "fast".into(),
                priority: 20,
                prefill: keel_qos::PrefillConfig { share: 3 },
                ..Default::default()
            },
            keel_qos::GroupConfig {
                tier: "standard".into(),
                priority: 10,
                prefill: keel_qos::PrefillConfig { share: 1 },
                ..Default::default()
            },
        ];
        let b = a.clone();
        let (_a, a) = master(&rt, a);
        let (_b, b) = master(&rt, b);

        let initial = request(&a, "GET", "", json!({}));
        assert_eq!(initial.0, 200);
        assert_eq!(
            initial.1["config"]["router"]["qos"]["prefill_share_barrier"],
            true
        );

        let off = request(
            &a,
            "PATCH",
            "",
            json!({
                "expected_revision": 0,
                "changes": {"router": {"qos": {"prefill_share_barrier": false}}}
            }),
        );
        assert_eq!(off.0, 200, "{off:?}");
        assert_eq!(off.1["applied"], true);
        assert_eq!(
            off.1["changed"],
            json!(["router.qos.prefill_share_barrier"])
        );

        // Migrate with barrier disabled, verify view and rollback back to true.
        let image = a.migration_export().unwrap();
        import(&b, image).unwrap();
        let migrated = request(&b, "GET", "", json!({}));
        assert_eq!(
            migrated.1["config"]["router"]["qos"]["prefill_share_barrier"],
            false
        );

        let rolled = request(&b, "POST", "/rollback", json!({"expected_revision": 1}));
        assert_eq!(rolled.0, 200, "{rolled:?}");
        let restored = request(&b, "GET", "", json!({}));
        assert_eq!(
            restored.1["config"]["router"]["qos"]["prefill_share_barrier"],
            true
        );
    }
}
