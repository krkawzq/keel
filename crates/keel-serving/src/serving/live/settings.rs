//! Allowlisted runtime view and recursive updates.
use super::*;
const EDITABLE_SECTIONS: &[&str] = &[
    "cluster",
    "gateway",
    "management",
    "model",
    "roles",
    "router",
];

pub(super) struct Settings<D: Deployment> {
    pub(super) cfg: MasterConfig<D>,
    pub(super) generation: Option<Value>,
    pub(super) http: HttpConfig,
    pub(super) timeouts: keel_gateway::handler::GatewayTimeouts,
    pub(super) input: Input,
    pub(super) budget: RouterBudget,
    pub(super) node: keel_router::wire::NodeTuning,
    pub(super) node_overrides: BTreeMap<String, Value>,
    pub(super) tick_ms: u64,
}
impl<D: Deployment> Settings<D> {
    pub(super) fn new(cfg: MasterConfig<D>) -> Self {
        Self {
            http: HttpConfig {
                trust_traceparent: cfg.gateway.trust_traceparent,
                ..Default::default()
            },
            cfg,
            node_overrides: Default::default(),
            timeouts: Default::default(),
            node: Default::default(),
            generation: D::generation_defaults(None),
            input: Input::default(),
            budget: RouterBudget::default(),
            tick_ms: 5,
        }
    }

    // Deliberately exclude filesystem paths, socket identities and key geometry.
    pub(super) fn view(&self) -> Result<Value, String> {
        let mut cfg = serde_json::to_value(&self.cfg).map_err(|e| e.to_string())?;
        cfg.as_object_mut()
            .ok_or("master configuration must serialize as an object")?
            .retain(|name, _| EDITABLE_SECTIONS.contains(&name.as_str()));
        cfg["cluster"] = json!({"drain_timeout_secs":self.cfg.cluster.drain_timeout_secs});
        cfg["model"].as_object_mut().unwrap().retain(|k, _| {
            k == "startup_timeout_secs"
                || k == "idle_gpu_utilization"
                || D::ASSIGNMENT_OPTIONS.contains(&k.as_str())
        });
        cfg["gateway"].as_object_mut().unwrap().retain(|k, _| {
            matches!(
                k.as_str(),
                "admission"
                    | "chunk_cache"
                    | "chunk_fetch_timeout_ms"
                    | "media_buffer_bytes"
                    | "media_fetch_timeout_ms"
                    | "media_url_text_fallback"
                    | "media_max_images"
                    | "media_max_bytes"
                    | "default_tier"
                    | "preprocess_ep"
            )
        });
        let qos = &mut cfg["router"]["qos"];
        qos.as_object_mut().unwrap().remove("physical");
        let billing = &mut qos["billing"];
        billing.as_object_mut().unwrap().remove("block_tokens");
        billing.as_object_mut().unwrap().remove("snapshot");
        cfg["node"] = json!(self.node);
        cfg["node_overrides"] = json!(self.node_overrides);
        cfg["polling"] = json!({"tick_ms":self.tick_ms,"budget":self.budget});
        if self.cfg.gateway.enabled {
            cfg["gateway_timeouts"] = json!(self.timeouts);
            cfg["http"] = serde_json::to_value(&self.http).map_err(|e| e.to_string())?;
        }
        cfg["input"] = json!(self.input);
        if let Some(value) = &self.generation {
            cfg["generation"] = value.clone();
        }
        Ok(cfg)
    }

    pub(super) fn patch(&self, changes: &Value) -> Result<Self, String> {
        if !changes.is_object() {
            return Err("changes must be an object".into());
        }
        let original = self.view()?;
        // Expand the tier-keyed shorthand against this revision, then run the
        // same strict validation and atomic commit as a complete groups patch.
        let expanded;
        let changes = if let Some(orders) = changes.pointer("/router/qos/preempt_orders") {
            let orders = orders
                .as_object()
                .ok_or("preempt_orders must be a tier map")?;
            let mut patch = changes.clone();
            let qos = patch["router"]["qos"].as_object_mut().unwrap();
            if qos.contains_key("groups") {
                return Err("cannot combine groups and preempt_orders".into());
            }
            qos.remove("preempt_orders");
            let mut groups = original["router"]["qos"]["groups"].clone();
            for (tier, order) in orders {
                let group = groups
                    .as_array_mut()
                    .and_then(|list| list.iter_mut().find(|g| g["tier"] == tier.as_str()))
                    .ok_or_else(|| format!("unknown preemption tier {tier}"))?;
                group["borrowing"]["preempt_order"] = order.clone();
            }
            qos.insert("groups".into(), groups);
            expanded = patch;
            &expanded
        } else {
            changes
        };
        let mut candidate = original.clone();
        merge(&mut candidate, changes, "")?;
        let mut full = serde_json::to_value(&self.cfg).map_err(|e| e.to_string())?;
        for &section in EDITABLE_SECTIONS {
            if let Some(delta) = changes.get(section) {
                merge(&mut full[section], delta, section)?;
            }
        }
        let cfg: MasterConfig<D> = serde_json::from_value(full).map_err(|e| e.to_string())?;
        let http = decode(&candidate, "http")?;
        let input = decode(&candidate, "input")?;
        let budget = decode(&candidate["polling"], "budget")?;
        let tick_ms = candidate["polling"]["tick_ms"]
            .as_u64()
            .ok_or("invalid polling.tick_ms")?;
        let next = Self {
            cfg,
            http,
            input,
            budget,
            tick_ms,
            timeouts: decode(&candidate, "gateway_timeouts")?,
            node: decode(&candidate, "node")?,
            node_overrides: decode(&candidate, "node_overrides")?,
            generation: self
                .generation
                .as_ref()
                .map(|_| candidate["generation"].clone()),
        };
        // Serde accepts extra fields on some checkpoint extensions. Do not
        // acknowledge a write to a key absent from the canonical live schema.
        check_keys(changes, &original, &next.view()?, "")?;
        Ok(next)
    }
}
fn decode<T: serde::de::DeserializeOwned + Default>(value: &Value, key: &str) -> Result<T, String> {
    match value.get(key) {
        None => Ok(T::default()),
        Some(v) => serde_json::from_value(v.clone()).map_err(|e| format!("{key}: {e}")),
    }
}
pub(super) fn merge(value: &mut Value, delta: &Value, parent: &str) -> Result<(), String> {
    if let Value::Object(patch) = delta {
        if value.is_null() {
            *value = json!({});
        }
        let map = value
            .as_object_mut()
            .ok_or_else(|| format!("expected scalar or array at {parent}"))?;
        for (key, change) in patch {
            if change.is_null()
                && matches!(
                    parent,
                    "nodes"
                        | "node_overrides"
                        | "tiers"
                        | "domains"
                        | "tier_domains"
                        | "required_labels"
                )
            {
                map.remove(key);
            } else {
                merge(map.entry(key.clone()).or_insert(Value::Null), change, key)?;
            }
        }
    } else if delta.is_array() && value.is_object() {
        // Serde can decode a sequence as positional struct fields. Only
        // named updates can be checked against the editable object keys.
        return Err(format!("expected an object at {parent}"));
    } else {
        *value = delta.clone();
    }
    Ok(())
}

fn check_keys(delta: &Value, old: &Value, new: &Value, path: &str) -> Result<(), String> {
    if let Value::Object(map) = delta {
        for (key, v) in map {
            let field = format!("{path}/{key}");
            if new.get(key).is_none() && !(v.is_null() && old.get(key).is_some()) {
                return Err(format!("unknown or immutable setting {field}"));
            }
            check_keys(v, &old[key], &new[key], &field)?;
        }
    } else if let Value::Array(list) = delta {
        if !new.is_array() {
            return Err(format!("unexpected positional array at {path}"));
        }
        for (i, v) in list.iter().enumerate() {
            check_keys(v, &Value::Null, &new[i], &format!("{path}/{i}"))?;
        }
    }
    Ok(())
}

pub(super) fn diff(before: &Value, after: &Value, path: &str, out: &mut Vec<String>) {
    if before == after {
        return;
    }
    if let (Some(a), Some(b)) = (before.as_object(), after.as_object()) {
        for key in a.keys().chain(b.keys().filter(|k| !a.contains_key(*k))) {
            let name = if path.is_empty() {
                key.clone()
            } else {
                format!("{path}.{key}")
            };
            if !a.contains_key(key) || !b.contains_key(key) {
                out.push(name);
            } else {
                diff(&a[key], &b[key], &name, out);
            }
        }
    } else {
        out.push(path.into());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::serving::tests::Fixture;

    #[test]
    fn worker_updates_keep_the_deployment_cap_and_reach_image_decode() {
        use keel_gateway::{DecodeMediaReq, PreprocessHandler};
        use keel_multithread::{LaneConfig, Pool, PoolConfig};
        let pool = Pool::new(PoolConfig {
            threads: 1,
            lanes: vec![LaneConfig::new("input")],
            ..Default::default()
        })
        .unwrap();
        let model = Fixture::load(Path::new("."), "test", &Default::default()).unwrap();
        let domain = Fixture::initial_domain(&model, 64);
        let lane = pool.lane("input").unwrap();
        let worker = ModelPreprocessor::new(Arc::new(model), domain, "worker".into(), pool, lane)
            .with_max_context_length(32);
        let mut settings = WorkerSettings {
            extra: Default::default(),
            input: Input::default(),
            generation: None,
        };
        let req = DecodeMediaReq {
            req_id: keel_router::ReqId(1),
            blob_id: 2,
            target_width: 1,
            target_height: 1,
            grid_h: 1,
            grid_w: 1,
        };
        for (limit, bytes, expected, code) in [
            (Some(16), 1, 16, "payload_too_large"),
            (None, 2, 32, "missing_planner"),
        ] {
            settings.input.max_context_length = limit;
            settings.extra.media_max_bytes = Some(bytes);
            worker.set_input_policy(settings.policy::<Fixture>(&worker).unwrap());
            assert_eq!(worker.effective_context_length(), expected);
            assert_eq!(
                worker.decode_media([0; 16], b"ab", &req).unwrap_err().code,
                code
            );
        }
    }

    #[test]
    fn live_objects_cannot_be_reset_by_positional_arrays() {
        let initial = Settings::new(MasterConfig::<Fixture>::default());
        let tuned = initial
            .patch(&json!({"node":{"heartbeat_ms": 350}}))
            .unwrap();
        assert!(tuned.patch(&json!({"node":[]})).is_err());
        assert!(tuned.patch(&json!({"management":{"events":[1]}})).is_err());
        assert_eq!(tuned.node.heartbeat_ms, Some(350));
        let invalid = tuned
            .patch(&json!({"model":{"startup_timeout_secs":0}}))
            .unwrap();
        assert!(invalid.cfg.validate().is_err());
    }

    #[test]
    fn url_text_fallback_is_opt_in_and_requires_a_boolean() {
        let initial = Settings::new(MasterConfig::<Fixture>::default());
        let patch = |v: Value| json!({"gateway":{"media_url_text_fallback":v}});
        assert!(!initial.cfg.gateway.media_url_text_fallback);
        assert!(initial.patch(&patch(json!("true"))).is_err());
        let enabled = initial.patch(&patch(json!(true))).unwrap();
        assert!(enabled.cfg.gateway.media_url_text_fallback);
        assert!(
            !enabled
                .patch(&patch(json!(false)))
                .unwrap()
                .cfg
                .gateway
                .media_url_text_fallback
        );
    }

    #[test]
    fn reclaim_idle_limit_can_be_enabled_and_explicitly_disabled() {
        let initial = Settings::new(MasterConfig::<Fixture>::default());
        let limit =
            |s: &Settings<Fixture>| s.view().unwrap()["router"]["reclaim_max_idle_secs"].clone();
        let patch = |v: Value| json!({"router": {"reclaim_max_idle_secs": v}});
        assert_eq!(limit(&initial), "disabled");
        let active = initial.patch(&patch(json!(90))).unwrap();
        assert_eq!(limit(&active), 90);
        for invalid in [json!(0), json!(-1), json!("0"), json!(false), json!(null)] {
            assert!(active.patch(&patch(invalid)).is_err());
        }
        let disabled = active.patch(&patch(json!("disabled"))).unwrap();
        assert_eq!(limit(&disabled), "disabled");
    }

    #[test]
    fn compiler_command_and_requirement_remain_local_across_live_updates() {
        let cfg = MasterConfig::<Fixture>::from_toml_str(
            r#"
            [cluster]
            require_compiled_constraints = true
            [constraint_pool]
            command = ["/opt/private/compiler", "--ready"]
            "#,
        )
        .unwrap();
        let initial = Settings::new(cfg);
        let view = initial.view().unwrap();
        assert!(view.get("constraint_pool").is_none());
        assert!(!view.to_string().contains("/opt/private/compiler"));
        for patch in [
            json!({"constraint_pool":{"command":["/tmp/other"]}}),
            json!({"constraint_pool":null}),
            json!({"gateway":{"constraint_pool":{"workers":1}}}),
            json!({"cluster":{"require_compiled_constraints":false}}),
        ] {
            assert!(initial.patch(&patch).is_err());
        }
        let next = initial
            .patch(&json!({"gateway":{"media_fetch_timeout_ms":5000}}))
            .unwrap();
        assert_eq!(next.cfg.constraint_pool, initial.cfg.constraint_pool);
        assert!(next.cfg.cluster.require_compiled_constraints);
    }

    #[test]
    fn hooks_are_private_and_immutable_across_live_updates() {
        let cfg = MasterConfig::<Fixture>::from_toml_str(
            r#"
            [[hooks]]
            name = "probe"
            event = "cluster.ready"
            type = "exec"
            command = ["/opt/example/probe"]
        "#,
        )
        .unwrap();
        let initial = Settings::new(cfg);
        assert!(initial.view().unwrap().get("hooks").is_none());
        assert!(initial.patch(&json!({"hooks":[]})).is_err());
        let next = initial
            .patch(&json!({"management":{"events":{"capacity":128}}}))
            .unwrap();
        assert_eq!(next.cfg.hooks, initial.cfg.hooks);
    }

    #[test]
    fn elastic_runtime_patch_uses_the_managed_qos_schema() {
        let initial = Settings::new(MasterConfig::<Fixture>::default());
        let edited = initial
            .patch(&json!({"router":{"qos":{
                "groups":[{"tier":"fast","decode":{"pd_lend_below_batch":4},
                    "borrowing":{"accept_idle_prefill":true}}],
                "rebalance":{"enabled":true,"elastic":{"enabled":true,
                    "mode":"enforce","idle_decode_order":["fast","fast"],"protect_order":["fast"]}}
            }}}))
            .unwrap();
        let qos = &edited.cfg.router.qos;
        qos.validate().unwrap();
        assert_eq!(
            qos.scheduling.rebalance.elastic_mode(),
            keel_qos::ElasticMode::Enforce
        );
        assert!(qos.scheduling.groups[0].borrowing.accept_idle_prefill);
        assert_eq!(qos.scheduling.groups[0].decode.pd_lend_below_batch, Some(4));
        let invalid = edited
            .patch(&json!({"router":{"qos":{"rebalance":{
                "restart_on_pd_change":true
            }}}}))
            .unwrap();
        assert!(invalid.cfg.router.qos.validate().is_err());
    }

    #[test]
    fn targeted_preemption_edits_keep_other_tiers_and_validate_selectors() {
        let initial = Settings::new(MasterConfig::<Fixture>::default());
        let base = initial
            .patch(&json!({"router":{"qos":{"groups":[
                {"tier":"fast","priority":20,"borrowing":{"min_replicas":2}},
                {"tier":"bulk","priority":10,"prefill":{"share":3}}
            ]}}}))
            .unwrap();
        let update = |order: Value| json!({"router":{"qos":{"preempt_orders":{"fast":order}}}});
        let edited = base.patch(&update(json!(["bulk:1", "replica:7"]))).unwrap();
        let groups = &edited.cfg.router.qos.scheduling.groups;
        assert_eq!(groups[1], base.cfg.router.qos.scheduling.groups[1]);
        assert_eq!(groups[0].borrowing.min_replicas, 2);
        assert_eq!(groups[0].borrowing.preempt_order, ["bulk:1", "replica:7"]);
        assert!(edited.cfg.router.qos.validate().is_ok());
        assert!(
            edited
                .patch(&update(json!([])))
                .unwrap()
                .cfg
                .router
                .qos
                .scheduling
                .groups[0]
                .borrowing
                .preempt_order
                .is_empty()
        );
        assert!(
            base.patch(&json!({"router":{"qos":{"preempt_orders":{"ghost":[]}}}}))
                .is_err()
        );
        assert!(
            base.patch(&json!({"router":{"qos":{"groups":[],"preempt_orders":{}}}}))
                .is_err()
        );
        assert!(
            base.patch(&update(json!(["fast"])))
                .unwrap()
                .cfg
                .router
                .qos
                .validate()
                .is_err()
        );
    }

    #[test]
    fn idle_gpu_utilization_live_overrides_and_clear() {
        let initial = Settings::new(MasterConfig::<Fixture>::default());
        let next = initial
            .patch(&json!({
                "model": {"idle_gpu_utilization": 0.95},
                "roles": {
                    "decode": {"idle_gpu_utilization": 0.0},
                    "prefill": {"idle_gpu_utilization": 0.800000001},
                    "nodes": {"n": {"idle_gpu_utilization": 1.0}}
                }
            }))
            .unwrap();
        let view = next.view().unwrap();
        assert_eq!(view["model"]["idle_gpu_utilization"], 0.95);
        assert_eq!(view["roles"]["decode"]["idle_gpu_utilization"], 0.0);
        assert_eq!(
            view["roles"]["prefill"]["idle_gpu_utilization"],
            0.800000001
        );
        assert_eq!(view["roles"]["nodes"]["n"]["idle_gpu_utilization"], 1.0);
        for invalid in [json!(1.000000001), json!(-1e-50), json!(true), json!("0.8")] {
            assert!(
                next.patch(&json!({"model": {"idle_gpu_utilization": invalid}}))
                    .is_err()
            );
            assert!(
                next.patch(&json!({"roles": {"decode": {"idle_gpu_utilization": invalid}}}))
                    .is_err()
            );
        }
        let cleared = next
            .patch(&json!({
                "model": {"idle_gpu_utilization": null},
                "roles": {"decode": {"idle_gpu_utilization": null}}
            }))
            .unwrap();
        let view = cleared.view().unwrap();
        assert!(view["model"]["idle_gpu_utilization"].is_null());
        assert!(view["roles"]["decode"]["idle_gpu_utilization"].is_null());
        assert_eq!(
            next.cfg.roles.decode.unwrap().idle_gpu_utilization,
            Some(0.0)
        );
    }
}
