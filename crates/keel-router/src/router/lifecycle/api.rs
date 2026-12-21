//! Low frequency management RPC. Parse and apply once on the owner thread
//! so a name lookup and the conditions on its instance cannot race.
use super::*;
use crate::wire::{ManagementReply, ManagementReq};
use serde_json::{Value, json};

type Error = (u16, String);
fn bad(e: impl ToString) -> Error {
    (400, e.to_string())
}
fn conflict(e: impl ToString) -> Error {
    (409, e.to_string())
}
fn missing(e: impl ToString) -> Error {
    (404, e.to_string())
}
fn reply(status: u16, value: impl Serialize) -> ManagementReply {
    ManagementReply {
        status,
        body: serde_json::to_string(&value).expect("serializable management response"),
    }
}

fn decode(raw: &str) -> Result<String, Error> {
    let mut bytes = raw.bytes();
    let mut name = Vec::with_capacity(raw.len());
    while let Some(b) = bytes.next() {
        if b != b'%' {
            name.push(b);
            continue;
        }
        let mut hex = || {
            bytes
                .next()
                .and_then(|v| (v as char).to_digit(16))
                .ok_or_else(|| bad("invalid percent escape"))
        };
        name.push((hex()? * 16 + hex()?) as u8);
    }
    String::from_utf8(name).map_err(bad)
}

fn number(v: Option<&Value>) -> Result<Option<u64>, Error> {
    v.map(|v| {
        v.as_u64()
            .or_else(|| v.as_str()?.parse().ok())
            .ok_or_else(|| bad("expected unsigned integer"))
    })
    .transpose()
}

fn field<T: serde::de::DeserializeOwned>(v: &Value, key: &str, default: T) -> Result<T, Error> {
    match v.get(key) {
        None => Ok(default),
        Some(v) => serde_json::from_value(v.clone()).map_err(|e| bad(format!("{key}: {e}"))),
    }
}

fn migration(default: &KvMigrationSpec, body: &Value) -> Result<KvMigrationSpec, Error> {
    let mut settings = serde_json::to_value(default).map_err(bad)?;
    if let Some(overrides) = body.get("migration") {
        for (key, v) in overrides
            .as_object()
            .ok_or_else(|| bad("migration must be an object"))?
        {
            if settings.get(key).is_none() {
                return Err(bad(format!("unknown migration setting {key}")));
            }
            settings[key] = match key.as_str() {
                "max_tier" => json!(
                    crate::tier::parse_cache_tier(v.as_str().ok_or_else(|| bad(key))?)
                        .map_err(bad)?
                ),
                "target_policy" => json!(
                    crate::tier::parse_migration_target_policy(v.as_str().ok_or_else(|| bad(key))?)
                        .map_err(bad)?
                ),
                _ => v.clone(),
            };
        }
    }
    serde_json::from_value(settings).map_err(bad)
}

fn check_keys(body: &Value, allowed: &[&str]) -> Result<(), Error> {
    for k in body
        .as_object()
        .ok_or_else(|| bad("body must be a JSON object"))?
        .keys()
    {
        if !matches!(
            k.as_str(),
            "request_id" | "expected_epoch" | "expected_incarnation" | "expected_generation"
        ) && !allowed.contains(&k.as_str())
        {
            return Err(bad(format!("unexpected field {k}")));
        }
    }
    Ok(())
}

impl<P: RouterPolicy> Router<P> {
    pub fn manage(&mut self, req: ManagementReq) -> ManagementReply {
        self.manage_inner(req).unwrap_or_else(|(status, message)| {
            reply(status, json!({"ok":false,"message":message}))
        })
    }

    fn manage_inner(&mut self, req: ManagementReq) -> Result<ManagementReply, Error> {
        let (path, query) = req.path.split_once('?').unwrap_or((&req.path, ""));
        let parts: Vec<_> = path
            .trim_end_matches('/')
            .strip_prefix("/admin/v1/")
            .ok_or_else(|| missing("unknown path"))?
            .split('/')
            .collect();
        let path = parts.as_slice();
        let method = req.method.as_str();
        let body: Value = if req.body.trim().is_empty() {
            json!({})
        } else {
            serde_json::from_str(&req.body).map_err(bad)?
        };
        let request_id = body
            .get("request_id")
            .map(|s| {
                s.as_str()
                    .filter(|s| !s.is_empty() && s.len() <= 128)
                    .ok_or_else(|| bad("invalid request_id"))
            })
            .transpose()?;
        let fingerprint = request_id.map(|_| format!("{method} {} {body}", req.path));
        if let Some(key) = request_id
            && let Some((known, id)) = self.management.requests.get(key)
        {
            if Some(known) != fingerprint.as_ref() {
                return Err(conflict("request_id already used for another operation"));
            }
            return Ok(reply(
                202,
                self.operation(*id)
                    .ok_or_else(|| missing("operation expired"))?,
            ));
        }
        // An exact replay returns its retained operation without writing. New
        // commands must always target the current authority.
        if number(body.get("expected_epoch"))?.is_some_and(|e| e != self.master_epoch()) {
            return Err(conflict("master epoch changed"));
        }
        if request_id.is_some() && self.management.requests.len() >= 4096 {
            return Err(conflict("request history is full"));
        }
        match (method, path) {
            ("GET", ["events"]) => {
                let (mut epoch, mut after) = (None, None);
                for arg in query.split('&').filter(|arg| !arg.is_empty()) {
                    let (name, value) = arg
                        .split_once('=')
                        .ok_or_else(|| bad("invalid event cursor"))?;
                    let n = value.parse::<u64>().map_err(bad)?;
                    match name {
                        "epoch" => epoch = Some(n),
                        "after" => after = Some(n),
                        _ => return Err(bad("invalid event cursor")),
                    }
                }
                return Ok(reply(200, self.events_since(epoch, after)));
            }
            ("GET", ["operations"]) => {
                return Ok(reply(200, self.operations().rev().collect::<Vec<_>>()));
            }
            ("GET", ["migrations"]) => {
                return Ok(reply(
                    200,
                    self.operations()
                        .rev()
                        .filter(|o| o.kv_migration.is_some())
                        .collect::<Vec<_>>(),
                ));
            }
            ("GET", ["retired-nodes"]) => return Ok(reply(200, self.retired_nodes())),
            ("GET" | "DELETE", ["operations", id]) => {
                let id = id.parse::<u64>().map_err(bad)?;
                let op = self
                    .operation(id)
                    .ok_or_else(|| missing("unknown operation"))?;
                if method == "GET" {
                    return Ok(reply(200, op));
                }
                check_keys(&body, &[])?;
                if number(body.get("expected_incarnation"))?.is_some_and(|v| v != op.incarnation.0)
                    || number(body.get("expected_generation"))?.is_some_and(|v| v != op.generation)
                {
                    return Err(conflict("operation target changed"));
                }
                self.cancel_operation(id).map_err(conflict)?;
                return Ok(reply(
                    202,
                    self.operation(id)
                        .ok_or_else(|| missing("operation expired"))?,
                ));
            }
            _ => {}
        }
        let (name, action) = match (method, path) {
            ("POST", ["migrations"]) | ("POST", ["migrations", "preview"]) => {
                let name = body
                    .get("node")
                    .and_then(Value::as_str)
                    .ok_or_else(|| bad("node must be a string"))?;
                (
                    name.to_owned(),
                    if parts.len() == 2 {
                        "migration-preview"
                    } else {
                        "migrate-kv"
                    },
                )
            }
            ("GET", ["nodes", name, "health" | "dependencies"]) => (decode(name)?, parts[2]),
            ("DELETE", ["nodes", name]) => (decode(name)?, "deregister"),
            ("POST", ["nodes", name, "drain", "preview"]) => (decode(name)?, "drain-preview"),
            ("POST", ["nodes", name, action])
                if matches!(
                    *action,
                    "start-workload"
                        | "pause"
                        | "cordon"
                        | "resume"
                        | "drain"
                        | "shutdown"
                        | "stop-workload"
                        | "restart-workload"
                        | "migrate-kv"
                ) =>
            {
                (decode(name)?, *action)
            }
            _ => return Err(missing("unknown management endpoint")),
        };
        let node = self
            .resolve_admin_node(name.parse::<u32>().ok().map(NodeId), Some(&name))
            .map_err(missing)?;
        let n = self
            .cluster
            .node(node)
            .ok_or_else(|| missing("unknown node"))?;
        if number(body.get("expected_incarnation"))?.is_some_and(|v| v != n.incarnation.0)
            || number(body.get("expected_generation"))?
                .is_some_and(|v| v != n.assignment_generation)
        {
            return Err(conflict("node instance or workload changed"));
        }
        let command = match action {
            "health" => return Ok(reply(200, self.runtime_state(n))),
            "dependencies" => {
                let regions: Vec<_> = self.dependent_regions(n).collect();
                let busy_regions: Vec<_> = regions
                    .iter()
                    .copied()
                    .filter(|&r| self.cache.region_busy(r))
                    .collect();
                return Ok(reply(
                    200,
                    json!({
                        "node_id":node,"incarnation":n.incarnation,"generation":n.assignment_generation,
                        "regions":regions,"replicas":n.replica_ids,"host_pools":n.host_pool_ids,
                        "busy_regions":busy_regions,
                        "execution_groups":n.assignment.iter().flat_map(|a|a.replicas.iter().map(|r|&r.execution)).collect::<Vec<_>>(),
                        "active_requests":self.count_active_requests_on_node(node),
                        "operation":self.current_operation(node),"unfenced_operations":self.unfenced_operations(node),
                        "kv_migration":self.migrations.progress(node),"chunk_worker":self.chunks.contains(&n.proc_name)
                    }),
                ));
            }
            "cordon" | "resume" => {
                check_keys(&body, &[])?;
                if action == "cordon" {
                    NodeCommand::Cordon
                } else {
                    NodeCommand::Resume
                }
            }
            "start-workload" => {
                check_keys(&body, &["assignment"])?;
                NodeCommand::Start(field(&body, "assignment", None)?)
            }
            "migrate-kv" | "migration-preview" => {
                check_keys(
                    &body,
                    if parts[0] == "migrations" {
                        &["node", "migration"]
                    } else {
                        &["migration"]
                    },
                )?;
                let spec = migration(&self.config.default_kv_migration, &body)?;
                if action == "migration-preview" {
                    return Ok(reply(
                        200,
                        self.preview_migration(node, &spec).map_err(conflict)?,
                    ));
                }
                NodeCommand::Migrate(spec)
            }
            _ => {
                check_keys(
                    &body,
                    &[
                        "scope",
                        "target",
                        "cache",
                        "requests",
                        "on_timeout",
                        "timeout_ms",
                        "migration",
                    ],
                )?;
                if action != "pause" && body.get("scope").is_some() {
                    return Err(bad("scope applies to pause only"));
                }
                if !matches!(action, "drain" | "drain-preview") && body.get("target").is_some() {
                    return Err(bad("target applies to drain only"));
                }
                let mut spec = self.management.defaults.clone();
                spec.target = match action {
                    "shutdown" => DrainTarget::NodeShutdown,
                    "deregister" => DrainTarget::Deregistered,
                    "pause" => DrainTarget::Paused,
                    "restart-workload" => DrainTarget::Restart,
                    "stop-workload" => DrainTarget::WorkloadStopped,
                    _ => field(&body, "target", spec.target)?,
                };
                spec.timeout_ms = number(body.get("timeout_ms"))?.or(spec.timeout_ms);
                spec.on_timeout = field(&body, "on_timeout", spec.on_timeout)?;
                spec.cache = field(
                    &body,
                    "cache",
                    if spec.target == DrainTarget::Paused {
                        CacheDisposition::Retain
                    } else {
                        spec.cache
                    },
                )?;
                spec.requests = field(&body, "requests", spec.requests)?;
                if body.get("migration").is_some() && spec.cache != CacheDisposition::Evacuate {
                    return Err(bad("migration requires evacuation"));
                }
                if spec.cache == CacheDisposition::Evacuate {
                    spec.migration = Some(migration(&self.config.default_kv_migration, &body)?);
                }
                spec.validate().map_err(bad)?;
                if action == "drain-preview" {
                    let plan = spec
                        .migration
                        .as_ref()
                        .map(|s| self.preview_migration(node, s))
                        .transpose()
                        .map_err(conflict)?;
                    let affected = if spec.target == DrainTarget::Paused {
                        vec![node]
                    } else {
                        self.execution_cohort(&[node])
                    };
                    let remote = self.remote_replicas_for(node);
                    let removed =
                        |r: &ReplicaState| affected.contains(&r.node_id) || remote.contains(&r.id);
                    let eligible = |r: &&ReplicaState| !removed(r) && r.healthy && !r.is_draining();
                    let remaining = self
                        .cluster
                        .all_replicas()
                        .filter(eligible)
                        .collect::<Vec<_>>();
                    let prefill = remaining.iter().filter(|r| r.role.can_prefill()).count();
                    let decode = remaining.iter().filter(|r| r.role.can_decode()).count();
                    let vision = remaining
                        .iter()
                        .filter(|r| {
                            r.capabilities
                                .has_feature(keel_engine_protocol::VISION_BATCH_V1)
                        })
                        .count();
                    let mut blockers = Vec::new();
                    if self.current_operation(node).is_some() {
                        blockers.push("OperationInProgress");
                    }
                    if plan.as_ref().is_some_and(|p| p.missing_target_slots > 0) {
                        blockers.push("NoReachableTarget");
                    }
                    if plan.as_ref().is_some_and(|p| p.capacity_deficit_slots > 0) {
                        blockers.push("InsufficientTargetCapacity");
                    }
                    let coverage = |info: ClusterInfoReply| {
                        let mut live = BTreeSet::new();
                        for (model, tier) in info
                            .routes
                            .into_iter()
                            .map(|(m, t, _, _)| (m, t))
                            .chain(info.local_routes.into_iter().map(|(m, t, _)| (m, t)))
                        {
                            live.insert(format!("{model}:prefill"));
                            live.insert(format!("{model}:decode:{}", tier.as_str()));
                        }
                        live
                    };
                    let before = coverage(self.cluster_info());
                    let after = coverage(self.cluster_info_without(&affected, remote));
                    let mut lost_routes: BTreeSet<_> = before.difference(&after).cloned().collect();
                    for source in self.cluster.all_replicas().filter(|r| removed(r)) {
                        let compatible = |r: &&ReplicaState| {
                            r.domain == source.domain && r.model_id() == source.model_id()
                        };
                        if source
                            .capabilities
                            .has_feature(keel_engine_protocol::VISION_BATCH_V1)
                            && !remaining.iter().copied().filter(compatible).any(|r| {
                                r.capabilities
                                    .has_feature(keel_engine_protocol::VISION_BATCH_V1)
                            })
                        {
                            lost_routes.insert(format!("{}:vision", source.model_id()));
                        }
                    }
                    let preprocess = self
                        .cluster
                        .preprocess_workers()
                        .filter(|p| !affected.contains(&p.node_id))
                        .count();
                    return Ok(reply(
                        200,
                        json!({"node_id":node,"target":spec.target,"cache":spec.cache,
                        "affected_nodes":affected,"remaining_vision":vision,"remaining_preprocess":preprocess,"lost_routes":lost_routes,"blockers":blockers,
                        "remaining_prefill":prefill,"remaining_decode":decode,"active_requests":self.count_active_requests_on_node(node),
                        "unfenced_operations":self.unfenced_operations(node),"migration":plan,"operation":self.current_operation(node)}),
                    ));
                }
                if action == "pause" {
                    NodeCommand::Pause(field(&body, "scope", PauseScope::Compute)?, spec)
                } else {
                    NodeCommand::Drain(spec)
                }
            }
        };
        let id = self
            .submit_operation(node, command, OperationOrigin::Admin)
            .map_err(conflict)?;
        if let (Some(key), Some(fingerprint)) = (request_id, fingerprint) {
            self.management
                .requests
                .insert(key.to_owned(), (fingerprint, id));
        }
        Ok(reply(
            202,
            self.operation(id)
                .ok_or_else(|| missing("operation expired"))?,
        ))
    }
}
