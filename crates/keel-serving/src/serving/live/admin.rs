//! JSON operations and bounded handoff to the scheduler.
use super::*;

impl<D: Deployment> Live<D> {
    fn read(&self) -> Result<Value, String> {
        let (revision, settings, previous) = {
            let s = self.state.read();
            (s.revision, s.current.clone(), s.previous.is_some())
        };
        let limit = self
            .worker
            .as_ref()
            .and_then(|w| w.chunk_store())
            .map(|s| (s.arena().quarantine() / 2).as_millis());
        Ok(
            json!({"ok":true,"revision":revision,"can_rollback":previous,"config":settings.view()?,
            "master_epoch":self.epoch.to_string(),"handoff_waiting":self.awaiting_start.load(Ordering::Acquire),
            "handoff_queued":self.gates.iter().map(|g|g.queued()).sum::<usize>(),
            "handoff_forwarding":!self.gates.is_empty() && self.gates.iter().all(|g|g.forwarding()),
            "handoff_phase":match self.phase.load(Ordering::Acquire) {
                handoff::SERVING=>"serving", handoff::COPYING=>"copying", handoff::PASSIVE=>"passive", handoff::ACTIVATING=>"activating", _=>"retired"
            },
            "handoff_inherited_requests":self.inherited_requests.load(Ordering::Acquire),
            "scope":{"embedded_http":self.http.is_some(),"embedded_preprocess":self.worker.is_some(),"chunk_timeout_ceiling_ms":limit,
            "requires_compiled_constraints":settings.cfg.requires_compiled_constraints(),
            "embedded_compiler_workers":self.worker.as_ref().and(settings.cfg.constraint_pool.as_ref()).map_or(0, |pool| pool.workers),
            "next_assignment":["roles","model","gateway.media_buffer_bytes","gateway.preprocess_ep"],
            "persistence":"memory","node_delivery":"/admin/v1/runtime/nodes"}}),
        )
    }

    async fn write(self: Arc<Self>, action: &str, body: &[u8]) -> Result<Value, Reply> {
        let update: Write = serde_json::from_slice(body).map_err(|e| error(400, e))?;
        let expected = update.expected_revision;
        let (old, previous, startup) = {
            let state = self.state.read();
            if state.revision != expected {
                return Err(error(
                    409,
                    format!("expected revision {expected}, current {}", state.revision),
                ));
            }
            (
                state.current.clone(),
                state.previous.clone(),
                state.startup.clone(),
            )
        };
        let next = match (action, update.changes) {
            ("/reset", None) => startup,
            ("/rollback", None) => previous.ok_or_else(|| error(409, "no previous revision"))?,
            ("" | "/validate", Some(delta)) => {
                Arc::new(old.patch(&delta).map_err(|e| error(400, e))?)
            }
            _ => {
                return Err(error(
                    400,
                    "apply and validate require changes; rollback and reset take only expected_revision",
                ));
            }
        };
        let plan = self.prepare(&old, &next).map_err(|e| error(400, e))?;
        let preview = action == "/validate";
        self.on_owner(move |live, source| live.commit(source, expected, plan, next, preview))
            .await
    }

    async fn on_owner(
        self: Arc<Self>,
        op: impl FnOnce(&Self, &mut RouterSource<QosPolicy>) -> Result<Value, Reply> + Send + 'static,
    ) -> Result<Value, Reply> {
        let (tx, rx) = oneshot::channel();
        let deadline = Instant::now() + Duration::from_secs(4);
        let live = self.clone();
        let command: Command = Box::new(move |source| {
            if Instant::now() >= deadline {
                return;
            }
            if live.phase.load(Ordering::Acquire) != handoff::SERVING {
                let _ = tx.send(Err(error(409, "master handoff in progress")));
                return;
            }
            let result = op(&live, source);
            let _ = tx.send(result);
        });
        self.sender
            .try_send(command)
            .map_err(|_| error(503, "runtime mailbox busy or closed"))?;
        self.wake.wake_by_ref();
        keel_runtime::timeout(Duration::from_secs(5), rx)
            .await
            .map_err(|_| error(503, "runtime timeout; read current revision"))?
            .map_err(|_| error(503, "router unavailable"))?
    }

    async fn node_plan(self: Arc<Self>, body: &[u8]) -> Result<Value, Reply> {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Target {
            node_id: keel_router::NodeId,
            expected_revision: u64,
        }
        let target: Target = serde_json::from_slice(body).map_err(|e| error(400, e))?;
        let cfg = {
            let state = self.state.read();
            if state.revision != target.expected_revision {
                return Err(error(409, "stale revision"));
            }
            state.current.clone()
        };
        let mut assigner = D::assigner(&cfg.cfg);
        self.on_owner(move |live, source| {
            use keel_router::NodeAssigner;
            if live.state.read().revision != target.expected_revision {
                return Err(error(409, "stale revision"));
            }
            let cluster = source.inner().router().cluster();
            let node = cluster.node(target.node_id).ok_or_else(|| error(404, "unknown node"))?;
            let mut batch = assigner.plan_assignments(node, cluster, &keel_router::NodeState::can_change_assignment).map_err(|e| error(409, e))?;
            let index = batch.iter().position(|(id, _)| *id == node.id)
                .ok_or_else(|| error(409, "no viable complete placement for this inventory"))?;
            let (_, assignment) = batch.remove(index);
            let peers = batch.into_iter()
                .map(|(id, a)| json!({"node_id":id,"assignment":a}))
                .collect::<Vec<_>>();
            Ok(json!({
                "ok": true, "revision": target.expected_revision, "node_id": target.node_id,
                "incarnation": node.incarnation, "assignment_generation": node.assignment_generation,
                "assignment": assignment, "peers": peers
            }))
        }).await
    }
}

impl<D: Deployment> RuntimeAdmin for Live<D> {
    fn request<'a>(
        self: Arc<Self>,
        method: &'a str,
        action: &'a str,
        body: &'a [u8],
    ) -> keel_gateway::BoxFuture<'a, Reply> {
        Box::pin(async move {
            let result = match (method, action) {
                ("GET", "/hooks") => {
                    let mut status=self.hooks.status();
                    status["hooks"].as_array_mut().unwrap().extend(self.local_hooks.status());
                    self.on_owner(move |_,source|{
                        let endpoint=source.inner();
                        status["nodes"]=Value::Array(endpoint.hook_reports().into_iter().map(|(age_ms,report)|{
                            let name=endpoint.router().cluster().node(report.node_id).map(|n|&n.name);
                            json!({"name":name,"age_ms":age_ms,"node_id":report.node_id,"incarnation":report.incarnation,"generation":report.generation,"hooks":report.hooks})
                        }).collect());
                        Ok(status)
                    }).await
                },
                ("GET", "/nodes") => {
                    self.on_owner(|live, source| {
                        let nodes = source
                            .inner()
                            .tuning_status()
                            .into_iter()
                            .map(|(stamp, ack)| {
                                let status = match (stamp.revision, ack) {
                                    (0, _) => "startup",
                                    (_, None) => "pending",
                                    (_, Some(a)) if a.rejection.is_none() => "applied",
                                    (_, Some(_)) => "rejected",
                                };
                                let name = source
                                    .inner()
                                    .router()
                                    .cluster()
                                    .node(stamp.node_id)
                                    .map(|n| n.name.as_str());
                                json!({"name":name,"target":stamp,"status":status,"rejection":ack.and_then(|a|a.rejection)})
                            })
                            .collect::<Vec<_>>();
                        Ok(json!({"ok":true,"revision":live.state.read().revision,"nodes":nodes}))
                    })
                    .await
                }
                ("POST", "/plan") => self.node_plan(body).await,
                ("GET", "") => self.read().map_err(|e| error(500, e)),
                ("PATCH", "") | ("POST", "/validate" | "/rollback" | "/reset") => {
                    self.clone().write(action, body).await
                }
                (_, "" | "/hooks" | "/nodes" | "/plan" | "/validate" | "/rollback" | "/reset") => {
                    Err(error(405, "invalid runtime method"))
                }
                _ => Err(error(404, "unknown runtime action")),
            };
            result.map_or_else(|e| e, |v| (200, v))
        })
    }
}
