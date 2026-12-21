//! Process-scale handoff on loopback. Each worker keeps its own mock engine and KV.
use super::*;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::net::TcpListener;

const NODES: [&str; 10] = [
    "worker0", "worker1", "worker2", "worker3", "worker4", "worker5", "worker6", "worker7",
    "worker8", "worker9",
];
const LOAD: usize = 420;
const STREAMS: usize = NODES.len() * 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Layout {
    Split,
    Hybrid,
}

impl Layout {
    fn roles(self) -> String {
        let mut config = String::new();
        let groups = match self {
            Self::Split => vec!["fast".to_owned(), "standard".to_owned()],
            // One tier per replica forces every worker to execute both streams locally.
            Self::Hybrid => (0..STREAMS).map(|i| format!("tier{i}")).collect(),
        };
        for (index, tier) in groups.iter().enumerate() {
            let priority = groups.len() - index;
            writeln!(
                config,
                r#"
[[router.qos.groups]]
tier = "{tier}"
priority = {priority}
prefill.share = 1
decode.preempt_batch = 32"#
            )
            .unwrap();
        }

        for (i, name) in NODES.iter().enumerate() {
            writeln!(
                config,
                r#"
[roles.nodes.{name}]
with_preprocess = true
chunk_cache_bytes = "8MiB"
max_outbound_pending_frames = 8192
max_seqs = 128
handoff_slots = 320
host_local_slots = 1024
handoff_staging_slots = 128"#
            )
            .unwrap();
            match self {
                Self::Split => {
                    // Five P+D nodes and five dual standard D nodes.
                    let (role, count, tier) = match i {
                        0..=4 => ("both", 1, "fast"),
                        _ => ("decode", 2, "standard"),
                    };
                    writeln!(
                        config,
                        "role = '{role}'\nreplicas_per_node = {count}\ntier = '{tier}'"
                    )
                    .unwrap();
                }
                Self::Hybrid => {
                    let tiers = &groups[2 * i..2 * i + 2];
                    writeln!(
                        config,
                        "role = 'hybrid'\nreplicas_per_node = 2\nreplica_tiers = {tiers:?}"
                    )
                    .unwrap();
                }
            }
        }
        config
    }

    fn master(self, cluster: &Cluster, source: Option<SocketAddr>) -> (Master, SocketAddr) {
        // Reserve the handoff listener together with the other ports to avoid duplicates.
        let ports: [_; 4] = std::array::from_fn(|_| TcpListener::bind("127.0.0.1:0").unwrap());
        let [link, admin, gateway, listen] = ports.each_ref().map(|s| s.local_addr().unwrap());
        let (name, id, env, handoff) = match source {
            Some(addr) => ("target", 51, "KEEL_HANDOFF_SOURCE", addr),
            None => ("source", 41, "KEEL_HANDOFF_LISTEN", listen),
        };
        let default_tier = if self == Self::Split { "fast" } else { "tier0" };
        let workers = if self == Layout::Split { 8 } else { 2 };
        let config = format!(
            r#"
[cluster]
proc_name = "{name}"
link_listen = "tcp:{link}"
admin_bind = "{admin}"
worker_threads = 2
[gateway]
bind = "{gateway}"
gateway_id = {id}
http_workers = {workers}
with_preprocess = false
default_tier = "{default_tier}"
[model]
model_id = "{MODEL}"
page_tokens = 256
mock = true
[management.drain]
cache_policy = "discard"
{}
"#,
            self.roles()
        );
        let mut cmd = cluster.command(name, "master", config);
        cmd.env(env, handoff.to_string())
            .env("KEEL_HANDOFF_DIR", cluster.dir.join("authority"))
            .env("KEEL_HANDOFF_CLUSTER", "101")
            .env("KEEL_HANDOFF_KEY_FILE", cluster.dir.join("key"));
        drop(ports);
        (
            Master {
                child: ChildGuard::start(name, &mut cmd),
                link,
                admin,
                gateway,
            },
            handoff,
        )
    }
}

fn identities(snapshot: &Value, layout: Layout) -> Value {
    let nodes = snapshot["nodes"].as_array().unwrap();
    assert_eq!(nodes.len(), NODES.len());
    let mut workers = BTreeMap::new();
    let mut roles = BTreeMap::new();
    let mut ids = BTreeSet::new();
    for node in nodes {
        let name = node["name"].as_str().unwrap();
        assert!(NODES.contains(&name));
        assert_eq!(node["lifecycle"], "Active", "{name}");
        assert_eq!(node["healthy"], true);
        assert_eq!(node["has_preprocess"], true);
        let mut replicas = BTreeMap::new();
        for replica in node["replicas"].as_array().unwrap() {
            assert_eq!(replica["healthy"], true);
            let id = replica["replica_id"].as_u64().unwrap();
            assert!(ids.insert(id));
            let role = replica["role"].as_str().unwrap();
            let tier = replica["tier"].as_str().unwrap_or_default();
            *roles.entry((role, tier)).or_insert(0) += 1;
            replicas.insert(
                id,
                json!([
                    role,
                    tier,
                    replica["replica_epoch"],
                    replica["role_generation"]
                ]),
            );
        }
        assert_eq!(replicas.len(), 2);
        let identity = json!([
            node["node_id"],
            node["incarnation"],
            node["assignment_generation"],
            node["members"],
            replicas
        ]);
        assert!(workers.insert(name, identity).is_none());
    }
    match layout {
        Layout::Split => assert_eq!(
            roles,
            BTreeMap::from([
                (("Prefill", ""), 5),
                (("Decode", "fast"), 5),
                (("Decode", "standard"), 10)
            ])
        ),
        Layout::Hybrid => {
            for i in 0..STREAMS {
                assert_eq!(roles[&("Hybrid", format!("tier{i}").as_str())], 1);
            }
        }
    }
    json!(workers)
}

fn stream(layout: Layout, gateway: SocketAddr, i: usize, tokens: usize) -> u64 {
    let tier = match layout {
        Layout::Hybrid => format!("tier{}", i % STREAMS),
        Layout::Split if i % 3 == 0 => "fast".to_owned(),
        Layout::Split => "standard".to_owned(),
    };
    let body = json!({
        "model": MODEL, "stream": true, "stream_options": {"include_usage": true},
        "thinking": {"type": "disabled"}, "max_tokens": tokens,
        "messages": [{"role":"user","content":format!("Worker stream {tier} {:?}.", std::thread::current().id())}]
    });
    let response = http_request(
        gateway,
        "POST",
        "/v1/chat/completions",
        &[("x-keel-tier", &tier)],
        Some(body.to_string().as_bytes()),
    );
    assert_eq!(response.status, 200, "{tier}: {}", response.body_text());
    let mut id = None;
    let (mut bytes, mut finishes, mut usage, mut done) = (0, 0, 0, false);
    for data in response
        .body_text()
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
    {
        assert!(!done);
        if data == "[DONE]" {
            done = true;
            continue;
        }
        let frame: Value = serde_json::from_str(data).unwrap();
        assert_eq!(frame["object"], "chat.completion.chunk", "{frame}");
        let current: u64 = frame["id"]
            .as_str()
            .unwrap()
            .strip_prefix("chatcmpl-")
            .unwrap()
            .parse()
            .unwrap();
        assert_eq!(*id.get_or_insert(current), current);
        let choice = &frame["choices"][0];
        bytes += choice["delta"]["content"]
            .as_str()
            .unwrap_or_default()
            .len();
        if !choice["finish_reason"].is_null() {
            assert_eq!(choice["finish_reason"], "length");
            finishes += 1;
        }
        if !frame["usage"].is_null() {
            assert_eq!(frame["usage"]["completion_tokens"], tokens);
            usage += 1;
        }
    }
    assert_eq!(
        (bytes, finishes, usage, done),
        (tokens, 1, 1, true),
        "{tier}"
    );
    id.unwrap()
}

fn wait_snapshot(
    master: &Master,
    workers: &mut [ChildGuard],
    ready: impl Fn(&Value) -> bool,
) -> Value {
    let deadline = Instant::now() + TIMEOUT;
    loop {
        for worker in &mut *workers {
            worker.assert_alive();
        }
        let snapshot = master.snapshot();
        if ready(&snapshot) {
            return snapshot;
        }
        assert!(
            Instant::now() < deadline,
            "timeout: active={} nodes={}",
            snapshot["active_requests"],
            snapshot["nodes"].as_array().unwrap().len()
        );
        thread::sleep(Duration::from_millis(20));
    }
}

fn verify_commit(cluster: &Cluster, before: &Value, after: &Value) {
    let current = Authority::new(cluster.dir.join("authority"), 101)
        .read()
        .unwrap();
    let Phase::Committed(proof) = current.phase else {
        panic!("expected committed handoff");
    };
    assert_eq!(current.term, 2);
    assert_eq!(before["epoch"], proof.transfer.source_epoch.to_string());
    assert_eq!(after["epoch"], current.owner_epoch.to_string());
    assert_eq!(proof.transfer.target_epoch, current.owner_epoch);
    assert_ne!(before["epoch"], after["epoch"]);
    let seal = proof.seal.unwrap();
    let expected: BTreeSet<_> = before["nodes"]
        .as_array()
        .unwrap()
        .iter()
        .map(|n| {
            (
                u128::from(n["node_id"].as_u64().unwrap()),
                n["incarnation"].as_u64().unwrap(),
            )
        })
        .collect();
    assert_eq!(expected.len(), NODES.len());
    assert_eq!(seal.lanes.len(), NODES.len());
    assert_eq!(
        seal.lanes
            .iter()
            .map(|l| (l.participant, l.incarnation))
            .collect::<BTreeSet<_>>(),
        expected
    );
    eprintln!(
        "{} lanes sealed through position {}",
        seal.lanes.len(),
        seal.through
    );
}

fn exercise(layout: Layout, nic: Option<&str>) {
    let transport = nic
        .map(|name| {
            format!(
                r#"
transport_addr = "127.0.0.1:0"
[hardware]
enable_rdma = true
rdma_nics = [{}]
gpu_direct_rdma = false
"#,
                toml::Value::String(name.to_owned())
            )
        })
        .unwrap_or_default();
    let cluster = Cluster::new();
    let (mut source, handoff) = layout.master(&cluster, None);
    wait_http_status(
        source.admin,
        "/health",
        200,
        TIMEOUT,
        &mut [&mut source.child],
    );
    let mut workers: Vec<_> = NODES
        .iter()
        .map(|&name| {
            let config = format!(
                r#"
[node]
name = "{name}"
master = "source@tcp:{}"
worker_threads = 2
heartbeat_interval_ms = 100
{transport}
"#,
                source.link
            );
            let mut cmd = cluster.command(name, "node", config);
            // The first decoder must still be emitting when the last producer binds.
            cmd.env("KEEL_MOCK_COMPLETION_DELAY_US", "500");
            ChildGuard::start(name, &mut cmd)
        })
        .collect();
    wait_http_status(
        source.gateway,
        "/ready",
        200,
        TIMEOUT,
        &mut [&mut source.child],
    );
    let before = wait_snapshot(&source, &mut workers, |s| {
        let nodes = s["nodes"].as_array().unwrap();
        nodes.len() == NODES.len()
            && nodes
                .iter()
                .all(|n| n["lifecycle"] == "Active" && n["replicas"].as_array().unwrap().len() == 2)
    });
    let roster = identities(&before, layout);
    let started = Instant::now();
    thread::scope(|scope| {
        let count = if nic.is_some() {
            LOAD
        } else if layout == Layout::Hybrid {
            STREAMS
        } else {
            0
        };
        // Release the entire burst only after the load generator is ready.
        let start = std::sync::Arc::new(std::sync::RwLock::new(()));
        let release = start.write().unwrap();
        let streams: Vec<_> = (0..count)
            .map(|i| {
                let wait = start.clone();
                scope.spawn(move || {
                    drop(wait.read().unwrap());
                    stream(layout, source.gateway, i, TOKENS)
                })
            })
            .collect();
        drop(release);
        let live = wait_snapshot(&source, &mut workers, |s| {
            assert!(
                streams.iter().all(|stream| !stream.is_finished()),
                "stream ended before handoff"
            );
            s["active_requests"] == count
                && (count == 0
                    || s["nodes"].as_array().unwrap().iter().all(|n| {
                        n["replicas"]
                            .as_array()
                            .unwrap()
                            .iter()
                            .filter(|r| r["role"] != "Prefill")
                            .all(|r| r["decoded_tokens"].as_u64().unwrap() > 0)
                    }))
        });
        let start = Instant::now();
        let (mut target, _) = layout.master(&cluster, Some(handoff));
        let after = target.ready(&mut workers[0]);
        eprintln!(
            "{layout:?} target launch to ready {:?}, active {} -> {}",
            start.elapsed(),
            live["active_requests"],
            after["active_requests"]
        );
        assert_eq!(
            target.admin_request("GET", "/admin/v1/runtime", Value::Null)["handoff_inherited_requests"],
            count
        );
        assert_eq!(identities(&after, layout), roster);
        verify_commit(&cluster, &before, &after);
        let mut ids = BTreeSet::new();
        if count > 0 {
            for snapshot in [&live, &after] {
                let mut decoded = Vec::new();
                for node in snapshot["nodes"].as_array().unwrap() {
                    if layout == Layout::Hybrid {
                        assert_eq!(
                            node["active_requests"],
                            count / NODES.len(),
                            "{}",
                            node["name"]
                        );
                    }
                    for replica in node["replicas"].as_array().unwrap() {
                        decoded.push(replica["decoded_tokens"].as_u64().unwrap());
                    }
                }
                eprintln!(
                    "epoch {} decoded tokens by replica {decoded:?}",
                    snapshot["epoch"]
                );
            }
            // Exercise B while A still owns the original HTTP sockets.
            let workers = if layout == Layout::Split { 8 } else { 2 };
            let mut reached = BTreeSet::new();
            // The kernel distributes independent connections across reuseport
            // listeners. Probe until each advertised target range responds.
            for i in 0..STREAMS * 8 {
                if i >= STREAMS && reached.len() == workers as usize {
                    break;
                }
                // Both upstream routes can be in use while the old streams drain.
                let ingress = if i % 2 == 0 {
                    source.gateway
                } else {
                    target.gateway
                };
                let id = stream(layout, ingress, i, 6);
                reached.insert(id >> 48);
                assert!((51..51 + workers).contains(&(id >> 48)));
                assert!(ids.insert(id));
            }
            for handle in streams {
                let id = handle.join().unwrap();
                assert!((41..41 + workers).contains(&(id >> 48)));
                assert!(ids.insert(id));
            }
            let gateways = ids.iter().map(|id| id >> 48).collect::<BTreeSet<_>>();
            assert_eq!(
                gateways,
                (41..41 + workers).chain(51..51 + workers).collect()
            );
        }
        assert!(source.child.terminate_and_wait(TIMEOUT).success());
        target.wait_for_source_exit("target", &mut workers[0]);
        if count > 0 {
            assert!(ids.insert(stream(layout, target.gateway, 0, 6)));
        }
        let idle = wait_snapshot(&target, &mut workers, |s| {
            s["active_requests"] == 0
                && s["nodes"].as_array().unwrap().iter().all(|n| {
                    n["active_requests"] == 0
                        && n["replicas"]
                            .as_array()
                            .unwrap()
                            .iter()
                            .all(|r| r["active_seqs"] == 0 && r["reserved_seqs"] == 0)
                })
        });
        assert_eq!(identities(&idle, layout), roster);
        eprintln!(
            "{layout:?} {} successful streams, final active=0, elapsed {:?}",
            ids.len(),
            started.elapsed()
        );
        for worker in &mut workers {
            assert!(worker.terminate_and_wait(TIMEOUT).success());
        }
        assert!(target.child.terminate_and_wait(TIMEOUT).success());
    });
}

#[test]
#[ignore = "starts two masters and ten mock worker processes per topology"]
fn ten_workers_master_handoff() {
    let nic = std::env::var("KEEL_TEST_HANDOFF_NIC").ok();
    exercise(Layout::Split, nic.as_deref());
    exercise(Layout::Hybrid, None);
}
