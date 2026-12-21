#[path = "master_migration/scale.rs"]
mod scale;
use super::*;
use keel_gateway::AdminHttpClient;
use keel_migrate::authority::{Authority, Phase};
use std::io::{Read, Write};
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt};

const MODEL: &str = "migration-mock";
const TIMEOUT: Duration = Duration::from_secs(20);
const TOKENS: usize = 7680;

struct Cluster {
    dir: PathBuf,
}

fn loopback() -> SocketAddr {
    SocketAddr::from(([127, 0, 0, 1], reserve_free_port()))
}

impl Cluster {
    fn new() -> Self {
        let dir = std::env::temp_dir().join(format!(
            "keel-migrate-{}-{}",
            std::process::id(),
            NEXT_ID.fetch_add(1, Ordering::Relaxed)
        ));
        fs::DirBuilder::new().mode(0o700).create(&dir).unwrap();
        let cluster = Self { dir };
        fs::DirBuilder::new()
            .mode(0o700)
            .create(cluster.dir.join("authority"))
            .unwrap();
        let mut key = [0; 32];
        fs::File::open("/dev/urandom")
            .unwrap()
            .read_exact(&mut key)
            .unwrap();
        fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(cluster.dir.join("key"))
            .unwrap()
            .write_all(&key)
            .unwrap();
        cluster
    }

    fn command(&self, name: &str, role: &str, config: String) -> Command {
        let path = self.dir.join(format!("{name}.toml"));
        fs::write(&path, config).unwrap();
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_keel-deepseek-v41-serve"));
        cmd.env_remove("KEEL_HANDOFF_LISTEN")
            .env_remove("KEEL_HANDOFF_SOURCE")
            .env_remove("KEEL_HANDOFF_START_FILE")
            .env_remove("KEEL_DEDICATED_ROUTER")
            .env_remove("KEEL_PIN_CPUS")
            .args([role, "--config"])
            .arg(path);
        cmd
    }

    fn master(
        &self,
        name: &'static str,
        gateway_id: u32,
        model: &str,
        source: Option<SocketAddr>,
        listen: Option<SocketAddr>,
    ) -> Master {
        let link = loopback();
        let admin = loopback();
        let gateway = loopback();
        let config = format!(
            r#"
[cluster]
proc_name = "{name}"
link_listen = "tcp:{link}"
admin_bind = "{admin}"
worker_threads = 2
[gateway]
enabled = true
bind = "{gateway}"
gateway_id = {gateway_id}
http_workers = 1
with_preprocess = false
default_tier = "fast"
[model]
model_id = "{model}"
page_tokens = 256
mock = true
[[router.qos.groups]]
tier = "fast"
priority = 1
prefill.share = 1
decode.preempt_batch = 4
[roles.nodes.worker]
role = "both"
with_preprocess = true
chunk_cache_bytes = "8MiB"
host_local_slots = 16
handoff_staging_slots = 4
tier = "fast"
"#
        );
        let mut cmd = self.command(name, "master", config);
        if let Some(addr) = source {
            cmd.env("KEEL_HANDOFF_SOURCE", addr.to_string());
            if self.dir.join("start").exists() {
                cmd.env("KEEL_HANDOFF_START_FILE", self.dir.join("start"));
            }
        }
        if let Some(addr) = listen {
            cmd.env("KEEL_HANDOFF_LISTEN", addr.to_string());
        }
        let child = ChildGuard::start(
            name,
            cmd.env("KEEL_HANDOFF_DIR", self.dir.join("authority"))
                .env("KEEL_HANDOFF_CLUSTER", "101")
                .env("KEEL_HANDOFF_KEY_FILE", self.dir.join("key")),
        );
        Master {
            child,
            link,
            admin,
            gateway,
        }
    }

    fn worker(&self, source: &Master) -> ChildGuard {
        let link = source.link;
        let config = format!(
            r#"
[node]
name = "worker"
master = "source@tcp:{link}"
role_hint = "both"
worker_threads = 2
heartbeat_interval_ms = 100
"#
        );
        ChildGuard::start("worker", &mut self.command("worker", "node", config))
    }
}

impl Drop for Cluster {
    fn drop(&mut self) {
        remove_dir_quiet(&self.dir);
    }
}

struct Master {
    child: ChildGuard,
    link: SocketAddr,
    admin: SocketAddr,
    gateway: SocketAddr,
}

impl Master {
    fn ready(&mut self, worker: &mut ChildGuard) -> Value {
        wait_http_status(
            self.gateway,
            "/ready",
            200,
            TIMEOUT,
            &mut [&mut self.child, worker],
        );
        self.snapshot()
    }

    fn admin_request(&self, method: &str, path: &str, data: Value) -> Value {
        let body = (!data.is_null()).then(|| data.to_string());
        let resp = http_request(
            self.admin,
            method,
            path,
            &[],
            body.as_deref().map(str::as_bytes),
        );
        assert_eq!(resp.status, 200, "{}", resp.body_text());
        serde_json::from_slice(&resp.body).unwrap()
    }

    fn snapshot(&self) -> Value {
        self.admin_request("GET", "/admin/v1/cluster", Value::Null)
    }

    fn admission(&self, revision: u64) -> Value {
        let settings = self.admin_request("GET", "/admin/v1/runtime", Value::Null);
        assert_eq!(settings["revision"], revision);
        settings["config"]["gateway"]["admission"]["http"]["max_requests"].clone()
    }

    fn wait_for_idle(&self, worker: &mut ChildGuard, workers: &Value) {
        let deadline = Instant::now() + TIMEOUT;
        loop {
            worker.assert_alive();
            let snapshot = self.snapshot();
            assert_eq!(&identities(&snapshot), workers);
            if snapshot["active_requests"] == 0 {
                return;
            }
            assert!(Instant::now() < deadline, "requests are still active");
            thread::sleep(Duration::from_millis(25));
        }
    }

    fn wait_for_source_exit(&self, name: &str, worker: &mut ChildGuard) {
        // The previous master is the only remote Link peer besides the surviving worker.
        let deadline = Instant::now() + TIMEOUT;
        loop {
            worker.assert_alive();
            let logs = self.admin_request(
                "GET",
                "/admin/v1/logs?event=link.session.disconnected",
                Value::Null,
            );
            if logs["records"]
                .as_array()
                .unwrap()
                .iter()
                .any(|e| e["source"] == name)
            {
                return;
            }
            assert!(
                Instant::now() < deadline,
                "{name} did not see its predecessor exit"
            );
            thread::sleep(Duration::from_millis(25));
        }
    }

    fn expect_rejected(mut self) {
        let client =
            AdminHttpClient::from_addr(self.gateway).with_timeout(Duration::from_millis(500));
        let deadline = Instant::now() + TIMEOUT;
        while self
            .child
            .child
            .as_mut()
            .unwrap()
            .try_wait()
            .unwrap()
            .is_none()
        {
            assert!(
                !matches!(client.request("GET", "/ready", None), Ok((200, _))),
                "incompatible target became ready"
            );
            assert!(
                Instant::now() < deadline,
                "incompatible target did not exit"
            );
            thread::sleep(Duration::from_millis(25));
        }
    }
}

fn identities(snapshot: &Value) -> Value {
    let nodes = snapshot["nodes"].as_array().unwrap();
    assert_eq!(nodes.len(), 1);
    let node = &nodes[0];
    assert_eq!(node["lifecycle"], "Active");
    assert_eq!(node["has_preprocess"], true);
    let replicas = node["replicas"].as_array().unwrap();
    assert_eq!(replicas.len(), 2);
    let mut ids = std::collections::BTreeMap::new();
    for replica in replicas {
        assert_eq!(replica["healthy"], true);
        let id = replica["replica_id"].as_u64().unwrap();
        ids.insert(
            id,
            json!([
                replica["role"],
                replica["replica_epoch"],
                replica["role_generation"]
            ]),
        );
    }
    assert_eq!(ids.len(), 2);
    json!([
        node["node_id"],
        node["incarnation"],
        node["assignment_generation"],
        ids
    ])
}

fn request() -> Vec<u8> {
    serde_json::to_vec(&json!({
        "model": MODEL, "stream": true, "stream_options": {"include_usage": true},
        "thinking": {"type": "disabled"}, "max_tokens": TOKENS,
        "messages": [{"role":"user","content":"Continue across the handoff."}]
    }))
    .unwrap()
}

fn long_stream(gateway: SocketAddr) {
    let response = http_request(
        gateway,
        "POST",
        "/v1/chat/completions",
        &[],
        Some(&request()),
    );
    assert_eq!(response.status, 200, "{}", response.body_text());
    let mut content = String::new();
    let mut finishes = 0;
    let mut usage = 0;
    let mut done = false;
    let text = response.body_text();
    for data in text.lines().filter_map(|l| l.strip_prefix("data: ")) {
        assert!(!done, "event after [DONE]");
        if data == "[DONE]" {
            done = true;
            continue;
        }
        let frame: Value = serde_json::from_str(data).unwrap();
        assert_eq!(frame["object"], "chat.completion.chunk", "{frame}");
        if let Some(choice) = frame["choices"].as_array().unwrap().first() {
            if let Some(delta) = choice["delta"]["content"].as_str() {
                content.push_str(delta);
            }
            if !choice["finish_reason"].is_null() {
                assert_eq!(choice["finish_reason"], "length");
                finishes += 1;
            }
        }
        if frame["usage"].is_object() {
            assert_eq!(frame["usage"]["completion_tokens"], TOKENS);
            usage += 1;
        }
    }
    // The mock samples one printable ASCII character per token.
    assert_eq!(content.len(), TOKENS);
    assert_eq!((finishes, usage, done), (1, 1, true));
}

fn start_live_decode(source: &Master) -> thread::JoinHandle<()> {
    let decoded = |snapshot: &Value| {
        snapshot["nodes"][0]["replicas"]
            .as_array()
            .unwrap()
            .iter()
            .find(|r| r["role"] == "Decode")
            .unwrap()["decoded_tokens"]
            .as_u64()
            .unwrap()
    };
    let baseline = decoded(&source.snapshot());
    let gateway = source.gateway;
    let stream = thread::spawn(move || long_stream(gateway));
    let deadline = Instant::now() + TIMEOUT;
    loop {
        let snapshot = source.snapshot();
        // A delayed heartbeat can still include both six-token probes.
        if snapshot["active_requests"] == 1 && decoded(&snapshot) > baseline + 12 {
            return stream;
        }
        assert!(
            !stream.is_finished() && Instant::now() < deadline,
            "expected live decode on source"
        );
        thread::sleep(Duration::from_millis(10));
    }
}

#[test]
fn standby_ignores_an_old_epoch_before_starting_handoff() {
    let cluster = Cluster::new();
    let authority = Authority::new(cluster.dir.join("authority"), 101);
    let first = loopback();
    let mut a = cluster.master("source", 11, MODEL, None, Some(first));
    wait_http_status(a.admin, "/health", 200, TIMEOUT, &mut [&mut a.child]);
    let mut worker = cluster.worker(&a);
    let before = a.ready(&mut worker);
    let grant = authority.read().unwrap();
    let start = cluster.dir.join("start");
    fs::write(&start, grant.owner_epoch.to_string()).unwrap();
    let mut b = cluster.master("standby", 21, MODEL, Some(first), None);
    wait_http_status(b.admin, "/health", 200, TIMEOUT, &mut [&mut b.child]);
    let client = AdminHttpClient::from_addr(b.gateway).with_timeout(Duration::from_secs(1));
    assert_chat_sse_and_json_ok(a.gateway, MODEL);
    assert!(!matches!(
        client.request("GET", "/ready", None),
        Ok((200, _))
    ));
    assert_eq!(grant, authority.read().unwrap());
    let deadline = Instant::now() + TIMEOUT;
    let epoch = loop {
        let runtime = b.admin_request("GET", "/admin/v1/runtime", Value::Null);
        if runtime["handoff_waiting"] == true {
            break runtime["master_epoch"].as_str().unwrap().to_owned();
        }
        assert!(Instant::now() < deadline);
        thread::sleep(Duration::from_millis(10));
    };
    assert_ne!(epoch, grant.owner_epoch.to_string());
    fs::write(cluster.dir.join("start.new"), epoch.as_bytes()).unwrap();
    fs::rename(cluster.dir.join("start.new"), start).unwrap();
    let after = b.ready(&mut worker);
    assert_eq!(identities(&before), identities(&after));
    assert_eq!(after["epoch"], epoch);
    assert_chat_sse_and_json_ok(b.gateway, MODEL);
}

#[test]
fn live_master_migration_preserves_workers_and_stream() {
    let cluster = Cluster::new();
    let first = loopback();
    let mut a = cluster.master("source", 11, MODEL, None, Some(first));
    wait_http_status(a.admin, "/health", 200, TIMEOUT, &mut [&mut a.child]);
    let mut worker = cluster.worker(&a);
    let before = a.ready(&mut worker);
    let workers = identities(&before);
    cluster
        .master("incompatible", 12, "other-model", Some(first), None)
        .expect_rejected();
    a.child.assert_alive();
    assert_eq!(identities(&a.snapshot()), workers);
    assert_chat_sse_and_json_ok(a.gateway, MODEL);

    let stream = start_live_decode(&a);
    let mut b = cluster.master("target", 13, MODEL, Some(first), None);
    let after = b.ready(&mut worker);
    assert_ne!(after["epoch"], before["epoch"]);
    assert_eq!(identities(&after), workers);
    assert_eq!(
        b.admin_request("GET", "/admin/v1/runtime", Value::Null)["handoff_inherited_requests"],
        1,
        "expected inherited decode on B"
    );
    assert_chat_sse_and_json_ok(a.gateway, MODEL);
    assert_chat_sse_and_json_ok(b.gateway, MODEL);
    stream.join().unwrap();

    drop(a);
    assert_chat_sse_and_json_ok(b.gateway, MODEL);
    b.wait_for_idle(&mut worker, &workers);
}

#[test]
fn successive_master_migrations_preserve_workers_and_live_settings() {
    let cluster = Cluster::new();
    let authority = Authority::new(cluster.dir.join("authority"), 101);
    let first = loopback();
    let mut a = cluster.master("source", 21, MODEL, None, Some(first));
    wait_http_status(a.admin, "/health", 200, TIMEOUT, &mut [&mut a.child]);
    let mut worker = cluster.worker(&a);
    let before = a.ready(&mut worker);
    let workers = identities(&before);
    let initial = authority.read().unwrap();
    assert_eq!(before["epoch"], initial.owner_epoch.to_string());
    assert_eq!(initial.term, 1);
    assert!(matches!(initial.phase, Phase::Initial));

    let startup = a.admission(0);
    let mut source = a;
    let first_epoch = initial.owner_epoch;
    let mut predecessor = initial;
    let second = loopback();
    // Reclaim A's gateway ID on C only after its owning session is gone.
    for (name, id, from, listen, revision, limit) in [
        ("middle", 22, first, Some(second), 0, 3),
        ("target", 21, second, None, 1, 0),
    ] {
        assert_chat_sse_and_json_ok(source.gateway, MODEL);
        let stream = start_live_decode(&source);
        let updated = source.admin_request(
            "PATCH",
            "/admin/v1/runtime",
            json!({
                "expected_revision": revision,
                "changes": {"gateway":{"admission":{"http":{"max_requests":limit}}}}
            }),
        );
        assert_eq!(updated["revision"], revision + 1);
        let mut target = cluster.master(name, id, MODEL, Some(from), listen);
        let after = target.ready(&mut worker);
        assert_eq!(
            target.admin_request("GET", "/admin/v1/runtime", Value::Null)["handoff_inherited_requests"],
            1,
            "no inherited decode on {name}"
        );
        assert_eq!(identities(&after), workers);
        let current = authority.read().unwrap();
        assert_eq!(current.term, predecessor.term + 1);
        assert_eq!(after["epoch"], current.owner_epoch.to_string());
        let Phase::Committed(proof) = &current.phase else {
            panic!("expected committed transfer to {name}");
        };
        assert_eq!(proof.transfer.source_epoch, predecessor.owner_epoch);
        assert_eq!(proof.transfer.target_epoch, current.owner_epoch);
        assert_eq!(proof.transfer.term, predecessor.term);
        assert_ne!(current.owner_epoch, first_epoch);
        assert_ne!(current.owner_epoch, predecessor.owner_epoch);

        stream.join().unwrap();
        target.wait_for_idle(&mut worker, &workers);
        assert!(source.child.terminate_and_wait(TIMEOUT).success());
        target.wait_for_source_exit(name, &mut worker);
        assert_eq!(target.admission(revision + 1), limit);
        predecessor = current;
        source = target;
    }

    let c = source;
    let denied = http_request(
        c.gateway,
        "POST",
        "/v1/chat/completions",
        &[],
        Some(&request()),
    );
    assert_eq!(denied.status, 429);
    for (action, revision, expected) in [
        ("/admin/v1/runtime/rollback", 2, json!(3)),
        ("/admin/v1/runtime/reset", 3, startup),
    ] {
        c.admin_request("POST", action, json!({"expected_revision":revision}));
        assert_eq!(c.admission(revision + 1), expected);
        assert_chat_sse_and_json_ok(c.gateway, MODEL);
    }
    c.wait_for_idle(&mut worker, &workers);
}

#[test]
fn stale_authority_and_id_conflict_cannot_take_the_source_offline() {
    let cluster = Cluster::new();
    let authority = Authority::new(cluster.dir.join("authority"), 101);
    let first = loopback();
    let mut a = cluster.master("source", 31, MODEL, None, Some(first));
    wait_http_status(a.admin, "/health", 200, TIMEOUT, &mut [&mut a.child]);
    let mut worker = cluster.worker(&a);
    let original = identities(&a.ready(&mut worker));
    let initial = authority.read().unwrap();
    cluster
        .master("collision", 31, MODEL, Some(first), None)
        .expect_rejected();
    assert_eq!(authority.read().unwrap(), initial);

    // Same epoch, cluster and secret, but the target sees an isolated
    // copy of the durable record and cannot contend for the same lock.
    let stale = Cluster::new();
    fs::copy(cluster.dir.join("key"), stale.dir.join("key")).unwrap();
    Authority::new(stale.dir.join("authority"), 101)
        .bootstrap(initial.owner_epoch)
        .unwrap();
    stale
        .master("stale", 32, MODEL, Some(first), None)
        .expect_rejected();
    // The two hosts must demonstrate exclusion before recording intent.
    assert_eq!(authority.read().unwrap(), initial);
    assert_eq!(identities(&a.ready(&mut worker)), original);
    assert_chat_sse_and_json_ok(a.gateway, MODEL);
    a.wait_for_idle(&mut worker, &original);
    let mut b = cluster.master("replacement", 32, MODEL, Some(first), None);
    assert_eq!(identities(&b.ready(&mut worker)), original);
    assert_chat_sse_and_json_ok(b.gateway, MODEL);
    assert_eq!(authority.read().unwrap().term, 2);
}

#[test]
fn old_ingress_stays_live_through_two_commits_and_exits_on_signal() {
    let cluster = Cluster::new();
    let first = loopback();
    let second = loopback();
    let mut a = cluster.master("source", 71, MODEL, None, Some(first));
    wait_http_status(a.admin, "/health", 200, TIMEOUT, &mut [&mut a.child]);
    let mut worker = cluster.worker(&a);
    let before = identities(&a.ready(&mut worker));
    let gateway = a.gateway;
    let run = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(true));
    let signal = run.clone();
    let load = thread::spawn(move || {
        let until = Instant::now() + TIMEOUT;
        let mut issued = std::collections::BTreeSet::new();
        let mut by_owner = std::collections::BTreeSet::new();
        while signal.load(Ordering::Acquire) && Instant::now() < until {
            let body = json!({"model":MODEL,"max_tokens":4,"thinking":{"type":"disabled"},
                "messages":[{"role":"user","content":"Keep this request."}]})
            .to_string();
            let response = http_request(
                gateway,
                "POST",
                "/v1/chat/completions",
                &[("X-Keel-Tier", "fast")],
                Some(body.as_bytes()),
            );
            assert_eq!(response.status, 200, "{}", response.body_text());
            let result: Value = serde_json::from_slice(&response.body).unwrap();
            let id = result["id"]
                .as_str()
                .unwrap()
                .strip_prefix("chatcmpl-")
                .unwrap()
                .parse::<u64>()
                .unwrap();
            assert!(issued.insert(id));
            by_owner.insert(id >> 48);
        }
        (issued.len(), by_owner)
    });
    thread::sleep(Duration::from_millis(60));
    let mut b = cluster.master("middle", 72, MODEL, Some(first), Some(second));
    assert_eq!(identities(&b.ready(&mut worker)), before);
    b.wait_for_source_exit("middle", &mut worker);
    a.child.assert_alive();
    assert_eq!(
        a.admin_request("GET", "/admin/v1/runtime", Value::Null)["handoff_forwarding"],
        true
    );
    assert_chat_sse_and_json_ok(a.gateway, MODEL);
    let mut c = cluster.master("target", 73, MODEL, Some(second), None);
    assert_eq!(identities(&c.ready(&mut worker)), before);
    c.wait_for_source_exit("target", &mut worker);
    for old in [&mut a, &mut b] {
        old.child.assert_alive();
        assert_chat_sse_and_json_ok(old.gateway, MODEL);
    }
    thread::sleep(Duration::from_millis(60));
    run.store(false, Ordering::Release);
    let (total, owners) = load.join().unwrap();
    eprintln!("retained ingress completed {total} unique requests on {owners:?}");
    assert_eq!(owners, std::collections::BTreeSet::from([71, 72, 73]));
    assert!(a.child.terminate_and_wait(TIMEOUT).success());
    assert_chat_sse_and_json_ok(b.gateway, MODEL);
    assert!(b.child.terminate_and_wait(TIMEOUT).success());
    assert_chat_sse_and_json_ok(c.gateway, MODEL);
    c.wait_for_idle(&mut worker, &before);
}

#[test]
fn an_idle_migration_peer_does_not_hold_shutdown() {
    let cluster = Cluster::new();
    let first = loopback();
    let mut a = cluster.master("idle-source", 81, MODEL, None, Some(first));
    wait_http_status(a.admin, "/health", 200, TIMEOUT, &mut [&mut a.child]);
    let mut socket = std::net::TcpStream::connect(first).unwrap();
    socket
        .set_read_timeout(Some(Duration::from_secs(3)))
        .unwrap();
    // Receipt of the initial hello proves the controller is waiting for this peer.
    socket.read_exact(&mut [0; 32]).unwrap();
    assert!(a.child.terminate_and_wait(Duration::from_secs(2)).success());
}
