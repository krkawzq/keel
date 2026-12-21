//! Exercise the master and GET-only UI on a shared reactor while a history
//! backend is unavailable. The recorder is process-local to this test binary.
use keel_gateway::{AdminHttpClient, AdminHttpConfig, AdminHttpServer, admin::ReadOnlyUi};
use keel_history::{Backend, BackendError, History};
use keel_link::{EndpointOpts, Link, LinkConfig};
use keel_observability::{self as obs, Event, Page, Query, Record, View};
use keel_runtime::{LoopConfig, LoopId, Runtime, sync::oneshot};
use serde_json::Value;
use std::sync::{Arc, Mutex, mpsc};
use std::time::Duration;

struct Archive {
    entered: mpsc::Sender<()>,
    resume: Mutex<mpsc::Receiver<()>>,
}
impl Backend for Archive {
    fn destination(&self) -> String {
        "test".into()
    }
    fn insert(&self, _: &[Record]) -> Result<(), BackendError> {
        Ok(())
    }
    fn query(&self, q: &Query) -> Result<Page, BackendError> {
        if q.view == View::Incidents {
            return Err(BackendError::Internal);
        }
        if q.view == View::Logs {
            let _ = self.entered.send(());
            self.resume
                .lock()
                .unwrap()
                .recv_timeout(Duration::from_secs(5))
                .unwrap();
        }
        Ok(Page {
            records: vec![Record {
                event: "archived".into(),
                request_id: q.request_id.clone(),
                ..Default::default()
            }],
            source: "history".into(),
            truncated: false,
        })
    }
}

fn get(client: &AdminHttpClient, path: &str) -> Value {
    let (status, body) = client.request("GET", path, None).unwrap();
    assert_eq!(status, 200, "{path} {body}");
    serde_json::from_str(&body).unwrap()
}

#[test]
fn master_observations_are_queryable_while_history_is_stalled() {
    let guard = obs::start(
        obs::Config {
            stderr: false,
            ..Default::default()
        },
        "admin-test",
        None,
    )
    .unwrap();
    let (entered, started) = mpsc::channel();
    let (resume, wait) = mpsc::channel();
    let archive = Archive {
        entered,
        resume: Mutex::new(wait),
    };
    let history = Arc::new(History::start(Arc::new(archive), Default::default()).unwrap());
    let runtime = Runtime::builder()
        .add_loop(LoopConfig::thread("admin-observations"))
        .build()
        .unwrap();
    let handle = runtime.loop_handle(LoopId(0));
    let link = Link::new_runtime(LinkConfig {
        name: "admin-test".into(),
        ..LinkConfig::default()
    })
    .unwrap();
    let router = link.endpoint("router", EndpointOpts::default()).unwrap();
    let server = || {
        AdminHttpServer::new(
            AdminHttpConfig {
                bind: "127.0.0.1:0".parse().unwrap(),
                rpc_timeout: Duration::from_millis(500),
                ..Default::default()
            },
            link.clone(),
            router.addr(),
        )
        .unwrap()
    };
    let listen = |server: AdminHttpServer| {
        let client =
            AdminHttpClient::from_addr(server.local_addr()).with_timeout(Duration::from_secs(3));
        let (stop, recv) = oneshot::channel();
        let join = server.serve_on(
            &handle,
            Box::pin(async move {
                let _ = recv.await;
            }),
        );
        (client, stop, join)
    };
    let admin = server().with_observability(Some(history));
    let base = admin.local_addr().to_string();
    let (master, stop, join) = listen(admin);
    let (monitor, stop_ui, join_ui) = listen(server().with_observability(None).with_read_only_ui(
        ReadOnlyUi {
            html: "",
            css: "",
            js: "",
        },
    ));
    let (private, stop_private, join_private) = listen(server());
    let settings = "/admin/v1/observability";
    assert_eq!(private.request("GET", settings, None).unwrap().0, 404);
    assert_eq!(get(&master, settings)["history_enabled"], true);
    assert_eq!(get(&monitor, settings)["history_enabled"], false);
    assert_eq!(
        monitor
            .request("GET", "/admin/v1/logs?source=history", None)
            .unwrap()
            .0,
        404
    );
    let change = r#"{"level":"debug","duration_secs":10}"#;
    assert_eq!(
        monitor.request("PATCH", settings, Some(change)).unwrap().0,
        405
    );
    for invalid in [
        r#"{"sample_ratio":2}"#,
        r#"{"component":"gateway"}"#,
        r#"{"level":null}"#,
        r#"{"request_id":"bad"}"#,
        r#"{"unknown":1}"#,
    ] {
        assert_eq!(
            master.request("PATCH", settings, Some(invalid)).unwrap().0,
            400
        );
    }
    assert_eq!(
        master.request("PATCH", settings, Some(change)).unwrap().0,
        200
    );
    assert_eq!(get(&master, settings)["level"], "debug");
    assert_eq!(
        master.request("PATCH", settings, Some("{}")).unwrap().0,
        200
    );
    assert_eq!(get(&master, settings)["level"], "info");

    let id = obs::new_id();
    let detail = format!("/admin/v1/requests/{id:032x}");
    Event::new("gateway", "request.started")
        .trace(id)
        .text("model", "tiny")
        .emit();
    Event::new("router", "router.queued")
        .trace(id)
        .num("node", 42)
        .text("stage", "prefill_queue")
        .emit();
    guard.flush();
    assert_eq!(get(&monitor, &detail)["active"]["fields"]["node"], 42);
    let live = "/admin/v1/requests?active=true&node=42&stage=prefill_queue";
    assert_eq!(
        get(&monitor, live)["records"][0]["request_id"],
        format!("{id:032x}")
    );
    Event::new("gateway", "request.failed")
        .warn()
        .trace(id)
        .text("outcome", "failed")
        .emit();
    guard.flush();
    assert_eq!(get(&master, live)["records"].as_array().unwrap().len(), 0);
    let result = get(&master, &detail);
    assert_eq!(result["coverage"]["has_start"], true);
    assert_eq!(result["coverage"]["has_terminal"], true);
    for report in obs::REPORTS {
        let path = format!("/admin/v1/{report}");
        let page = get(&monitor, &path);
        assert_eq!(page["source"], "memory");
        if *report == "series" {
            assert_eq!(
                page["points"].as_array().unwrap().last().unwrap()["failed"],
                1
            );
        }
        if *report == "requests/stats" {
            assert_eq!(page["total"]["failed"], 1);
        }
        assert_eq!(monitor.request("PATCH", &path, Some("{}")).unwrap().0, 405);
    }
    let first = get(&monitor, &format!("{detail}?limit=1"));
    let cursor = first["next_cursor"].as_str().unwrap();
    let second = get(&monitor, &format!("{detail}?limit=1&cursor={cursor}"));
    assert_eq!(second["records"][0]["event"], "router.queued");
    for bad in [
        "min_ttft_us=-1",
        "retry=yes",
        "cursor=bad",
        "frontier_hit=%20",
    ] {
        assert_eq!(
            monitor
                .request("GET", &format!("/admin/v1/requests?{bad}"), None)
                .unwrap()
                .0,
            400
        );
    }
    let records = result["records"].as_array().unwrap();
    assert_eq!(records.first().unwrap()["event"], "request.started");
    assert_eq!(records.last().unwrap()["event"], "request.failed");
    assert_eq!(
        get(&master, "/admin/v1/requests?outcome=failed")["records"][0]["request_id"],
        format!("{id:032x}")
    );
    assert_eq!(
        get(&master, "/admin/v1/incidents?event=request.failed")["records"][0]["request_id"],
        format!("{id:032x}")
    );
    assert_eq!(
        get(&master, "/admin/v1/logs?event=admin.mutation&limit=1")["records"][0]["fields"]["audit"],
        true
    );
    assert_eq!(
        get(&master, &format!("{detail}?source=history"))["records"][0]["event"],
        "archived"
    );
    let (status, body) = master
        .request("GET", "/admin/v1/incidents?source=history", None)
        .unwrap();
    assert_eq!(status, 503);
    assert!(!body.contains("Internal"));

    for cmd in [
        format!("request {id:032x} --source history"),
        "requests --active --node 42 --stalled-for 10s".to_owned(),
        "observability set --sample-ratio 0.5 --duration 1m".to_owned(),
        "observability reset".to_owned(),
    ] {
        let mut args = vec!["--master-http".to_owned(), base.clone()];
        args.extend(cmd.split_whitespace().map(str::to_owned));
        keel_gateway::admin_cli::run_admin_cli("test", args).unwrap();
    }
    let client = master.clone();
    let pending = std::thread::spawn(move || {
        client
            .request("GET", "/admin/v1/logs?source=history", None)
            .unwrap()
    });
    started.recv_timeout(Duration::from_secs(2)).unwrap();
    assert_eq!(get(&master, "/health")["status"], "ok");
    let (status, metrics) = monitor.request("GET", "/metrics", None).unwrap();
    assert_eq!(status, 200);
    assert!(metrics.contains("admin-test"));
    assert_eq!(get(&master, &detail)["source"], "memory");
    assert_eq!(pending.join().unwrap().0, 504);
    resume.send(()).unwrap();
    for stop in [stop, stop_ui, stop_private] {
        stop.send(()).unwrap();
    }
    for task in [join, join_ui, join_private] {
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        while !task.is_finished() {
            assert!(std::time::Instant::now() < deadline);
            std::thread::sleep(Duration::from_millis(5));
        }
    }
    runtime.shutdown();
}
