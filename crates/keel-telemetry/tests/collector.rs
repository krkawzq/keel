//! Isolate the process-wide observation recorder from transport-only unit tests.
use keel_link::{Addr, DialSpec, EpId, Link, LinkAddr, LinkConfig, Retry};
use keel_observability::{self as obs, Config, Query, Record, View};
use std::sync::mpsc;
use std::time::{Duration, Instant};

#[test]
fn master_exports_remote_events_and_keeps_metrics_out_of_request_history() {
    let (tx, rx) = mpsc::channel();
    let recorder = obs::start(
        Config {
            stderr: false,
            ..Default::default()
        },
        "control",
        Some(Box::new(move |batch| {
            for record in batch.iter().filter(|r| r.source == "worker") {
                tx.send(record.event.clone()).unwrap();
            }
        })),
    )
    .unwrap();
    let master = Link::new(LinkConfig {
        name: "control".into(),
        listen: Some(LinkAddr::Tcp("127.0.0.1:0".parse().unwrap())),
        ..Default::default()
    })
    .unwrap();
    let _collector = keel_telemetry::master(&master).unwrap();
    let worker = Link::new(LinkConfig {
        name: "worker".into(),
        ..Default::default()
    })
    .unwrap();
    let peer = worker
        .dial(DialSpec {
            name: master.name().into(),
            addr: master.local_addr().unwrap(),
            retry: Retry::Never,
        })
        .unwrap();
    let sender = keel_telemetry::forward(
        &worker,
        Addr {
            peer,
            ep: EpId::of("router"),
        },
    )
    .unwrap();
    let id = format!("{:032x}", obs::new_id());
    let base = Record {
        source: worker.name().into(),
        instance: "worker1".into(),
        level: "info".into(),
        ..Default::default()
    };
    sender.submit(&[
        Record {
            sequence: 1,
            component: "gateway".into(),
            event: "request.completed".into(),
            request_id: id.clone(),
            ..base.clone()
        },
        Record {
            sequence: 2,
            component: "observability".into(),
            event: "telemetry.metrics".into(),
            fields: serde_json::Map::from_iter([("keel_worker_tokens_total".into(), 42.into())]),
            ..base
        },
    ]);
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        master.poll();
        worker.poll();
        if obs::metrics().lines().any(|line| {
            line.starts_with("keel_worker_tokens_total{")
                && line.contains("source=\"worker\"")
                && line.ends_with(" 42")
        }) {
            break;
        }
        assert!(Instant::now() < deadline);
        std::thread::sleep(Duration::from_millis(1));
    }
    recorder.flush();
    assert_eq!(rx.try_iter().collect::<Vec<_>>(), ["request.completed"]);
    let page = obs::query(Query {
        view: View::Requests,
        request_id: id,
        ..Default::default()
    })
    .unwrap();
    assert_eq!(page.records.len(), 1);
    assert_eq!(page.records[0].source, worker.name());
}
