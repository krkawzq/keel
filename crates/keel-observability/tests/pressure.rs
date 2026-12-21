use keel_observability::{self as obs, Config, Event, Query, View};
use std::sync::mpsc;
use std::time::Duration;

#[test]
fn stalled_exporter_never_blocks_producers_and_reserves_terminal_capacity() {
    let (started, ready) = mpsc::sync_channel(1);
    let (resume, gate) = mpsc::sync_channel(1);
    let guard = obs::start(
        Config {
            stderr: false,
            queue_capacity: 64,
            ..Config::default()
        },
        "gateway",
        Some(Box::new(move |batch| {
            if batch.iter().any(|e| e.event == "service.started") {
                started.send(()).unwrap();
                gate.recv_timeout(Duration::from_secs(5)).unwrap();
            }
        })),
    )
    .unwrap();
    ready.recv_timeout(Duration::from_secs(2)).unwrap();
    std::thread::scope(|s| {
        for n in 1..=4 {
            s.spawn(move || {
                for i in 0..2000 {
                    Event::new("router", "router.stage")
                        .req(n)
                        .num("index", i)
                        .emit();
                }
            });
        }
    });
    let id = obs::new_id();
    Event::new("gateway", "request.started").trace(id).emit();
    Event::new("gateway", "request.completed")
        .trace(id)
        .num("ttft_us", 7_000_000)
        .emit();
    assert!(obs::status()["dropped"].as_u64().unwrap() > 0);
    resume.send(()).unwrap();
    guard.flush();
    let incidents = obs::query(Query {
        view: View::Incidents,
        request_id: format!("{id:032x}"),
        ..Query::default()
    })
    .unwrap();
    assert_eq!(incidents.records.len(), 1);
    assert_eq!(incidents.records[0].event, "request.completed");
    assert_eq!(obs::status()["active"], 0);
}
