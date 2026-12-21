use std::sync::mpsc;
use std::time::Duration;

use keel_multithread::{LaneConfig, Pool, PoolConfig, Shutdown};
use keel_observability as obs;
use keel_runtime::{LoopConfig, LoopId, Runtime};

#[test]
fn busy_worker_and_slow_loop_are_visible_without_waiting_for_completion() {
    let service = obs::start(
        obs::Config {
            stderr: false,
            ..Default::default()
        },
        "worker",
        None,
    )
    .unwrap();
    let pool = Pool::new(PoolConfig {
        threads: 1,
        lanes: vec![LaneConfig::new("work")],
        ..PoolConfig::default()
    })
    .unwrap();
    let group = pool.group(&pool.lane("work").unwrap());
    let (release, blocked) = mpsc::channel();
    let (started, ready) = mpsc::channel();
    let first = group.spawn(move || {
        started.send(()).unwrap();
        blocked.recv_timeout(Duration::from_secs(10)).unwrap();
    });
    ready.recv_timeout(Duration::from_secs(10)).unwrap();
    let queued = group.spawn(|| 42);
    let runtime = Runtime::builder()
        .add_loop(LoopConfig::current("observe"))
        .slow_callback(Duration::from_micros(100))
        .build()
        .unwrap();
    runtime
        .block_on(LoopId(0), async {
            std::thread::sleep(Duration::from_millis(1));
        })
        .unwrap();
    obs::sources::collect();
    let sample = obs::metrics();
    assert!(
        sample
            .lines()
            .any(|s| s == "keel_pool_queued_tasks{source=\"worker\"} 1"),
        "{sample}"
    );
    service.flush();
    let slow = obs::query(obs::Query {
        event: "runtime.slow_callback".into(),
        ..Default::default()
    })
    .unwrap();
    assert!(
        slow.records
            .iter()
            .any(|s| s.fields["loop"] == "observe"
                && s.fields["duration_us"].as_u64().unwrap() >= 100)
    );
    release.send(()).unwrap();
    first.join().unwrap();
    assert_eq!(queued.join().unwrap(), 42);
    drop(group);
    pool.shutdown(Shutdown::Drain);
    obs::sources::collect();
    let sample = obs::metrics();
    assert!(
        sample
            .lines()
            .any(|s| s == "keel_pool_completed_tasks_total{source=\"worker\"} 2"),
        "{sample}"
    );
}
