//! Dependencies within a batch and across batches, `op_done`, `hold`, and
//! GPU readiness of batches without GPU work.

mod common;

use std::sync::{Arc, mpsc};
use std::time::{Duration, Instant};

use common::*;
use keel_transport::*;
use parking_lot::Mutex;

/// Host memory on the first NUMA node, so copies queue behind each other.
fn near(f: &Fabric, len: u64) -> Region {
    let numa = f.capabilities().numa.first().map(|n| n.node);
    f.alloc_host(
        len,
        HostOpts {
            numa,
            ..HostOpts::default()
        },
    )
    .unwrap()
}

/// A batch that keeps the copy threads busy for a while: a large copy into
/// memory not yet faulted in.
fn blocker(f: &Fabric) -> (Ticket, Region, Region) {
    let len = 1 << 30;
    let numa = f.capabilities().numa.first().map(|n| n.node);
    let lazy = HostOpts {
        numa,
        lock: false,
        ..HostOpts::default()
    };
    let (src, dst) = (
        f.alloc_host(len, lazy).unwrap(),
        f.alloc_host(len, lazy).unwrap(),
    );
    let t = f.submit(
        single(Loc::span(&src, 0, len), Loc::span(&dst, 0, len)),
        SubmitOpts::default(),
    );
    (t, src, dst)
}

/// A chain of copies, each reading what the one before wrote: dependent
/// operations see their dependencies' results.
#[test]
fn dependent_operations_run_in_order() {
    let f = fabric("chain");
    let len: u64 = 32 << 20;
    let regions: Vec<Region> = (0..5)
        .map(|_| f.alloc_host(len, HostOpts::default()).unwrap())
        .collect();
    let mut rng = Rng::new(60);
    for round in 0..4 {
        rng.fill(bytes(&regions[0]));
        let mut batch = Batch::default();
        let mut prev: Option<u32> = None;
        for w in regions.windows(2) {
            // Reverse page order each hop, so a premature read is visible.
            let pages: Vec<u32> = (0..(len / 65536) as u32).rev().collect();
            let op = Op::moves(vec![Transfer::new(
                Loc::pages(&w[0], 0, 65536, 65536, pages),
                Loc::span(&w[1], 0, len),
            )]);
            prev = Some(batch.push(match prev {
                Some(p) => op.after(&[p]),
                None => op,
            }));
        }
        let t = f.submit(batch, SubmitOpts::default());
        let c = t.wait();
        assert_ok(&c);
        for i in 0..4 {
            assert_eq!(t.op_done(i), Some(true));
        }
        // Four reversals restore the order.
        assert!(bytes(&regions[4]) == bytes(&regions[0]), "round {round}");
    }
}

/// A failed operation skips what depends on it, transitively and through
/// operations without transfers; independent operations still run.
#[test]
fn failures_skip_dependents() {
    let f = fabric("skip");
    let h = f.alloc_host(1 << 20, HostOpts::default()).unwrap();
    let g = f.alloc_host(1 << 20, HostOpts::default()).unwrap();
    let good = |o: u64| Transfer::new(Loc::span(&h, o, 100), Loc::span(&g, o, 100));
    let bad = Transfer::new(Loc::span(&h, 0, 100), Loc::span(&g, 1 << 20, 100));
    let mut b = Batch::default();
    let failing = b.push(Op::moves(vec![good(0), bad]));
    let empty = b.push(Op::moves(vec![]).after(&[failing]));
    b.push(Op::moves(vec![good(200), good(400)]).after(&[empty]));
    let free = b.push(Op::moves(vec![good(600)]));
    b.push(Op::moves(vec![good(800)]).after(&[free, free]));
    // Dependencies must be earlier operations.
    b.push(Op::moves(vec![good(1000)]).after(&[5]));
    b.push(Op::moves(vec![good(1200)]).after(&[5]));
    let t = f.submit(b, SubmitOpts::default());
    let c = t.wait();
    assert_eq!(c.status, Status::Partial);
    assert_eq!(
        kinds(&c),
        vec![
            (0, 1, None, "invalid"),
            (1, 0, None, "skipped"),
            (2, 0, None, "skipped"),
            (2, 1, None, "skipped"),
            (5, 0, None, "invalid"),
            (6, 0, None, "skipped"),
        ]
    );
    // `op_done` agrees with the completion.
    for op in 0..7u32 {
        assert_eq!(
            t.op_done(op),
            Some(!c.failed.iter().any(|x| x.op == op)),
            "op {op}"
        );
    }
    assert_eq!(t.op_done(7), None);
    assert!(
        bytes(&g)[600..700] == bytes(&h)[600..700] && bytes(&g)[800..900] == bytes(&h)[800..900]
    );
}

/// `SubmitOpts::after`: a batch starts once its dependencies have succeeded,
/// and is skipped when one has not.
#[test]
fn batches_wait_for_the_batches_they_depend_on() {
    let f = fabric("after");
    let (block, _s, _d) = blocker(&f);
    let len: u64 = 8 << 20;
    let (a, b, c) = (near(&f, len), near(&f, len), near(&f, len));
    Rng::new(61).fill(bytes(&a));
    let first = f.submit(
        single(Loc::span(&a, 0, len), Loc::span(&b, 0, len)),
        SubmitOpts {
            after: vec![block.clone()],
            ..SubmitOpts::default()
        },
    );
    let second = f.submit(
        single(Loc::span(&b, 0, len), Loc::span(&c, 0, len)),
        SubmitOpts {
            after: vec![first.clone()],
            ..SubmitOpts::default()
        },
    );
    // Nothing of the second has run while the blocker holds the first.
    assert!(first.try_get().is_none() && second.op_done(0).is_none());
    assert_ok(&second.wait());
    assert!(block.try_get().is_some() && first.try_get().is_some());
    assert!(bytes(&c) == bytes(&a));

    // A failed dependency skips the whole batch.
    let failed = f.submit(
        single(Loc::span(&a, 0, 10), Loc::span(&b, len, 10)),
        SubmitOpts::default(),
    );
    let mut two = Batch::new(vec![Op::moves(vec![Transfer::new(
        Loc::span(&a, 0, 10),
        Loc::span(&c, 0, 10),
    )])]);
    // An operation without transfers is reported at transfer 0.
    two.push(Op::moves(vec![]));
    let skipped = f
        .submit(
            two,
            SubmitOpts {
                after: vec![failed.clone(), first.clone()],
                ..SubmitOpts::default()
            },
        )
        .wait();
    assert_eq!(skipped.status, Status::Failed);
    assert_eq!(
        kinds(&skipped),
        vec![(0, 0, None, "skipped"), (1, 0, None, "skipped")]
    );

    // Batches of another fabric cannot be waited for.
    let other = fabric("after-other");
    let h = other.alloc_host(4096, HostOpts::default()).unwrap();
    let foreign = other.submit(
        single(Loc::span(&h, 0, 10), Loc::span(&h, 100, 10)),
        SubmitOpts::default(),
    );
    let c2 = f
        .submit(
            single(Loc::span(&a, 0, 10), Loc::span(&b, 0, 10)),
            SubmitOpts {
                after: vec![foreign],
                ..SubmitOpts::default()
            },
        )
        .wait();
    assert_eq!(kinds(&c2), vec![(0, 0, None, "invalid")]);
}

/// A batch waiting for another is cancelled, or times out, without waiting
/// for it.
#[test]
fn waiting_batches_cancel_and_time_out() {
    let f = fabric("waitcancel");
    let (block, _s, _d) = blocker(&f);
    let h = f.alloc_host(4096, HostOpts::default()).unwrap();
    let t = f.submit(
        single(Loc::span(&h, 0, 10), Loc::span(&h, 100, 10)),
        SubmitOpts {
            after: vec![block.clone()],
            ..SubmitOpts::default()
        },
    );
    t.cancel();
    let c = t
        .wait_timeout(Duration::from_secs(5))
        .expect("a cancelled batch completes at once");
    assert_eq!(c.status, Status::Cancelled);
    let soon = Instant::now() + Duration::from_millis(5);
    let t = f.submit(
        single(Loc::span(&h, 0, 10), Loc::span(&h, 100, 10)),
        SubmitOpts {
            after: vec![block.clone()],
            deadline: Some(soon),
            ..SubmitOpts::default()
        },
    );
    let c = t
        .wait_timeout(Duration::from_secs(5))
        .expect("a batch past its deadline completes at once");
    assert_eq!(c.status, Status::TimedOut);
    assert!(
        block.try_get().is_none(),
        "the blocker finished first; the test proves nothing"
    );
    assert_ok(&block.wait());
}

/// Held objects are released only after the batch's result is in.
#[test]
fn held_objects_outlive_the_batch() {
    struct Probe {
        ticket: Arc<Mutex<Option<Ticket>>>,
        completed_first: mpsc::Sender<bool>,
    }
    impl Drop for Probe {
        fn drop(&mut self) {
            let done = self
                .ticket
                .lock()
                .as_ref()
                .is_some_and(|t| t.try_get().is_some());
            let _ = self.completed_first.send(done);
        }
    }
    let f = fabric("hold");
    let (block, _s, _d) = blocker(&f);
    let h = f.alloc_host(4096, HostOpts::default()).unwrap();
    let slot = Arc::new(Mutex::new(None));
    let (completed_first, dropped) = mpsc::channel();
    let probe: Owner = Arc::new(Probe {
        ticket: slot.clone(),
        completed_first,
    });
    let weak = Arc::downgrade(&probe);
    let mut batch = single(Loc::span(&h, 0, 10), Loc::span(&h, 100, 10));
    batch.hold(probe);
    let t = f.submit(
        batch,
        SubmitOpts {
            after: vec![block],
            ..SubmitOpts::default()
        },
    );
    *slot.lock() = Some(t.clone());
    assert!(weak.upgrade().is_some());
    assert_ok(&t.wait());
    // The last strong reference disappears before Drop finishes inspecting the ticket.
    assert!(
        dropped
            .recv_timeout(Duration::from_secs(5))
            .expect("probe was not released")
    );
    assert!(weak.upgrade().is_none());
}

/// Without GPU work a batch, and each of its operations, is enqueued at
/// once and done when it completes; a scope must name operations of the
/// batch.
#[test]
fn batches_without_gpu_work_are_enqueued() {
    let f = fabric("gpustate");
    let (block, _s, _d) = blocker(&f);
    assert_eq!(block.gpu_state(None), GpuState::Enqueued);
    assert_eq!(block.gpu_state(Some(&[0])), GpuState::Enqueued);
    assert!(matches!(
        block.try_enqueue_wait(0, Some(&[0, 1])),
        Err(Error::Invalid(_))
    ));
    block.wait();
    assert_eq!(block.gpu_state(None), GpuState::Done);
    assert_eq!(block.gpu_state(Some(&[0])), GpuState::Done);
}
