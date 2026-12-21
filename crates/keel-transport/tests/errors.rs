//! Validation, deadlines, cancellation, priorities and completion delivery.

mod common;

use std::time::{Duration, Instant};

use common::*;
use keel_transport::*;

fn one_error(f: &Fabric, t: Transfer) -> Error {
    let c = run(f, moves(vec![t], 0));
    assert_eq!(c.status, Status::Failed, "{c:?}");
    assert_eq!(c.failed.len(), 1);
    assert_eq!(c.failed[0].dst, None);
    c.failed[0].error.clone()
}

/// Every validation rule, each failing only its transfer.
#[test]
fn malformed_transfers_fail_individually() {
    let dir = TempDir::new();
    let f = fabric("bad");
    let h = f.alloc_host(1 << 20, HostOpts::default()).unwrap();
    let h2 = f.alloc_host(1 << 20, HostOpts::default()).unwrap();
    let file = open_file(&f, &dir.file("x.bin"), 1 << 20);
    let other = fabric("other");
    let foreign = other.alloc_host(4096, HostOpts::default()).unwrap();
    let t = Transfer::new;

    let invalid = |e: Error| assert!(matches!(e, Error::Invalid(_)), "{e:?}");
    // Out of bounds, including overflowing offsets, pages and windows.
    invalid(one_error(
        &f,
        t(Loc::span(&h, (1 << 20) - 10, 20), Loc::span(&h2, 0, 20)),
    ));
    invalid(one_error(
        &f,
        t(Loc::span(&h, u64::MAX - 1, 4), Loc::span(&h2, 0, 4)),
    ));
    invalid(one_error(
        &f,
        t(
            Loc::pages(&h, 0, 4096, 4096, vec![0, 256]),
            Loc::span(&h2, 0, 8192),
        ),
    ));
    invalid(one_error(
        &f,
        t(
            Loc::pages(&h, 0, u64::MAX / 2, 4096, vec![3]),
            Loc::span(&h2, 0, 4096),
        ),
    ));
    invalid(one_error(
        &f,
        t(
            Loc::pages(&h, 0, 4096, 4096, 250..260),
            Loc::span(&h2, 0, 40960),
        ),
    ));
    invalid(one_error(
        &f,
        t(
            Loc::extents(&h, vec![(0, 10), (1 << 20, 1)]),
            Loc::span(&h2, 0, 11),
        ),
    ));
    invalid(one_error(
        &f,
        t(Loc::span(&h, 0, 100).slice(50, 51), Loc::span(&h2, 0, 51)),
    ));
    let narrow = Loc::span(&h, 0, 100).slice(20, 5);
    invalid(one_error(&f, t(narrow.slice(4, 2), Loc::span(&h2, 0, 2))));
    invalid(one_error(
        &f,
        t(narrow.slice(0, 10).slice(0, 1), Loc::span(&h2, 0, 1)),
    ));
    invalid(one_error(
        &f,
        t(
            Loc::pages(&file, 0, 2048, 2048, 0..2),
            Loc::span(&h2, 0, 4096),
        ),
    ));
    invalid(one_error(
        &f,
        t(Loc::span(&h, 0, 4096), Loc::span(&file, 1 << 20, 4096)),
    ));
    // Unequal lengths, also of one destination of several.
    invalid(one_error(
        &f,
        t(Loc::span(&h, 0, 4096), Loc::span(&h2, 0, 4097)),
    ));
    invalid(one_error(
        &f,
        t(
            Loc::pages(&h, 0, 8192, 4096, vec![1, 2]),
            Loc::span(&h2, 0, 4096),
        ),
    ));
    invalid(one_error(
        &f,
        Transfer::fanout(
            Loc::span(&h, 0, 64),
            vec![Loc::span(&h2, 0, 64), Loc::span(&h2, 64, 63)],
        ),
    ));
    invalid(one_error(
        &f,
        Transfer::fanout(Loc::span(&h, 0, 64), vec![]),
    ));
    // File alignment: offset, length, page length, page start, extents,
    // window.
    invalid(one_error(
        &f,
        t(Loc::span(&h, 0, 4096), Loc::span(&file, 512, 4096)),
    ));
    invalid(one_error(
        &f,
        t(Loc::span(&file, 0, 4000), Loc::span(&h, 0, 4000)),
    ));
    invalid(one_error(
        &f,
        t(
            Loc::pages(&file, 0, 8192, 2048, vec![0, 1]),
            Loc::span(&h, 0, 4096),
        ),
    ));
    invalid(one_error(
        &f,
        t(
            Loc::pages(&file, 1024, 8192, 4096, vec![0]),
            Loc::span(&h, 0, 4096),
        ),
    ));
    invalid(one_error(
        &f,
        t(
            Loc::extents(&file, vec![(0, 4096), (8192, 100)]),
            Loc::span(&h, 0, 4196),
        ),
    ));
    invalid(one_error(
        &f,
        t(
            Loc::span(&file, 0, 8192).slice(512, 4096),
            Loc::span(&h, 0, 4096),
        ),
    ));
    // Overlap: source and destination, two destinations, within one region.
    invalid(one_error(
        &f,
        t(Loc::span(&h, 0, 8192), Loc::span(&h, 4096, 8192)),
    ));
    invalid(one_error(
        &f,
        t(
            Loc::pages(&h, 0, 4096, 4096, vec![5, 9]),
            Loc::pages(&h, 0, 4096, 4096, vec![7, 9]),
        ),
    ));
    invalid(one_error(
        &f,
        t(
            Loc::span(&h, 0, 100),
            Loc::extents(&h, vec![(1000, 50), (99, 50)]),
        ),
    ));
    invalid(one_error(
        &f,
        Transfer::fanout(
            Loc::span(&h, 0, 100),
            vec![Loc::span(&h2, 0, 100), Loc::span(&h2, 99, 100)],
        ),
    ));
    // A region of another fabric.
    invalid(one_error(
        &f,
        t(Loc::span(&foreign, 0, 64), Loc::span(&h, 0, 64)),
    ));
    // Inline sources are bounded.
    invalid(one_error(
        &f,
        Transfer::inline(
            vec![0u8; INLINE_MAX + 1],
            Loc::span(&h, 0, INLINE_MAX as u64 + 1),
        ),
    ));

    // Disjoint parts of one region are fine, as are empty transfers, pages
    // that repeat in a source, and zero-length pages.
    assert_ok(&run(
        &f,
        single(Loc::span(&h, 0, 4096), Loc::span(&h, 4096, 4096)),
    ));
    assert_ok(&run(&f, single(Loc::span(&h, 0, 0), Loc::span(&h2, 7, 0))));
    assert_ok(&run(
        &f,
        single(
            Loc::pages(&h, 0, 4096, 4096, vec![3, 3]),
            Loc::span(&h2, 0, 8192),
        ),
    ));
    assert_ok(&run(
        &f,
        single(Loc::pages(&h, 0, 4096, 0, vec![1, 2]), Loc::span(&h2, 0, 0)),
    ));
    assert_ok(&run(&f, Batch::default()));
    assert_ok(&run(&f, Batch::new(vec![Op::moves(vec![])])));
}

#[test]
fn partial_and_failed_batches_report_each_transfer() {
    let f = fabric("partial");
    let h = f.alloc_host(1 << 16, HostOpts::default()).unwrap();
    let g = f.alloc_host(1 << 16, HostOpts::default()).unwrap();
    let good = || Transfer::new(Loc::span(&h, 0, 100), Loc::span(&g, 0, 100));
    let bad = || Transfer::new(Loc::span(&h, 0, 100), Loc::span(&g, 1 << 16, 100));
    let c = run(
        &f,
        Batch {
            tag: 5,
            ..Batch::new(vec![
                Op::moves(vec![good(), bad()]),
                Op::moves(vec![bad(), good()]),
            ])
        },
    );
    assert_eq!(c.status, Status::Partial);
    assert_eq!(
        kinds(&c),
        vec![(0, 1, None, "invalid"), (1, 0, None, "invalid")]
    );
    let c = run(&f, moves(vec![bad(), bad()], 6));
    assert_eq!(c.status, Status::Failed);
}

#[test]
fn files_must_be_aligned_and_device_memory_must_be_real() {
    let dir = TempDir::new();
    let f = fabric("open");
    assert!(matches!(
        f.open_file(&dir.file("a"), 1000, FileOpts::default()),
        Err(Error::Invalid(_))
    ));
    assert!(matches!(
        f.open_file(
            &dir.file("b"),
            4096,
            FileOpts {
                align: Some(3000),
                ..FileOpts::default()
            }
        ),
        Err(Error::Invalid(_))
    ));
    assert!(matches!(
        f.open_file(
            &dir.file("missing"),
            4096,
            FileOpts {
                create: false,
                ..FileOpts::default()
            }
        ),
        Err(Error::Io(_))
    ));
    let r = f
        .open_file(
            &dir.file("c"),
            8192,
            FileOpts {
                align: Some(512),
                ..FileOpts::default()
            },
        )
        .unwrap();
    assert_eq!(r.align(), 512);
    assert_eq!(r.kind(), RegionKind::File);
    let h = f.alloc_host(4096, HostOpts::default()).unwrap();
    let t = f.submit(
        single(Loc::span(&h, 0, 1), Loc::span(&h, 1, 1)),
        SubmitOpts::default(),
    );
    match f.capabilities().cuda {
        None => {
            assert!(matches!(
                unsafe { f.register_device(0, 0x1000, 4096, None) },
                Err(Error::Unsupported(_))
            ));
            assert!(matches!(
                t.enqueue_wait(0, None),
                Err(Error::Unsupported(_))
            ));
            assert!(matches!(
                t.try_enqueue_wait(0, None),
                Err(Error::Unsupported(_))
            ));
            t.wait();
        }
        Some(caps) => {
            // The kernels cannot check bounds, so registration checks the
            // memory itself.
            assert!(matches!(
                unsafe { f.register_device(0, 0x1000, 4096, None) },
                Err(Error::Invalid(_))
            ));
            let n = caps.gpus.len() as u32;
            assert!(matches!(
                unsafe { f.register_device(n, 0x1000, 4096, None) },
                Err(Error::Invalid(_))
            ));
            // A completed batch has nothing left to wait for.
            t.wait();
            t.enqueue_wait(0, None).unwrap();
            assert!(t.try_enqueue_wait(0, None).unwrap());
        }
    }
    assert_eq!(t.gpu_state(None), GpuState::Done);
    assert!(matches!(f.share_host(&h), Err(Error::Invalid(_))));
}

/// Host memory on the first NUMA node. Copy threads keep one FIFO queue per
/// node, so batches meant to queue behind a blocker must share its node.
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

/// A large copy that keeps every copy thread busy for a while.
struct Blocker {
    _src: Region,
    _dst: Region,
    ticket: Ticket,
}

fn blocker(f: &Fabric, prio: Priority) -> Blocker {
    let len = 256 << 20;
    let (src, dst) = (near(f, len), near(f, len));
    let ticket = f.submit(
        single(Loc::span(&src, 0, len), Loc::span(&dst, 0, len)),
        SubmitOpts {
            priority: prio,
            ..SubmitOpts::default()
        },
    );
    Blocker {
        _src: src,
        _dst: dst,
        ticket,
    }
}

#[test]
fn expired_deadlines_time_out() {
    let mut cfg = config("deadline");
    cfg.qos.copy = Some(CHUNK);
    let f = Fabric::new(cfg).unwrap();
    let (h, g) = (near(&f, 1 << 20), near(&f, 1 << 20));
    let past = SubmitOpts {
        deadline: Some(Instant::now()),
        ..SubmitOpts::default()
    };
    let c = f
        .submit(
            single(Loc::span(&h, 0, 1 << 20), Loc::span(&g, 0, 1 << 20)),
            past,
        )
        .wait();
    assert_eq!(c.status, Status::TimedOut);
    assert_eq!(kinds(&c), vec![(0, 0, None, "timed_out")]);

    // Charge one second of allowance on this lane. A queued request must
    // expire without performing any writes or waiting for replenishment.
    let bg = SubmitOpts {
        priority: Priority::Background,
        ..Default::default()
    };
    assert_ok(
        &f.submit(
            single(Loc::span(&h, 0, CHUNK), Loc::span(&g, 0, CHUNK)),
            bg.clone(),
        )
        .wait(),
    );
    bytes(&g).fill(99);
    let soon = SubmitOpts {
        deadline: Some(Instant::now() + Duration::from_millis(10)),
        ..bg
    };
    let c = f
        .submit(
            single(Loc::span(&h, 0, 1 << 20), Loc::span(&g, 0, 1 << 20)),
            soon,
        )
        .wait();
    assert_eq!(c.status, Status::TimedOut);
    assert!(bytes(&g).iter().all(|&b| b == 99));
}

#[test]
fn cancelled_batches_skip_unstarted_parts() {
    let dir = TempDir::new();
    let f = fabric("cancel");
    let (h, g) = (near(&f, 4 << 20), near(&f, 4 << 20));
    let b = blocker(&f, Priority::Normal);
    let t = f.submit(
        single(Loc::span(&h, 0, 4 << 20), Loc::span(&g, 0, 4 << 20)),
        SubmitOpts::default(),
    );
    t.cancel();
    let c = t.wait();
    assert_eq!(c.status, Status::Cancelled);
    assert_eq!(kinds(&c), vec![(0, 0, None, "cancelled")]);
    assert_ok(&b.ticket.wait());

    // Staged chunks waiting for slots are cancelled too (unaligned host end).
    let file = open_file(&f, &dir.file("c.bin"), 4 << 20);
    let len = (4 << 20) - 4096;
    let t = f.submit(
        single(Loc::span(&file, 0, len), Loc::span(&h, 1, len)),
        SubmitOpts::default(),
    );
    t.cancel();
    assert_eq!(t.wait().status, Status::Cancelled);
}

#[test]
fn expedited_batches_overtake_background_ones() {
    let f = fabric("prio");
    let (h, g) = (near(&f, 1 << 20), near(&f, 1 << 20));
    let b = blocker(&f, Priority::Background);
    let urgent = SubmitOpts {
        priority: Priority::Expedited,
        ..SubmitOpts::default()
    };
    let c = f
        .submit(
            single(Loc::span(&h, 0, 1 << 20), Loc::span(&g, 0, 1 << 20)),
            urgent,
        )
        .wait();
    assert_ok(&c);
    assert!(
        b.ticket.try_get().is_none(),
        "the background copy finished before the expedited one"
    );
    assert_ok(&b.ticket.wait());
}

#[test]
fn completions_reach_the_queue_once() {
    let f = fabric("queue");
    let h = f.alloc_host(1 << 16, HostOpts::default()).unwrap();
    let g = f.alloc_host(1 << 16, HostOpts::default()).unwrap();
    assert!(f.drain_completions().is_empty());
    let t1 = f.submit(
        Batch {
            tag: 1,
            ..single(Loc::span(&h, 0, 10), Loc::span(&g, 0, 10))
        },
        SubmitOpts::default(),
    );
    let t2 = f.submit(
        Batch {
            tag: 2,
            ..single(Loc::span(&h, 0, 10), Loc::span(&g, 10, 10))
        },
        SubmitOpts::default(),
    );
    assert!(readable(f.completion_fd(), 5000));
    while t2.try_get().is_none() || t1.try_get().is_none() {
        std::thread::sleep(Duration::from_millis(1));
    }
    // Both were observed through their tickets, so the queue is empty.
    assert!(f.drain_completions().is_empty());
    assert!(!readable(f.completion_fd(), 0));

    let t3 = f.submit(
        Batch {
            tag: 3,
            ..single(Loc::span(&h, 0, 10), Loc::span(&g, 20, 10))
        },
        SubmitOpts::default(),
    );
    assert!(readable(f.completion_fd(), 5000));
    let drained = loop {
        let d = f.drain_completions();
        if !d.is_empty() {
            break d;
        }
        assert!(readable(f.completion_fd(), 5000));
    };
    assert_eq!(drained.len(), 1);
    assert_eq!(
        (drained[0].id, drained[0].tag, drained[0].status),
        (t3.id(), 3, Status::Ok)
    );
    assert_eq!(t3.wait(), drained[0]);
    assert!(!readable(f.completion_fd(), 0));
    assert!(t3.wait_timeout(Duration::from_millis(1)).is_some());
}

#[test]
fn copy_batches_signal_their_shared_notifier() {
    let f = fabric("notifier");
    let notifier = Notifier::new().unwrap();
    let src = f.alloc_host(8 << 12, HostOpts::default()).unwrap();
    let dst = f.alloc_host(src.len(), HostOpts::default()).unwrap();
    Rng::new(73).fill(bytes(&src));
    assert!(!readable(notifier.fd(), 0));

    for count in [1, 8] {
        let tickets: Vec<_> = (0..count)
            .map(|i| {
                let offset = i << 12;
                let batch = single(Loc::span(&src, offset, 4096), Loc::span(&dst, offset, 4096));
                let opts = SubmitOpts {
                    notify: Some(notifier.clone()),
                    ..SubmitOpts::default()
                };
                f.submit(batch, opts)
            })
            .collect();
        let mut signaled = 0;
        while signaled < count {
            assert!(readable(notifier.fd(), 5000));
            let n = notifier.clear();
            assert!(n > 0);
            signaled += n;
        }
        assert_eq!(signaled, count);
        for ticket in tickets {
            assert_ok(&ticket.try_get().expect("signal follows result publication"));
        }
        let len = (count << 12) as usize;
        assert_eq!(bytes(&dst)[..len], bytes(&src)[..len]);
        assert!(!readable(notifier.fd(), 0));
        assert_eq!(notifier.clear(), 0);
    }
    assert!(f.drain_completions().is_empty());
}

#[test]
fn dropping_the_fabric_waits_for_batches_in_flight() {
    let f = fabric("drop");
    let b = blocker(&f, Priority::Normal);
    drop(f);
    assert_ok(
        &b.ticket
            .try_get()
            .expect("the fabric finished the batch before closing"),
    );
}
