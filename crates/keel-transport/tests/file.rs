//! O_DIRECT files: random host ↔ file and file ↔ file transfers in every
//! piece combination, fan-out through staging, inline and fill sources,
//! slices, and persistence.

mod common;

use common::*;
use keel_transport::*;

const ALIGN: u64 = 4096;

/// Reads a whole file region back into a fresh host region.
fn read_back(f: &Fabric, file: &Region) -> Vec<u8> {
    let h = f.alloc_host(file.len(), HostOpts::default()).unwrap();
    assert_ok(&run(
        f,
        single(Loc::span(file, 0, file.len()), Loc::span(&h, 0, file.len())),
    ));
    bytes(&h).to_vec()
}

/// Random host → file and file → host batches against a byte model. Host
/// ends are aligned (direct I/O) or not (through staging) at random.
#[test]
fn random_file_transfers_match_a_model() {
    let dir = TempDir::new();
    let f = fabric("file");
    let size: u64 = 4 << 20;
    let file = open_file(&f, &dir.file("a.bin"), size);
    let host = f.alloc_host(size, HostOpts::default()).unwrap();
    let mut rng = Rng::new(10);
    rng.fill(bytes(&host));
    assert_ok(&run(
        &f,
        single(Loc::span(&host, 0, size), Loc::span(&file, 0, size)),
    ));
    let mut mfile = bytes(&host).to_vec();
    let mut mhost = mfile.clone();
    let (fref, href) = (RegionRef::from(&file), RegionRef::from(&host));
    for round in 0..60u64 {
        let write = round % 2 == 0;
        let k = rng.range(1, 5);
        let window = size / k / ALIGN * ALIGN;
        let mut transfers = Vec::new();
        for t in 0..k {
            let len = (rng.range(0, 3) * 64 + rng.range(0, 64)).min(window / ALIGN) * ALIGN;
            // Host locations aligned half of the time.
            let host_align = if rng.chance(50) { ALIGN } else { 1 };
            let (lo, hi) = (t * window, (t + 1) * window);
            let t = if write {
                Transfer::new(
                    random_src(&mut rng, &href, size, len, host_align),
                    random_dst(&mut rng, &fref, lo, hi, len, ALIGN),
                )
            } else {
                Transfer::new(
                    random_src(&mut rng, &fref, size, len, ALIGN),
                    random_dst(&mut rng, &href, lo, hi, len, host_align),
                )
            };
            transfers.push(t);
        }
        assert_ok(&run(&f, moves(transfers.clone(), round)));
        for t in &transfers {
            let (from, to) = if write {
                (&mhost, &mut mfile)
            } else {
                (&mfile, &mut mhost)
            };
            let data = gather(from, &t.src);
            scatter(to, &t.dsts[0], &data);
        }
        if write {
            if round % 6 == 0 {
                assert!(read_back(&f, &file) == mfile, "round {round}");
            }
        } else {
            assert!(bytes(&host) == mhost.as_slice(), "round {round}");
        }
    }
    assert!(read_back(&f, &file) == mfile);
}

/// File → file goes through staging; many chunks share few slots.
#[test]
fn file_to_file_through_staging() {
    let dir = TempDir::new();
    let f = fabric("f2f");
    let size: u64 = 3 << 20;
    let a = open_file(&f, &dir.file("a.bin"), size);
    let b = open_file(&f, &dir.file("b.bin"), size);
    let host = f.alloc_host(size, HostOpts::default()).unwrap();
    let mut rng = Rng::new(11);
    rng.fill(bytes(&host));
    assert_ok(&run(
        &f,
        single(Loc::span(&host, 0, size), Loc::span(&a, 0, size)),
    ));
    let ma = bytes(&host).to_vec();
    let mut mb = read_back(&f, &b);
    let (aref, bref) = (RegionRef::from(&a), RegionRef::from(&b));
    for round in 0..20 {
        let k = rng.range(1, 4);
        let window = size / k / ALIGN * ALIGN;
        let transfers: Vec<Transfer> = (0..k)
            .map(|t| {
                let len = rng.range(0, window / ALIGN) * ALIGN;
                Transfer::new(
                    random_src(&mut rng, &aref, size, len, ALIGN),
                    random_dst(&mut rng, &bref, t * window, (t + 1) * window, len, ALIGN),
                )
            })
            .collect();
        assert_ok(&run(&f, moves(transfers.clone(), round)));
        for t in &transfers {
            let data = gather(&ma, &t.src);
            scatter(&mut mb, &t.dsts[0], &data);
        }
        assert!(read_back(&f, &b) == mb, "round {round}");
    }
}

/// One file read fanned out to host memory (aligned and not) and another
/// file: read once into staging, written from there to each; inline and
/// fill sources reach files through staging too.
#[test]
fn fan_out_inline_and_fill_reach_files() {
    let dir = TempDir::new();
    let f = fabric("ffan");
    let size: u64 = 2 << 20;
    let a = open_file(&f, &dir.file("a.bin"), size);
    let b = open_file(&f, &dir.file("b.bin"), size);
    let (h1, h2) = (
        f.alloc_host(size, HostOpts::default()).unwrap(),
        f.alloc_host(size + 1, HostOpts::default()).unwrap(),
    );
    let mut rng = Rng::new(12);
    rng.fill(bytes(&h1));
    assert_ok(&run(
        &f,
        single(Loc::span(&h1, 0, size), Loc::span(&a, 0, size)),
    ));
    let src = bytes(&h1).to_vec();
    rng.fill(bytes(&h1));
    let pages: Vec<u32> = (0..(size / ALIGN) as u32).rev().collect();
    let reads0 = metric(&f, "file.read.bytes");
    let t = Transfer::fanout(
        Loc::span(&a, 0, size),
        vec![
            Loc::pages(&b, 0, ALIGN, ALIGN, pages.clone()),
            Loc::span(&h1, 0, size),
            Loc::span(&h2, 1, size),
        ],
    );
    assert_ok(&run(&f, moves(vec![t], 0)));
    // The source was read once.
    assert_eq!(metric(&f, "file.read.bytes") - reads0, size as f64);
    assert!(bytes(&h1) == src.as_slice() && bytes(&h2)[1..] == src[..]);
    let mb = read_back(&f, &b);
    for (i, &p) in pages.iter().enumerate() {
        let (at, from) = (p as usize * ALIGN as usize, i * ALIGN as usize);
        assert!(mb[at..at + ALIGN as usize] == src[from..from + ALIGN as usize]);
    }

    let mut payload = vec![0u8; 3 * ALIGN as usize];
    rng.fill(&mut payload);
    let batch = moves(
        vec![
            Transfer::inline(payload.clone(), Loc::span(&b, ALIGN, 3 * ALIGN)),
            Transfer::fill(
                0xAB,
                Loc::extents(&b, vec![(16 * ALIGN, ALIGN), (8 * ALIGN, 2 * ALIGN)]),
            ),
        ],
        1,
    );
    assert_ok(&run(&f, batch));
    let mb = read_back(&f, &b);
    assert!(mb[ALIGN as usize..4 * ALIGN as usize] == payload[..]);
    assert!(
        mb[8 * ALIGN as usize..10 * ALIGN as usize]
            .iter()
            .all(|&x| x == 0xAB)
    );
    assert!(
        mb[16 * ALIGN as usize..17 * ALIGN as usize]
            .iter()
            .all(|&x| x == 0xAB)
    );
}

fn metric(f: &Fabric, name: &str) -> f64 {
    f.metrics().into_iter().find(|(k, _)| k == name).unwrap().1
}

/// File slices keep the alignment and address their own range.
#[test]
fn file_slices_keep_alignment() {
    let dir = TempDir::new();
    let f = fabric("fslice");
    let size: u64 = 1 << 20;
    let file = open_file(&f, &dir.file("s.bin"), size);
    assert!(matches!(file.slice(100, ALIGN), Err(Error::Invalid(_))));
    assert!(matches!(file.slice(ALIGN, 100), Err(Error::Invalid(_))));
    let s = file.slice(4 * ALIGN, 8 * ALIGN).unwrap();
    let RegionInfo::File { offset, len, .. } = s.info() else {
        panic!()
    };
    assert_eq!((offset, len), (4 * ALIGN, 8 * ALIGN));
    let host = f.alloc_host(size, HostOpts::default()).unwrap();
    Rng::new(13).fill(bytes(&host));
    assert_ok(&run(
        &f,
        single(Loc::span(&host, 0, 8 * ALIGN), Loc::span(&s, 0, 8 * ALIGN)),
    ));
    let c = run(
        &f,
        single(Loc::span(&host, 0, ALIGN), Loc::span(&s, 8 * ALIGN, ALIGN)),
    );
    assert!(matches!(c.failed[0].error, Error::Invalid(_)), "{c:?}");
    let all = read_back(&f, &file);
    assert!(all[4 * ALIGN as usize..12 * ALIGN as usize] == bytes(&host)[..8 * ALIGN as usize]);
}

/// Bytes written through one region are there when the file is opened again.
#[test]
fn contents_survive_reopening() {
    let dir = TempDir::new();
    let path = dir.file("c.bin");
    let f = fabric("reopen");
    let len = 1 << 20;
    let host = f.alloc_host(len, HostOpts::default()).unwrap();
    Rng::new(14).fill(bytes(&host));
    {
        let file = open_file(&f, &path, len);
        assert_ok(&run(
            &f,
            single(Loc::span(&host, 0, len), Loc::span(&file, 0, len)),
        ));
    }
    let file = f
        .open_file(
            &path,
            len,
            FileOpts {
                create: false,
                ..FileOpts::default()
            },
        )
        .unwrap();
    assert!(read_back(&f, &file) == bytes(&host));
    assert_eq!(std::fs::read(&path).unwrap(), bytes(&host));
}

#[test]
fn ephemeral_regions_are_private_and_live_until_last_reference() {
    let dir = TempDir::new();
    let f = fabric("anonymous");
    let path = dir.file("storage_p0_k0_r0.kv");
    std::fs::write(&path, b"other generation").unwrap();
    for direct in [false, true] {
        let opts = FileOpts {
            ephemeral: true,
            direct,
            ..Default::default()
        };
        let a = f.open_file(&path, ALIGN, opts).unwrap();
        let b = f.open_file(&path, ALIGN, opts).unwrap();
        let released = a.file_release_probe().unwrap();
        let host = f.alloc_host(ALIGN, HostOpts::default()).unwrap();
        bytes(&host).fill(42);
        assert_ok(&run(
            &f,
            single(Loc::span(&host, 0, ALIGN), Loc::span(&a, 0, ALIGN)),
        ));
        assert_eq!(read_back(&f, &a), bytes(&host));
        assert_eq!(read_back(&f, &b), vec![0; ALIGN as usize]);
        assert_eq!(std::fs::read(&path).unwrap(), b"other generation");
        assert_eq!(std::fs::read_dir(&dir.0).unwrap().count(), 1);
        assert!(!released());
        drop(a);
        let end = std::time::Instant::now() + std::time::Duration::from_secs(1);
        while !released() && std::time::Instant::now() < end {
            std::thread::yield_now();
        }
        assert!(released());
    }
}

#[test]
fn anonymous_backing_leaves_no_entry_after_process_kill() {
    use std::{
        process::Command,
        time::{Duration, Instant},
    };
    const CHILD: &str = "KEEL_TEST_ANONYMOUS_CHILD";
    if let Some(root) = std::env::var_os(CHILD) {
        let root = std::path::Path::new(&root);
        let fabric = fabric("anonymous-child");
        let _file = fabric
            .open_file(
                &root.join("test.kv"),
                ALIGN,
                FileOpts {
                    ephemeral: true,
                    direct: false,
                    ..Default::default()
                },
            )
            .unwrap();
        std::fs::write(root.join("opened"), []).unwrap();
        std::thread::sleep(Duration::from_secs(15));
        return;
    }
    let dir = TempDir::new();
    let mut child = Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "anonymous_backing_leaves_no_entry_after_process_kill",
        ])
        .env(CHILD, &dir.0)
        .spawn()
        .unwrap();
    let end = Instant::now() + Duration::from_secs(5);
    while !dir.file("opened").exists() && Instant::now() < end {
        if let Some(status) = child.try_wait().unwrap() {
            panic!("child exited early: {status}")
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    child.kill().unwrap();
    assert!(!child.wait().unwrap().success());
    assert!(dir.file("opened").exists());
    assert_eq!(std::fs::read_dir(&dir.0).unwrap().count(), 1);
}
