use super::super::{profile, tree::hash};
use super::*;
use crate::deepseek_v41::{Deployment, MasterConfig};
use keel_serving::Deployment as _;

const X: Transfer = Transfer {
    cluster: 1,
    attempt: 2,
    source_epoch: 3,
    target_epoch: 4,
    term: 5,
    base: 6,
};

fn config() -> MasterConfig {
    let mut cfg = MasterConfig::default();
    cfg.model.mock = true;
    cfg
}

fn parts() -> Parts {
    OWNERS
        .map(|(name, _)| (name.to_string(), name.as_bytes().to_vec()))
        .into_iter()
        .collect()
}

fn pair() -> (Box<dyn Encoder>, Box<dyn Decoder>) {
    let a = profile(&config()).unwrap();
    let b = profile(&config()).unwrap();
    (
        a.encoder(X).unwrap(),
        b.decoder(X, &a.hello().unwrap()).unwrap(),
    )
}

fn update(encoder: &mut dyn Encoder, parts: Parts) -> (u64, Vec<Vec<u8>>) {
    let mut frames = vec![];
    let n = encoder
        .update(parts, &mut |data| {
            frames.push(data);
            Ok(())
        })
        .unwrap();
    (n, frames)
}

fn lanes() -> Vec<LaneCut> {
    vec![LaneCut {
        participant: 15,
        incarnation: 13,
        lane: 2,
        accepted_command: 11,
        applied_report: 3,
    }]
}

#[test]
fn compare_real_asset_bytes_and_exclude_local_listeners() {
    let mut cfg = config();
    let hello = profile(&cfg).unwrap().hello().unwrap();
    let root = std::env::temp_dir().join(format!("keel-migration-test-{}", std::process::id()));
    std::fs::create_dir(&root).unwrap();
    Deployment::write_mock(&root).unwrap();
    cfg.model.model_path = Some(root.clone());
    cfg.gateway.bind = "127.0.0.1:0".into();
    cfg.cluster.admin_bind = "127.0.0.1:0".into();
    assert_eq!(hello, profile(&cfg).unwrap().hello().unwrap());
    cfg.model.mock = false;
    assert!(profile(&cfg).is_err());
    let weights = root.join("model.safetensors");
    std::fs::write(&weights, [7, 4, 1]).unwrap();
    let real = profile(&cfg).unwrap().hello().unwrap();
    std::fs::write(&weights, [7, 4, 2]).unwrap();
    assert!(profile(&cfg).unwrap().decoder(X, &real).is_err());
    std::fs::remove_dir_all(root).unwrap();
    cfg = config();
    cfg.model.page_tokens *= 2;
    assert!(profile(&cfg).unwrap().decoder(X, &hello).is_err());
    cfg = config();
    cfg.router.qos.billing.block_tokens *= 2;
    assert!(profile(&cfg).unwrap().decoder(X, &hello).is_err());
}

#[test]
fn round_trip_partial_block_shrink_regrow_and_seal() {
    let (mut tx, mut rx) = pair();
    let mut image = parts();
    image.insert("role_policy".into(), vec![]);
    image.insert("cache".into(), vec![3; BLOCK * 2 + 1]);
    let (n, base) = update(tx.as_mut(), image.clone());
    assert_eq!(n, X.base);
    assert_eq!(base.len(), 19);
    for (i, b) in base.iter().enumerate() {
        assert_eq!(rx.receive(b).unwrap(), (i == 18).then_some(n));
    }
    assert_eq!(update(tx.as_mut(), image.clone()), (n, vec![]));
    image.get_mut("cache").unwrap()[BLOCK] = 7;
    let (n, mut batches) = update(tx.as_mut(), image.clone());
    assert_eq!(n, X.base + 1);
    assert_eq!(batches.len(), 1);
    assert!(batches[0].len() < BLOCK + 128);
    let mut corrupted = batches[0].clone();
    corrupted.push(0);
    assert!(rx.receive(&corrupted).is_err());
    assert_eq!(rx.receive(&batches.pop().unwrap()).unwrap(), Some(n));
    image.get_mut("cache").unwrap().truncate(5);
    image.get_mut("work").unwrap().push(42);
    let (n, batches) = update(tx.as_mut(), image.clone());
    let mut bad = postcard::from_bytes::<Packet<Row>>(&batches[0]).unwrap();
    let Packet::Frame(Frame {
        body: Body::Batch { changes, .. },
        ..
    }) = &mut bad
    else {
        panic!()
    };
    changes.retain(|r| r.image.is_some());
    assert!(rx.receive(&encode(bad).unwrap()).is_err());
    assert_eq!(rx.receive(&batches[0]).unwrap(), Some(n));
    image.get_mut("cache").unwrap().resize(BLOCK * 2 + 1, 9);
    let (n, batches) = update(tx.as_mut(), image.clone());
    let Packet::Frame(Frame {
        body: Body::Batch { changes, .. },
        ..
    }) = postcard::from_bytes::<Packet<Row>>(&batches[0]).unwrap()
    else {
        panic!()
    };
    assert_eq!(
        changes
            .iter()
            .find(|r| r.key == key(4, 2))
            .unwrap()
            .revision,
        4
    );
    assert_eq!(rx.receive(&batches[0]).unwrap(), Some(n));
    let (seal, proof) = tx.seal(lanes()).unwrap();
    assert!(tx.update(parts(), &mut |_| Ok(())).is_err());
    let mut bad_seal = seal.clone();
    bad_seal.state_root[0] ^= 1;
    let bad = encode(Packet::Frame(Frame::<Row> {
        transfer: X,
        body: Body::Seal(bad_seal),
    }))
    .unwrap();
    assert!(rx.receive(&bad).is_err());
    rx.receive(&proof).unwrap();
    assert_eq!(rx.finish(&seal).unwrap(), image);
}

#[test]
fn reject_missing_components_failed_sends_and_unconfirmed_lanes() {
    let (mut tx, mut rx) = pair();
    let (_, mut base) = update(tx.as_mut(), parts());
    let mut wrong = postcard::from_bytes::<Packet<Row>>(&base[0]).unwrap();
    let Packet::Frame(Frame {
        body: Body::Base { rows, .. },
        ..
    }) = &mut wrong
    else {
        panic!()
    };
    rows.pop();
    assert!(rx.receive(&encode(wrong).unwrap()).is_err());
    for b in base.drain(..) {
        rx.receive(&b).unwrap();
    }
    let (mut seal, proof) = tx.seal(lanes()).unwrap();
    rx.receive(&proof).unwrap();
    seal.lanes[0].applied_report += 1;
    assert!(rx.finish(&seal).is_err());
    let (mut tx, _) = pair();
    let mut missing = parts();
    missing.remove("policy");
    assert!(tx.update(missing, &mut |_| Ok(())).is_err());
    let (mut tx, _) = pair();
    update(tx.as_mut(), parts());
    let mut changed = parts();
    changed.insert("config".into(), vec![123]);
    assert!(tx.update(changed, &mut |_| Ok(())).is_err());
    let (mut tx, _) = pair();
    assert!(
        tx.update(parts(), &mut |_| Err("send failure".into()))
            .is_err()
    );
    assert!(tx.seal(lanes()).is_err());
}

#[test]
fn fragmented_batch_only_advances_on_final_part() {
    let (mut tx, mut rx) = pair();
    let (_, base) = update(tx.as_mut(), parts());
    for b in base {
        rx.receive(&b).unwrap();
    }
    let mut data = parts();
    let len = BLOCK * PART_ROWS;
    data.insert("cache".into(), vec![17; len]);
    let mut seen = vec![];
    tx.update(data, &mut |frame| {
        assert!(frame.len() <= MAX_PACKET);
        seen.push(rx.receive(&frame)?);
        Ok(())
    })
    .unwrap();
    assert_eq!(seen, [Some(X.base), Some(X.base + 1)]);
    let (seal, packet) = tx.seal(lanes()).unwrap();
    rx.receive(&packet).unwrap();
    let got = rx.finish(&seal).unwrap();
    assert_eq!(got["cache"].len(), len);
    assert!(got["cache"].iter().all(|v| *v == 17));
}

#[test]
fn rotating_growth_releases_inactive_buffers() {
    let (mut tx, mut rx) = pair();
    let mut input = parts();
    for data in update(tx.as_mut(), input.clone()).1 {
        rx.receive(&data).unwrap();
    }
    let size = 37 * BLOCK + 17;
    for i in 3..OWNERS.len() {
        if i > 3 {
            input.get_mut(OWNERS[i - 1].0).unwrap().clear();
        }
        input.get_mut(OWNERS[i].0).unwrap().resize(size, i as u8);
        for data in update(tx.as_mut(), input.clone()).1 {
            let mut p = postcard::from_bytes::<Packet<Row>>(&data).unwrap();
            let Packet::Frame(Frame {
                body: Body::Batch { changes, .. },
                ..
            }) = &mut p
            else {
                panic!()
            };
            changes.reverse();
            rx.receive(&encode(p).unwrap()).unwrap();
        }
    }
    let (seal, packet) = tx.seal(lanes()).unwrap();
    rx.receive(&packet).unwrap();
    let live = rx.finish(&seal).unwrap();
    assert!(live == input);
    let retained: usize = live.values().map(Vec::capacity).sum();
    assert!(
        retained < 3 * size,
        "retained {retained} for a single {size}-byte owner"
    );
}

#[test]
fn sparse_tree_matches_independent_postcard_path() {
    use sha2::{Digest, Sha256};
    let b: Binding =
        postcard::from_bytes(&profile(&config()).unwrap().hello().unwrap().binding).unwrap();
    let offer = offer::<MasterV2>(b).unwrap();
    let k = key(0, 1);
    let row = Row {
        table: Table::Configuration,
        key: k.to_vec(),
        revision: 1,
        image: Some(vec![0, 255, 241]),
    };
    let mut tree = Tree::default();
    tree.update(&BTreeMap::from([(k, row.clone())]), std::iter::once(k));
    let bucket = Sha256::digest(k);
    let index = u16::from_be_bytes([bucket[0], bucket[1]]);
    let leaf =
        postcard::to_stdvec(&(0u8, vec![(row.table, row.key, row.revision, row.image)])).unwrap();
    let mut path: [u8; 32] = Sha256::digest(leaf).into();
    let mut empty: [u8; 32] = Sha256::digest([0, 0]).into();
    for level in 0..16 {
        let (a, b) = if index & (1 << level) == 0 {
            (path, empty)
        } else {
            (empty, path)
        };
        path = hash((1u8, a, b));
        empty = hash((1u8, empty, empty));
    }
    let mut roots = vec![empty; 19];
    roots[0] = path;
    assert_eq!(
        tree.root(&offer, X, X.base),
        hash((2u8, &offer, X, X.base, roots))
    );
}

#[test]
fn fixed_history_is_verified_once_and_omitted_from_tail_transfers() {
    let (mut tx, mut rx) = pair();
    let mut base = parts();
    base.insert("usage_base".into(), vec![2; BLOCK * 3]);
    assert!(rx.fixed().is_err());
    for frame in update(tx.as_mut(), base.clone()).1 {
        rx.receive(&frame).unwrap();
    }
    let mut staged = rx.fixed().unwrap();
    assert_eq!(
        staged.remove("usage_base").unwrap(),
        base.remove("usage_base").unwrap()
    );
    assert!(rx.fixed().is_err());
    assert_eq!(staged.remove("cache_base"), base.remove("cache_base"));
    base.insert("usage_policy".into(), vec![4; 17]);
    let (_, tail) = update(tx.as_mut(), base.clone());
    assert_eq!(tail.len(), 1);
    assert!(tail[0].len() < BLOCK);
    rx.receive(&tail[0]).unwrap();
    let (seal, packet) = tx.seal(lanes()).unwrap();
    rx.receive(&packet).unwrap();
    base.remove("config");
    assert_eq!(rx.finish(&seal).unwrap(), base);
}

#[test]
#[ignore = "release-only migration frame, heap and TCP load test"]
fn large_owner_transfer() {
    use keel_migrate::transport::{Channel, Limits};
    use std::{
        net::TcpListener,
        thread,
        time::{Duration, Instant},
    };
    let mib = 1usize << 20;
    let size = std::env::var("KEEL_TEST_HANDOFF_MIB")
        .ok()
        .map(|s| s.parse::<usize>().unwrap())
        .unwrap_or(512);
    assert!((64..=16380).contains(&size));
    let (mut tx, mut rx) = pair();
    let server = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = server.local_addr().unwrap();
    let history = (size / 4) * mib;
    let mutable = std::env::var_os("KEEL_TEST_HANDOFF_MUTABLE").is_some();
    let cache = if mutable {
        size * mib - history
    } else {
        mib.min((size * mib - history) / 2)
    };
    let frozen = size * mib - history - cache;
    let limits = Limits {
        timeout: Duration::from_secs(120),
        ..Default::default()
    };
    let mut secret = [0; 32];
    std::io::Read::read_exact(
        &mut std::fs::File::open("/dev/urandom").unwrap(),
        &mut secret,
    )
    .unwrap();
    let receiver = thread::spawn(move || {
        let mut chan = Channel::accept(server.accept().unwrap().0, 91, &secret, limits).unwrap();
        let mut staged = false;
        loop {
            let message = chan.recv().unwrap();
            if message.is_empty() {
                break;
            }
            let applied = rx.receive(&message).unwrap();
            if applied == Some(X.base) && !staged {
                let fixed = rx.fixed().unwrap();
                assert_eq!(fixed["cache_base"].len(), frozen);
                assert!(fixed["cache_base"].iter().all(|&b| b == 39));
                assert_eq!(fixed["usage_base"].len(), history);
                assert!(fixed["usage_base"].iter().all(|&b| b == 13));
                // A real checkpoint is acknowledged after staging consumes
                // its input, including the release of the fixed byte buffers.
                drop(fixed);
                staged = true;
                chan.send(b"staged").unwrap();
            }
        }
        let seal = postcard::from_bytes::<Seal>(&chan.recv().unwrap()).unwrap();
        let result = rx.finish(&seal).unwrap();
        assert_eq!(result["cache"].len(), cache);
        assert_eq!(result["cache"][cache - 1], 25);
        assert_eq!(result["cache"][0], 41);
        assert_eq!(result["usage_policy"], vec![7; 64]);
        chan.send(b"verified").unwrap();
    });
    let mut chan = Channel::connect(addr, 91, &secret, limits).unwrap();
    let mut image = parts();
    image.insert("usage_base".into(), vec![13; history]);
    image.insert("cache_base".into(), vec![39; frozen]);
    image.insert("cache".into(), vec![41; cache]);
    let mut initial = 0usize;
    let start = Instant::now();
    tx.update(image, &mut |frame| {
        initial += frame.len();
        chan.send(&frame).unwrap();
        Ok(())
    })
    .unwrap();
    assert_eq!(chan.recv().unwrap(), b"staged");
    let base_time = start.elapsed();
    let mut image = parts();
    image.remove("usage_base");
    image.remove("cache_base");
    let mut data = vec![41; cache];
    data[cache - 1] = 25;
    image.insert("cache".into(), data);
    image.insert("usage_policy".into(), vec![7; 64]);
    let mut tail = 0usize;
    let start = Instant::now();
    tx.update(image, &mut |frame| {
        tail += frame.len();
        chan.send(&frame).unwrap();
        Ok(())
    })
    .unwrap();
    let delta_time = start.elapsed();
    assert!(tail < 2 * BLOCK);
    let (s, packet) = tx
        .seal(
            (1..=10)
                .map(|participant| LaneCut {
                    participant,
                    incarnation: 7,
                    lane: 0,
                    accepted_command: 1,
                    applied_report: 1,
                })
                .collect(),
        )
        .unwrap();
    chan.send(&packet).unwrap();
    chan.send(&[]).unwrap();
    chan.send(&postcard::to_stdvec(&s).unwrap()).unwrap();
    assert_eq!(chan.recv().unwrap(), b"verified");
    let elapsed = start.elapsed();
    receiver.join().unwrap();
    let status = std::fs::read_to_string("/proc/self/status").unwrap();
    println!(
        "owner_mib={size} base_bytes={initial} tail_bytes={tail} base={base_time:?} diff={delta_time:?} tail_with_assembly={elapsed:?} {}",
        status.lines().find(|s| s.starts_with("VmHWM:")).unwrap()
    );
}
