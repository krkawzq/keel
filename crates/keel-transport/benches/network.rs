//! Two-process network check and benchmark.
//!
//! ```text
//! cargo bench -p keel-transport --bench network -- serve --listen 0.0.0.0:7700 --advertise 192.0.2.1:7700 --info /shared/info [--nics mlx5_0,...] [--gpu N]
//! cargo bench -p keel-transport --bench network -- run   --info /shared/info [--nics ...] [--gpu N] [--seconds 2] [--rounds 20]
//! ```
//!
//! `serve` exports a host region (and a GPU region with `--gpu`) filled with
//! random bytes, writes how to reach it to `--info`, and waits for the
//! client's "quit" notification. `run` checks random writes and read-backs
//! byte for byte against the server's regions, then measures one-sided read
//! and write bandwidth for several transfer sizes and small-transfer
//! latency, and stops the server.
//!
//! Common options: `--nics` (rails, default `auto`), `--size` (region bytes, default 1 GiB), `--no-gpudirect`,
//! `--inflight` (requests posted per rail), `--no-bind-numa` (threads not
//! bound to their resources' NUMA nodes).
//!
//! With `--gpus N` on both sides, verify simultaneous transfers between
//! matching GPU ordinals then report aggregate bytes/s in each direction.
//! The client can use `--local-vmm` to exercise imported allocations and
//! `--check-repair` to inject a local rail failure.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

use keel_transport::*;

/// Verify remote transfers and measure RDMA bandwidth and latency.
#[derive(clap::Parser)]
struct Args {
    #[arg(value_enum)]
    role: Role,
    /// Shared file containing the peer address and exported regions.
    #[arg(long)]
    info: String,
    #[arg(long, default_value = "0.0.0.0:0")]
    listen: std::net::SocketAddr,
    #[arg(long)]
    advertise: Option<String>,
    #[arg(long)]
    peer: Option<String>,
    #[arg(long, value_delimiter = ',', default_value = "auto")]
    nics: Vec<String>,
    #[arg(long, default_value="1G", value_parser=parse_size)]
    size: u64,
    #[arg(long, default_value="512M", value_parser=parse_size)]
    window: u64,
    #[arg(long, value_parser=keel_bench::count)]
    inflight: Option<usize>,
    #[arg(long, conflicts_with = "gpus")]
    gpu: Option<u32>,
    /// Use matching GPU ordinals on both peers.
    #[arg(long, value_parser=clap::value_parser!(u32).range(1..))]
    gpus: Option<u32>,
    #[arg(long, alias="secs", default_value_t=2.0, value_parser=keel_bench::positive)]
    seconds: f64,
    /// Verification rounds (20 for single-region, 2 for multi-GPU).
    #[arg(long, value_parser=clap::value_parser!(u64).range(1..))]
    rounds: Option<u64>,
    #[arg(long)]
    no_gpudirect: bool,
    #[arg(long)]
    no_bind_numa: bool,
    #[arg(long)]
    check_only: bool,
    /// Import a local VMM mapping on the client. Host staging is allowed.
    #[arg(long)]
    local_vmm: bool,
    /// Register the allocation owner's VMM mapping directly. Fail if it cannot be pinned.
    #[arg(long, conflicts_with_all = ["local_vmm", "no_gpudirect"])]
    owned_vmm: bool,
    #[arg(long, requires = "gpus")]
    check_repair: bool,
    /// Cycle live connections and check old handles before measuring bandwidth.
    #[arg(long, requires = "gpus")]
    reconnects: Option<u32>,
}

#[derive(Clone, Copy, clap::ValueEnum)]
enum Role {
    Serve,
    Run,
}

fn parse_size(v: &str) -> Result<u64, &'static str> {
    let (n, mul) = match v.chars().last() {
        Some('K' | 'k') => (&v[..v.len() - 1], 1 << 10),
        Some('M' | 'm') => (&v[..v.len() - 1], 1 << 20),
        Some('G' | 'g') => (&v[..v.len() - 1], 1 << 30),
        _ => (v, 1),
    };
    n.parse::<u64>()
        .ok()
        .and_then(|n| n.checked_mul(mul))
        .filter(|&n| n > 0)
        .ok_or("expected a positive byte count with an optional K, M or G suffix")
}

fn fabric(a: &Args) -> Result<Arc<Fabric>, String> {
    let listen = matches!(a.role, Role::Serve).then_some(a.listen);
    let mut rdma = RdmaConfig {
        nics: a.nics.clone(),
        gpudirect: !a.no_gpudirect,
        ..RdmaConfig::default()
    };
    if let Some(n) = a.inflight {
        rdma.inflight_per_rail = n;
    }
    let cfg = FabricConfig {
        name: format!(
            "network-{}-{}",
            if listen.is_some() { "serve" } else { "run" },
            std::process::id()
        ),
        staging: StagingConfig {
            host_bytes_per_numa: 256 << 20,
            ..StagingConfig::default()
        },
        threads: ThreadConfig {
            bind_numa: !a.no_bind_numa,
            ..ThreadConfig::default()
        },
        rdma: Some(rdma),
        control: listen.map(|l| ControlConfig {
            listen: Some(l),
            ..ControlConfig::default()
        }),
        ..FabricConfig::default()
    };
    let f = Fabric::new(cfg).map_err(|e| e.to_string())?;
    let caps = f.capabilities();
    let Some(n) = caps.rdma else {
        return Err(format!(
            "RDMA is unavailable: {}",
            caps.unavailable.join("; ")
        ));
    };
    eprintln!(
        "rails: {:?}; gpudirect {:?} (in use: {})",
        n.nics
            .iter()
            .map(|x| format!("{} {}G numa {:?} gpus {:?}", x.name, x.gbps, x.numa, x.gpus))
            .collect::<Vec<_>>(),
        n.gpudirect,
        n.gpudirect_rdma
    );
    Ok(f)
}

/// xorshift64*.
fn fill(seed: u64, buf: &mut [u8]) {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    for c in buf.chunks_mut(8) {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        let v = s.wrapping_mul(0x2545_F491_4F6C_DD1D).to_le_bytes();
        c.copy_from_slice(&v[..c.len()]);
    }
}

#[allow(clippy::mut_from_ref)]
fn host_bytes(r: &Region) -> &mut [u8] {
    // SAFETY: the benchmark touches region memory only between batches.
    unsafe { std::slice::from_raw_parts_mut(r.host_ptr().unwrap(), r.len() as usize) }
}

/// GPU memory registered with a fabric; kept alive with its region.
struct Gpu {
    region: Region,
    buf: Arc<keel_cuda::DeviceBuffer>,
}

fn gpu_region(f: &Fabric, ordinal: u32, len: u64, seed: u64, imported: bool, owned: bool) -> Gpu {
    let drv = keel_cuda::Driver::load(None).unwrap();
    let dev = keel_cuda::Device::open(&drv, ordinal).unwrap();
    let buf = Arc::new(
        if imported || owned {
            dev.alloc_shareable_with(len, true)
        } else {
            dev.alloc(len)
        }
        .unwrap(),
    );
    let mut init = vec![0u8; len as usize];
    fill(seed, &mut init);
    buf.write(0, &init).unwrap();
    let region = if imported {
        let share = dev.ipc_export(buf.ptr(), len).unwrap();
        f.import_device(&DeviceShare {
            desc: share.desc.to_bytes(),
            fd: share.fd,
        })
        .unwrap()
    } else {
        // SAFETY: the registration retains the allocation, including while
        // a peer still has a transfer in flight.
        unsafe {
            if owned {
                f.register_device_rdma(ordinal, buf.ptr(), len, Some(buf.clone()))
            } else {
                f.register_device(ordinal, buf.ptr(), len, Some(buf.clone()))
            }
        }
        .unwrap()
    };
    Gpu { buf, region }
}

fn serve(a: &Args, f: Arc<Fabric>) {
    let size = a.size;
    let host = f.alloc_host(size, HostOpts::default()).unwrap();
    fill(1, host_bytes(&host));
    let ordinals: Vec<u32> = match a.gpus {
        Some(n) => (0..n).collect(),
        None => a.gpu.into_iter().collect(),
    };
    let gpus: Vec<_> = ordinals
        .iter()
        .map(|&g| gpu_region(&f, g, size, 2 + g as u64, false, a.owned_vmm))
        .collect();
    let port = f.capabilities().control.unwrap().port();
    let advertise = a.advertise.as_deref().map_or_else(
        || format!("127.0.0.1:{port}"),
        |s| {
            if s.contains(':') {
                s.to_string()
            } else {
                format!("{s}:{port}")
            }
        },
    );
    let mut info = format!(
        "{advertise}\n{}\n",
        hex(&f.export(&host).unwrap().to_bytes())
    );
    for g in &gpus {
        let desc = f.export(&g.region).unwrap();
        assert_ne!(
            desc.addr,
            0,
            "server GPU registration unavailable: {:?}",
            f.capabilities().rdma
        );
        info += &format!("{}\n", hex(&desc.to_bytes()));
    }
    let path = &a.info;
    std::fs::write(format!("{path}.tmp"), info).unwrap();
    std::fs::rename(format!("{path}.tmp"), path).unwrap();
    eprintln!("serving {size} bytes at {advertise}");
    loop {
        let n = f.wait_notification(None).unwrap();
        if n.payload == b"quit" {
            break;
        }
    }
    let _ = std::fs::remove_file(path);
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn unhex(s: &str) -> Vec<u8> {
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
        .collect()
}

fn run_batch(f: &Fabric, ts: Vec<Transfer>) {
    let c = f
        .submit(Batch::new(vec![Op::moves(ts)]), SubmitOpts::default())
        .wait();
    assert!(c.is_ok(), "{c:?}");
}

/// Writes random bytes to the remote at random places (segments and pages),
/// reads them back into another buffer and compares.
fn check(
    f: &Fabric,
    remote: &RemoteRegion,
    local: &Region,
    scratch: &Region,
    rounds: u64,
    gpu_scratch: Option<&Gpu>,
) {
    let len = remote.len().min(local.len()).min(scratch.len());
    let mut seed = 99u64;
    let mut rnd = |n: u64| {
        seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (seed >> 33) % n.max(1)
    };
    for round in 0..rounds {
        let n = 1 + rnd(32 << 20).min(len / 2);
        let page = [512u64, 4096, 4032, 65536][rnd(4) as usize].min(n);
        let n = n / page * page;
        if n == 0 {
            continue;
        }
        let at = rnd(len - n);
        fill(1000 + round, &mut host_bytes(local)[..n as usize]);
        // Local contiguous → remote pages (stride 2 × page, from `at`) when
        // they fit, else a segment.
        let pages = n / page;
        let dst = if at + pages * 2 * page <= len {
            Loc::pages(
                remote,
                at,
                2 * page,
                page,
                (0..pages as u32).rev().collect::<Vec<_>>(),
            )
        } else {
            Loc::span(remote, at, n)
        };
        run_batch(f, vec![Transfer::new(Loc::span(local, 0, n), dst.clone())]);
        let back: &Region = match gpu_scratch {
            Some(g) if round % 2 == 1 => &g.region,
            _ => scratch,
        };
        run_batch(f, vec![Transfer::new(dst, Loc::span(back, 0, n))]);
        let got = match gpu_scratch {
            Some(g) if round % 2 == 1 => {
                let mut v = vec![0u8; n as usize];
                g.buf.read(0, &mut v).unwrap();
                v
            }
            _ => host_bytes(scratch)[..n as usize].to_vec(),
        };
        assert!(
            got == host_bytes(local)[..n as usize],
            "round {round}: {n} bytes at {at} (pages of {page}) differ"
        );
    }
    eprintln!("checked {rounds} write/read-back rounds");
}

fn bandwidth(f: &Fabric, remote: &RemoteRegion, local: &RegionRef, total: u64, secs: f64) {
    for read in [true, false] {
        for block in [64u64 << 10, 1 << 20, 8 << 20, 64 << 20] {
            if block > total {
                continue;
            }
            let n = total / block;
            let make = || -> Vec<Transfer> {
                (0..n)
                    .map(|i| {
                        let (r, l) = (
                            Loc::span(remote, i * block, block),
                            Loc::span(local, i * block, block),
                        );
                        if read {
                            Transfer::new(r, l)
                        } else {
                            Transfer::new(l, r)
                        }
                    })
                    .collect()
            };
            run_batch(f, make());
            let (start, mut batches) = (Instant::now(), 0u64);
            while batches == 0 || start.elapsed().as_secs_f64() < secs {
                run_batch(f, make());
                batches += 1;
            }
            let gbs = (batches * n * block) as f64 / start.elapsed().as_secs_f64() / 1e9;
            println!(
                "network direction={} bytes={block} gb_per_s={gbs:.2} batches={batches}",
                if read { "read" } else { "write" }
            );
        }
    }
}

fn latency(f: &Fabric, remote: &RemoteRegion, local: &RegionRef, size: u64, secs: f64) {
    for read in [true, false] {
        for block in [8u64, 4096, 65536] {
            if block > size {
                continue;
            }
            let mut lat = Vec::new();
            let start = Instant::now();
            while lat.is_empty() || start.elapsed().as_secs_f64() < secs {
                let (r, l) = (Loc::span(remote, 0, block), Loc::span(local, 0, block));
                let t = Instant::now();
                run_batch(
                    f,
                    vec![if read {
                        Transfer::new(r, l)
                    } else {
                        Transfer::new(l, r)
                    }],
                );
                lat.push(t.elapsed().as_secs_f64() * 1e6);
            }
            let stats = keel_bench::Latency::measure("us", &mut lat);
            println!(
                "network direction={} bytes={block} {stats}",
                if read { "read" } else { "write" }
            );
        }
    }
}

fn run(a: &Args, f: Arc<Fabric>) {
    let info = std::fs::read_to_string(&a.info).unwrap();
    let mut lines = info.lines();
    let advertised = lines.next().expect("missing peer address");
    let addr: PeerAddr = a.peer.as_deref().unwrap_or(advertised).parse().unwrap();
    let t = Instant::now();
    let peer = f.connect(&addr).unwrap();
    eprintln!(
        "connected to {} at {addr} in {:?}",
        peer.name(),
        t.elapsed()
    );
    let host = f
        .import(
            &peer,
            &RegionDesc::from_bytes(&unhex(lines.next().unwrap())).unwrap(),
        )
        .unwrap();
    if let Some(n) = a.gpus {
        let remotes: Vec<_> = lines
            .map(|l| {
                f.import(&peer, &RegionDesc::from_bytes(&unhex(l)).unwrap())
                    .unwrap()
            })
            .collect();
        assert_eq!(remotes.len(), n as usize);
        let (peer, remotes) = reconnect(&f, a, peer, remotes);
        multi_gpu(&f, a, &remotes);
        quit(&f, peer);
        return;
    }
    let dev = lines.next().map(|l| {
        f.import(&peer, &RegionDesc::from_bytes(&unhex(l)).unwrap())
            .unwrap()
    });
    let size = a.size.min(host.len());
    let local = f.alloc_host(size, HostOpts::default()).unwrap();
    let scratch = f
        .alloc_host(size.min(64 << 20), HostOpts::default())
        .unwrap();
    let gpu = a
        .gpu
        .map(|g| gpu_region(&f, g, size, 3, a.local_vmm, a.owned_vmm));
    let secs: f64 = a.seconds;
    let rounds = a.rounds.unwrap_or(20);
    let targets: Vec<(&str, &RemoteRegion)> = std::iter::once(("peer host", &host))
        .chain(dev.as_ref().map(|d| ("peer GPU", d)))
        .collect();
    for (what, remote) in &targets {
        eprintln!("== {what}");
        check(&f, remote, &local, &scratch, rounds, gpu.as_ref());
    }
    if !a.check_only {
        let locals: Vec<(&str, RegionRef)> =
            std::iter::once(("local host", RegionRef::from(&local)))
                .chain(
                    gpu.as_ref()
                        .map(|g| ("local GPU", RegionRef::from(&g.region))),
                )
                .collect();
        for (rw, remote) in &targets {
            for (lw, local) in &locals {
                println!("\n### {rw} ↔ {lw}\n");
                bandwidth(&f, remote, local, size.min(a.window), secs);
                println!();
                latency(&f, remote, local, size, secs / 2.0);
            }
        }
    }
    let m: HashMap<String, f64> = f.metrics().into_iter().collect();
    eprintln!(
        "staged through host memory: {} bytes",
        m["cuda.h2d.bytes"] + m["cuda.d2h.bytes"]
    );
    quit(&f, peer);
}

fn quit(f: &Fabric, peer: Peer) {
    let c = f
        .submit(
            Batch::new(vec![Op::notify(peer, b"quit".to_vec())]),
            SubmitOpts::default(),
        )
        .wait();
    assert!(c.is_ok());
    std::thread::sleep(Duration::from_millis(100));
}

fn main() -> Result<(), String> {
    let args: Args = keel_bench::parse(env!("CARGO_CRATE_NAME"));
    let fabric = fabric(&args)?;
    match args.role {
        Role::Serve => serve(&args, fabric),
        Role::Run => run(&args, fabric),
    }
    Ok(())
}

fn reconnect(
    f: &Fabric,
    a: &Args,
    mut peer: Peer,
    mut remotes: Vec<RemoteRegion>,
) -> (Peer, Vec<RemoteRegion>) {
    let Some(rounds) = a.reconnects else {
        return (peer, remotes);
    };
    let len = a
        .size
        .min(8 << 20)
        .min(remotes.iter().map(RemoteRegion::len).min().unwrap());
    let local: Vec<_> = (0..remotes.len())
        .map(|i| gpu_region(f, i as u32, len, 90 + i as u64, a.local_vmm, a.owned_vmm))
        .collect();
    let mut expected = vec![0u8; len as usize];
    let mut actual = vec![0u8; len as usize];
    let transfers = |rs: &[RemoteRegion], read: bool| {
        local
            .iter()
            .zip(rs)
            .map(|(g, r)| {
                let l = Loc::span(&g.region, 0, len);
                let target = Loc::span(r, 0, len);
                if read {
                    Transfer::new(target, l)
                } else {
                    Transfer::new(l, target)
                }
            })
            .collect::<Vec<_>>()
    };
    for round in 0..rounds {
        for (index, g) in local.iter().enumerate() {
            fill(
                1 + (round as u64) * local.len() as u64 + index as u64,
                &mut expected,
            );
            g.buf.write(0, &expected).unwrap();
        }
        run_batch(f, transfers(&remotes, false));
        assert!(f.wait_idle(Duration::from_secs(5)));
        f.disconnect_peers();
        assert!(!peer.is_connected() && remotes.iter().all(|r| !r.is_live()));
        let stale = f.submit(
            Batch::new(vec![Op::moves(transfers(&remotes, true))]),
            SubmitOpts::default(),
        );
        assert!(
            !stale
                .wait_timeout(Duration::from_secs(5))
                .expect("stale read hung")
                .is_ok()
        );
        peer = f.connect(peer.addr()).unwrap();
        remotes = remotes
            .iter()
            .map(|r| f.import(&peer, r.desc()).unwrap())
            .collect();
        actual.fill(0);
        for g in &local {
            g.buf.write(0, &actual).unwrap();
        }
        run_batch(f, transfers(&remotes, true));
        for (index, g) in local.iter().enumerate() {
            fill(
                1 + (round as u64) * local.len() as u64 + index as u64,
                &mut expected,
            );
            g.buf.read(0, &mut actual).unwrap();
            assert!(actual == expected, "reconnect round {round}, GPU {index}");
        }
        assert!(!f.dma_unconfirmed());
    }
    eprintln!("verified {rounds} reconnects, stale handle rejection and byte-for-byte readback");
    (peer, remotes)
}

fn multi_gpu(f: &Fabric, a: &Args, remote: &[RemoteRegion]) {
    assert!(!remote.is_empty());
    let bytes = remote
        .iter()
        .map(RemoteRegion::len)
        .min()
        .unwrap()
        .min(a.size);
    assert!(bytes > 0);
    let imported = a.local_vmm;
    let gpu: Vec<_> = (0..remote.len())
        .map(|i| gpu_region(f, i as u32, bytes, 30 + i as u64, imported, a.owned_vmm))
        .collect();
    let caps = f.capabilities().rdma.unwrap();
    eprintln!(
        "GPU registrations: imported={:?} failures={:?}",
        caps.imported_vram, caps.registration_failures
    );
    let all = |read: bool, count: usize| {
        gpu.iter()
            .zip(remote)
            .take(count)
            .map(|(g, r)| {
                let local = Loc::span(&g.region, 0, bytes);
                let peer = Loc::span(r, 0, bytes);
                if read {
                    Transfer::new(peer, local)
                } else {
                    Transfer::new(local, peer)
                }
            })
            .collect::<Vec<_>>()
    };
    let check = |seed: u64, count: usize| {
        let mut expected = vec![0u8; bytes as usize];
        let mut got = vec![0u8; bytes as usize];
        for (i, g) in gpu.iter().take(count).enumerate() {
            fill(seed + i as u64, &mut expected);
            g.buf.write(0, &expected).unwrap();
        }
        run_batch(f, all(false, count));
        for g in gpu.iter().take(count) {
            g.buf.write(0, &got).unwrap();
        }
        run_batch(f, all(true, count));
        for (i, g) in gpu.iter().take(count).enumerate() {
            fill(seed + i as u64, &mut expected);
            g.buf.read(0, &mut got).unwrap();
            assert!(
                got == expected,
                "GPU {i} round trip differs for seed {seed}"
            );
        }
    };
    let rounds = a.rounds.unwrap_or(2);
    for i in 0..rounds {
        check(101 + 101 * i, gpu.len());
    }
    eprintln!(
        "verified {rounds} full write/clear/read rounds on {} GPUs, {bytes} bytes each",
        gpu.len()
    );
    if a.check_repair {
        assert!(caps.nics.len() > 1);
        let first = &caps.nics[0].name;
        let others = |on| {
            for n in &caps.nics[1..] {
                f.set_nic_enabled(&n.name, on).unwrap();
            }
        };
        others(false);
        f.break_nic(first);
        let c = f
            .submit(
                Batch::new(vec![Op::moves(all(true, 1))]),
                SubmitOpts::default(),
            )
            .wait();
        assert!(
            matches!(c.failed.first().map(|f| &f.error), Some(Error::Io(_))),
            "{c:?}"
        );
        others(true);
        check(10001, 1);
        std::thread::sleep(RDMA_REPAIR_AFTER);
        others(false);
        check(10002, 1);
        others(true);
        eprintln!("verified {first} queue failure, alternate rail and isolated repair");
    }
    if !a.check_only {
        let secs: f64 = a.seconds;
        for read in [true, false] {
            let batch = Batch::new(vec![Op::moves(all(read, gpu.len()))]);
            let mut lat = Vec::new();
            let start = Instant::now();
            while lat.is_empty() || start.elapsed().as_secs_f64() < secs {
                let t = Instant::now();
                let done = f.submit(batch.clone(), SubmitOpts::default()).wait();
                assert!(done.is_ok(), "{done:?}");
                lat.push(t.elapsed().as_secs_f64() * 1e3);
            }
            let elapsed = start.elapsed().as_secs_f64();
            let rate = bytes as f64 * gpu.len() as f64 * lat.len() as f64 / elapsed / 1e9;
            let stats = keel_bench::Latency::measure("ms", &mut lat);
            println!(
                "network gpus={} direction={} aggregate_gb_per_s={rate:.2} elapsed_s={elapsed:.3} {stats}",
                gpu.len(),
                if read { "read" } else { "write" }
            );
        }
        check(11001, gpu.len());
    }
    let m: HashMap<_, _> = f.metrics().into_iter().collect();
    for key in [
        "net.read.bytes",
        "net.write.bytes",
        "net.register_failed",
        "net.failures",
        "cuda.h2d.bytes",
        "cuda.d2h.bytes",
        "inflight.bytes",
    ] {
        eprintln!("{key}={}", m[key]);
    }
    assert!(!f.dma_unconfirmed());
    if a.owned_vmm {
        for key in ["net.register_failed", "cuda.h2d.bytes", "cuda.d2h.bytes"] {
            assert_eq!(m[key], 0.0, "unexpected {key} on direct VMM path");
        }
    }
    assert_eq!(m["inflight.bytes"], 0.0);
}
