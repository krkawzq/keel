//! Transfer benchmarks for keel-cuda. Every result is one JSON line.
//!
//! `raw`: plain pinned H2D and D2H of one contiguous buffer per size, the
//! link's ceiling.
//! `h2d` / `d2h`: `Stager::host_to_paged` / `paged_to_host` between a pinned
//! host buffer and `--tensors` paged tensors, `--blocks` pages each. GPU
//! blocks are `0..n`, or random with `--random`.
//!
//! Options: --device N, --iters N, --warmup-s S, --numa N (host buffer node;
//! default the GPU's), --pageable (host buffer not pinned), --verify;
//! raw: --sizes-mib LIST; h2d/d2h: --blocks LIST, --tensors N,
//! --page-bytes N, --stride N, --chunk-mib N, --slots N, --piece-kib N,
//! --max-ctas N, --random.

use std::collections::HashMap;
use std::time::{Duration, Instant};

use keel_cuda::{Device, Driver, Order, Paged, Stager, StagerConfig, StreamPriority};

type Res<T> = Result<T, String>;

struct Args {
    cmd: String,
    kv: HashMap<String, String>,
    flags: Vec<String>,
}

impl Args {
    fn parse() -> Res<Args> {
        let mut it = std::env::args().skip(1);
        let cmd = it
            .next()
            .ok_or("usage: keel-cuda-bench raw|h2d|d2h [--option value]...")?;
        let (mut kv, mut flags) = (HashMap::new(), Vec::new());
        let rest: Vec<String> = it.collect();
        let mut i = 0;
        while i < rest.len() {
            let k = rest[i]
                .strip_prefix("--")
                .ok_or_else(|| format!("unexpected argument {}", rest[i]))?
                .to_string();
            if matches!(k.as_str(), "random" | "verify" | "pageable") {
                flags.push(k);
                i += 1;
            } else {
                let v = rest
                    .get(i + 1)
                    .ok_or_else(|| format!("--{k} needs a value"))?;
                kv.insert(k, v.clone());
                i += 2;
            }
        }
        Ok(Args { cmd, kv, flags })
    }

    fn get<T: std::str::FromStr>(&self, k: &str, default: T) -> Res<T> {
        match self.kv.get(k) {
            Some(v) => v.parse().map_err(|_| format!("bad value for --{k}: {v}")),
            None => Ok(default),
        }
    }

    fn opt<T: std::str::FromStr>(&self, k: &str) -> Res<Option<T>> {
        self.kv
            .get(k)
            .map(|v| v.parse().map_err(|_| format!("bad value for --{k}: {v}")))
            .transpose()
    }

    fn list(&self, k: &str, default: &str) -> Res<Vec<u64>> {
        self.kv
            .get(k)
            .map(String::as_str)
            .unwrap_or(default)
            .split(',')
            .filter(|s| !s.is_empty())
            .map(|s| s.trim().parse().map_err(|_| format!("bad list item {s}")))
            .collect()
    }

    fn flag(&self, k: &str) -> bool {
        self.flags.iter().any(|f| f == k)
    }
}

fn gbps(bytes: u64, d: Duration) -> f64 {
    bytes as f64 / d.as_secs_f64() / 1e9
}

fn percentile(v: &[f64], p: f64) -> f64 {
    let mut v = v.to_vec();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[((v.len() - 1) as f64 * p).round() as usize]
}

/// Host memory for the contiguous side: pinned on a NUMA node, or plain.
enum Host {
    Pinned(keel_cuda::PinnedBuffer),
    Plain(Vec<u8>),
}

impl Host {
    fn new(dev: &Device, len: u64, numa: Option<u16>, pageable: bool) -> Res<Host> {
        Ok(if pageable {
            Host::Plain(vec![0u8; len as usize])
        } else {
            Host::Pinned(dev.alloc_pinned(len, numa).map_err(|e| e.to_string())?)
        })
    }

    fn slice(&mut self) -> &mut [u8] {
        match self {
            Host::Pinned(p) => p.as_mut_slice(),
            Host::Plain(v) => v,
        }
    }
}

fn fill(out: &mut [u8], seed: u64) {
    let mut x = seed | 1;
    for c in out.chunks_mut(8) {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        c.copy_from_slice(&x.to_ne_bytes()[..c.len()]);
    }
}

fn raw(a: &Args, dev: &Device) -> Res<()> {
    let iters: usize = a.get("iters", 20)?;
    let numa = a.opt::<u16>("numa")?.or_else(|| dev.numa_node());
    let s = dev
        .stream(StreamPriority::Normal)
        .map_err(|e| e.to_string())?;
    for mib in a.list("sizes-mib", "1,8,64,256,1024")? {
        let len = mib << 20;
        let mut host = Host::new(dev, len, numa, a.flag("pageable"))?;
        let buf = dev.alloc(len).map_err(|e| e.to_string())?;
        for (name, h2d) in [("raw_h2d", true), ("raw_d2h", false)] {
            let mut samples = Vec::new();
            for it in 0..=iters {
                let t0 = Instant::now();
                let p = host.slice().as_mut_ptr();
                unsafe {
                    if h2d {
                        dev.h2d_async(buf.ptr(), p, len, s.handle())
                    } else {
                        dev.d2h_async(p, buf.ptr(), len, s.handle())
                    }
                    .map_err(|e| e.to_string())?;
                }
                s.synchronize().map_err(|e| e.to_string())?;
                if it > 0 {
                    samples.push(gbps(len, t0.elapsed()));
                }
            }
            println!(
                "{{\"bench\":\"{name}\",\"mib\":{mib},\"pageable\":{},\"numa\":{},\"gb_s_p50\":{:.2},\"gb_s_p10\":{:.2},\"gb_s_p90\":{:.2}}}",
                a.flag("pageable"),
                numa.map_or("null".into(), |n| n.to_string()),
                percentile(&samples, 0.5),
                percentile(&samples, 0.1),
                percentile(&samples, 0.9)
            );
        }
    }
    Ok(())
}

fn xfer(a: &Args, dev: &Device, inbound: bool) -> Res<()> {
    let iters: usize = a.get("iters", 20)?;
    let tensors: u64 = a.get("tensors", 29)?;
    let page: u64 = a.get("page-bytes", 4032)?;
    let stride: u64 = a.get("stride", page)?;
    let sizes = a.list("blocks", "16,128,512,1563")?;
    let random = a.flag("random");
    let maxb = *sizes.iter().max().ok_or("no sizes")?;
    let num_blocks = if random { maxb * 4 } else { maxb };
    let numa = a.opt::<u16>("numa")?.or_else(|| dev.numa_node());
    let cfg = StagerConfig {
        chunk_bytes: a.get::<u64>("chunk-mib", 8)? << 20,
        slots: a.get("slots", 4)?,
        piece_bytes: a.get::<u64>("piece-kib", 16)? << 10,
        max_ctas: a.get("max-ctas", 0)?,
        desc_bytes: a.get::<u64>("desc-mib", 4)? << 20,
        ..Default::default()
    };
    let stager = Stager::new(dev, cfg.clone()).map_err(|e| e.to_string())?;
    let bufs: Vec<_> = (0..tensors)
        .map(|_| dev.alloc(stride * num_blocks))
        .collect::<Result<_, _>>()
        .map_err(|e| e.to_string())?;
    let mut host = Host::new(dev, tensors * page * maxb, numa, a.flag("pageable"))?;
    fill(host.slice(), 42);
    std::thread::sleep(Duration::from_secs_f64(a.get("warmup-s", 1.0)?));
    for &n in &sizes {
        let len = tensors * page * n;
        let mut samples = Vec::new();
        let mut lat = Vec::new();
        for it in 0..=iters {
            let blocks: Vec<u32> = if random {
                let mut all: Vec<u32> = (0..num_blocks as u32).collect();
                let mut x = 0x9E37_79B9_7F4A_7C15u64 ^ it as u64;
                for i in 0..n as usize {
                    x ^= x << 13;
                    x ^= x >> 7;
                    x ^= x << 17;
                    all.swap(i, i + (x % (num_blocks - i as u64)) as usize);
                }
                all.truncate(n as usize);
                all
            } else {
                (0..n as u32).collect()
            };
            let parts: Vec<Paged<'_>> = bufs
                .iter()
                .map(|b| Paged {
                    base: b.ptr(),
                    stride,
                    page_len: page,
                    pages: &blocks,
                })
                .collect();
            let p = host.slice().as_mut_ptr();
            let t0 = Instant::now();
            let pending = unsafe {
                if inbound {
                    stager.host_to_paged(p, len, &parts, Order::default())
                } else {
                    stager.paged_to_host(&parts, p, len, Order::default())
                }
            }
            .map_err(|e| e.to_string())?;
            pending.wait().map_err(|e| e.to_string())?;
            let el = t0.elapsed();
            if it > 0 {
                samples.push(gbps(len, el));
                lat.push(el.as_secs_f64() * 1e3);
            }
        }
        println!(
            "{{\"bench\":\"{}\",\"impl\":\"keel-cuda\",\"blocks\":{n},\"tensors\":{tensors},\"page_bytes\":{page},\"stride\":{stride},\"random\":{random},\"pageable\":{},\"chunk_mib\":{},\"slots\":{},\"numa\":{},\"mb\":{:.1},\"gb_s_p50\":{:.2},\"gb_s_p10\":{:.2},\"gb_s_p90\":{:.2},\"ms_p50\":{:.3},\"iters\":{}}}",
            if inbound { "h2d" } else { "d2h" },
            a.flag("pageable"),
            cfg.chunk_bytes >> 20,
            cfg.slots,
            numa.map_or("null".into(), |n| n.to_string()),
            len as f64 / 1e6,
            percentile(&samples, 0.5),
            percentile(&samples, 0.1),
            percentile(&samples, 0.9),
            percentile(&lat, 0.5),
            samples.len()
        );
    }
    if a.flag("verify") {
        verify(dev, &stager, &bufs, stride, page, maxb.min(num_blocks))?;
    }
    Ok(())
}

/// One host -> pages -> host round trip with distinct data, compared.
fn verify(
    dev: &Device,
    stager: &Stager,
    bufs: &[keel_cuda::DeviceBuffer],
    stride: u64,
    page: u64,
    n: u64,
) -> Res<()> {
    let blocks: Vec<u32> = (0..n as u32).rev().collect();
    let parts: Vec<Paged<'_>> = bufs
        .iter()
        .map(|b| Paged {
            base: b.ptr(),
            stride,
            page_len: page,
            pages: &blocks,
        })
        .collect();
    let len = bufs.len() as u64 * page * n;
    let mut src = dev.alloc_pinned(len, None).map_err(|e| e.to_string())?;
    let mut back = dev.alloc_pinned(len, None).map_err(|e| e.to_string())?;
    fill(src.as_mut_slice(), 7);
    unsafe {
        stager
            .host_to_paged(src.as_ptr(), len, &parts, Order::default())
            .and_then(|p| p.wait())
            .map_err(|e| e.to_string())?;
        stager
            .paged_to_host(&parts, back.as_mut_ptr(), len, Order::default())
            .and_then(|p| p.wait())
            .map_err(|e| e.to_string())?;
    }
    let ok = src.as_slice() == back.as_slice();
    println!("{{\"bench\":\"verify\",\"ok\":{ok},\"blocks\":{n}}}");
    if ok {
        Ok(())
    } else {
        Err("verification failed".into())
    }
}

fn main() {
    let r = (|| {
        let a = Args::parse()?;
        let drv = Driver::load(None).map_err(|e| e.to_string())?;
        let dev = Device::open(&drv, a.get("device", 0)?).map_err(|e| e.to_string())?;
        match a.cmd.as_str() {
            "raw" => raw(&a, &dev),
            "h2d" => xfer(&a, &dev, true),
            "d2h" => xfer(&a, &dev, false),
            c => Err(format!("unknown command {c}")),
        }
    })();
    if let Err(e) = r {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
