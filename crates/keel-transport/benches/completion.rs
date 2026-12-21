//! Submit-to-discovery latency for one 4 KiB host copy or 64 KiB H2D copy.
//!
//! cargo bench -p keel-transport --bench completion -- host --samples 5000

use std::io;
use std::time::{Duration, Instant};

use keel_transport::*;

const TIMEOUT: Duration = Duration::from_secs(5);
const WARMUP: usize = 100;

fn wait_fd(notifier: &Notifier) {
    let mut pollfd = libc::pollfd {
        fd: notifier.fd(),
        events: libc::POLLIN,
        revents: 0,
    };
    loop {
        // SAFETY: pollfd and the notifier's descriptor are live during the syscall.
        let ready = unsafe { libc::poll(&mut pollfd, 1, TIMEOUT.as_millis() as i32) };
        if ready < 0 && io::Error::last_os_error().kind() == io::ErrorKind::Interrupted {
            continue;
        }
        assert!(ready > 0 && pollfd.revents & libc::POLLIN != 0);
        return;
    }
}

fn sample(fabric: &Fabric, batch: Batch, notifier: &Notifier, interval: Option<Duration>) -> f64 {
    let opts = SubmitOpts {
        notify: interval.is_none().then(|| notifier.clone()),
        ..SubmitOpts::default()
    };
    let start = Instant::now();
    let ticket = fabric.submit(batch, opts);
    let elapsed = if let Some(interval) = interval {
        loop {
            if let Some(completion) = ticket.try_get() {
                let elapsed = start.elapsed();
                assert!(completion.is_ok(), "{completion:?}");
                break elapsed;
            }
            assert!(start.elapsed() < TIMEOUT, "batch did not finish in time");
            std::thread::sleep(interval);
        }
    } else {
        wait_fd(notifier);
        let elapsed = start.elapsed();
        assert_eq!(notifier.clear(), 1);
        let completion = ticket.try_get().expect("result before signal");
        assert!(completion.is_ok(), "{completion:?}");
        elapsed
    };
    elapsed.as_secs_f64() * 1e6
}

fn measure(fabric: &Fabric, src: &Region, dst: &Region, iterations: usize) {
    let len = src.len();
    let notifier = Notifier::new().unwrap();
    let modes = [
        ("notifier/poll", None),
        ("try_get / 50 us", Some(Duration::from_micros(50))),
        ("try_get / 200 us", Some(Duration::from_micros(200))),
    ];
    let mut latencies: [Vec<f64>; 3] = std::array::from_fn(|_| Vec::with_capacity(iterations));
    for i in 0..WARMUP + iterations {
        // Rotate the order so no wait method consistently sees the warmest run.
        for j in 0..modes.len() {
            let k = (j + i) % modes.len();
            let batch = Batch::new(vec![Op::moves(vec![Transfer::new(
                Loc::span(src, 0, len),
                Loc::span(dst, 0, len),
            )])]);
            let us = sample(fabric, batch, &notifier, modes[k].1);
            if i >= WARMUP {
                latencies[k].push(us);
            }
        }
    }
    for ((name, _), samples) in modes.into_iter().zip(&mut latencies) {
        let stats = keel_bench::Latency::measure("us", samples);
        println!("completion mode={name:?} bytes={len} warmup={WARMUP} {stats}");
    }
}

fn fabric(cuda: Option<CudaConfig>) -> std::sync::Arc<Fabric> {
    Fabric::new(FabricConfig {
        io: None,
        cuda,
        threads: ThreadConfig {
            copy_threads_per_numa: 1,
            ..ThreadConfig::default()
        },
        ..FabricConfig::default()
    })
    .unwrap()
}

fn host(iterations: usize) {
    let f = fabric(None);
    let src = f.alloc_host(4096, HostOpts::default()).unwrap();
    let dst = f.alloc_host(4096, HostOpts::default()).unwrap();
    measure(&f, &src, &dst, iterations);
}

#[cfg(feature = "cuda")]
fn h2d(iterations: usize) {
    let f = fabric(Some(CudaConfig::default()));
    let driver = keel_cuda::Driver::load(None).unwrap();
    let device = keel_cuda::Device::open(&driver, 0).unwrap();
    let len = 64 << 10;
    let src = f.alloc_host(len, HostOpts::default()).unwrap();
    let buffer = device.alloc(len).unwrap();
    // SAFETY: buffer is kept alive until after the region is dropped.
    let dst = unsafe { f.register_device(0, buffer.ptr(), len, None) }.unwrap();
    f.warm_gpu(0).unwrap();
    measure(&f, &src, &dst, iterations);
}

/// Compare completion notification with periodic ticket polling.
#[derive(clap::Parser)]
struct Args {
    #[arg(value_enum, default_value = "host")]
    path: Path,
    #[arg(long, default_value_t=5000, value_parser=keel_bench::count)]
    samples: usize,
}

#[derive(Clone, Copy, clap::ValueEnum)]
enum Path {
    Host,
    #[cfg(feature = "cuda")]
    H2d,
}

fn main() {
    let Args { path, samples } = keel_bench::parse(env!("CARGO_CRATE_NAME"));
    match path {
        Path::Host => host(samples),
        #[cfg(feature = "cuda")]
        Path::H2d => h2d(samples),
    }
}
