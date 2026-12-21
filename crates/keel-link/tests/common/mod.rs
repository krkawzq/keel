#![allow(dead_code)]

use std::io;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use keel_link::{
    Addr, CallId, CallOpts, DialSpec, Endpoint, EndpointOpts, EpId, Error, Flush, Incoming, Limits,
    Link, LinkAddr, LinkConfig, Message, Method, Prio, ReplyBody, Request, Retry, SendOpts, Spin,
    StreamKind, StreamOpts,
};

pub struct Random(pub u64);

impl Random {
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut value = self.0;
        value = (value ^ (value >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94d049bb133111eb);
        value ^ (value >> 31)
    }

    pub fn index(&mut self, len: usize) -> usize {
        (self.next() % len as u64) as usize
    }
}

pub const NOTICE: Message<u64> = Message::new("test.notice", 1);
pub const RPC: Method<u64, u64> = Method::new("test.rpc", 1);
pub const STREAM: StreamKind<u64, u64> = StreamKind::new("test.stream", 1);
pub const BLOB: Message<Vec<u8>> = Message::new("test.blob", 1);

pub const TIMEOUT: Duration = Duration::from_secs(5);
pub const MODES: [Mode; 4] = [Mode::Local, Mode::Encoded, Mode::Unix, Mode::Tcp];
pub const WIRES: [Mode; 2] = [Mode::Unix, Mode::Tcp];

#[derive(Clone, Copy, Debug)]
pub enum Mode {
    Local,
    Encoded,
    Unix,
    Tcp,
}

impl Mode {
    pub fn local(self) -> bool {
        matches!(self, Self::Local | Self::Encoded)
    }

    pub fn listen(self, dir: &SocketDir, name: &str) -> Option<LinkAddr> {
        match self {
            Self::Local | Self::Encoded => None,
            Self::Unix => Some(LinkAddr::Unix(dir.path.join(format!("{name}.sock")))),
            Self::Tcp => Some(LinkAddr::Tcp("127.0.0.1:0".parse().unwrap())),
        }
    }
}

pub struct SocketDir {
    path: PathBuf,
}

impl SocketDir {
    pub fn new() -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let base =
            std::env::var_os("KEEL_LINK_SOCK_DIR").map_or_else(std::env::temp_dir, PathBuf::from);
        std::fs::create_dir_all(&base).unwrap();
        loop {
            let n = NEXT.fetch_add(1, Ordering::Relaxed);
            let path = base.join(format!("kl-{}-{n}", std::process::id()));
            match std::fs::create_dir(&path) {
                Ok(()) => return Self { path },
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
                Err(error) => panic!("create socket directory {path:?}: {error}"),
            }
        }
    }
}

impl Drop for SocketDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

pub fn config(mode: Mode, name: &str, dir: &SocketDir) -> LinkConfig {
    LinkConfig {
        name: name.into(),
        listen: mode.listen(dir, name),
        heartbeat: Duration::from_millis(150),
        session_timeout: Duration::from_secs(2),
        spin: Spin::Off,
        limits: Limits {
            max_body: 4 << 20,
            send_high_water: 8 << 20,
            urgent_limit: 1 << 20,
            recv_buffered: 64 << 20,
            max_calls: 65536,
        },
        force_encode: matches!(mode, Mode::Encoded),
        ..LinkConfig::default()
    }
}

pub fn endpoint(link: &Link, name: &str, epoch: u64, announce: bool) -> Endpoint {
    link.endpoint(
        name,
        EndpointOpts {
            epoch,
            announce,
            ..EndpointOpts::default()
        },
    )
    .unwrap()
}

pub fn inline_endpoint(link: &Link, name: &str, epoch: u64) -> Endpoint {
    link.endpoint(
        name,
        EndpointOpts {
            epoch,
            inline: true,
            ..EndpointOpts::default()
        },
    )
    .unwrap()
}

pub fn remote(link: &Link, process: &str, name: &str) -> Addr {
    Addr {
        peer: link.peer(process),
        ep: EpId::of(name),
    }
}

pub fn send_opts() -> SendOpts {
    SendOpts {
        prio: Prio::Normal,
        flush: Flush::Now,
    }
}

pub fn call_opts(deadline: Option<Instant>) -> CallOpts {
    CallOpts {
        prio: Prio::Normal,
        flush: Flush::Now,
        deadline,
    }
}

pub fn stream_opts(credit: u32) -> StreamOpts {
    StreamOpts {
        prio: Prio::Normal,
        flush: Flush::Now,
        credit,
    }
}

pub fn retry() -> Retry {
    Retry::Backoff {
        initial: Duration::from_millis(12),
        max: Duration::from_millis(50),
        attempts: None,
    }
}

pub fn dial(from: &Link, to: &Link, retry: Retry) {
    dial_addr(from, to.name(), to.local_addr().unwrap(), retry);
}

pub fn dial_addr(from: &Link, name: &str, addr: LinkAddr, retry: Retry) {
    from.dial(DialSpec {
        name: name.into(),
        addr,
        retry,
    })
    .unwrap();
}

pub fn connected(a: &Link, b: &Link) -> bool {
    a.session(a.peer(b.name())).is_some() && b.session(b.peer(a.name())).is_some()
}

#[track_caller]
pub fn drive_until<T>(
    links: &[&Link],
    description: &str,
    mut check: impl FnMut() -> Option<T>,
) -> T {
    let deadline = Instant::now() + TIMEOUT;
    loop {
        let work: usize = links.iter().map(|link| link.poll()).sum();
        if let Some(result) = check() {
            return result;
        }
        assert!(
            Instant::now() < deadline,
            "timed out waiting for {description}"
        );
        if work == 0 {
            std::thread::sleep(Duration::from_micros(200));
        }
    }
}

pub fn drive_for(links: &[&Link], duration: Duration) {
    let until = Instant::now() + duration;
    drive_until(links, "elapsed observation window", || {
        (Instant::now() >= until).then_some(())
    });
}

#[track_caller]
pub fn next(links: &[&Link], endpoint: &mut Endpoint) -> Incoming {
    let description = format!("event at {}", endpoint.name());
    drive_until(links, &description, || endpoint.poll())
}

#[track_caller]
pub fn request(links: &[&Link], endpoint: &mut Endpoint) -> Request {
    let Incoming::Request(value) = next(links, endpoint) else {
        panic!("expected request at {}", endpoint.name());
    };
    value
}

#[track_caller]
pub fn notice(links: &[&Link], endpoint: &mut Endpoint) -> u64 {
    let Incoming::Message(value) = next(links, endpoint) else {
        panic!("expected message at {}", endpoint.name());
    };
    value.take(&NOTICE).unwrap()
}

#[track_caller]
pub fn reply(
    links: &[&Link],
    endpoint: &mut Endpoint,
    expected: CallId,
) -> Result<ReplyBody, Error> {
    let Incoming::Reply { call, result } = next(links, endpoint) else {
        panic!("expected reply at {}", endpoint.name());
    };
    assert_eq!(call, expected);
    result
}

pub struct Pair {
    pub a: Link,
    pub b: Link,
    pub caller: Endpoint,
    pub server: Endpoint,
    pub to_a: Addr,
    pub to_b: Addr,
    pub dir: SocketDir,
}

impl Pair {
    pub fn new(mode: Mode) -> Self {
        Self::with_config(mode, |_, _| {})
    }

    pub fn with_config(mode: Mode, tune: impl Fn(&mut LinkConfig, &mut LinkConfig)) -> Self {
        let dir = SocketDir::new();
        let mut ca = config(mode, "a", &dir);
        let mut cb = config(mode, "b", &dir);
        tune(&mut ca, &mut cb);
        let a = Link::new(ca).unwrap();
        let b = if mode.local() {
            a.clone()
        } else {
            Link::new(cb).unwrap()
        };
        let caller = endpoint(&a, "caller", 1, false);
        let server = endpoint(&b, "server", 1, false);
        let (to_a, to_b) = if mode.local() {
            (caller.addr(), server.addr())
        } else {
            dial(&a, &b, retry());
            drive_until(&[&a, &b], "established session", || {
                connected(&a, &b).then_some(())
            });
            (
                remote(&b, a.name(), caller.name()),
                remote(&a, b.name(), server.name()),
            )
        };
        Self {
            a,
            b,
            caller,
            server,
            to_a,
            to_b,
            dir,
        }
    }
}
