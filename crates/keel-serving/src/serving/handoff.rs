//! Planned whole-cluster handoff. Only the dedicated controller thread
//! performs network I/O, state hashing and authority persistence.
use super::*;
use keel_gateway::GatewayHandoff;
use keel_migrate::{
    LaneCut, Seal, Transfer,
    authority::Authority,
    host::{Encoder, Hello, HostProfile, Parts},
    transport::{Cancellation, Channel, Limits},
};
use keel_router::{WorkerManifest, WorkerTransfer};
use serde::{Deserialize, Serialize};
use std::{
    io::{self, Read, Write},
    net::{TcpListener, TcpStream},
    os::unix::fs::MetadataExt,
};

pub(super) const SERVING: u8 = 0;
pub(super) const COPYING: u8 = 1;
pub(super) const PASSIVE: u8 = 2;
const RETIRED: u8 = 3;
pub(super) const ACTIVATING: u8 = 4;
const REPLAY_SLICE: Duration = Duration::from_millis(250);
// Bound the time new work can spend behind a speculative cut. Copying,
// rollback and post-commit recovery use separate deadlines.
const CUT_BUDGET: Duration = Duration::from_secs(2);
const BARRIER: Duration = Duration::from_secs(15);
type ResultOf<T> = Result<T, String>;

pub(super) struct Options {
    listener: Option<TcpListener>,
    source: Option<SocketAddr>,
    cluster: u128,
    key: [u8; 32],
    authority: Authority,
}

fn text_error(e: impl std::fmt::Display) -> String {
    e.to_string()
}

impl Options {
    pub(super) fn passive(&self) -> bool {
        self.source.is_some()
    }
    pub(super) fn from_env() -> ResultOf<Option<Self>> {
        let addr = |key| {
            env::var_os(key)
                .map(|s| {
                    s.to_str()
                        .ok_or("invalid handoff address")?
                        .parse::<SocketAddr>()
                        .map_err(text_error)
                })
                .transpose()
        };
        let source = addr("KEEL_HANDOFF_SOURCE")?;
        let listen = addr("KEEL_HANDOFF_LISTEN")?;
        if source.is_none() && listen.is_none() {
            return Ok(None);
        }
        let cluster = env::var("KEEL_HANDOFF_CLUSTER")
            .map_err(text_error)?
            .parse::<u128>()
            .map_err(text_error)?;
        let path = env::var_os("KEEL_HANDOFF_KEY_FILE").ok_or("missing KEEL_HANDOFF_KEY_FILE")?;
        let mut file = fs::File::open(path).map_err(text_error)?;
        let meta = file.metadata().map_err(text_error)?;
        if !meta.is_file() || meta.mode() & 0o077 != 0 || meta.len() != 32 || cluster == 0 {
            return Err("handoff requires a nonzero cluster and a private 32-byte key file".into());
        }
        let mut key = [0; 32];
        file.read_exact(&mut key).map_err(text_error)?;
        let directory = env::var_os("KEEL_HANDOFF_DIR").ok_or("missing KEEL_HANDOFF_DIR")?;
        let listener = listen
            .map(TcpListener::bind)
            .transpose()
            .map_err(text_error)?;
        if let Some(l) = &listener {
            l.set_nonblocking(true).map_err(text_error)?;
        }
        Ok(Some(Self {
            source,
            listener,
            cluster,
            key,
            authority: Authority::new(PathBuf::from(directory), cluster),
        }))
    }
    pub(super) fn preflight(&self, epoch: u64) -> ResultOf<()> {
        if self.passive() {
            self.authority.until(Instant::now() + BARRIER).read()
        } else {
            self.authority
                .until(Instant::now() + BARRIER)
                .bootstrap(epoch)
        }
        .map_err(text_error)?;
        Ok(())
    }
}

#[derive(Serialize, Deserialize)]
struct Candidate {
    epoch: u64,
    proc_name: String,
    address: String,
    endpoint: String,
    incarnation: keel_link::Incarnation,
    gateways: Vec<u16>,
    offer: Hello,
    http: Option<SocketAddr>,
}

#[derive(Serialize, Deserialize)]
enum ControlMessage {
    Hello(Candidate),
    Roster(WorkerManifest, Hello),
    Listening,
    Part(#[serde(with = "part_bytes")] Vec<u8>),
    Checkpoint(u64, Duration),
    Cut(Seal, Duration),
    Bound,
    Applied(u64),
    Prepared(Seal),
    Active,
    CheckLock,
    LockContended,
}

// Postcard uses the same length and payload for a byte slice as for a
// sequence of u8. Avoid a per-byte visitor on multi-gigabyte transfers.
mod part_bytes {
    use serde::{Deserialize, Deserializer, Serializer};

    pub(super) fn serialize<S: Serializer>(data: &[u8], s: S) -> Result<S::Ok, S::Error> {
        s.serialize_bytes(data)
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<u8>, D::Error> {
        <&[u8]>::deserialize(d).map(<[u8]>::to_vec)
    }
}

fn send(channel: &mut Channel, msg: ControlMessage) -> ResultOf<()> {
    channel
        .send(&postcard::to_stdvec(&msg).map_err(text_error)?)
        .map_err(text_error)
}
fn recv(channel: &mut Channel) -> ResultOf<ControlMessage> {
    let packet = channel.recv().map_err(text_error)?;
    let (message, tail) = postcard::take_from_bytes(&packet).map_err(text_error)?;
    if !tail.is_empty() {
        return Err("trailing handoff data".into());
    }
    Ok(message)
}

// Joining the controller must not depend on a peer finishing its upload.
// A single owner replaces the handle at the connection boundary. After
// shutdown starts, installation fails even if the join raced with accept.
#[derive(Default)]
struct Interrupt {
    closing: bool,
    socket: Option<InFlight>,
}

enum InFlight {
    Hello(std::net::TcpStream),
    Transfer(Cancellation),
}

pub(super) struct Controller {
    task: thread::JoinHandle<ResultOf<()>>,
    interrupt: Arc<Mutex<Interrupt>>,
}

impl Controller {
    pub(super) fn join(self) -> thread::Result<ResultOf<()>> {
        let handle = {
            let mut state = self.interrupt.lock();
            state.closing = true;
            state.socket.take()
        };
        match handle {
            Some(InFlight::Hello(s)) => {
                let _ = s.shutdown(std::net::Shutdown::Both);
            }
            Some(InFlight::Transfer(c)) => {
                let _ = c.cancel();
            }
            None => (),
        }
        self.task.join()
    }
}

// The migration controller needs only a complete HTTP status line. Waiting
// for EOF or renewing the timeout on each byte can pin the controller even
// when the peer never finishes its response.
fn probe(addr: SocketAddr, path: &str, deadline: Instant) -> io::Result<u16> {
    let remaining = || {
        deadline
            .checked_duration_since(Instant::now())
            .filter(|t| !t.is_zero())
            .ok_or_else(|| io::Error::from(io::ErrorKind::TimedOut))
    };
    let mut stream = TcpStream::connect_timeout(&addr, remaining()?)?;
    stream.set_write_timeout(Some(remaining()?))?;
    write!(
        stream,
        "HEAD {path} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n"
    )?;
    let mut bytes = [0; 1024];
    let mut used = 0;
    while used < bytes.len() {
        stream.set_read_timeout(Some(remaining()?))?;
        let n = stream.read(&mut bytes[used..])?;
        if n == 0 {
            break;
        }
        used += n;
        if let Some(end) = bytes[..used].windows(2).position(|b| b == b"\r\n") {
            if end >= 13
                && bytes[..used].starts_with(b"HTTP/1.1 ")
                && bytes[12] == b' '
                && bytes[9..12].iter().all(u8::is_ascii_digit)
            {
                return Ok(bytes[9..12]
                    .iter()
                    .fold(0, |v, b| v * 10 + u16::from(b - b'0')));
            }
            break;
        }
    }
    Err(io::ErrorKind::InvalidData.into())
}

struct Host<D: Deployment> {
    interrupt: Arc<Mutex<Interrupt>>,
    options: Options,
    epoch: u64,
    link: Link,
    address: String,
    endpoint: String,
    ids: Vec<u16>,
    http: Option<SocketAddr>,
    ingress: Vec<GatewayHandoff>,
    live: Arc<live::Live<D>>,
    profile: Box<dyn HostProfile>,
    shutdown: ServingShutdown,
}

#[allow(clippy::too_many_arguments)]
pub(super) fn start<D: Deployment>(
    options: Options,
    cfg: MasterConfig<D>,
    live: Arc<live::Live<D>>,
    link: Link,
    epoch: u64,
    address: String,
    ingress: Vec<GatewayHandoff>,
    mut http: Option<SocketAddr>,
    shutdown: ServingShutdown,
) -> ResultOf<Controller> {
    let interrupt = Arc::new(Mutex::new(Interrupt::default()));
    let signal = interrupt.clone();
    let task = thread::Builder::new()
        .name("master-handoff".into())
        .spawn(move || {
            let phase = live.phase.clone();
            let run = || {
                let profile = D::migration_profile(&cfg)?;
                if let Some(addr) = &mut http
                    && addr.ip().is_unspecified()
                {
                    let advertised = address
                        .strip_prefix("tcp:")
                        .unwrap_or(&address)
                        .parse::<SocketAddr>()
                        .map_err(
                            |_| "wildcard HTTP bind requires a concrete TCP Link advertisement",
                        )?;
                    addr.set_ip(advertised.ip());
                }
                let ids = (0..ingress.len())
                    .map(|index| {
                        cfg.gateway
                            .gateway_id
                            .checked_add(index as u16)
                            .ok_or("gateway id overflow")
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                let mut host = Host {
                    interrupt: signal,
                    options,
                    epoch,
                    link,
                    address,
                    endpoint: cfg.cluster.router_ep.clone(),
                    ids,
                    http,
                    ingress,
                    live,
                    profile,
                    shutdown: shutdown.clone(),
                };
                host.run()
            };
            let result: ResultOf<()> = run();
            if let Err(e) = &result {
                eprintln!("[handoff] controller stopped: {e}");
                // The old HTTP plane may still own live streams after commit.
                // A control failure cannot authorize either a restart or a rollback.
                if !matches!(phase.load(Ordering::Acquire), RETIRED | ACTIVATING) {
                    shutdown.request();
                }
            }
            result
        })
        .map_err(text_error)?;
    Ok(Controller { task, interrupt })
}

impl<D: Deployment> Host<D> {
    fn monitor(&self, handle: InFlight) -> ResultOf<()> {
        let mut state = self.interrupt.lock();
        if state.closing || self.shutdown.is_requested() {
            return Err("shutdown during handoff connection".into());
        }
        state.socket = Some(handle);
        Ok(())
    }

    fn accept(&self, stream: std::net::TcpStream, limits: Limits) -> ResultOf<()> {
        stream.set_nonblocking(false).map_err(text_error)?;
        self.monitor(InFlight::Hello(stream.try_clone().map_err(text_error)?))?;
        let mut ch = Channel::accept(stream, self.options.cluster, &self.options.key, limits)
            .map_err(text_error)?;
        self.monitor(InFlight::Transfer(
            ch.cancellation_handle().map_err(text_error)?,
        ))?;
        self.transfer(&mut ch)
    }

    fn run(&mut self) -> ResultOf<()> {
        let limits = || Limits {
            timeout: CUT_BUDGET,
            ..Limits::default()
        };
        if let Some(addr) = self.options.source {
            if let Some(path) = env::var_os("KEEL_HANDOFF_START_FILE") {
                let path = PathBuf::from(path);
                self.live.awaiting_start.store(true, Ordering::Release);
                eprintln!(
                    "[handoff] target prepared, awaiting start for epoch {}",
                    self.epoch
                );
                while !self.shutdown.is_requested() {
                    match start_epoch(&path) {
                        Ok(Some(epoch)) if epoch == self.epoch => break,
                        Ok(_) => (),
                        Err(e) if e.kind() == std::io::ErrorKind::NotFound => (),
                        Err(e) => return Err(format!("handoff start file: {e}")),
                    }
                    thread::sleep(Duration::from_millis(25));
                }
                self.live.awaiting_start.store(false, Ordering::Release);
                if self.shutdown.is_requested() {
                    return Ok(());
                }
            }
            let mut channel =
                Channel::connect(addr, self.options.cluster, &self.options.key, limits())
                    .map_err(text_error)?;
            self.monitor(InFlight::Transfer(
                channel.cancellation_handle().map_err(text_error)?,
            ))?;
            channel.set_message_timeout(BARRIER).map_err(text_error)?;
            self.receive(&mut channel)?;
            self.interrupt.lock().socket = None;
        }
        let Some(listener) = &self.options.listener else {
            return Ok(());
        };
        eprintln!("[handoff] accepting targets at epoch {}", self.epoch);
        while !self.shutdown.is_requested() {
            let (stream, _) = match listener.accept() {
                Ok(v) => v,
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    thread::sleep(Duration::from_millis(20));
                    continue;
                }
                Err(e)
                    if matches!(
                        e.kind(),
                        std::io::ErrorKind::ConnectionAborted | std::io::ErrorKind::Interrupted
                    ) =>
                {
                    continue;
                }
                Err(e) if matches!(e.raw_os_error(), Some(libc::EMFILE | libc::ENFILE)) => {
                    thread::sleep(Duration::from_millis(100));
                    continue;
                }
                Err(e) => return Err(e.to_string()),
            };
            let result = self.accept(stream, limits());
            self.interrupt.lock().socket = None;
            match result {
                Ok(()) => return Ok(()),
                Err(e) if self.live.phase.load(Ordering::Acquire) == SERVING => {
                    eprintln!("[handoff] attempt declined: {e}")
                }
                Err(e) => return Err(e),
            }
        }
        Ok(())
    }

    fn precopy(&self) -> ResultOf<keel_router::cache::CacheCopy> {
        let mut seed = self
            .live
            .migration_call(|_, s| s.inner_mut().router_mut().cache_mut().migration_precopy())?;
        let mut worst = Duration::ZERO;
        let mut count = 0;
        loop {
            if self.shutdown.is_requested() {
                return Err("shutdown during precopy".into());
            }
            let (next, done, cost) = self.live.migration_call(move |_, s| {
                let start = Instant::now();
                let done = seed.advance(s.inner().router().cache())?
                    && s.inner_mut().migration_precopy_usage()?;
                Ok((seed, done, start.elapsed()))
            })?;
            seed = next;
            count += 1;
            worst = worst.max(cost);
            if done {
                eprintln!("[handoff] precopy {count} slices longest {worst:?}");
                return Ok(seed);
            }
        }
    }

    fn capture(
        &self,
        origin: Instant,
        roster: WorkerManifest,
        cut: Option<Instant>,
    ) -> ResultOf<Parts> {
        self.live.migration_call_until(
            cut.unwrap_or_else(|| Instant::now() + BARRIER),
            move |live, source| {
                let ep = source.inner_mut();
                if ep.migration_workers(roster.transfer)? != roster {
                    return Err("worker roster changed during copy".into());
                }
                if let Some(deadline) = cut {
                    if Instant::now() >= deadline {
                        return Err("expired before worker seal".into());
                    }
                    if ep
                        .migration_gateways()?
                        .iter()
                        .any(|(addr, _, _)| addr.peer != keel_link::Peer::LOCAL)
                    {
                        return Err("external gateway appeared during copy".into());
                    }
                    live.phase.store(PASSIVE, Ordering::Release);
                    ep.migration_seal_workers(deadline)?;
                }
                let mut parts = ep.migration_capture(origin, cut.is_some())?;
                parts.insert("config".into(), live.migration_export()?);
                Ok(parts)
            },
        )
    }

    fn transfer(&self, ch: &mut Channel) -> ResultOf<()> {
        let ControlMessage::Hello(peer) = recv(ch)? else {
            return Err("expected target hello".into());
        };
        ch.set_message_timeout(BARRIER).map_err(text_error)?;
        let hello = self.profile.hello()?;
        if peer.offer != hello
            || peer.proc_name == self.link.name()
            || peer.epoch == self.epoch
            || peer.gateways.iter().any(|id| self.ids.contains(id))
        {
            return Err("incompatible target profile, identity or gateway id range".into());
        }
        if peer.proc_name.is_empty()
            || peer.proc_name.contains('@')
            || peer.gateways.is_empty() != self.ids.is_empty()
            || peer.http.is_some() != self.http.is_some()
            || peer
                .http
                .is_some_and(|a| a.port() == 0 || a.ip().is_unspecified() || Some(a) == self.http)
            || self.link.session(self.link.peer(&peer.proc_name)).is_some()
        {
            return Err(
                "target requires a distinct unused process identity and compatible ingress".into(),
            );
        }
        if let Some(http) = peer.http {
            let deadline = Instant::now() + CUT_BUDGET;
            if !matches!(probe(http, "/health", deadline), Ok(200))
                || !matches!(probe(http, "/ready", deadline), Ok(503))
            {
                return Err("successor HTTP endpoint is unreachable or not in standby".into());
            }
        }
        {
            let _probe = self
                .options
                .authority
                .try_probe()
                .map_err(text_error)?
                .ok_or("authority busy before exclusion check")?;
            ch.set_message_timeout(CUT_BUDGET).map_err(text_error)?;
            send(ch, ControlMessage::CheckLock)?;
            if !matches!(recv(ch)?, ControlMessage::LockContended) {
                return Err("successor did not confirm shared exclusion".into());
            }
            ch.set_message_timeout(BARRIER).map_err(text_error)?;
        }
        let authority = self.options.authority.until(Instant::now() + CUT_BUDGET);
        let current = authority.read().map_err(text_error)?;
        let mut nonce = [0; 16];
        fs::File::open("/dev/urandom")
            .and_then(|mut f| f.read_exact(&mut nonce))
            .map_err(text_error)?;
        let transfer = Transfer {
            cluster: self.options.cluster,
            attempt: u128::from_le_bytes(nonce),
            source_epoch: self.epoch,
            target_epoch: peer.epoch,
            term: current.term,
            base: 0,
        };
        let mut encoder = self.profile.encoder(transfer)?;
        authority.begin(transfer, &hello).map_err(text_error)?;
        let successor = self.link.peer(&peer.proc_name);
        let mut committed = false;
        let mut paused = 0;
        let result = self.send_state(
            ch,
            peer,
            transfer,
            &mut *encoder,
            &mut committed,
            &mut paused,
        );
        if result.is_err() && !committed {
            self.reconcile(|a| a.abort(transfer))?;
            self.link.undial(successor);
            self.finish_barrier("worker rollback", || {
                self.live.migration_call(|live, source| {
                    let ep = source.inner_mut();
                    if !ep.migration_abort_slice(Instant::now() + REPLAY_SLICE)? {
                        return Ok(false);
                    }
                    ep.migration_resume();
                    live.phase.store(SERVING, Ordering::Release);
                    Ok(true)
                })
            })?;
            for gate in &self.ingress[..paused] {
                gate.resume()?;
            }
        }
        result
    }

    fn send_state(
        &self,
        ch: &mut Channel,
        peer: Candidate,
        tx: Transfer,
        enc: &mut dyn Encoder,
        committed: &mut bool,
        paused: &mut usize,
    ) -> ResultOf<()> {
        let target = format!("{}@{}", peer.proc_name, peer.address);
        let address = dial_router(&self.link, &target, &peer.endpoint)?;
        let deadline = Instant::now() + BARRIER;
        while self.link.session(address.peer).is_none() {
            if self.shutdown.is_requested() || Instant::now() >= deadline {
                return Err("target Link not connected".into());
            }
            thread::sleep(Duration::from_millis(2));
        }
        let lane = self
            .link
            .session(address.peer)
            .ok_or("target Link disconnected")?;
        if lane.1 != peer.incarnation {
            return Err("wrong target process incarnation".into());
        }
        let roster = self.live.migration_call(move |live, source| {
            let ep = source.inner_mut();
            ep.migration_hold()?;
            live.phase.store(COPYING, Ordering::Release);
            let roster = ep.migration_workers(WorkerTransfer {
                cluster: tx.cluster,
                attempt: tx.attempt,
                source_epoch: tx.source_epoch,
                target_epoch: tx.target_epoch,
                term: tx.term,
            })?;
            if roster.lanes().count() == 0 {
                return Err("handoff requires a managed worker".into());
            }
            if ep
                .migration_gateways()?
                .iter()
                .any(|(a, _, _)| a.peer != keel_link::Peer::LOCAL)
            {
                return Err("external gateway must be drained before migration".into());
            }
            Ok(roster)
        })?;
        send(
            ch,
            ControlMessage::Roster(roster.clone(), self.profile.hello()?),
        )?;
        if !matches!(recv(ch)?, ControlMessage::Listening) {
            return Err("target has not verified the pending decision".into());
        }
        let planned = roster.clone();
        self.live.migration_call(move |_, source| {
            source.inner_mut().migration_prepare_workers(
                planned,
                target,
                peer.endpoint,
                Instant::now() + BARRIER,
            )
        })?;
        if !matches!(recv(ch)?, ControlMessage::Bound) {
            return Err("worker prebind failed".into());
        }
        ch.set_message_timeout(Duration::from_secs(300))
            .map_err(text_error)?;
        let mut seed = Some(self.precopy()?);
        let origin = Instant::now();
        // Each sampled cut is a complete image. Folding intervening writes
        // into a batch is safe only while A owns all external effects.
        const MAX_ROUNDS: usize = 8;
        const MAX_TAIL: usize = 8 << 20;
        for i in 0..MAX_ROUNDS {
            if self.shutdown.is_requested() {
                return Err("shutdown during migration".into());
            }
            let start = Instant::now();
            let (parts, capture_time) = if let Some(copy) = seed.take() {
                let initial = roster.clone();
                let (mut parts, cache, usage) = self.live.migration_call(move |live, source| {
                    let ep = source.inner_mut();
                    if ep.migration_workers(initial.transfer)? != initial {
                        return Err("roster changed during precopy".into());
                    }
                    let (mut parts, cache, usage) = ep.migration_base(copy, origin)?;
                    parts.insert("config".into(), live.migration_export()?);
                    Ok((parts, cache, usage))
                })?;
                let elapsed = start.elapsed();
                parts.insert("usage_base".into(), usage()?);
                parts.insert("cache_base".into(), cache.encode(origin)?);
                (parts, elapsed)
            } else {
                let parts = self.capture(origin, roster.clone(), None)?;
                (parts, start.elapsed())
            };
            let mut bytes = 0usize;
            let position = enc.update(parts, &mut |data| {
                bytes = bytes.saturating_add(data.len());
                send(ch, ControlMessage::Part(data))
            })?;
            send(ch, ControlMessage::Checkpoint(position, origin.elapsed()))?;
            if !matches!(recv(ch)?,ControlMessage::Applied(n) if n==position) {
                return Err("target did not apply checkpoint".into());
            }
            eprintln!(
                "[handoff] copy round {i} position {position} bytes {bytes} capture {capture_time:?} elapsed {:?}",
                start.elapsed()
            );
            if i > 0 && bytes <= MAX_TAIL && start.elapsed() < CUT_BUDGET / 3 {
                break;
            }
            if i + 1 == MAX_ROUNDS || (i > 0 && capture_time >= CUT_BUDGET / 3) {
                return Err("handoff cannot converge within the seal budget".into());
            }
            if i == 0 {
                thread::sleep(Duration::from_millis(10));
            }
        }
        let freeze = Instant::now();
        let deadline = freeze + CUT_BUDGET;
        ch.limit_until(deadline);
        if self.link.session(address.peer) != Some(lane) {
            return Err("target Link replaced during copy".into());
        }
        for gate in &self.ingress {
            gate.pause()?;
            *paused += 1;
            gate.prepare_redirect(address)?;
        }
        while self.ingress.iter().any(|g| !g.quiescent()) {
            if Instant::now() >= deadline {
                return Err("gateway did not quiesce".into());
            }
            thread::sleep(Duration::from_millis(1));
        }
        let admitted = freeze.elapsed();
        let parts = self.capture(origin, roster.clone(), Some(deadline))?;
        let captured = freeze.elapsed();
        if Instant::now() >= deadline || self.shutdown.is_requested() {
            return Err("handoff expired during final capture".into());
        }
        enc.update(parts, &mut |data| send(ch, ControlMessage::Part(data)))?;
        let (seal, frame) = enc.seal(lanes(&roster))?;
        send(ch, ControlMessage::Part(frame))?;
        send(ch, ControlMessage::Cut(seal.clone(), origin.elapsed()))?;
        if !matches!(recv(ch)?,ControlMessage::Prepared(ref ack) if *ack==seal) {
            return Err("invalid prepared proof".into());
        }
        if Instant::now() >= deadline || self.shutdown.is_requested() {
            return Err("handoff deadline exceeded before commit".into());
        }
        let prepared = freeze.elapsed();
        let authority = self.options.authority.until(deadline);
        // B writes Prepared. This readback proves both processes are using
        // the same authority directory before A releases a single worker.
        if !matches!(authority.read().map_err(text_error)?.phase,
            keel_migrate::authority::Phase::Prepared(ref p) if p.transfer==tx && p.seal.as_ref()==Some(&seal))
        {
            return Err("target preparation is missing from shared authority".into());
        }
        for gate in &self.ingress {
            gate.prepare_redirect(address)?;
        }
        if self.link.session(address.peer) != Some(lane) {
            return Err("target Link replaced before commit".into());
        }
        let roster_at_commit = roster.clone();
        self.live.migration_call_until(deadline, move |_, source| {
            let ep = source.inner();
            if ep.migration_workers(roster_at_commit.transfer)? != roster_at_commit {
                return Err("worker lost before commit".into());
            }
            Ok(())
        })?;
        // An ambiguous publication must be reconciled against durable state
        // before attempting any participant transition.
        if Instant::now() >= deadline || self.shutdown.is_requested() {
            return Err("seal expired".into());
        }
        *committed = true;
        if let Err(e) = authority.commit(tx, &seal) {
            if matches!(e, keel_migrate::authority::Error::Deadline) {
                *committed = false;
                return Err("seal expired before authority publication".into());
            }
            // A failed publication may already be durable. Reconcile on a
            // fresh handle even when the original cut budget has expired.
            let durable = self.reconcile(|a| a.read())?;
            if durable.owner_epoch == tx.source_epoch
                && durable.term == tx.term
                && matches!(durable.phase,
                    keel_migrate::authority::Phase::Aborted(ref proof) |
                    keel_migrate::authority::Phase::Prepared(ref proof)
                    if proof.transfer==tx && proof.seal.as_ref()==Some(&seal))
            {
                // Rollback still requires a successful conditional abort.
                // A concurrent commit wins at the same authority lock.
                *committed = false;
                return Err(format!("commit did not publish: {e}"));
            }
            let hello = self.profile.hello()?;
            self.reconcile(|a| a.verify_commit(tx, &hello, &seal))
                .map_err(|_| e.to_string())?;
        }
        let published = freeze.elapsed();
        ch.limit_until(Instant::now() + BARRIER);
        self.live.phase.store(RETIRED, Ordering::Release);
        // The receiver observes the durable decision independently of this
        // connection. Losing the final acknowledgment cannot restore A.
        self.live.migration_call(|_, source| {
            source.inner_mut().migration_release_capture();
            Ok(())
        })?;
        self.finish_barrier("activation", || {
            self.live.migration_call(|_, source| {
                source
                    .inner_mut()
                    .migration_activate_slice(Instant::now() + REPLAY_SLICE)
            })
        })?;
        for gate in &self.ingress {
            gate.redirect(address)?;
        }
        for gate in &self.ingress {
            self.finish_barrier("gateway replay", || {
                let done = gate.report_handoff_cut(tx.attempt)?;
                if !done {
                    thread::sleep(Duration::from_millis(1));
                }
                Ok(done)
            })?;
        }
        // B can activate independently after the durable grant. Do not wait
        // an entire worker barrier for a lost final channel acknowledgment.
        ch.limit_until(Instant::now() + Duration::from_millis(500));
        let active = matches!(recv(ch), Ok(ControlMessage::Active));
        if !active {
            eprintln!("[handoff] final receipt missing after commit, checking successor readiness");
        }
        if let Some(http) = peer.http {
            while !active
                && !matches!(
                    probe(http, "/ready", Instant::now() + Duration::from_millis(500)),
                    Ok(200)
                )
            {
                if self.shutdown.is_requested() {
                    return Ok(());
                }
                thread::sleep(Duration::from_millis(10));
            }
            for gate in &self.ingress {
                gate.forward_to(http)?;
            }
        }
        eprintln!(
            "[handoff] ingress wait {admitted:?}, seal and capture {:?}, send and restore {:?}, commit {:?}, activation {:?}",
            captured - admitted,
            prepared - captured,
            published - prepared,
            freeze.elapsed() - published
        );
        eprintln!(
            "[handoff] retired epoch {}, active epoch {}, pause {:?}, draining {} HTTP requests",
            self.epoch,
            tx.target_epoch,
            freeze.elapsed(),
            self.ingress.iter().map(|g| g.active()).sum::<usize>()
        );
        // Proxied connections only use HTTP. Once A's original streams
        // finish, release their Link lane so B can hand off again.
        while !self.shutdown.is_requested() && self.ingress.iter().any(|g| !g.drained()) {
            thread::sleep(Duration::from_millis(25));
        }
        if !self.shutdown.is_requested() {
            self.link.undial(address.peer);
            self.link.close_session_if(address.peer, lane);
            eprintln!("[handoff] original streams drained, forwarding until shutdown");
        }
        Ok(())
    }

    // Retry only lock contention and expiry before publication. Neither
    // timeout nor cancellation establishes a grant or an abort.
    fn reconcile<T>(
        &self,
        mut operation: impl FnMut(&Authority) -> Result<T, keel_migrate::authority::Error>,
    ) -> ResultOf<T> {
        loop {
            let store = self.options.authority.until(Instant::now() + CUT_BUDGET);
            match operation(&store) {
                Ok(value) => return Ok(value),
                Err(keel_migrate::authority::Error::Deadline) if !self.shutdown.is_requested() => {
                    eprintln!("[handoff] still waiting for authority, holding current fence");
                }
                Err(e) => return Err(e.to_string()),
            }
        }
    }

    // Preserve acknowledgments across owner turns on both durable decisions.
    fn finish_barrier(
        &self,
        stage: &str,
        mut step: impl FnMut() -> ResultOf<bool>,
    ) -> ResultOf<()> {
        let mut warn = Instant::now() + CUT_BUDGET;
        while !step()? {
            if self.shutdown.is_requested() {
                return Err(format!("shutdown during {stage}"));
            }
            if Instant::now() >= warn {
                eprintln!("[handoff] still awaiting {stage}, retaining state");
                warn = Instant::now() + BARRIER;
            }
        }
        Ok(())
    }

    fn receive(&self, ch: &mut Channel) -> ResultOf<()> {
        let hello = self.profile.hello()?;
        send(
            ch,
            ControlMessage::Hello(Candidate {
                epoch: self.epoch,
                proc_name: self.link.name().into(),
                address: self.address.clone(),
                endpoint: self.endpoint.clone(),
                incarnation: self.link.incarnation(),
                gateways: self.ids.clone(),
                offer: hello.clone(),
                http: self.http,
            }),
        )?;
        if !matches!(recv(ch)?, ControlMessage::CheckLock) {
            return Err("missing authority exclusion check".into());
        }
        if self
            .options
            .authority
            .try_probe()
            .map_err(text_error)?
            .is_some()
        {
            return Err("authority lock is not shared with source".into());
        }
        send(ch, ControlMessage::LockContended)?;
        let ControlMessage::Roster(roster, remote) = recv(ch)? else {
            return Err("expected worker roster".into());
        };
        let t = roster.transfer;
        if t.cluster != self.options.cluster || t.target_epoch != self.epoch || remote != hello {
            return Err("wrong target or profile".into());
        }
        let tx = Transfer {
            cluster: t.cluster,
            attempt: t.attempt,
            source_epoch: t.source_epoch,
            target_epoch: t.target_epoch,
            term: t.term,
            base: 0,
        };
        let authority = &self.options.authority;
        let state = authority
            .until(Instant::now() + BARRIER)
            .read()
            .map_err(text_error)?;
        if state.owner_epoch != tx.source_epoch
            || state.term != tx.term
            || !matches!(state.phase,keel_migrate::authority::Phase::Pending(ref p) if p.transfer==tx)
        {
            return Err("target cannot verify source intent".into());
        }
        let mut decoder = self.profile.decoder(tx, &remote)?;
        let planned = roster.clone();
        self.live.migration_call(move |_, source| {
            source.inner_mut().migration_accept_workers(planned)
        })?;
        send(ch, ControlMessage::Listening)?;
        let deadline = Instant::now() + BARRIER;
        while !self
            .live
            .migration_call(|_, source| source.inner_mut().migration_poll_passive())?
        {
            if self.shutdown.is_requested() || Instant::now() >= deadline {
                return Err("waiting for passive sessions timed out".into());
            }
            thread::sleep(Duration::from_millis(1));
        }
        send(ch, ControlMessage::Bound)?;
        ch.set_message_timeout(Duration::from_secs(300))
            .map_err(text_error)?;
        let mut applied = None;
        let mut staged = None;
        let (seal, elapsed) = loop {
            match recv(ch)? {
                ControlMessage::Part(data) => {
                    applied = decoder.receive(&data)?;
                }
                ControlMessage::Checkpoint(n, elapsed) if applied == Some(n) => {
                    if staged.is_none() {
                        // Include local image assembly time in the age of the base.
                        let origin = Instant::now()
                            .checked_sub(elapsed)
                            .ok_or("invalid base clock")?;
                        let mut fixed = decoder.fixed()?;
                        let config = fixed.remove("config").ok_or("missing fixed settings")?;
                        let base = fixed.remove("usage_base").ok_or("missing usage baseline")?;
                        let cache = fixed.remove("cache_base").ok_or("missing cache baseline")?;
                        if !fixed.is_empty() {
                            return Err("unrecognized fixed component".into());
                        }
                        self.live.migration_call(move |live, source| {
                            live.migration_import(source, &config)?;
                            source
                                .inner_mut()
                                .migration_stage_base(&base, &cache, origin)
                        })?;
                        staged = Some(origin);
                    }
                    send(ch, ControlMessage::Applied(n))?
                }
                ControlMessage::Cut(s, elapsed)
                    if staged.is_some() && s.lanes == lanes(&roster) =>
                {
                    break (s, elapsed);
                }
                _ => return Err("invalid handoff checkpoint or cut".into()),
            }
        };
        let origin = staged.ok_or("base clock not established")?;
        if elapsed > origin.elapsed() + BARRIER {
            return Err("source clock diverged during copy".into());
        }
        let parts = decoder.finish(&seal)?;
        let inherited = self.live.migration_call(move |_, source| {
            let ep = source.inner_mut();
            ep.migration_restore(parts, origin)?;
            ep.migration_check_rebound_workers()?;
            Ok(ep.router().active_count())
        })?;
        authority
            .until(Instant::now() + CUT_BUDGET)
            .prepare(tx, &seal)
            .map_err(text_error)?;
        let deadline = Instant::now() + BARRIER;
        ch.limit_until(deadline);
        if let Err(e) = send(ch, ControlMessage::Prepared(seal.clone())) {
            // Delivery may have succeeded even if the channel ack was lost.
            eprintln!("[handoff] prepared receipt uncertain, checking authority: {e}");
        }
        loop {
            let state = self.reconcile(|a| a.read())?;
            if state.owner_epoch == self.epoch {
                self.reconcile(|a| a.verify_commit(tx, &hello, &seal))?;
                break;
            }
            if !matches!(state.phase,keel_migrate::authority::Phase::Prepared(ref p) if p.transfer==tx)
            {
                return Err("transfer was not committed".into());
            }
            if self.shutdown.is_requested() || Instant::now() >= deadline {
                // Serialize timeout with A's final write. A slow committer
                // cannot acquire a grant to an abandoned image.
                if self.reconcile(|a| a.abort(tx)).is_ok() {
                    return Err("target prepare expired".into());
                }
                self.reconcile(|a| a.verify_commit(tx, &hello, &seal))?;
                break;
            }
            thread::sleep(Duration::from_millis(2));
        }
        self.live.phase.store(ACTIVATING, Ordering::Release);
        self.finish_barrier("worker replay", || {
            self.live.migration_call(move |live, source| {
                let ep = source.inner_mut();
                if !ep.migration_replay_slice(Instant::now() + REPLAY_SLICE)? {
                    return Ok(false);
                }
                ep.migration_resume();
                live.inherited_requests.store(inherited, Ordering::Release);
                live.phase.store(SERVING, Ordering::Release);
                Ok(true)
            })
        })?;
        for gate in &self.ingress {
            gate.activate()?;
        }
        eprintln!(
            "[handoff] activated term {} epoch {} at position {}",
            tx.term + 1,
            self.epoch,
            seal.through
        );
        // Each HTTP loop must have a registered request range and a route
        // before A can release queued connections to an arbitrary listener.
        let until = Instant::now() + BARRIER;
        while self
            .live
            .ready
            .iter()
            .any(|ready| !ready.load(Ordering::Acquire))
        {
            if self.shutdown.is_requested() || Instant::now() >= until {
                return Ok(());
            }
            thread::sleep(Duration::from_millis(1));
        }
        if let Err(e) = send(ch, ControlMessage::Active) {
            eprintln!("[handoff] source did not receive final receipt: {e}");
        }
        Ok(())
    }
}

// Each transfer uses fresh command and report lanes. Position one is the
// accepted Seal and the matching FIFO Sealed marker on the original session.
fn lanes(roster: &WorkerManifest) -> Vec<LaneCut> {
    roster
        .lanes()
        .map(|key| LaneCut {
            participant: key.node_id.0.into(),
            incarnation: key.incarnation.0,
            lane: 0,
            accepted_command: 1,
            applied_report: 1,
        })
        .collect()
}

fn start_epoch(path: &std::path::Path) -> std::io::Result<Option<u64>> {
    let meta = fs::symlink_metadata(path)?;
    if !meta.file_type().is_file() || meta.len() > 32 {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "expected a small regular file",
        ));
    }
    let mut text = String::new();
    fs::File::open(path)?.take(33).read_to_string(&mut text)?;
    Ok(text.trim().parse::<u64>().ok())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn readiness_is_bounded_by_status_line_not_peer_close() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let (done, release) = std_mpsc::channel();
        let peer = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            stream.write_all(b"HTTP/1.1 200 OK\r\n").unwrap();
            release.recv_timeout(Duration::from_secs(4)).unwrap();
            let (mut bad, _) = listener.accept().unwrap();
            bad.write_all(&[b'x'; 1024]).unwrap();
        });
        assert_eq!(
            probe(addr, "/ready", Instant::now() + Duration::from_secs(2)).unwrap(),
            200
        );
        done.send(()).unwrap();
        assert!(probe(addr, "/ready", Instant::now() + Duration::from_secs(2)).is_err());
        peer.join().unwrap();
    }
}
