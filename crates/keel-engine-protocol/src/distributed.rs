//! Engine-side collective for ordered Step execution over a trusted cluster network.
//! Each connection belongs to one immutable group epoch. The engine retains
//! ownership of the payload format for its input context and shard results.
//! Run blocking collectives on an executor thread, never on a routing loop.
use crate::ipc::{codec, control::wait_poll};
use crate::{CORE_SCHEMA_DIGEST, MAX_RING_CAPACITY, StepSubmit};
use serde::{Deserialize, Serialize};
use std::io::{self, ErrorKind, Read, Write};
use std::net::{Shutdown, SocketAddr, TcpListener, TcpStream};
use std::os::fd::AsRawFd;
use std::sync::{Arc, Weak};
use std::time::{Duration, Instant};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DistributedConfig {
    pub rendezvous: String,
    pub group: String,
    pub epoch: u64,
    pub member: u32,
    pub members: u32,
    pub timeout_ms: u64,
}

fn invalid(reason: &'static str) -> io::Error {
    io::Error::new(ErrorKind::InvalidData, reason)
}
fn expired() -> io::Error {
    io::Error::new(ErrorKind::TimedOut, "step collective deadline exceeded")
}
impl DistributedConfig {
    fn validate(&self, leader: bool) -> io::Result<SocketAddr> {
        let address = self
            .rendezvous
            .parse::<SocketAddr>()
            .map_err(|_| invalid("expected an IP and port for step rendezvous"))?;
        if self.group.trim().is_empty()
            || self.group.len() > 1024
            || self.epoch == 0
            || self.member >= self.members
            || !(2..=4096).contains(&self.members)
            || leader != (self.member == 0)
            || !(1..=86_400_000).contains(&self.timeout_ms)
            || address.ip().is_unspecified()
            || address.port() == 0
        {
            return Err(invalid("invalid distributed step configuration"));
        }
        Ok(address)
    }

    fn timeout(&self) -> Duration {
        Duration::from_millis(self.timeout_ms)
    }

    // Fixed for one deployment. Both peers verify the exact protocol digest
    // before sending a prompt or any model-owned bytes.
    fn identity(&self) -> [u8; 32] {
        let mut id = CORE_SCHEMA_DIGEST.as_bytes().to_vec();
        id.extend(self.epoch.to_le_bytes());
        id.extend(self.members.to_le_bytes());
        id.extend((self.group.len() as u32).to_le_bytes());
        id.extend(self.group.as_bytes());
        crate::sha256(&id)
    }
}

fn progress(
    s: &TcpStream,
    events: i16,
    end: Instant,
    mut op: impl FnMut() -> io::Result<usize>,
) -> io::Result<usize> {
    loop {
        if Instant::now() >= end {
            return Err(expired());
        }
        match op() {
            Ok(0) => {
                return Err(io::Error::new(
                    ErrorKind::UnexpectedEof,
                    "step peer disconnected",
                ));
            }
            Err(e) if e.kind() == ErrorKind::WouldBlock => wait_poll(s.as_raw_fd(), events, end)?,
            Err(e) if e.kind() == ErrorKind::Interrupted => continue,
            other => return other,
        }
    }
}

fn read(mut s: &TcpStream, mut b: &mut [u8], end: Instant) -> io::Result<()> {
    while !b.is_empty() {
        let n = progress(s, libc::POLLIN, end, || s.read(b))?;
        b = &mut b[n..];
    }
    Ok(())
}

fn write(mut s: &TcpStream, mut b: &[u8], end: Instant) -> io::Result<()> {
    while !b.is_empty() {
        let n = progress(s, libc::POLLOUT, end, || s.write(b))?;
        b = &b[n..];
    }
    Ok(())
}

fn configure(s: &TcpStream) -> io::Result<()> {
    s.set_nodelay(true)?;
    s.set_nonblocking(true)
}

fn encode_header(seq: u64, ticket: u64, body: usize, context: usize) -> io::Result<[u8; 24]> {
    if body.saturating_add(context) > MAX_RING_CAPACITY {
        return Err(invalid("oversized step payload"));
    }
    let mut b = [0; 24];
    b[..8].copy_from_slice(&seq.to_le_bytes());
    b[8..16].copy_from_slice(&ticket.to_le_bytes());
    b[16..20].copy_from_slice(&(body as u32).to_le_bytes());
    b[20..].copy_from_slice(&(context as u32).to_le_bytes());
    Ok(b)
}
fn header(b: &[u8; 24]) -> io::Result<(u64, u64, usize, usize)> {
    let seq = u64::from_le_bytes(b[..8].try_into().unwrap());
    let ticket = u64::from_le_bytes(b[8..16].try_into().unwrap());
    let len = u32::from_le_bytes(b[16..20].try_into().unwrap()) as usize;
    let extra = u32::from_le_bytes(b[20..].try_into().unwrap()) as usize;
    if len.saturating_add(extra) > MAX_RING_CAPACITY {
        return Err(invalid("oversized step payload"));
    }
    Ok((seq, ticket, len, extra))
}

/// Interrupts outstanding network I/O. Cancellation retires the entire
/// collective because peers may have applied different subsets of a step.
pub struct StepAbort(Vec<Weak<TcpStream>>);
impl StepAbort {
    pub fn cancel(&self) {
        for peer in self.0.iter().filter_map(Weak::upgrade) {
            let _ = peer.shutdown(Shutdown::Both);
        }
    }
}

/// A single execution order for all members. The caller must discard all
/// partial reductions if any step fails.
pub struct StepCoordinator {
    peers: Vec<Arc<TcpStream>>,
    timeout: Duration,
    sequence: u64,
    encoded: Vec<u8>,
    reply: Vec<u8>,
}
impl StepCoordinator {
    /// Accept all nonzero members before enabling the local engine session.
    pub fn bind(
        cfg: &DistributedConfig,
        cancelled: impl Fn() -> io::Result<bool>,
    ) -> io::Result<Self> {
        let address = cfg.validate(true)?;
        let listener = TcpListener::bind(address)?;
        Self::accept(cfg, listener, cancelled)
    }

    fn accept(
        cfg: &DistributedConfig,
        listener: TcpListener,
        cancelled: impl Fn() -> io::Result<bool>,
    ) -> io::Result<Self> {
        listener.set_nonblocking(true)?;
        let end = Instant::now() + cfg.timeout();
        let id = cfg.identity();
        let mut members: Vec<_> = (1..cfg.members).map(|_| None).collect();
        let mut remaining = members.len();
        let mut pending = std::collections::VecDeque::new();
        while remaining > 0 {
            if cancelled()? {
                return Err(io::Error::new(
                    ErrorKind::ConnectionAborted,
                    "step group startup cancelled",
                ));
            }
            if Instant::now() >= end {
                return Err(expired());
            }
            // Advance partial hellos independently. One stalled connection
            // must not consume the startup budget of the entire group.
            for _ in 0..32 {
                if pending.len() >= cfg.members as usize + 32 {
                    break;
                }
                match listener.accept() {
                    Ok((peer, _)) => {
                        configure(&peer)?;
                        pending.push_back((peer, [0; 36], 0usize, Instant::now()));
                    }
                    Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                    Err(e) if e.kind() == ErrorKind::WouldBlock => break,
                    Err(e) => return Err(e),
                }
            }
            for _ in 0..pending.len() {
                let (mut peer, mut hello, mut used, start) = pending.pop_front().unwrap();
                if start.elapsed() >= Duration::from_secs(1) {
                    continue;
                }
                match peer.read(&mut hello[used..]) {
                    Ok(0) => continue,
                    Ok(n) => used += n,
                    Err(e)
                        if matches!(e.kind(), ErrorKind::Interrupted | ErrorKind::WouldBlock) => {}
                    Err(_) => continue,
                }
                if used < hello.len() {
                    pending.push_back((peer, hello, used, start));
                    continue;
                }
                let rank = u32::from_le_bytes(hello[32..].try_into().unwrap());
                if hello.starts_with(&id)
                    && let Some(slot) = members.get_mut(rank.wrapping_sub(1) as usize)
                    && slot.is_none()
                {
                    *slot = Some(peer);
                    remaining -= 1;
                }
            }
            if remaining == 0 {
                break;
            }
            if pending.len() >= cfg.members as usize + 32 {
                std::thread::sleep(Duration::from_millis(1));
            } else {
                let ms = if pending.is_empty() { 50 } else { 2 };
                let until = end.min(Instant::now() + Duration::from_millis(ms));
                match wait_poll(listener.as_raw_fd(), libc::POLLIN, until) {
                    Err(e) if e.kind() == ErrorKind::TimedOut => continue,
                    other => other?,
                }
            }
        }
        let peers: Vec<_> = members.into_iter().flatten().map(Arc::new).collect();
        for peer in &peers {
            write(peer, &id, end)?;
        }
        Ok(Self {
            peers,
            timeout: cfg.timeout(),
            sequence: 0,
            encoded: vec![],
            reply: vec![],
        })
    }

    pub fn abort_handle(&self) -> StepAbort {
        StepAbort(self.peers.iter().map(Arc::downgrade).collect())
    }

    /// Probe idle members when the engine has no work to send. An unsolicited
    /// reply is an ordering failure, even if its ticket matches a future step.
    pub fn check_idle(&mut self) -> io::Result<()> {
        for s in &self.peers {
            let error = match s.peek(&mut [0u8; 1]) {
                Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::Interrupted) => {
                    continue;
                }
                Err(e) => e,
                Ok(0) => io::Error::new(ErrorKind::UnexpectedEof, "step peer disconnected"),
                Ok(_) => invalid("unexpected step reply"),
            };
            self.peers.clear();
            return Err(error);
        }
        if self.peers.is_empty() {
            return Err(io::Error::new(
                ErrorKind::NotConnected,
                "retired step group",
            ));
        }
        Ok(())
    }

    /// Send one complete submission to every member. Wait for all results
    /// under a single deadline and invoke reduce in member order.
    pub fn execute(
        &mut self,
        step: &StepSubmit,
        context: &[u8],
        mut reduce: impl FnMut(u32, &[u8]) -> io::Result<()>,
    ) -> io::Result<()> {
        if self.peers.is_empty() {
            return Err(io::Error::new(
                ErrorKind::NotConnected,
                "retired step group",
            ));
        }
        let end = Instant::now() + self.timeout;
        let seq = self
            .sequence
            .checked_add(1)
            .ok_or_else(|| invalid("step sequence exhausted"))?;
        codec::encode_step_submit_into(step, &mut self.encoded).map_err(invalid)?;
        let request = encode_header(seq, step.ticket.0, self.encoded.len(), context.len())?;
        // Take ownership until every reply is verified. An error or an unwind
        // after sending the first byte must prevent reuse of the old stream.
        let peers = std::mem::take(&mut self.peers);
        for peer in &peers {
            write(peer, &request, end)?;
            write(peer, &self.encoded, end)?;
            write(peer, context, end)?;
        }
        for (i, peer) in peers.iter().enumerate() {
            let mut frame = [0; 24];
            read(peer, &mut frame, end)?;
            let (ack, ticket, n, extra) = header(&frame)?;
            if ack != seq || ticket != step.ticket.0 || extra != 0 {
                return Err(invalid("wrong step completion"));
            }
            self.reply.resize(n, 0);
            read(peer, &mut self.reply, end)?;
            reduce(i as u32 + 1, &self.reply)?;
        }
        if Instant::now() >= end {
            return Err(expired());
        }
        self.sequence = seq;
        self.peers = peers;
        Ok(())
    }

    pub fn finish(self) -> io::Result<()> {
        let end = Instant::now() + self.timeout;
        for peer in &self.peers {
            write(peer, &[0; 24], end)?;
        }
        Ok(())
    }
}

/// Run a member on an isolated execution thread. The callback declares its
/// result ready by returning after all references to the step have drained.
pub fn run_step_member(
    cfg: &DistributedConfig,
    mut apply: impl FnMut(&StepSubmit, &[u8], &mut Vec<u8>) -> io::Result<()>,
) -> io::Result<()> {
    let addr = cfg.validate(false)?;
    let end = Instant::now() + cfg.timeout();
    let stream = loop {
        let left = end.saturating_duration_since(Instant::now());
        if left.is_zero() {
            return Err(expired());
        }
        match TcpStream::connect_timeout(&addr, left.min(Duration::from_secs(1))) {
            Ok(s) => break s,
            Err(e)
                if matches!(
                    e.kind(),
                    ErrorKind::ConnectionRefused | ErrorKind::TimedOut | ErrorKind::Interrupted
                ) =>
            {
                std::thread::sleep(left.min(Duration::from_millis(10)))
            }
            Err(e) => return Err(e),
        }
    };
    configure(&stream)?;
    let id = cfg.identity();
    write(&stream, &id, end)?;
    write(&stream, &cfg.member.to_le_bytes(), end)?;
    let mut ack = vec![0; id.len()];
    read(&stream, &mut ack, end)?;
    if ack != id {
        return Err(invalid("wrong step group acknowledgement"));
    }
    let mut last = 0u64;
    let mut payload = Vec::new();
    let mut reply = Vec::new();
    loop {
        // An idle replica has no step deadline. Apply the timeout once
        // the first byte of a frame arrives, including a partial header.
        let mut frame = [0; 24];
        stream.set_nonblocking(false)?;
        (&stream).read_exact(&mut frame[..1])?;
        stream.set_nonblocking(true)?;
        let end = Instant::now() + cfg.timeout();
        read(&stream, &mut frame[1..], end)?;
        if frame == [0; 24] {
            return Ok(());
        }
        let (seq, ticket, n, extra) = header(&frame)?;
        if last.checked_add(1) != Some(seq) || ticket == 0 {
            return Err(invalid("invalid step order"));
        }
        payload.resize(n + extra, 0);
        read(&stream, &mut payload, end)?;
        let cmd = codec::decode_step_submit(&payload[..n]).map_err(invalid)?;
        if cmd.ticket.0 != ticket {
            return Err(invalid("invalid step ticket"));
        }
        reply.clear();
        apply(&cmd, &payload[n..], &mut reply)?;
        write(&stream, &encode_header(seq, ticket, reply.len(), 0)?, end)?;
        write(&stream, &reply, end)?;
        last = seq;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{SlotOp, SlotRef, Ticket};
    use std::thread;

    fn pair() -> (DistributedConfig, TcpListener) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        (
            DistributedConfig {
                rendezvous: listener.local_addr().unwrap().to_string(),
                group: "mock".to_string(),
                epoch: 10,
                member: 0,
                members: 2,
                timeout_ms: 3000,
            },
            listener,
        )
    }
    fn step() -> StepSubmit {
        StepSubmit {
            ticket: Ticket(73),
            ops: vec![SlotOp::Release {
                slot_ref: SlotRef {
                    slot: 9,
                    generation: 1,
                },
                flags: 0,
            }],
            step: None,
            ext: vec![],
        }
    }
    fn join(cfg: &DistributedConfig, rank: u32) -> TcpStream {
        let mut tcp = TcpStream::connect(&cfg.rendezvous).unwrap();
        tcp.set_read_timeout(Some(cfg.timeout())).unwrap();
        tcp.write_all(&cfg.identity()).unwrap();
        tcp.write_all(&rank.to_le_bytes()).unwrap();
        tcp
    }

    #[test]
    fn stale_epochs_and_duplicate_indices_do_not_complete_the_group() {
        let (mut cfg, listener) = pair();
        cfg.members = 3;
        let mut old = cfg.clone();
        old.epoch -= 1;
        let mut stale = join(&old, 2);
        let mut first = join(&cfg, 1);
        let mut duplicate = join(&cfg, 1);
        let mut last = join(&cfg, 2);
        let c = StepCoordinator::accept(&cfg, listener, || Ok(false)).unwrap();
        for p in [&mut stale, &mut duplicate] {
            assert_eq!(p.read(&mut [0; 1]).unwrap(), 0);
        }
        for p in [&mut first, &mut last] {
            let mut id = [0; 32];
            p.read_exact(&mut id).unwrap();
            assert_eq!(id, cfg.identity());
        }
        c.finish().unwrap();
    }

    #[test]
    fn partial_hello_does_not_block_another_member_or_cancel() {
        let (mut cfg, listener) = pair();
        cfg.timeout_ms = 500;
        let mut pending = TcpStream::connect(&cfg.rendezvous).unwrap();
        pending.write_all(&[0]).unwrap();
        let _worker = join(&cfg, 1);
        StepCoordinator::accept(&cfg, listener, || Ok(false))
            .unwrap()
            .finish()
            .unwrap();
        let (cfg, listener) = pair();
        assert!(
            matches!(StepCoordinator::accept(&cfg,listener,||Ok(true)),Err(e) if e.kind()==ErrorKind::ConnectionAborted)
        );
    }

    #[test]
    fn stalled_reply_fails_under_one_deadline_and_forbids_reuse() {
        let (cfg, listener) = pair();
        let _stalled = join(&cfg, 1);
        let mut c = StepCoordinator::accept(&cfg, listener, || Ok(false)).unwrap();
        c.timeout = Duration::from_millis(30);
        let t = Instant::now();
        assert_eq!(
            c.execute(&step(), &[], |_, _| Ok(())).unwrap_err().kind(),
            ErrorKind::TimedOut
        );
        assert!(t.elapsed() < cfg.timeout());
        assert_eq!(
            c.execute(&step(), &[], |_, _| Ok(())).unwrap_err().kind(),
            ErrorKind::NotConnected
        );
    }

    #[test]
    fn rejects_wrong_sequence_ticket_and_oversized_result_before_reduction() {
        for which in 0..3 {
            let (cfg, listener) = pair();
            let mut peer = join(&cfg, 1);
            let mut c = StepCoordinator::accept(&cfg, listener, || Ok(false)).unwrap();
            let mut frame = encode_header(1, 73, 0, 0).unwrap();
            match which {
                0 => frame[0] = 2,
                1 => frame[8] = 99,
                _ => frame[19] = 255,
            }
            peer.write_all(&frame).unwrap();
            let err = c
                .execute(&step(), &[], |_, _| panic!("invalid result was accepted"))
                .unwrap_err();
            assert_eq!(err.kind(), ErrorKind::InvalidData);
            assert!(c.check_idle().is_err());
        }
    }

    #[test]
    fn callback_failure_disconnects_siblings_and_retires_the_epoch() {
        let (mut cfg, listener) = pair();
        cfg.members = 3;
        let peers = (1..cfg.members)
            .map(|member| {
                let member_cfg = DistributedConfig {
                    member,
                    ..cfg.clone()
                };
                thread::spawn(move || {
                    run_step_member(&member_cfg, |request, context, result| {
                        assert_eq!(request, &step());
                        assert_eq!(context, b"phase");
                        result.push(member as u8);
                        Ok(())
                    })
                })
            })
            .collect::<Vec<_>>();
        let mut c = StepCoordinator::accept(&cfg, listener, || Ok(false)).unwrap();
        let _abort = c.abort_handle();
        assert!(
            c.execute(&step(), b"phase", |member, result| {
                assert_eq!(result, [member as u8]);
                if member == 2 {
                    return Err(invalid("rejected shard"));
                }
                Ok(())
            })
            .is_err()
        );
        for p in peers {
            assert!(p.join().unwrap().is_err());
        }
    }
}
