use std::io;
use std::sync::atomic::Ordering::{Acquire, Release};

use keel_observability as obs;
use serde::Serialize;

use super::*;
use crate::conn::{OutBody, Output, Payload, Phase, Writer, errno};
use crate::frame::{ACCEPT, ANNOUNCE, Announce, BYE, HELLO, Hello, MAGIC, REJECT, RejectCode};
use crate::incoming::ReplySession;
use crate::wire::{Socket, Wire};

const IN: u32 = libc::EPOLLIN as u32;
const OUT: u32 = libc::EPOLLOUT as u32;
const HANGUP: u32 = (libc::EPOLLHUP | libc::EPOLLRDHUP) as u32;
const ERR: u32 = libc::EPOLLERR as u32;

struct ReceivedFrom {
    route: Route,
    incarnation: Incarnation,
    clock_offset: Option<i64>,
    call_source: Option<Arc<ReplySession>>,
    now: u64,
}

pub(super) struct Dial {
    spec: DialSpec,
    pub(super) generation: u64,
    used: u32,
    delay: Duration,
    conn: Option<u64>,
}

impl Peers {
    fn get_peer_mut(&mut self, peer: Peer) -> &mut PeerState {
        &mut self.peers[peer.0 as usize - 1]
    }
}

impl Link {
    fn peer_event(&self, peer: Peer, event: PeerEvent) {
        let watchers: Vec<_> = self
            .0
            .endpoints
            .read()
            .by_id
            .values()
            .filter(|endpoint| endpoint.watches(peer))
            .cloned()
            .collect();
        for endpoint in watchers {
            endpoint.push(Incoming::Peer(event.clone()));
        }
    }

    pub fn dial(&self, spec: DialSpec) -> Result<Peer, Error> {
        let mut state = self.0.net.lock();
        self.check_open()?;
        let peer = self.try_peer(&spec.name).ok_or(Error::Full)?;
        if let Some(old) = state.dials.remove(&peer).and_then(|d| d.conn) {
            self.remove_socket(&mut state, old);
        }
        let delay = match spec.retry {
            Retry::Never => Duration::ZERO,
            Retry::Backoff { initial, max, .. } => initial.min(max),
        };
        let generation = self.fresh_id();
        state.dials.insert(
            peer,
            Dial {
                spec,
                generation,
                used: 0,
                delay,
                conn: None,
            },
        );
        if !state.active.contains_key(&peer) {
            self.arm(&mut state, self.now(), Timer::Dial(peer, generation));
        }
        Ok(peer)
    }

    pub fn undial(&self, peer: Peer) {
        let mut state = self.0.net.lock();
        if let Some(conn) = state.dials.remove(&peer).and_then(|dial| dial.conn) {
            self.remove_socket(&mut state, conn);
        }
    }

    pub fn close_session(&self, peer: Peer) {
        let mut state = self.0.net.lock();
        if let Some(key) = state.active.get(&peer).copied() {
            self.drop_connection(&mut state, key, DownReason::Local);
        }
    }

    /// Close only the original session. A peer may have reconnected with
    /// the same process incarnation while the caller drained its work.
    pub fn close_session_if(&self, peer: Peer, expected: (SessionId, Incarnation)) -> bool {
        let mut state = self.0.net.lock();
        let Some(key) = state.active.get(&peer).copied() else {
            return false;
        };
        if self.session(peer) != Some(expected) {
            return false;
        }
        self.drop_connection(&mut state, key, DownReason::Local);
        true
    }

    pub(super) fn session_stats(&self, state: &Net) -> Vec<SessionStats> {
        state
            .active
            .iter()
            .filter_map(|(peer, key)| {
                let name = self.0.peers.read().get_peer(*peer)?.name.clone();
                state.connections.get(key)?.stats(name.to_string())
            })
            .collect()
    }

    pub(super) fn close_network(&self, state: &mut Net) {
        state.dials.clear();
        let now = self.now();
        let bye = Header {
            send_ts: now,
            ..control(BYE)
        };
        while let Some(&key) = state.connections.keys().next() {
            let conn = &state.connections[&key];
            if matches!(conn.phase, Phase::Active { .. }) {
                let mut writer = conn.output.write.lock();
                if writer.failure.is_none()
                    && writer
                        .enqueue(bye, &[], OutBody::Borrowed(&[]), self.0.config.limits)
                        .is_ok()
                {
                    // No writable turn follows teardown. Make the final
                    // best-effort send until the socket would block.
                    let _ = writer.flush_batch(&conn.output.socket, now, usize::MAX);
                }
                writer.closed = true;
            }
            self.drop_connection(state, key, DownReason::Shutdown);
        }
        if let Some(listener) = state.listener.take() {
            self.0.epoll.delete(listener.fd());
        }
        self.0.wake.notify();
    }

    pub(super) fn announce(&self, state: &mut Net, name: &str, epoch: u64) {
        let keys: Vec<_> = state.active.values().copied().collect();
        for key in keys {
            let body = Announce {
                name: name.to_owned(),
                epoch,
            };
            if let Err(error) = self.send_control(state, key, ANNOUNCE, &body) {
                self.fail_queue(state, key, &error);
            }
        }
    }

    pub(super) fn poll_network(&self, state: &mut Net, events: &[libc::epoll_event]) -> usize {
        let mut work = 0;
        for event in events {
            let key = event.u64;
            match key {
                WAKE => self.0.wake.drain(),
                TIMER => self.0.timer.drain(),
                LISTENER => work += self.accept_sockets(state),
                key if key & 1 == 0 => work += self.poll_connection(state, key, event.events),
                key => {
                    let endpoints = self.0.endpoints.read();
                    if let Some(ep) = endpoints
                        .inline
                        .get(&key)
                        .and_then(|id| endpoints.by_id.get(id))
                    {
                        ep.mail.drain_ready();
                        work += 1;
                    }
                }
            }
        }
        // Connections with complete frames in userspace must be revisited
        // even when the receive socket has already been drained.
        if self.resume_receiving(state) {
            state.read_again.extend(state.active.values().copied());
            state
                .read_again
                .extend(state.connections.iter().filter_map(|(&key, conn)| {
                    matches!(conn.phase, Phase::AwaitHello | Phase::AwaitAccept(_)).then_some(key)
                }));
        }
        if self.0.buffers.paused.load(Acquire) {
            return work;
        }
        while let Some(key) = state.assembly.ready() {
            state.assembly.waiting.pop_front();
            let conn = state.connections.get_mut(&key).unwrap();
            conn.start_body(&self.0.buffers, &mut state.assembly);
            self.set_read_interest(&conn.output, true);
            state.read_again.insert(key);
        }
        if state.read_again.is_empty() {
            return work;
        }
        let mut ready = std::mem::take(&mut state.read_ready);
        ready.extend(state.read_again.drain());
        for key in ready.drain(..) {
            if self.0.buffers.paused.load(Acquire) {
                state.read_again.insert(key);
            } else {
                work += self.read_connection(state, key, false);
            }
        }
        state.read_ready = ready;
        work
    }

    pub(super) fn poll_direct(
        &self,
        drive: &mut PollDrive,
        observe_ready: impl FnOnce(),
    ) -> Option<usize> {
        let mut state = self.0.net.try_lock()?;
        if state.connections.len() != 1
            || !state.read_again.is_empty()
            || self.0.buffers.paused.load(Acquire)
        {
            return None;
        }
        let key = state.hot?;
        let conn = state.connections.get_mut(&key)?;
        if !conn.can_probe() {
            return None;
        }
        if !drive.reserve_direct_read() {
            return None;
        }
        let read = conn.probe_read();
        if matches!(read, Ok(false)) {
            return (!drive.empty_read_needs_scan(monotonic_ns)).then_some(0);
        }
        let now = monotonic_ns();
        drive.received_at(now);
        observe_ready();
        let _batch = self.poll_batch(now);
        if let Err(reason) = read {
            self.drop_connection(&mut state, key, reason);
            return Some(1);
        }
        conn.last_rx = now;
        // The direct pass processes up to one read chunk. Later fragments
        // of a partial frame will trigger the level-triggered registration.
        Some(1 + self.read_connection_with_buffer(&mut state, key, false, true))
    }

    fn pause_receiving(&self, state: &mut Net) {
        if !self.0.buffers.over_limit() || self.0.buffers.paused.swap(true, Release) {
            return;
        }
        self.refresh_receivers(state);
        if obs::enabled() {
            obs::Event::new("link", "link.backpressure.started")
                .num("buffered_bytes", self.0.buffers.bytes.load(Relaxed) as u64)
                .debug()
                .emit();
        }
        // Pair the transition with a second count read to cover returns that
        // raced the first over-limit check before paused became visible.
        std::sync::atomic::fence(std::sync::atomic::Ordering::SeqCst);
        if self.0.buffers.can_resume() {
            self.0.wake.notify();
        }
    }

    fn resume_receiving(&self, state: &mut Net) -> bool {
        if !self.0.buffers.paused.load(Acquire) || !self.0.buffers.can_resume() {
            return false;
        }
        self.0.buffers.paused.store(false, Release);
        self.refresh_receivers(state);
        if obs::enabled() {
            obs::Event::new("link", "link.backpressure.cleared")
                .num("buffered_bytes", self.0.buffers.bytes.load(Relaxed) as u64)
                .debug()
                .emit();
        }
        true
    }

    fn refresh_receivers(&self, state: &Net) {
        for conn in state.connections.values() {
            self.set_read_interest(
                &conn.output,
                !conn.waiting && !matches!(conn.phase, Phase::Connecting(_) | Phase::Rejecting),
            );
        }
    }

    fn set_read_interest(&self, output: &Output, enabled: bool) {
        let mut writer = output.write.lock();
        writer.allow_in = enabled;
        if let Err(err) = self.refresh_interest(output, &mut writer) {
            writer.failure = Some(DownReason::Io(errno(&err)));
            self.mark_dirty(output.key, &mut writer);
        }
    }

    fn accept_sockets(&self, state: &mut Net) -> usize {
        let mut count = 0;
        for _ in 0..64 {
            let Some(listener) = state.listener.as_ref() else {
                break;
            };
            match listener.accept(self.0.config.session_timeout) {
                Ok(socket) => {
                    let _ = self.insert_socket(state, socket, Phase::AwaitHello, self.now());
                    count += 1;
                }
                Err(err) if err.kind() == io::ErrorKind::Interrupted => continue,
                Err(_) => break,
            }
        }
        count
    }

    fn insert_socket(
        &self,
        state: &mut Net,
        socket: Socket,
        phase: Phase,
        now: u64,
    ) -> io::Result<u64> {
        let key = self.event_key(false);
        let conn = Conn::new(key, socket, phase, now);
        {
            let mut writer = conn.output.write.lock();
            Self::set_mode(&mut writer, phase);
            let flags = self.events_for(&writer);
            self.0
                .epoll
                .add(conn.output.socket.as_raw_fd(), key, flags)?;
            writer.interest = Some(flags);
        }
        state.connections.insert(key, conn);
        self.schedule_connection(
            state,
            key,
            now.saturating_add(ns(self.0.config.session_timeout).max(1_000)),
        );
        Ok(key)
    }

    fn remove_socket(&self, state: &mut Net, key: u64) -> Option<Conn> {
        let conn = state.connections.remove(&key)?;
        conn.cancel_body(&mut state.assembly);
        if state.assembly.ready().is_some() {
            self.0.wake.notify();
        }
        if state.hot == Some(key) {
            state.hot = None;
        }
        state.read_again.remove(&key);
        {
            let mut writer = conn.output.write.lock();
            writer.closed = true;
            writer.notify_senders();
            if writer.scheduled {
                self.0.dirty.lock().remove(&key);
            }
            if writer.interest.take().is_some() {
                self.0.epoll.delete(conn.output.socket.as_raw_fd());
            }
            conn.output.socket.shutdown();
        }
        Some(conn)
    }

    fn set_mode(writer: &mut Writer, phase: Phase) {
        writer.always_out = matches!(phase, Phase::Connecting(_) | Phase::Rejecting);
        writer.allow_in = !writer.always_out;
    }

    fn events_for(&self, writer: &Writer) -> u32 {
        let input = if writer.allow_in && !self.0.buffers.paused.load(Acquire) {
            IN
        } else {
            0
        };
        let output = if writer.always_out || writer.pending() {
            OUT
        } else {
            0
        };
        let peer_close = if input != 0 || writer.always_out {
            HANGUP
        } else {
            0
        };
        input | output | peer_close
    }

    #[inline]
    fn refresh_interest(&self, output: &Output, writer: &mut Writer) -> io::Result<()> {
        let flags = self.events_for(writer);
        if writer.interest == Some(flags) {
            return Ok(());
        }
        self.update_interest(output, writer, flags)
    }

    #[inline(never)]
    fn update_interest(&self, output: &Output, writer: &mut Writer, flags: u32) -> io::Result<()> {
        let fd = output.socket.as_raw_fd();
        match writer.interest {
            Some(_) => self.0.epoll.modify(fd, output.key, flags)?,
            None if !writer.allow_in || self.0.buffers.paused.load(Acquire) => return Ok(()),
            None => self.0.epoll.add(fd, output.key, flags)?,
        }
        writer.interest = Some(flags);
        Ok(())
    }

    pub(super) fn start_dial(&self, state: &mut Net, peer: Peer, generation: u64, now: u64) {
        let Some(dial) = state.dials.get(&peer) else {
            return;
        };
        if dial.generation != generation || dial.conn.is_some() || state.active.contains_key(&peer)
        {
            return;
        }
        if peer == Peer::LOCAL {
            self.dial_failed(state, peer, DialError::SelfConnect);
            return;
        }
        let result = Socket::connect(&dial.spec.addr, self.0.config.session_timeout);
        match result {
            Ok((socket, connected)) => {
                let phase = if connected {
                    Phase::AwaitAccept(peer)
                } else {
                    Phase::Connecting(peer)
                };
                match self.insert_socket(state, socket, phase, now) {
                    Ok(key) => {
                        state.dials.get_mut(&peer).unwrap().conn = Some(key);
                        if connected {
                            self.send_hello(state, key);
                        }
                    }
                    Err(err) => self.dial_failed(state, peer, DialError::Io(errno(&err))),
                }
            }
            Err(err) => self.dial_failed(state, peer, DialError::Io(errno(&err))),
        }
    }

    fn dial_failed(&self, state: &mut Net, peer: Peer, reason: DialError) {
        self.0.stats.dial_failures.fetch_add(1, Relaxed);
        let Some(dial) = state.dials.get_mut(&peer) else {
            return;
        };
        dial.used = dial.used.saturating_add(1);
        let exhausted = match dial.spec.retry {
            Retry::Never => true,
            Retry::Backoff { attempts, .. } => attempts.is_some_and(|n| dial.used >= n),
        };
        if (dial.used == 1 || exhausted) && obs::enabled() {
            let code = match reason {
                DialError::Io(_) => "io",
                DialError::Timeout => "timeout",
                DialError::Version => "version",
                DialError::SelfConnect => "self_connect",
                DialError::NameMismatch => "name_mismatch",
                DialError::Protocol => "protocol",
            };
            let mut event = obs::Event::new("link", "link.dial_failed")
                .num("peer", peer.0)
                .num("attempt", u64::from(dial.used))
                .label("error_code", code)
                .flag("exhausted", exhausted);
            if let DialError::Io(errno) = reason {
                event = event.num("errno", u64::from(errno.unsigned_abs()));
            }
            event.warn().emit();
        }
        if exhausted {
            state.dials.remove(&peer);
            self.peer_event(peer, PeerEvent::GaveUp { peer, reason });
        } else {
            self.reschedule_dial(state, peer, false);
        }
    }

    fn reschedule_dial(&self, state: &mut Net, peer: Peer, duplicate: bool) {
        if self.is_closed() || state.active.contains_key(&peer) {
            return;
        }
        let generation = self.fresh_id();
        let Some(dial) = state.dials.get_mut(&peer) else {
            return;
        };
        let delay = match dial.spec.retry {
            Retry::Never if duplicate => self.0.config.heartbeat.min(Duration::from_millis(20)),
            Retry::Never => Duration::ZERO,
            Retry::Backoff { max, .. } => {
                let delay = dial.delay;
                dial.delay = delay.saturating_mul(2).min(max);
                delay
            }
        };
        dial.generation = generation;
        let at = self.now().saturating_add(ns(delay).max(1_000));
        self.arm(state, at, Timer::Dial(peer, generation));
    }

    fn hello(&self) -> Hello {
        Hello {
            magic: MAGIC,
            major: 1,
            minor: 0,
            name: self.name().to_owned(),
            incarnation: self.incarnation().0,
            services: self
                .0
                .endpoints
                .read()
                .by_id
                .values()
                .filter(|ep| ep.opts.announce)
                .map(|ep| (ep.name.clone(), ep.opts.epoch))
                .collect(),
            features: 0,
        }
    }

    fn send_hello(&self, state: &mut Net, key: u64) {
        let hello = self.hello();
        if let Err(error) = self.send_control(state, key, HELLO, &hello) {
            self.fail_queue(state, key, &error);
        }
    }

    fn send_control<T: Serialize>(
        &self,
        state: &mut Net,
        key: u64,
        method: MethodId,
        body: &T,
    ) -> Result<(), Error> {
        let mut body = Encoded::new(body, self.0.config.limits.max_body.min(u32::MAX as usize))?;
        self.queue_frame(
            state,
            key,
            control(method),
            &[],
            OutBody::Encoded(&mut body),
            Flush::Now,
        )
    }

    fn poll_connection(&self, state: &mut Net, key: u64, flags: u32) -> usize {
        let Some(conn) = state.connections.get_mut(&key) else {
            return 0;
        };
        if let Phase::Connecting(peer) = conn.phase {
            if flags & (OUT | HANGUP | ERR) == 0 {
                return 0;
            }
            if let Err(err) = conn.output.socket.connect_error() {
                self.drop_connection(state, key, DownReason::Io(errno(&err)));
                return 1;
            }
            conn.phase = Phase::AwaitAccept(peer);
            Self::set_mode(&mut conn.output.write.lock(), conn.phase);
            self.send_hello(state, key);
        }
        let terminal = flags & (HANGUP | ERR) != 0;
        let processed = if flags & IN != 0 || terminal {
            self.read_connection(state, key, terminal)
        } else {
            0
        };
        if flags & OUT != 0 {
            self.flush_connection(state, key, self.now());
        }
        if terminal && let Some(conn) = state.connections.get(&key) {
            if conn.waiting || state.read_again.contains(&key) {
                // HUP/ERR are level-triggered even with an empty interest
                // mask. Park until the low-water wake, preserving unread frames.
                if conn.waiting || self.0.buffers.paused.load(Acquire) {
                    let mut writer = conn.output.write.lock();
                    if writer.interest.take().is_some() {
                        self.0.epoll.delete(conn.output.socket.as_raw_fd());
                    }
                }
                return 1 + processed;
            }
            let reason = conn
                .output
                .socket
                .connect_error()
                .err()
                .map_or(DownReason::Closed, |err| DownReason::Io(errno(&err)));
            self.drop_connection(state, key, reason);
        }
        1 + processed
    }

    fn read_connection(&self, state: &mut Net, key: u64, drain_to_eof: bool) -> usize {
        self.read_connection_with_buffer(state, key, drain_to_eof, false)
    }

    fn read_connection_with_buffer(
        &self,
        state: &mut Net,
        key: u64,
        drain_to_eof: bool,
        mut drained: bool,
    ) -> usize {
        let mut count = 0;
        let now = self.now();
        for _ in 0..256 {
            let Some(conn) = state.connections.get_mut(&key) else {
                return count;
            };
            if conn.waiting || matches!(conn.phase, Phase::Connecting(_) | Phase::Rejecting) {
                return count;
            }
            if self.0.buffers.paused.load(Acquire) {
                break;
            }
            match conn.recv(
                self.0.config.limits.max_body,
                &self.0.buffers,
                &mut state.assembly,
                &mut drained,
                drain_to_eof,
                now,
            ) {
                Ok(Some((header, payload))) => {
                    if header.len >= crate::buf::LARGE_BODY && state.assembly.ready().is_some() {
                        self.0.wake.notify();
                    }
                    count += 1;
                    let at_end = drained && conn.read_buffer_empty();
                    if let Phase::Active {
                        peer,
                        session,
                        incarnation,
                    } = conn.phase
                    {
                        if state.hot.is_none() {
                            state.hot = Some(key);
                        }
                        let from = ReceivedFrom {
                            route: Route {
                                addr: Addr {
                                    peer,
                                    ep: header.src,
                                },
                                session: Some(session),
                            },
                            incarnation,
                            clock_offset: conn.clock_offset(),
                            call_source: (header.kind == Kind::Call)
                                .then(|| conn.reply_session.as_ref().unwrap().clone()),
                            now,
                        };
                        self.active_frame(state, key, from, header, payload);
                    } else {
                        let phase = conn.phase;
                        self.on_handshake(state, key, phase, header, payload);
                    }
                    self.pause_receiving(state);
                    if at_end {
                        if !state.read_again.is_empty() {
                            state.read_again.remove(&key);
                        }
                        return count;
                    }
                }
                Ok(None) => {
                    if conn.waiting {
                        self.set_read_interest(&conn.output, false);
                    }
                    if !state.read_again.is_empty() {
                        state.read_again.remove(&key);
                    }
                    return count;
                }
                Err(reason) => {
                    self.drop_connection(state, key, reason);
                    return count + 1;
                }
            }
        }
        if state.connections.contains_key(&key) {
            state.read_again.insert(key);
            if !self.0.buffers.paused.load(Acquire) {
                self.0.wake.notify();
            }
        }
        count
    }

    fn on_handshake(
        &self,
        state: &mut Net,
        key: u64,
        phase: Phase,
        header: Header,
        payload: Payload,
    ) {
        match phase {
            Phase::AwaitHello => {
                if let (Kind::Ctrl, HELLO, Payload::Hello(hello)) =
                    (header.kind, header.method, payload)
                {
                    self.receive_hello(state, key, hello);
                } else {
                    self.drop_connection(state, key, DownReason::Protocol);
                }
            }
            Phase::AwaitAccept(peer) => match (header.kind, header.method, payload) {
                (Kind::Ctrl, ACCEPT, Payload::Hello(hello)) => {
                    self.receive_accept(state, key, peer, hello)
                }
                (Kind::Ctrl, REJECT, Payload::Reject(reason)) => {
                    self.receive_reject(state, key, peer, reason)
                }
                _ => self.drop_connection(state, key, DownReason::Protocol),
            },
            _ => unreachable!("only handshaking connections enter this path"),
        }
    }

    fn receive_hello(&self, state: &mut Net, key: u64, hello: Hello) {
        if hello.magic != MAGIC {
            self.drop_connection(state, key, DownReason::Protocol);
            return;
        }
        if hello.major != 1 {
            self.reject_handshake(state, key, RejectCode::Version);
            return;
        }
        if hello.name == self.name() {
            self.reject_handshake(state, key, RejectCode::SelfConnect);
            return;
        }
        let Some(peer) = self.try_peer(&hello.name) else {
            self.reject_handshake(state, key, RejectCode::Protocol);
            return;
        };
        if let Some(old) = state.active.get(&peer).copied() {
            let incarnation = self.session(peer).unwrap().1;
            if incarnation.0 == hello.incarnation {
                self.reject_handshake(state, key, RejectCode::Duplicate);
                return;
            }
            self.drop_connection(state, old, DownReason::Restarted);
        } else if let Some(outgoing) = state.dials.get(&peer).and_then(|dial| dial.conn) {
            if (hello.name.as_str(), hello.incarnation) >= (self.name(), self.incarnation().0) {
                self.reject_handshake(state, key, RejectCode::Duplicate);
                return;
            }
            self.remove_socket(state, outgoing);
            state.dials.get_mut(&peer).unwrap().conn = None;
        }
        let accept = self.hello();
        if let Err(error) = self.send_control(state, key, ACCEPT, &accept) {
            self.fail_queue(state, key, &error);
            self.reschedule_dial(state, peer, true);
            return;
        }
        self.link_up(state, key, peer, hello);
    }

    fn receive_accept(&self, state: &mut Net, key: u64, peer: Peer, hello: Hello) {
        if hello.magic != MAGIC {
            self.drop_connection(state, key, DownReason::Protocol);
        } else if hello.major != 1 {
            self.receive_reject(state, key, peer, RejectCode::Version);
        } else if hello.name.as_str() != self.0.peers.read().get_peer(peer).unwrap().name.as_ref() {
            self.receive_reject(state, key, peer, RejectCode::NameMismatch);
        } else {
            self.link_up(state, key, peer, hello);
        }
    }

    fn reject_handshake(&self, state: &mut Net, key: u64, reason: RejectCode) {
        if self.send_control(state, key, REJECT, &reason).is_err() {
            self.remove_socket(state, key);
            return;
        }
        if let Some(conn) = state.connections.get_mut(&key) {
            conn.phase = Phase::Rejecting;
            Self::set_mode(&mut conn.output.write.lock(), conn.phase);
            self.flush_connection(state, key, self.now());
        }
    }

    fn receive_reject(&self, state: &mut Net, key: u64, peer: Peer, reason: RejectCode) {
        self.remove_socket(state, key);
        if let Some(dial) = state.dials.get_mut(&peer) {
            dial.conn = None;
        }
        let reason = match reason {
            RejectCode::Version => DialError::Version,
            RejectCode::Duplicate => {
                self.reschedule_dial(state, peer, true);
                return;
            }
            RejectCode::SelfConnect => DialError::SelfConnect,
            RejectCode::NameMismatch => DialError::NameMismatch,
            RejectCode::Protocol => DialError::Protocol,
        };
        self.dial_failed(state, peer, reason);
    }

    fn link_up(&self, state: &mut Net, key: u64, peer: Peer, hello: Hello) {
        let session = SessionId(self.fresh_id());
        let incarnation = Incarnation(hello.incarnation);
        let failure = state.connections[&key].output.write.lock().failure;
        if let Some(reason) = failure {
            self.drop_connection(state, key, reason);
            return;
        }
        let conn = state.connections.get_mut(&key).unwrap();
        conn.phase = Phase::Active {
            peer,
            session,
            incarnation,
        };
        state.hot = Some(key);
        state.active.insert(peer, key);
        {
            let mut peers = self.0.peers.write();
            let remote = peers.get_peer_mut(peer);
            let session = Arc::new(Session {
                id: session,
                incarnation,
                output: conn.output.clone(),
                live: AtomicBool::new(true),
            });
            conn.reply_session = Some(Arc::new(ReplySession {
                name: remote.name.clone(),
                route: Arc::downgrade(&session),
            }));
            remote.session = Some(session);
        }
        if let Some(dial) = state.dials.get_mut(&peer) {
            dial.conn = None;
            dial.used = 0;
            if let Retry::Backoff { initial, max, .. } = dial.spec.retry {
                dial.delay = initial.min(max);
            }
        }
        self.0.stats.sessions_up.fetch_add(1, Relaxed);
        if obs::enabled() {
            obs::Event::new("link", "link.session.connected")
                .num("peer", peer.0)
                .num("session", session.0)
                .num("incarnation", incarnation.0)
                .emit();
        }
        self.peer_event(
            peer,
            PeerEvent::Up {
                peer,
                session,
                incarnation,
                services: hello.services,
            },
        );
        let now = self.now();
        let heartbeat = ns(self.0.config.heartbeat).max(1_000);
        let timeout = ns(self.0.config.session_timeout).max(1_000);
        self.schedule_connection(state, key, now.saturating_add(heartbeat.min(timeout)));
    }

    fn schedule_connection(&self, state: &mut Net, key: u64, at: u64) {
        let conn = state.connections.get_mut(&key).unwrap();
        if conn.timer_at != at {
            conn.timer_at = at;
            self.arm(state, at, Timer::Connection(key));
        }
    }

    pub(super) fn check_connection(&self, state: &mut Net, key: u64, at: u64, now: u64) {
        let Some(conn) = state.connections.get(&key) else {
            return;
        };
        if conn.timer_at != at {
            return;
        }
        let timeout = ns(self.0.config.session_timeout).max(1_000);
        let live = matches!(conn.phase, Phase::Active { .. });
        if live && !conn.waiting {
            if self.0.buffers.paused.load(Acquire) {
                if conn.output.write.lock().interest.is_some() {
                    self.poll_paused_heartbeats(state, key, now);
                }
            } else if conn.last_rx.saturating_add(timeout) <= now {
                // Readiness may have fallen outside the current epoll batch.
                self.read_connection(state, key, false);
            }
        }
        let Some(conn) = state.connections.get(&key) else {
            return;
        };
        let writer = conn.output.write.lock();
        let failure = writer.failure;
        let parked = writer.interest.is_none();
        let last_tx = writer.last_tx.max(conn.last_ping);
        drop(writer);
        if let Some(reason) = failure {
            self.drop_connection(state, key, reason);
            return;
        }
        let deadline = if live { conn.last_rx } else { conn.created }.saturating_add(timeout);
        if deadline <= now {
            self.drop_connection(state, key, DownReason::Timeout);
            return;
        }
        // A parked peer has already signalled hangup. A ping can fail
        // before the consumer releases space to drain its last frames.
        if live && !parked {
            let gap = ns(self.0.config.heartbeat).max(1_000);
            let ping_at = last_tx.saturating_add(gap);
            if ping_at <= now {
                state.connections.get_mut(&key).unwrap().last_ping = now;
                let header = Header {
                    send_ts: now,
                    ..Header::new(Kind::Ping)
                };
                if let Err(error) =
                    self.queue_frame(state, key, header, &[], OutBody::Borrowed(&[]), Flush::Now)
                {
                    self.fail_queue(state, key, &error);
                    return;
                }
                self.schedule_connection(state, key, deadline.min(now.saturating_add(gap)));
            } else {
                self.schedule_connection(state, key, deadline.min(ping_at));
            }
        } else {
            self.schedule_connection(state, key, deadline);
        }
    }

    fn poll_paused_heartbeats(&self, state: &mut Net, key: u64, now: u64) {
        // Drain a small burst without letting one peer monopolize the timer pass.
        for _ in 0..8 {
            let Some(conn) = state.connections.get_mut(&key) else {
                return;
            };
            match conn.recv_heartbeat(self.0.config.limits.max_body, now) {
                Ok(Some(header)) => self.on_heartbeat(state, key, header),
                Ok(None) => return,
                Err(reason) => {
                    self.drop_connection(state, key, reason);
                    return;
                }
            }
        }
    }

    fn on_heartbeat(&self, state: &mut Net, key: u64, header: Header) {
        if header.kind == Kind::Pong {
            state.connections.get_mut(&key).unwrap().pong(header);
            return;
        }
        let pong = Header {
            corr: header.send_ts,
            ..Header::new(Kind::Pong)
        };
        if let Err(error) =
            self.queue_frame(state, key, pong, &[], OutBody::Borrowed(&[]), Flush::Now)
        {
            self.fail_queue(state, key, &error);
        }
    }

    fn drop_connection(&self, state: &mut Net, key: u64, reason: DownReason) {
        let Some(conn) = self.remove_socket(state, key) else {
            return;
        };
        if reason == DownReason::Protocol {
            self.0.stats.protocol_errors.fetch_add(1, Relaxed);
        }
        match conn.phase {
            Phase::Connecting(peer) | Phase::AwaitAccept(peer) => {
                if let Some(dial) = state.dials.get_mut(&peer)
                    && dial.conn == Some(key)
                {
                    dial.conn = None;
                    let reason = match reason {
                        DownReason::Io(errno) => DialError::Io(errno),
                        DownReason::Timeout => DialError::Timeout,
                        DownReason::Protocol => DialError::Protocol,
                        _ => DialError::Io(libc::ECONNRESET),
                    };
                    self.dial_failed(state, peer, reason);
                }
            }
            Phase::Active { peer, session, .. } => {
                state.active.remove(&peer);
                {
                    let mut peers = self.0.peers.write();
                    let remote = peers.get_peer_mut(peer).session.take().unwrap();
                    remote.live.store(false, Release);
                }
                self.finish_session(session);
                self.0.stats.sessions_down.fetch_add(1, Relaxed);
                if obs::enabled() {
                    let code = match reason {
                        DownReason::Io(_) => "io",
                        DownReason::Timeout => "timeout",
                        DownReason::Protocol => "protocol",
                        DownReason::Local => "local",
                        DownReason::Shutdown => "shutdown",
                        DownReason::Closed => "closed",
                        DownReason::Restarted => "restarted",
                    };
                    let now = self.now();
                    let writer = conn.output.write.lock();
                    let (normal, urgent) = writer.queued_bytes();
                    let tx_idle_us = now.saturating_sub(writer.last_tx) / 1_000;
                    let rejected_kind = writer.rejected_kind;
                    drop(writer);
                    let mut event = obs::Event::new("link", "link.session.disconnected")
                        .num("peer", peer.0)
                        .num("session", session.0)
                        .label("reason", code)
                        .num("rx_idle_us", now.saturating_sub(conn.last_rx) / 1_000)
                        .num("rx_pending_bytes", conn.pending_rx_bytes() as u64)
                        .num("tx_idle_us", tx_idle_us)
                        .num("normal_queued", normal as u64)
                        .num("urgent_queued", urgent as u64)
                        .flag("delivery_paused", self.0.buffers.paused.load(Acquire))
                        .flag("assembly_waiting", conn.waiting);
                    if let Some(kind) = rejected_kind {
                        event = event.num("rejected_frame_kind", kind as u64);
                    }
                    if let DownReason::Io(errno) = reason {
                        event = event.num("errno", u64::from(errno.unsigned_abs()));
                    }
                    if matches!(
                        reason,
                        DownReason::Io(_) | DownReason::Timeout | DownReason::Protocol
                    ) {
                        event = event.warn();
                    }
                    event.emit();
                }
                self.peer_event(
                    peer,
                    PeerEvent::Down {
                        peer,
                        session,
                        reason,
                    },
                );
                if reason != DownReason::Restarted {
                    self.reschedule_dial(state, peer, false);
                }
            }
            Phase::AwaitHello | Phase::Rejecting => {}
        }
    }

    fn finish_session(&self, session: SessionId) {
        let calls = self.0.calls.lock().take_owned(Owner::Session(session));
        let now = self.now();
        for (_, call) in calls {
            self.complete(call, Err(Error::PeerLost), now);
        }
        self.finish_streams(Some(session));
    }

    pub(super) fn output(&self, route: Route) -> Result<Arc<Output>, Error> {
        self.check_open()?;
        self.0
            .peers
            .read()
            .session(route.addr.peer)
            .filter(|session| Some(session.id) == route.session)
            .map(|session| session.output.clone())
            .ok_or(Error::PeerLost)
    }

    pub(super) fn queue_value(
        &self,
        output: &Output,
        header: Header,
        value: &mut Prepared,
        prefix: &[u8],
        flush: Flush,
    ) -> Result<(), Error> {
        let Prepared::Wire(bytes) = value else {
            unreachable!("remote destination")
        };
        self.queue_body(output, header, prefix, OutBody::Encoded(bytes), flush)
    }

    fn queue_frame(
        &self,
        state: &Net,
        key: u64,
        header: Header,
        prefix: &[u8],
        body: OutBody<'_>,
        flush: Flush,
    ) -> Result<(), Error> {
        let conn = state.connections.get(&key).ok_or(Error::PeerLost)?;
        self.queue_body(&conn.output, header, prefix, body, flush)
    }

    pub(super) fn queue_output(
        &self,
        output: &Output,
        header: Header,
        prefix: &[u8],
        bytes: &[u8],
        flush: Flush,
    ) -> Result<(), Error> {
        self.queue_body(output, header, prefix, OutBody::Borrowed(bytes), flush)
    }

    fn queue_body(
        &self,
        output: &Output,
        mut header: Header,
        prefix: &[u8],
        body: OutBody<'_>,
        flush: Flush,
    ) -> Result<(), Error> {
        let mut writer = output.write.try_lock().unwrap_or_else(|| {
            // Contending small writes often release the writer before a
            // parked producer could wake. Keep large and deferred writes on
            // the mutex's normal wait path.
            if matches!(flush, Flush::Now) && prefix.len().saturating_add(body.len()) <= 1024 {
                for _ in 1..48 {
                    std::hint::spin_loop();
                    if let Some(writer) = output.write.try_lock() {
                        return writer;
                    }
                }
            }
            output.write.lock()
        });
        if writer.closed || writer.failure.is_some() {
            return Err(Error::PeerLost);
        }
        if header.send_ts == 0 {
            header.send_ts = self.now();
        }
        let limits = self.0.config.limits;
        // These frames consume a one-shot handle or return credit. The caller
        // cannot retry them. Drain deferred writes before deciding the peer
        // is blocked, and fail the session if the frame still cannot fit.
        let required = matches!(
            header.kind,
            Kind::Reply | Kind::ReplyErr | Kind::StreamEnd | Kind::StreamClose | Kind::Credit
        );
        let heartbeat = matches!(header.kind, Kind::Ping | Kind::Pong);
        if (required || heartbeat) && writer.pending() {
            header.len = prefix.len() + body.len();
            if heartbeat || matches!(writer.admit(header, limits), Err(Error::Full)) {
                self.write_now(output, &mut writer, header.send_ts);
                if writer.failure.is_some() {
                    return Err(Error::PeerLost);
                }
            }
        }
        let result = match flush {
            Flush::Now if heartbeat && writer.pending() => Err(Error::Full),
            Flush::Now => writer.send(&output.socket, header, prefix, body, limits),
            Flush::Defer => writer.enqueue(header, prefix, body, limits),
        };
        if let Err(error) = result {
            if let Error::Io(err) = error {
                writer.failure = Some(DownReason::Io(errno(&err)));
                self.mark_dirty(output.key, &mut writer);
                return Err(Error::PeerLost);
            }
            if heartbeat && matches!(error, Error::Full) {
                // A heartbeat carries no application obligation. Pending data
                // also proves liveness when it reaches the peer.
                obs::count("link_heartbeat_skipped_total", 1);
                return Ok(());
            }
            if header.kind == Kind::Reply
                && header.prio == Prio::Normal
                && matches!(error, Error::Full)
            {
                // Admission failed before any byte of this reply reached the socket.
                // The same session will carry an urgent ReplyErr for this call.
                return Err(Error::Full);
            }
            if required || (header.kind == Kind::Ctrl && matches!(error, Error::Full)) {
                writer.rejected_kind = Some(header.kind);
            }
            if required {
                obs::count("link_required_frame_rejected_total", 1);
                writer.failure = Some(DownReason::Io(libc::ENOBUFS));
                self.mark_dirty(output.key, &mut writer);
            }
            return Err(error);
        }
        match flush {
            Flush::Now => {
                writer.notify_senders();
                self.clear_dirty(output.key, &mut writer);
                if let Err(err) = self.refresh_interest(output, &mut writer) {
                    writer.failure = Some(DownReason::Io(errno(&err)));
                    self.mark_dirty(output.key, &mut writer);
                }
            }
            Flush::Defer => self.mark_dirty(output.key, &mut writer),
        }
        if writer.failure.is_some() {
            Err(Error::PeerLost)
        } else {
            Ok(())
        }
    }

    fn mark_dirty(&self, key: u64, writer: &mut Writer) {
        if !writer.scheduled {
            writer.scheduled = true;
            self.0.dirty.lock().insert(key);
            self.0.wake.notify();
        }
    }

    fn clear_dirty(&self, key: u64, writer: &mut Writer) {
        if std::mem::take(&mut writer.scheduled) {
            self.0.dirty.lock().remove(&key);
        }
    }

    fn write_now(&self, output: &Output, writer: &mut Writer, now: u64) {
        self.clear_dirty(output.key, writer);
        if writer.failure.is_none() && !writer.closed {
            writer.failure = writer
                .flush(&output.socket, now)
                .and_then(|()| self.refresh_interest(output, writer))
                .err()
                .map(|err| DownReason::Io(errno(&err)));
        }
        writer.notify_senders();
        if writer.failure.is_some() {
            self.mark_dirty(output.key, writer);
        }
    }

    fn flush_connection(&self, state: &mut Net, key: u64, now: u64) {
        let Some(conn) = state.connections.get(&key) else {
            return;
        };
        let rejected = {
            let mut writer = conn.output.write.lock();
            self.write_now(&conn.output, &mut writer, now);
            matches!(conn.phase, Phase::Rejecting) && writer.failure.is_none() && !writer.pending()
        };
        if rejected {
            self.remove_socket(state, key);
        }
    }

    pub(super) fn flush_dirty(&self, state: &mut Net) -> usize {
        let mut dirty = self.0.dirty.lock();
        if dirty.is_empty() {
            return 0;
        }
        let mut ready = std::mem::take(&mut state.write_ready);
        ready.extend(dirty.drain());
        drop(dirty);
        let count = ready.len();
        let now = self.now();
        for key in ready.drain(..) {
            let failure = state
                .connections
                .get(&key)
                .and_then(|conn| conn.output.write.lock().failure);
            if let Some(reason) = failure {
                self.drop_connection(state, key, reason);
            } else {
                self.flush_connection(state, key, now);
            }
        }
        state.write_ready = ready;
        count
    }

    fn fail_queue(&self, state: &mut Net, key: u64, error: &Error) {
        let failure = state
            .connections
            .get(&key)
            .and_then(|conn| conn.output.write.lock().failure);
        let reason = failure.unwrap_or_else(|| match error {
            Error::TooLarge | Error::Codec => DownReason::Protocol,
            Error::Io(err) => DownReason::Io(errno(err)),
            _ => DownReason::Io(libc::ENOBUFS),
        });
        self.drop_connection(state, key, reason);
    }

    fn active_frame(
        &self,
        state: &mut Net,
        key: u64,
        from: ReceivedFrom,
        header: Header,
        payload: Payload,
    ) {
        let ReceivedFrom {
            route: from,
            incarnation,
            clock_offset: offset,
            call_source,
            now,
        } = from;
        let peer = from.addr.peer;
        let stream = StreamId {
            peer,
            id: header.corr,
        };
        match (header.kind, payload) {
            (Kind::Send, Payload::Data(buf)) => {
                let endpoints = self.0.endpoints.read();
                if let Ok(ep) = self.destination(&endpoints, header) {
                    let envelope = self.envelope(
                        ep,
                        peer,
                        from.session.map(|id| (id, incarnation)),
                        header,
                        Body::Encoded(buf),
                    );
                    ep.push(Incoming::Message(envelope));
                    drop(endpoints);
                    self.record_receive(header, offset, now);
                }
            }
            (Kind::Call, Payload::Data(buf)) => {
                let endpoints = self.0.endpoints.read();
                match self.destination(&endpoints, header) {
                    Ok(ep) => {
                        ep.push(Incoming::Request(self.request(
                            ep,
                            peer,
                            ReplyPeer::Session(call_source.unwrap()),
                            incarnation,
                            header,
                            Body::Encoded(buf),
                        )));
                        drop(endpoints);
                        self.record_receive(header, offset, now);
                    }
                    Err(error) => {
                        drop(endpoints);
                        self.send_internal_error(
                            state,
                            key,
                            self.reverse(header, Kind::ReplyErr),
                            error,
                        );
                    }
                }
            }
            (Kind::Reply, Payload::Data(buf)) => {
                let _ = self.accept_reply(
                    header,
                    Some(&mut Prepared::Local(Some(Body::Encoded(buf)))),
                    None,
                    now,
                    None,
                );
                self.record_receive(header, offset, now);
            }
            (Kind::ReplyErr, Payload::Error(error)) => {
                let _ = self.accept_reply(header, None, Some(parse_error(error)), now, None);
                self.record_receive(header, offset, now);
            }
            (Kind::Cancel, Payload::Empty) => {
                self.push(
                    header.dst,
                    Incoming::Cancel(RequestId {
                        peer,
                        id: header.corr,
                    }),
                );
            }
            (Kind::StreamOpen, Payload::Open(credit, buf)) => {
                let mut buf = Prepared::Local(Some(Body::Encoded(buf)));
                match self.deliver_open(from, header, &mut buf, credit) {
                    Ok(()) => self.record_receive(header, offset, now),
                    Err(error) => self.send_internal_error(
                        state,
                        key,
                        self.reverse(header, Kind::StreamClose),
                        error,
                    ),
                }
            }
            (Kind::StreamItem, Payload::Data(buf)) => {
                if let Some((endpoint, flow)) = self.item_flow(stream, from.session, header)
                    && self
                        .destination_snapshot(header)
                        .is_ok_and(|ep| Arc::ptr_eq(&endpoint, &ep))
                {
                    self.deliver_item(
                        &endpoint,
                        flow,
                        &mut Prepared::Local(Some(Body::Encoded(buf))),
                    );
                }
                self.record_receive(header, offset, now);
            }
            (Kind::StreamEnd, Payload::Error(error)) => {
                self.finish_rx(
                    stream,
                    error.and_then(|err| err.map_or(Ok(()), |code| Err(code.into()))),
                    |flow| flow_matches(flow.route.session, from.session, flow.header, header),
                );
            }
            (Kind::StreamClose, Payload::Error(error)) => {
                self.finish_tx(stream, parse_error(error), |flow| {
                    flow_matches(
                        flow.route.session,
                        from.session,
                        flow.header.reversed(Kind::StreamClose),
                        header,
                    )
                });
            }
            (Kind::Credit, Payload::Credit(n)) => {
                self.credit_tx(stream, n, |flow| {
                    flow_matches(
                        flow.route.session,
                        from.session,
                        flow.header.reversed(Kind::Credit),
                        header,
                    )
                });
            }
            (Kind::Ping | Kind::Pong, Payload::Empty) => self.on_heartbeat(state, key, header),
            (Kind::Ctrl, Payload::Announce(announce)) => {
                let Announce { name, epoch } = announce;
                self.peer_event(
                    peer,
                    PeerEvent::Announce {
                        peer,
                        session: from.session.unwrap(),
                        name,
                        epoch,
                    },
                );
            }
            (Kind::Ctrl, Payload::Empty) if header.method == BYE => {
                self.drop_connection(state, key, DownReason::Closed);
            }
            (Kind::Ctrl, Payload::Invalid) if header.method == ANNOUNCE => {}
            // Unexpected phases and structural frame errors invalidate the
            // session. Typed body decode errors stay local to their frame.
            _ => self.drop_connection(state, key, DownReason::Protocol),
        }
    }

    fn send_internal_error(&self, state: &mut Net, key: u64, header: Header, error: ErrorCode) {
        let conn = &state.connections[&key];
        if let Err(err) = self.transmit_error(&conn.output, header, error, Flush::Now) {
            self.fail_queue(state, key, &err);
        }
    }
}

fn control(method: MethodId) -> Header {
    Header {
        method,
        ..Header::new(Kind::Ctrl)
    }
}

fn flow_matches(
    expected_session: Option<SessionId>,
    session: Option<SessionId>,
    expected: Header,
    actual: Header,
) -> bool {
    expected_session == session
        && expected.src == actual.src
        && expected.dst == actual.dst
        && expected.method == actual.method
}

fn parse_error(result: Result<Option<ErrorCode>, Error>) -> Error {
    result
        .unwrap_or(Some(ErrorCode::Codec))
        .map_or(Error::Codec, Error::from)
}
