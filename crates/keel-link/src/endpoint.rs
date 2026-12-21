use std::collections::HashSet;
use std::fmt;
use std::os::fd::BorrowedFd;
use std::sync::Arc;
use std::time::{Duration, Instant};

use parking_lot::Mutex;

use crate::frame::{Header, Kind};
use crate::mailbox::Mailbox;
use crate::{
    Addr, CallId, CallOpts, EndpointOpts, EpId, Error, Incoming, Link, Message, Method, Peer,
    SendOpts, Spin, StreamKind, StreamOpts, StreamTx, Target, Value, Watch,
};

pub(crate) struct EndpointState {
    pub id: EpId,
    pub name: String,
    pub opts: EndpointOpts,
    pub inline_key: Option<u64>,
    pub link_key: usize,
    pub mail: Mailbox,
    pub watch: Mutex<HashSet<Watch>>,
}

impl EndpointState {
    pub(crate) fn should_notify(&self) -> bool {
        !self.opts.inline || !crate::link::in_poll(self.link_key)
    }

    pub(crate) fn push(&self, incoming: Incoming) {
        self.mail.push(incoming, self.should_notify());
    }

    pub(crate) fn watches(&self, peer: Peer) -> bool {
        let watch = self.watch.lock();
        watch.contains(&Watch::All) || watch.contains(&Watch::Peer(peer))
    }
}

pub struct Endpoint {
    pub(crate) link: Link,
    pub(crate) shared: Arc<EndpointState>,
}

impl fmt::Debug for Endpoint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Endpoint")
            .field("name", &self.name())
            .field("id", &self.id())
            .finish()
    }
}

impl Endpoint {
    pub fn name(&self) -> &str {
        &self.shared.name
    }
    pub fn id(&self) -> EpId {
        self.shared.id
    }
    pub fn epoch(&self) -> u64 {
        self.shared.opts.epoch
    }
    pub fn addr(&self) -> Addr {
        Addr {
            peer: Peer::LOCAL,
            ep: self.id(),
        }
    }

    pub fn send<'a, T: Value>(
        &self,
        to: impl Into<Target<'a>>,
        m: &Message<T>,
        value: T,
        opts: SendOpts,
    ) -> Result<(), Error> {
        self.send_impl(to.into(), m, value, opts, false)
    }

    /// Like [`Self::send`], but a full wire queue also arms a one-shot
    /// [`Incoming::SendReady`] notification. Retry pending messages on the
    /// indicated peer and priority. The notification reserves no capacity.
    /// A normal frame larger than the entire queue returns [`Error::TooLarge`].
    pub fn send_notify<'a, T: Value>(
        &self,
        to: impl Into<Target<'a>>,
        m: &Message<T>,
        value: T,
        opts: SendOpts,
    ) -> Result<(), Error> {
        self.send_impl(to.into(), m, value, opts, true)
    }

    /// Like [`Self::send_notify`], but avoids cloning `value` for remote peers
    /// by encoding directly from the borrowed reference.
    pub fn send_notify_ref<'a, T: Value + Clone>(
        &self,
        to: impl Into<Target<'a>>,
        m: &Message<T>,
        value: &T,
        opts: SendOpts,
    ) -> Result<(), Error> {
        let route = self.link.resolve(to.into())?;
        let body = self.link.prepare_ref(route.addr, value, 0)?;
        self.send_prepared(route, m, body, opts, true)
    }

    fn send_impl<T: Value>(
        &self,
        to: Target<'_>,
        m: &Message<T>,
        value: T,
        opts: SendOpts,
        notify: bool,
    ) -> Result<(), Error> {
        let route = self.link.resolve(to)?;
        let body = self.link.prepare(route.addr, value, 0)?;
        self.send_prepared(route, m, body, opts, notify)
    }

    fn send_prepared<T: Value>(
        &self,
        route: crate::link::Resolved,
        m: &Message<T>,
        mut body: crate::link::Prepared,
        opts: SendOpts,
        notify: bool,
    ) -> Result<(), Error> {
        let header = Header {
            src: self.id(),
            dst: route.addr.ep,
            epoch: self.epoch(),
            method: m.id(),
            prio: opts.prio,
            ..Header::new(Kind::Send)
        };
        self.link.send_message(
            route,
            header,
            &mut body,
            opts.flush,
            notify.then_some(&self.shared),
        )
    }

    pub fn call<'a, Q: Value, R: Value>(
        &self,
        to: impl Into<Target<'a>>,
        m: &Method<Q, R>,
        req: Q,
        opts: CallOpts,
    ) -> Result<CallId, Error> {
        let route = self.link.resolve(to.into())?;
        let mut body = self.link.prepare(route.addr, req, 0)?;
        let header = Header {
            src: self.id(),
            dst: route.addr.ep,
            epoch: self.epoch(),
            method: m.id(),
            prio: opts.prio,
            ..Header::new(Kind::Call)
        };
        self.link
            .start_call(&self.shared, route, header, &mut body, opts)
    }

    pub fn cancel(&self, call: CallId) {
        self.link.cancel(&self.shared, call);
    }

    pub fn open_stream<'a, H: Value, T: Value>(
        &self,
        to: impl Into<Target<'a>>,
        s: &StreamKind<H, T>,
        head: H,
        opts: StreamOpts,
    ) -> Result<StreamTx<T>, Error> {
        if opts.credit == 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "stream credit must be greater than zero",
            )
            .into());
        }
        let route = self.link.resolve(to.into())?;
        let mut body = self.link.prepare(route.addr, head, 4)?;
        let header = Header {
            src: self.id(),
            dst: route.addr.ep,
            epoch: self.epoch(),
            method: s.id(),
            prio: opts.prio,
            ..Header::new(Kind::StreamOpen)
        };
        let stream = self
            .link
            .start_stream(&self.shared, route, header, &mut body, opts)?;
        Ok(StreamTx::new(self.link.clone(), stream))
    }

    pub fn watch(&self, watch: Watch) {
        self.shared.watch.lock().insert(watch);
    }
    pub fn unwatch(&self, watch: Watch) {
        self.shared.watch.lock().remove(&watch);
    }

    pub fn poll(&mut self) -> Option<Incoming> {
        loop {
            let incoming = self.shared.mail.pop(true)?;
            if self.deliver(&incoming) {
                return Some(incoming);
            }
        }
    }

    pub fn poll_timeout(&mut self, timeout: Option<Duration>) -> Option<Incoming> {
        if timeout == Some(Duration::ZERO) {
            return self.poll();
        }
        let until = timeout.and_then(|d| Instant::now().checked_add(d));
        let mut spin = self.shared.opts.spin;
        loop {
            let incoming = self.shared.mail.spin_wait(spin, until)?;
            if self.deliver(&incoming) {
                return Some(incoming);
            }
            spin = Spin::Off;
        }
    }

    fn deliver(&self, incoming: &Incoming) -> bool {
        match incoming {
            Incoming::StreamItem { item, .. } => self.link.consume_item(&item.flow),
            _ => true,
        }
    }

    pub fn wait_fd(&self) -> BorrowedFd<'_> {
        self.shared.mail.fd()
    }
    pub fn pending(&self) -> usize {
        self.shared.mail.len()
    }
}

impl Drop for Endpoint {
    fn drop(&mut self) {
        self.link.drop_endpoint(&self.shared);
    }
}
