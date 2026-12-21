use std::any::Any;
use std::cell::RefCell;
use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use parking_lot::Mutex;
use postcard::ser_flavors::Flavor;
use serde::Serialize;
use serde::de::DeserializeOwned;

use crate::sys::CounterFd;
use crate::{Error, Value};

pub(crate) struct Buffers {
    pool: Mutex<Pool>,
    pub bytes: AtomicUsize,
    pub paused: AtomicBool,
    limit: usize,
    wake: Arc<CounterFd>,
}

#[derive(Default)]
struct Pool {
    small: Vec<Vec<u8>>,
    large: Vec<Vec<u8>>,
    retained: usize,
}

pub(crate) const LARGE_BODY: usize = 8 * 1024;

impl Buffers {
    pub(crate) fn new(limit: usize, wake: Arc<CounterFd>) -> Self {
        Self {
            pool: Mutex::default(),
            bytes: AtomicUsize::new(0),
            paused: AtomicBool::new(false),
            limit,
            wake,
        }
    }

    pub(crate) fn copy(self: &Arc<Self>, data: &[u8]) -> Buf {
        let mut storage = self.take(data.len(), data.len().saturating_mul(2));
        storage.bytes.reserve_exact(data.len());
        storage.bytes.extend_from_slice(data);
        storage.finish(0)
    }

    pub(crate) fn take(self: &Arc<Self>, len: usize, max_capacity: usize) -> Pooled {
        let mut pool = self.pool.lock();
        let bytes = if len < LARGE_BODY {
            pool.small.pop()
        } else if pool.large.last().is_some_and(|buf| buf.capacity() == len) {
            // Equal-size bursts can reuse the most recent exact fit directly.
            pool.large.pop()
        } else {
            let fit = pool
                .large
                .iter()
                .enumerate()
                .filter(|(_, v)| (len..=max_capacity).contains(&v.capacity()))
                .min_by_key(|(_, v)| v.capacity())
                .map(|(i, _)| i);
            fit.map(|i| pool.large.swap_remove(i))
        };
        if let Some(buf) = &bytes {
            pool.retained -= buf.capacity() + std::mem::size_of::<Vec<u8>>();
        }
        drop(pool);
        Pooled {
            bytes: bytes.unwrap_or_default(),
            pool: self.clone(),
        }
    }

    pub(crate) fn over_limit(&self) -> bool {
        self.bytes.load(Ordering::Acquire) > self.limit
    }

    pub(crate) fn can_resume(&self) -> bool {
        self.bytes.load(Ordering::Acquire) <= self.limit / 2
    }
}

pub(crate) struct Pooled {
    pub bytes: Vec<u8>,
    pool: Arc<Buffers>,
}

impl Pooled {
    fn charge(&self) -> usize {
        // Even an empty postcard value occupies a mailbox entry. Reused
        // buffers can also hold substantially more memory than their payload.
        self.bytes.capacity() + std::mem::size_of::<crate::Incoming>()
    }

    pub(crate) fn finish(self, start: usize) -> Buf {
        self.pool.bytes.fetch_add(self.charge(), Ordering::AcqRel);
        Buf {
            storage: self,
            start,
        }
    }
}

impl Drop for Pooled {
    fn drop(&mut self) {
        let mut bytes = std::mem::take(&mut self.bytes);
        if bytes.capacity() == 0 {
            return;
        }
        bytes.clear();
        let mut pool = self.pool.pool.lock();
        let retained = bytes.capacity() + std::mem::size_of::<Vec<u8>>();
        if retained <= self.pool.limit - pool.retained {
            pool.retained += retained;
            if bytes.capacity() < LARGE_BODY {
                pool.small.push(bytes);
            } else {
                pool.large.push(bytes);
            }
        }
    }
}

pub(crate) struct Buf {
    storage: Pooled,
    start: usize,
}

impl Buf {
    pub(crate) fn bytes(&self) -> &[u8] {
        &self.storage.bytes[self.start..]
    }
}

impl Drop for Buf {
    fn drop(&mut self) {
        let len = self.storage.charge();
        let pool = &self.storage.pool;
        let before = pool.bytes.fetch_sub(len, Ordering::AcqRel);
        if before > pool.limit / 2 && before - len <= pool.limit / 2 {
            // Pair with the driver's pause fence so one side sees the
            // other's transition even on weakly ordered machines.
            std::sync::atomic::fence(Ordering::SeqCst);
            if pool.paused.load(Ordering::Acquire) {
                pool.wake.notify();
            }
        }
    }
}

pub(crate) enum Body {
    Direct(Box<dyn Any + Send>),
    Encoded(Buf),
}

impl fmt::Debug for Body {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Direct(_) => f.write_str("Direct"),
            Self::Encoded(buf) => f.debug_tuple("Encoded").field(&buf.bytes().len()).finish(),
        }
    }
}

impl Body {
    pub(crate) fn encoded_charge(&self) -> usize {
        match self {
            Self::Direct(_) => 0,
            Self::Encoded(buf) => buf.storage.charge(),
        }
    }

    pub(crate) fn direct<T: Value>(value: T) -> Self {
        Self::Direct(Box::new(value))
    }
}

pub(crate) fn decode<T: DeserializeOwned>(bytes: &[u8]) -> Result<T, Error> {
    match postcard::take_from_bytes(bytes) {
        Ok((value, [])) => Ok(value),
        _ => Err(Error::Codec),
    }
}

struct Scratch {
    bytes: Vec<u8>,
    queued_capacity: usize,
}

thread_local! {
    static SCRATCH: RefCell<Scratch> = const {
        RefCell::new(Scratch { bytes: Vec::new(), queued_capacity: 0 })
    };
}

// The writer may finish on a different thread from the encoder.
static RETURNED: Mutex<[Vec<u8>; 8]> = Mutex::new([const { Vec::new() }; 8]);

pub(crate) struct QueuedBytes(Vec<u8>);

impl QueuedBytes {
    pub(crate) fn bytes(&self) -> &[u8] {
        &self.0
    }

    fn take_recycled(len: usize) -> Option<Vec<u8>> {
        let mut pool = RETURNED.lock();
        pool.iter_mut()
            .filter(|slot| slot.capacity() >= len)
            .min_by_key(|slot| slot.capacity())
            .map(std::mem::take)
    }
}

impl Drop for QueuedBytes {
    fn drop(&mut self) {
        if self.0.capacity() > 4 * 1024 * 1024 {
            return;
        }
        self.0.clear();
        let mut pool = RETURNED.lock();
        let slot = pool.iter_mut().min_by_key(|slot| slot.capacity()).unwrap();
        if slot.capacity() < self.0.capacity() {
            std::mem::swap(slot, &mut self.0);
        }
    }
}

/// Keep scratch outside the TLS borrow so serializers can invoke other sends.
pub(crate) struct Encoded(Vec<u8>);

impl Encoded {
    pub(crate) fn new<T: Serialize>(value: &T, limit: usize) -> Result<Self, Error> {
        let mut out = Self(SCRATCH.with(|slot| {
            let mut slot = slot.borrow_mut();
            let bytes = std::mem::take(&mut slot.bytes);
            let capacity = std::mem::take(&mut slot.queued_capacity);
            if capacity > bytes.capacity() {
                QueuedBytes::take_recycled(capacity).unwrap_or(bytes)
            } else {
                bytes
            }
        }));
        let mut flavor = Bounded {
            bytes: &mut out.0,
            limit,
            full: false,
        };
        let result = postcard::serialize_with_flavor(value, &mut flavor);
        if result.is_ok() {
            Ok(out)
        } else if flavor.full {
            Err(Error::TooLarge)
        } else {
            Err(Error::Codec)
        }
    }

    pub(crate) fn bytes(&self) -> &[u8] {
        &self.0
    }

    pub(crate) fn take_for_queue(&mut self) -> QueuedBytes {
        SCRATCH.with(|slot| {
            slot.borrow_mut().queued_capacity = self.0.capacity();
        });
        QueuedBytes(std::mem::take(&mut self.0))
    }

    #[cfg(test)]
    pub(crate) fn from_bytes(bytes: Vec<u8>) -> Self {
        Self(bytes)
    }
}

impl Drop for Encoded {
    fn drop(&mut self) {
        self.0.clear();
        let _ = SCRATCH.try_with(|slot| {
            let mut slot = slot.borrow_mut();
            if self.0.capacity() > slot.bytes.capacity() {
                std::mem::swap(&mut self.0, &mut slot.bytes);
            }
        });
    }
}

struct Bounded<'a> {
    bytes: &'a mut Vec<u8>,
    limit: usize,
    full: bool,
}

impl Flavor for &mut Bounded<'_> {
    type Output = ();

    fn try_push(&mut self, data: u8) -> postcard::Result<()> {
        self.try_extend(&[data])
    }

    fn try_extend(&mut self, data: &[u8]) -> postcard::Result<()> {
        if data.len() > self.limit - self.bytes.len() {
            self.full = true;
            return Err(postcard::Error::SerializeBufferFull);
        }
        let len = self.bytes.len() + data.len();
        if len >= LARGE_BODY
            && len > self.bytes.capacity()
            && let Some(mut recycled) = QueuedBytes::take_recycled(len)
        {
            recycled.extend_from_slice(self.bytes);
            *self.bytes = recycled;
        }
        self.bytes.extend_from_slice(data);
        Ok(())
    }

    fn finalize(self) -> postcard::Result<Self::Output> {
        Ok(())
    }
}
