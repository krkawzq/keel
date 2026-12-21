//! Single-owner reliable-connected verbs queues. The caller exchanges addresses
//! on its control connection and keeps memory alive through the completion token.
pub mod topology;
use serde::{Deserialize, Serialize};
use std::{
    collections::VecDeque,
    ffi::{CString, c_void},
    io,
    ptr::null_mut,
    sync::Arc,
    time::{Duration, Instant},
};

/// Whether this build has the native verbs provider.
pub const NATIVE: bool = cfg!(verbs);
const DEPTH: u64 = 512;
const BATCH: usize = 64;
const _: () = assert!(BATCH <= u8::MAX as usize);
const STALL: Duration = Duration::from_secs(10);

#[repr(C)]
#[derive(Clone, Copy, Debug, Serialize, Deserialize, Default)]
pub struct Address {
    qpn: u32,
    psn: u32,
    lid: u16,
    mtu: u8,
    ethernet: u8,
    gid: [u8; 16],
}
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Piece {
    local: u64,
    remote: u64,
    length: u32,
    lkey: u32,
    rkey: u32,
}

impl Piece {
    pub fn local_address(&self) -> u64 {
        self.local
    }
    pub fn remote_address(&self) -> u64 {
        self.remote
    }
    pub fn length(&self) -> u32 {
        self.length
    }
}
/// Keys are valid only for the lifetime of the registration in its protection domain.
#[derive(Clone, Copy, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct Key {
    pub base: u64,
    pub len: u64,
    pub key: u32,
}
impl Key {
    pub fn end(self) -> io::Result<u64> {
        self.base
            .checked_add(self.len)
            .filter(|_| self.len != 0)
            .ok_or_else(|| io::Error::other("invalid MR range"))
    }
}

/// A logical transfer can cross registration and maximum WR boundaries.
pub fn plan(pieces: &[(u64, u64, u64)], local: &[Key], remote: &[Key]) -> io::Result<Vec<Piece>> {
    fn lookup(keys: &[Key], addr: u64) -> io::Result<Key> {
        let i = keys.partition_point(|k| k.base <= addr);
        if i > 0 && addr < keys[i - 1].end()? {
            Ok(keys[i - 1])
        } else {
            Err(io::Error::other("address outside registered segments"))
        }
    }
    let mut out = Vec::with_capacity(pieces.len());
    for &(mut l, mut r, mut n) in pieces {
        while n > 0 {
            let a = lookup(local, l)?;
            let b = lookup(remote, r)?;
            let len = n.min(a.end()? - l).min(b.end()? - r).min(1 << 30);
            out.push(Piece {
                local: l,
                remote: r,
                length: len as u32,
                lkey: a.key,
                rkey: b.key,
            });
            l += len;
            r += len;
            n -= len;
        }
    }
    Ok(out)
}

const _: () = assert!(std::mem::size_of::<Piece>() == 32);
const _: () = assert!(std::mem::size_of::<Address>() == 28);
type Raw = *mut c_void;
#[repr(C)]
#[derive(Default)]
struct NativeRegistration {
    mr: Raw,
    lkey: u32,
    rkey: u32,
    dma_status: i32,
}
const _: () = assert!(std::mem::size_of::<NativeRegistration>() == 24);
macro_rules! bindings {
    ($(fn $f:ident($($p:ident:$t:ty),*) -> $ret:ty = $fallback:expr;)+) => {
        #[cfg(verbs)] unsafe extern "C" { $(fn $f($($p:$t),*) -> $ret;)+ }
        $(#[cfg(not(verbs))] #[allow(unused_variables)] unsafe fn $f($($p:$t),*) -> $ret { $fallback })+
    }
}
bindings! {
    fn kr_open(name:*const libc::c_char,index:u8,out:*mut Raw,addr:*mut Address)->i32=libc::ENOSYS;
    fn kr_close(port:Raw)->()=();
    fn kr_register(port:Raw,addr:u64,len:usize,gpu:i32,out:*mut NativeRegistration)->i32=libc::ENOSYS;
    fn kr_deregister(mr:Raw)->i32=libc::ENOSYS;
    fn kr_create(port:Raw,qp:*mut Raw,addr:*mut Address,depth:i32)->i32=libc::ENOSYS;
    fn kr_connect(qp:Raw,index:u8,local:*const Address,remote:*const Address)->i32=libc::ENOSYS;
    fn kr_destroy(qp:Raw)->i32=libc::ENOSYS;
    fn kr_post(qp:Raw,read:i32,pieces:*const Piece,n:usize,token:u64)->i32=libc::ENOSYS;
    fn kr_poll(qp:Raw,token:*mut u64,status:*mut u32,vendor:*mut u32,read:*mut i32)->i32= -1;
}
fn check(status: i32) -> io::Result<()> {
    if status == 0 {
        Ok(())
    } else {
        Err(io::Error::from_raw_os_error(status.saturating_abs()))
    }
}
fn registration_error(gpu: Option<u32>, len: u64, dma_status: i32, peer: io::Error) -> io::Error {
    let Some(ordinal) = gpu else { return peer };
    let dma = match dma_status {
        code if code > 0 => format!("CUDA status {code}"),
        code if code < 0 => io::Error::from_raw_os_error(code.saturating_abs()).to_string(),
        _ => "unavailable".to_owned(),
    };
    io::Error::new(
        peer.kind(),
        format!("GPU {ordinal}, {len} bytes, DMA-BUF {dma}, peer memory {peer}"),
    )
}

pub struct Port {
    raw: Raw,
    addr: Address,
    index: u8,
}
// SAFETY: the verbs PD is thread safe and kept alive by its children.
unsafe impl Send for Port {}
unsafe impl Sync for Port {}
impl Drop for Port {
    fn drop(&mut self) {
        unsafe { kr_close(self.raw) }
    }
}
impl Port {
    pub fn open(name: &str, index: u8) -> io::Result<Arc<Self>> {
        let name = CString::new(name)?;
        let mut raw = null_mut();
        let mut addr = Address::default();
        check(unsafe { kr_open(name.as_ptr(), index, &mut raw, &mut addr) })?;
        Ok(Arc::new(Self { raw, addr, index }))
    }
    pub fn ethernet(&self) -> bool {
        self.addr.ethernet != 0
    }
    /// # Safety
    /// For device memory, pass the CUDA ordinal whose primary context
    /// owns the mapping. Host mappings use None.
    /// The mapping must remain live and writable until deregistration succeeds.
    /// The caller must coordinate access with peers that receive the remote key.
    pub unsafe fn register(
        self: &Arc<Self>,
        addr: u64,
        len: u64,
        gpu: Option<u32>,
    ) -> io::Result<Registration> {
        let key = Key {
            base: addr,
            len,
            key: 0,
        };
        key.end()?;
        let mut out = NativeRegistration::default();
        check(unsafe {
            kr_register(
                self.raw,
                addr,
                len.try_into().map_err(io::Error::other)?,
                gpu.map(i32::try_from)
                    .transpose()
                    .map_err(io::Error::other)?
                    .unwrap_or(-1),
                &mut out,
            )
        })
        .map_err(|peer| registration_error(gpu, len, out.dma_status, peer))?;
        Ok(Registration {
            raw: out.mr,
            local: Key {
                key: out.lkey,
                ..key
            },
            remote: Key {
                key: out.rkey,
                ..key
            },
            port: self.clone(),
        })
    }
    pub fn queue(self: &Arc<Self>) -> io::Result<Queue> {
        let mut raw = null_mut();
        let mut addr = self.addr;
        let mut psn = [0u8; 4];
        std::io::Read::read_exact(&mut std::fs::File::open("/dev/urandom")?, &mut psn)?;
        addr.psn = u32::from_ne_bytes(psn) & 0xffffff;
        check(unsafe { kr_create(self.raw, &mut raw, &mut addr, DEPTH as i32) })?;
        Ok(Queue {
            raw,
            addr,
            port: self.clone(),
            phase: Phase::Init,
            window: Window::new(),
        })
    }
}

pub struct Registration {
    raw: Raw,
    local: Key,
    remote: Key,
    port: Arc<Port>,
}
// SAFETY: only immutable descriptors are shared. Deregistration requires unique access.
unsafe impl Send for Registration {}
unsafe impl Sync for Registration {}
impl Registration {
    pub fn local(&self) -> Key {
        self.local
    }
    pub fn remote(&self) -> Key {
        self.remote
    }
    pub fn deregister(&mut self) -> io::Result<()> {
        if !self.raw.is_null() {
            check(unsafe { kr_deregister(self.raw) })?;
            self.raw = null_mut();
        }
        Ok(())
    }
}
impl Drop for Registration {
    fn drop(&mut self) {
        if self.deregister().is_err() {
            std::mem::forget(self.port.clone());
        }
    }
}

/// Credits count WRs, including unsignaled ones. A failed submission can own
/// a partial prefix, so the queue must be fenced before discarding the window.
struct Window {
    completed: u64,
    posted: u64,
    progress: Instant,
    // Count one expected CQE per successful doorbell. The queue is private,
    // so an unexpected opcode or a skipped signal cannot certify a prefix.
    signals: VecDeque<(u8, bool)>,
}
impl Window {
    fn new() -> Self {
        Self {
            completed: 0,
            posted: 0,
            progress: Instant::now(),
            signals: VecDeque::with_capacity(DEPTH as usize),
        }
    }
    fn submit(
        &mut self,
        read: bool,
        pieces: &[Piece],
        mut post: impl FnMut(&[Piece], u64) -> io::Result<()>,
    ) -> io::Result<(usize, u64)> {
        let count = pieces
            .len()
            .min((DEPTH - (self.posted - self.completed)) as usize);
        if self.posted == self.completed {
            self.progress = Instant::now();
        }
        for chunk in pieces[..count].chunks(BATCH) {
            self.posted = self
                .posted
                .checked_add(chunk.len() as u64)
                .ok_or_else(|| io::Error::other("send token exhausted"))?;
            post(chunk, self.posted)?;
            self.signals.push_back((chunk.len() as u8, read));
        }
        Ok((count, self.posted))
    }
    fn poll(
        &mut self,
        mut next: impl FnMut() -> io::Result<Option<(u64, bool)>>,
    ) -> io::Result<u64> {
        while self.completed < self.posted {
            let Some((token, read)) = next()? else {
                if self.progress.elapsed() >= STALL {
                    return Err(io::Error::new(
                        io::ErrorKind::TimedOut,
                        "RC completion stalled",
                    ));
                }
                break;
            };
            let Some(&(count, expected_read)) = self.signals.front() else {
                return Err(io::Error::other("no pending RC signal"));
            };
            let expected = self.completed + u64::from(count);
            if token != expected || read != expected_read {
                return Err(io::Error::other(format!(
                    "unexpected RC completion token={token} read={read} expected token={expected} read={expected_read}"
                )));
            }
            self.signals.pop_front();
            self.completed = token;
            self.progress = Instant::now();
        }
        Ok(self.completed)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Phase {
    Init,
    Connected,
    Retiring,
}

/// A single send queue and private CQ. Tokens count submitted WRs, so polling
/// once can retire multiple batches without a callback or pointer in wr_id.
pub struct Queue {
    raw: Raw,
    addr: Address,
    port: Arc<Port>,
    phase: Phase,
    window: Window,
}
// SAFETY: all operations on the queue require exclusive access.
unsafe impl Send for Queue {}
impl Queue {
    pub fn address(&self) -> Address {
        self.addr
    }
    pub fn connect(&mut self, remote: Address) -> io::Result<()> {
        if self.phase != Phase::Init
            || remote.ethernet != self.addr.ethernet
            || !(1..=5).contains(&remote.mtu)
            || remote.qpn == 0
            || remote.qpn > 0xffffff
            || remote.psn > 0xffffff
            || (remote.ethernet == 1 && remote.gid == [0; 16])
            || (remote.ethernet == 0 && remote.lid == 0)
        {
            return Err(io::Error::other("invalid RC peer or queue state"));
        }
        // A provider can enter RTR and fail before RTS. Reconnection requires
        // a fresh QP and CQ even when no data has been posted.
        self.phase = Phase::Retiring;
        check(unsafe { kr_connect(self.raw, self.port.index, &self.addr, &remote) })?;
        self.phase = Phase::Connected;
        Ok(())
    }
    /// # Safety
    /// Hold registered storage until poll returns the token or close succeeds.
    /// On error a prefix may be posted and the queue must be closed before reuse.
    pub unsafe fn post(&mut self, read: bool, pieces: &[Piece]) -> io::Result<(usize, u64)> {
        if self.phase != Phase::Connected {
            return Err(io::Error::other("RC queue not connected"));
        }
        let result = self.window.submit(read, pieces, |chunk, token| {
            // SAFETY: the caller retains all MRs across the token. The provider
            // consumes the scatter list synchronously during post_send.
            check(unsafe { kr_post(self.raw, read.into(), chunk.as_ptr(), chunk.len(), token) })
        });
        if result.is_err() {
            self.phase = Phase::Retiring;
        }
        result
    }
    /// Returns the last completed token. Close on any failure to fence DMA.
    pub fn poll(&mut self) -> io::Result<u64> {
        if self.phase != Phase::Connected {
            return Err(io::Error::other("RC queue not connected"));
        }
        let result = self.window.poll(|| {
            let (mut token, mut status, mut vendor, mut read) = (0, 0, 0, -1);
            // SAFETY: queue ownership serializes polling and destruction.
            match unsafe { kr_poll(self.raw, &mut token, &mut status, &mut vendor, &mut read) } {
                0 => Ok(None),
                1 if status == 0 && matches!(read, 0 | 1) => Ok(Some((token, read == 1))),
                n => Err(io::Error::other(format!(
                    "RC completion failed poll={n} status={status} vendor={vendor} token={token}"
                ))),
            }
        });
        if result.is_err() {
            self.phase = Phase::Retiring;
        }
        result
    }
    pub fn close(&mut self) -> io::Result<()> {
        self.phase = Phase::Retiring;
        if !self.raw.is_null() {
            check(unsafe { kr_destroy(self.raw) })?;
            self.raw = null_mut();
        }
        Ok(())
    }
}
impl Drop for Queue {
    fn drop(&mut self) {
        if self.close().is_err() {
            std::mem::forget(self.port.clone());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn send_list() -> Vec<Piece> {
        let keys = [key(0, 4096, 1)];
        plan(&[(4, 8, 1); 600], &keys, &keys).unwrap()
    }
    #[test]
    fn completion_returns_only_signaled_credits() {
        let mut w = Window::new();
        let pieces = send_list();
        let mut tokens = Vec::new();
        assert_eq!(
            w.submit(false, &pieces, |chunk, t| {
                assert_eq!(chunk.len(), BATCH);
                tokens.push(t);
                Ok(())
            })
            .unwrap(),
            (512, 512)
        );
        assert_eq!(tokens, [64, 128, 192, 256, 320, 384, 448, 512]);
        assert_eq!(
            w.submit(false, &pieces, |_, _| unreachable!()).unwrap(),
            (0, 512)
        );
        let mut ack = [64, 128].into_iter();
        assert_eq!(
            w.poll(|| Ok(ack.next().map(|token| (token, false))))
                .unwrap(),
            128
        );
        assert_eq!(
            w.submit(false, &pieces[512..], |_, _| Ok(())).unwrap(),
            (88, 600)
        );
        assert!(w.poll(|| Ok(Some((128, false)))).is_err());
        assert!(w.poll(|| Ok(Some((601, false)))).is_err());
    }
    #[test]
    fn partial_post_and_stalled_cq_do_not_grant_credit() {
        let mut w = Window::new();
        let pieces = send_list();
        assert!(
            w.submit(false, &pieces, |_, t| if t > 64 {
                Err(io::Error::other("partial post"))
            } else {
                Ok(())
            })
            .is_err()
        );
        assert_eq!((w.posted, w.completed), (128, 0));
        w.progress -= STALL;
        assert_eq!(
            w.poll(|| Ok(None)).unwrap_err().kind(),
            io::ErrorKind::TimedOut
        );
        assert_eq!(w.completed, 0);
    }
    #[test]
    fn only_exact_signals_retire_mixed_and_partial_doorbells() {
        let mut w = Window::new();
        let pieces = send_list();
        w.submit(true, &pieces[..65], |_, _| Ok(())).unwrap();
        w.submit(false, &pieces[..3], |_, _| Ok(())).unwrap();
        for invalid in [(1, true), (65, true), (68, false), (64, false)] {
            assert!(w.poll(|| Ok(Some(invalid))).is_err());
            assert_eq!((w.completed, w.signals.len()), (0, 3));
        }
        let mut ack = [(64, true), (65, true), (68, false)].into_iter();
        assert_eq!(w.poll(|| Ok(ack.next())).unwrap(), 68);
        assert!(w.signals.is_empty());
        for _ in 0..2 {
            for _ in 0..DEPTH {
                w.submit(true, &pieces[..1], |_, _| Ok(())).unwrap();
            }
            let mut ack = (w.completed + 1..=w.posted).map(|t| (t, true));
            assert_eq!(w.poll(|| Ok(ack.next())).unwrap(), w.posted);
        }
    }

    #[test]
    fn gpu_failure_preserves_both_registration_paths() {
        let failure = |gpu, code| {
            registration_error(gpu, 8192, code, io::Error::from_raw_os_error(libc::EFAULT))
        };
        assert_eq!(failure(None, 0).raw_os_error(), Some(libc::EFAULT));
        let message = failure(Some(7), 801).to_string();
        assert!(message.contains("GPU 7") && message.contains("CUDA status 801"));
        assert!(message.contains(&io::Error::from_raw_os_error(libc::EFAULT).to_string()));
        assert!(
            failure(Some(2), -libc::ENOMEM)
                .to_string()
                .contains(&io::Error::from_raw_os_error(libc::ENOMEM).to_string())
        );
    }

    fn key(base: u64, len: u64, key: u32) -> Key {
        Key { base, len, key }
    }
    #[test]
    fn independent_mr_cuts_and_gaps() {
        let a = [key(10, 4, 1), key(14, 5, 2)];
        let b = [key(30, 6, 3), key(36, 2, 4)];
        let got = plan(&[(11, 30, 8)], &a, &b).unwrap();
        assert_eq!(
            got.iter()
                .map(|p| (p.lkey, p.rkey, p.length))
                .collect::<Vec<_>>(),
            [(1, 3, 3), (2, 3, 3), (2, 4, 2)]
        );
        assert!(plan(&[(11, 30, 9)], &a, &b).is_err());
        assert!(plan(&[(10, 31, 6)], &a, &[b[0], key(37, 2, 4)]).is_err());
        assert!(key(u64::MAX, 1, 0).end().is_err());
    }
}
