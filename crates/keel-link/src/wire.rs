use std::fs;
use std::io::{self, IoSlice};
use std::mem::{MaybeUninit, offset_of, size_of, zeroed};
use std::net::{SocketAddr, TcpListener};
use std::os::fd::{AsRawFd, FromRawFd, OwnedFd, RawFd};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::{FileTypeExt, MetadataExt};
use std::os::unix::net::UnixListener;
use std::path::{Path, PathBuf};
use std::time::Duration;

use crate::sys::check;
use crate::{Error, LinkAddr};

pub(crate) trait Wire: Send {
    fn as_raw_fd(&self) -> RawFd;
    fn read(&self, dst: &mut [MaybeUninit<u8>]) -> io::Result<usize>;
    fn readv(
        &self,
        body: &mut [MaybeUninit<u8>],
        tail: &mut [MaybeUninit<u8>],
    ) -> io::Result<usize>;
    fn writev(&self, slices: &[IoSlice<'_>]) -> io::Result<usize>;
    fn shutdown(&self);
    fn connect_error(&self) -> io::Result<()>;
}

pub(crate) struct Socket(OwnedFd);

impl Socket {
    #[inline]
    pub(crate) fn read_raw(&self, dst: &mut [MaybeUninit<u8>]) -> Result<usize, i32> {
        loop {
            // SAFETY: dst is writable for dst.len() bytes on a live socket.
            let n = unsafe { libc::read(self.as_raw_fd(), dst.as_mut_ptr().cast(), dst.len()) };
            if n >= 0 {
                return Ok(n as usize);
            }
            // SAFETY: errno is live thread-local storage, read immediately
            // after the failed syscall.
            let err = unsafe { *libc::__errno_location() };
            if err != libc::EINTR {
                return Err(err);
            }
        }
    }
}

impl Wire for Socket {
    fn as_raw_fd(&self) -> RawFd {
        self.0.as_raw_fd()
    }

    #[inline]
    fn read(&self, dst: &mut [MaybeUninit<u8>]) -> io::Result<usize> {
        self.read_raw(dst).map_err(io::Error::from_raw_os_error)
    }

    fn readv(
        &self,
        body: &mut [MaybeUninit<u8>],
        tail: &mut [MaybeUninit<u8>],
    ) -> io::Result<usize> {
        let slices = [
            libc::iovec {
                iov_base: body.as_mut_ptr().cast(),
                iov_len: body.len(),
            },
            libc::iovec {
                iov_base: tail.as_mut_ptr().cast(),
                iov_len: tail.len(),
            },
        ];
        loop {
            // SAFETY: both iovecs refer to disjoint writable slices for the syscall.
            let n = unsafe { libc::readv(self.as_raw_fd(), slices.as_ptr(), slices.len() as _) };
            if n >= 0 {
                return Ok(n as usize);
            }
            let err = io::Error::last_os_error();
            if err.kind() != io::ErrorKind::Interrupted {
                return Err(err);
            }
        }
    }

    fn writev(&self, slices: &[IoSlice<'_>]) -> io::Result<usize> {
        let fd = self.as_raw_fd();
        let send = || {
            if let [buf] = slices {
                // SAFETY: the initialized slice remains live for the syscall.
                unsafe { libc::send(fd, buf.as_ptr().cast(), buf.len(), libc::MSG_NOSIGNAL) }
            } else {
                // IoSlice is ABI-compatible with iovec on Unix.
                let mut msg: libc::msghdr = unsafe { zeroed() };
                msg.msg_iov = slices.as_ptr().cast_mut().cast();
                msg.msg_iovlen = slices.len();
                // SAFETY: msg and its iovecs borrow live byte slices for the syscall.
                unsafe { libc::sendmsg(fd, &msg, libc::MSG_NOSIGNAL) }
            }
        };
        loop {
            let n = send();
            if n >= 0 {
                return Ok(n as usize);
            }
            let err = io::Error::last_os_error();
            if err.kind() != io::ErrorKind::Interrupted {
                return Err(err);
            }
        }
    }

    fn shutdown(&self) {
        // SAFETY: self owns a socket.
        unsafe { libc::shutdown(self.as_raw_fd(), libc::SHUT_RDWR) };
    }

    fn connect_error(&self) -> io::Result<()> {
        let mut value = 0i32;
        let mut len = size_of::<i32>() as libc::socklen_t;
        // SAFETY: value is an out pointer of the specified size.
        check(unsafe {
            libc::getsockopt(
                self.as_raw_fd(),
                libc::SOL_SOCKET,
                libc::SO_ERROR,
                (&mut value as *mut i32).cast(),
                &mut len,
            )
        })?;
        if value == 0 {
            Ok(())
        } else {
            Err(io::Error::from_raw_os_error(value))
        }
    }
}

fn tune_tcp(fd: RawFd, timeout: Duration) -> io::Result<()> {
    let set = |opt, v: i32| {
        // SAFETY: v is a live integer matching the option ABI.
        check(unsafe {
            libc::setsockopt(
                fd,
                libc::IPPROTO_TCP,
                opt,
                (&v as *const i32).cast(),
                size_of::<i32>() as libc::socklen_t,
            )
        })
        .map(drop)
    };
    set(libc::TCP_NODELAY, 1)?;
    set(
        libc::TCP_USER_TIMEOUT,
        timeout.as_millis().clamp(1, i32::MAX as u128) as i32,
    )
}

impl Socket {
    #[cfg(test)]
    pub(crate) fn pair() -> io::Result<(Self, std::os::unix::net::UnixStream)> {
        let (socket, peer) = std::os::unix::net::UnixStream::pair()?;
        socket.set_nonblocking(true)?;
        Ok((Self(socket.into()), peer))
    }

    pub(crate) fn connect(addr: &LinkAddr, timeout: Duration) -> io::Result<(Self, bool)> {
        let family = match addr {
            LinkAddr::Tcp(SocketAddr::V4(_)) => libc::AF_INET,
            LinkAddr::Tcp(SocketAddr::V6(_)) => libc::AF_INET6,
            LinkAddr::Unix(_) => libc::AF_UNIX,
        };
        // SAFETY: successful creation returns a uniquely owned socket.
        let fd = check(unsafe {
            libc::socket(
                family,
                libc::SOCK_STREAM | libc::SOCK_CLOEXEC | libc::SOCK_NONBLOCK,
                0,
            )
        })?;
        let sock = Self(unsafe { OwnedFd::from_raw_fd(fd) });
        if family != libc::AF_UNIX {
            tune_tcp(fd, timeout)?;
        }
        let rc = match addr {
            LinkAddr::Tcp(SocketAddr::V4(addr)) => {
                let raw = libc::sockaddr_in {
                    sin_family: libc::AF_INET as libc::sa_family_t,
                    sin_port: addr.port().to_be(),
                    sin_addr: libc::in_addr {
                        s_addr: u32::from_ne_bytes(addr.ip().octets()),
                    },
                    sin_zero: [0; 8],
                };
                connect(fd, &raw, size_of::<libc::sockaddr_in>())
            }
            LinkAddr::Tcp(SocketAddr::V6(addr)) => {
                let raw = libc::sockaddr_in6 {
                    sin6_family: libc::AF_INET6 as libc::sa_family_t,
                    sin6_port: addr.port().to_be(),
                    sin6_flowinfo: addr.flowinfo().to_be(),
                    sin6_scope_id: addr.scope_id(),
                    sin6_addr: libc::in6_addr {
                        s6_addr: addr.ip().octets(),
                    },
                };
                connect(fd, &raw, size_of::<libc::sockaddr_in6>())
            }
            LinkAddr::Unix(path) => {
                let (raw, len) = unix_addr(path)?;
                connect(fd, &raw, len)
            }
        };
        match rc {
            Ok(_) => Ok((sock, true)),
            Err(err)
                if matches!(
                    err.raw_os_error(),
                    Some(libc::EINPROGRESS | libc::EALREADY | libc::EINTR)
                ) =>
            {
                Ok((sock, false))
            }
            Err(err) => Err(err),
        }
    }
}

fn connect<T>(fd: RawFd, addr: &T, len: usize) -> io::Result<i32> {
    debug_assert!(len <= size_of::<T>());
    // SAFETY: addr points to an initialized socket address of up to len bytes.
    check(unsafe { libc::connect(fd, std::ptr::from_ref(addr).cast(), len as libc::socklen_t) })
}

fn unix_addr(path: &Path) -> io::Result<(libc::sockaddr_un, usize)> {
    let path = path.as_os_str().as_bytes();
    // SAFETY: sockaddr_un is valid with all fields initialized to zero.
    let mut addr: libc::sockaddr_un = unsafe { zeroed() };
    if path.is_empty() || path.len() >= addr.sun_path.len() || path.contains(&0) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "invalid Unix socket path",
        ));
    }
    addr.sun_family = libc::AF_UNIX as libc::sa_family_t;
    for (dest, src) in addr.sun_path.iter_mut().zip(path) {
        *dest = *src as libc::c_char;
    }
    Ok((
        addr,
        offset_of!(libc::sockaddr_un, sun_path) + path.len() + 1,
    ))
}

pub(crate) enum Listener {
    Tcp(TcpListener),
    Unix {
        socket: UnixListener,
        _path: SocketPath,
    },
}

pub(crate) struct SocketPath {
    path: PathBuf,
    dev: u64,
    ino: u64,
}

impl SocketPath {
    fn is_current(&self) -> bool {
        fs::symlink_metadata(&self.path)
            .is_ok_and(|m| m.file_type().is_socket() && m.dev() == self.dev && m.ino() == self.ino)
    }
}

impl Drop for SocketPath {
    fn drop(&mut self) {
        if self.is_current() {
            let _ = fs::remove_file(&self.path);
        }
    }
}

impl Listener {
    pub(crate) fn bind(addr: &LinkAddr) -> Result<(Self, LinkAddr), Error> {
        match addr {
            LinkAddr::Tcp(addr) => {
                let listener = TcpListener::bind(addr).map_err(bind_error)?;
                listener.set_nonblocking(true)?;
                let addr = LinkAddr::Tcp(listener.local_addr()?);
                Ok((Self::Tcp(listener), addr))
            }
            LinkAddr::Unix(path) => {
                let absolute = std::path::absolute(path)?;
                let socket = match UnixListener::bind(&absolute) {
                    Ok(listener) => listener,
                    Err(e) if e.kind() == io::ErrorKind::AddrInUse => {
                        let meta = fs::symlink_metadata(&absolute)?;
                        if !meta.file_type().is_socket() {
                            return Err(Error::AddrInUse);
                        }
                        match Socket::connect(&LinkAddr::Unix(absolute.clone()), Duration::ZERO) {
                            Err(e) if e.raw_os_error() == Some(libc::ECONNREFUSED) => {
                                let current = fs::symlink_metadata(&absolute)?;
                                if current.dev() != meta.dev() || current.ino() != meta.ino() {
                                    return Err(Error::AddrInUse);
                                }
                                fs::remove_file(&absolute)?;
                            }
                            _ => return Err(Error::AddrInUse),
                        }
                        UnixListener::bind(&absolute).map_err(bind_error)?
                    }
                    Err(e) => return Err(e.into()),
                };
                let meta = fs::symlink_metadata(&absolute)?;
                let path = SocketPath {
                    path: absolute.clone(),
                    dev: meta.dev(),
                    ino: meta.ino(),
                };
                socket.set_nonblocking(true)?;
                Ok((
                    Self::Unix {
                        socket,
                        _path: path,
                    },
                    LinkAddr::Unix(absolute),
                ))
            }
        }
    }

    pub(crate) fn fd(&self) -> RawFd {
        match self {
            Self::Tcp(socket) => socket.as_raw_fd(),
            Self::Unix { socket, .. } => socket.as_raw_fd(),
        }
    }

    pub(crate) fn accept(&self, timeout: Duration) -> io::Result<Socket> {
        let mut addr = MaybeUninit::<libc::sockaddr_storage>::uninit();
        let mut len = size_of::<libc::sockaddr_storage>() as libc::socklen_t;
        // SAFETY: addr and len are valid writable out parameters.
        let fd = check(unsafe {
            libc::accept4(
                self.fd(),
                addr.as_mut_ptr().cast(),
                &mut len,
                libc::SOCK_NONBLOCK | libc::SOCK_CLOEXEC,
            )
        })?;
        let socket = Socket(unsafe { OwnedFd::from_raw_fd(fd) });
        if matches!(self, Self::Tcp(_)) {
            tune_tcp(fd, timeout)?;
        }
        Ok(socket)
    }
}

fn bind_error(error: io::Error) -> Error {
    if error.kind() == io::ErrorKind::AddrInUse {
        Error::AddrInUse
    } else {
        error.into()
    }
}
