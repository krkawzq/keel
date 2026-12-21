//! Linux requires SO_REUSEPORT on every socket before bind.
use std::io;
use std::net::{SocketAddr, TcpListener};
use std::os::fd::{AsRawFd, FromRawFd};

pub(super) fn reuse_port(addr: SocketAddr) -> io::Result<TcpListener> {
    let family = if addr.is_ipv4() {
        libc::AF_INET
    } else {
        libc::AF_INET6
    };
    // SAFETY: all address and option pointers below refer to initialized values
    // of the supplied size. The listener owns the fd immediately after socket.
    unsafe {
        let fd = libc::socket(
            family,
            libc::SOCK_STREAM | libc::SOCK_CLOEXEC | libc::SOCK_NONBLOCK,
            0,
        );
        if fd < 0 {
            return Err(io::Error::last_os_error());
        }
        let socket = TcpListener::from_raw_fd(fd);
        for option in [libc::SO_REUSEADDR, libc::SO_REUSEPORT] {
            let one: libc::c_int = 1;
            if libc::setsockopt(
                fd,
                libc::SOL_SOCKET,
                option,
                (&raw const one).cast(),
                size_of_val(&one) as _,
            ) != 0
            {
                return Err(io::Error::last_os_error());
            }
        }
        let result = with_address(addr, |ptr, len| libc::bind(fd, ptr, len));
        if result != 0 || libc::listen(socket.as_raw_fd(), libc::SOMAXCONN) != 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(socket)
    }
}

pub(super) fn with_address(
    addr: SocketAddr,
    call: impl FnOnce(*const libc::sockaddr, libc::socklen_t) -> libc::c_int,
) -> libc::c_int {
    let family = if addr.is_ipv4() {
        libc::AF_INET
    } else {
        libc::AF_INET6
    };
    match addr {
        SocketAddr::V4(addr) => {
            let raw = libc::sockaddr_in {
                sin_family: family as _,
                sin_port: addr.port().to_be(),
                sin_addr: libc::in_addr {
                    s_addr: u32::from_ne_bytes(addr.ip().octets()),
                },
                sin_zero: [0; 8],
            };
            call((&raw const raw).cast(), size_of_val(&raw) as _)
        }
        SocketAddr::V6(addr) => {
            let raw = libc::sockaddr_in6 {
                sin6_family: family as _,
                sin6_port: addr.port().to_be(),
                sin6_flowinfo: addr.flowinfo().to_be(),
                sin6_addr: libc::in6_addr {
                    s6_addr: addr.ip().octets(),
                },
                sin6_scope_id: addr.scope_id(),
            };
            call((&raw const raw).cast(), size_of_val(&raw) as _)
        }
    }
}
