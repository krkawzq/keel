//! Host memory shared with another process through a memfd passed over a
//! Unix socket. The child is this test binary, re-run on the ignored test
//! `shared_child`.

mod common;

use std::os::fd::AsRawFd;
use std::os::unix::net::{UnixListener, UnixStream};
use std::os::unix::process::CommandExt;
use std::process::Command;

use common::*;
use keel_transport::fdpass::{recv_fds, send_fds};
use keel_transport::*;

const LEN: u64 = 8 << 20;
const SOCKET_ENV: &str = "KEEL_SHARED_SOCKET";

#[test]
fn helper_forks_exclude_private_host_pages_and_preserve_shared_mappings() {
    let f = fabric("fork");
    let private = f.alloc_host(LEN, HostOpts::default()).unwrap();
    let shared = f
        .alloc_host(
            LEN,
            HostOpts {
                shareable: true,
                ..HostOpts::default()
            },
        )
        .unwrap();
    let imported = f
        .import_host(f.share_host(&shared).unwrap(), LEN, HostOpts::default())
        .unwrap();
    bytes(&private)[0] = 42;
    let excluded = private.host_ptr().unwrap() as usize;
    let inherited = [
        shared.host_ptr().unwrap() as usize,
        imported.host_ptr().unwrap() as usize,
    ];

    // Inspect the child before exec replaces its address space, including a
    // replacement helper launched while the same host pools are still live.
    for _ in 0..2 {
        let mut cmd = Command::new("/bin/true");
        // SAFETY: Only query page-aligned addresses with the Linux mincore
        // syscall and a one-page result buffer. No child allocation or locks.
        unsafe {
            cmd.pre_exec(move || {
                let mut state = 0;
                if libc::mincore(excluded as *mut _, 1, &mut state) == 0 {
                    return Err(std::io::Error::from_raw_os_error(libc::EEXIST));
                }
                let err = std::io::Error::last_os_error();
                if err.raw_os_error() != Some(libc::ENOMEM) {
                    return Err(err);
                }
                for addr in inherited {
                    if libc::mincore(addr as *mut _, 1, &mut state) != 0 {
                        return Err(std::io::Error::last_os_error());
                    }
                }
                Ok(())
            });
        }
        assert!(cmd.status().unwrap().success());
        assert_eq!(bytes(&private)[0], 42);
    }
}

#[test]
fn shared_memory_crosses_processes() {
    let f = fabric("share-parent");
    let region = f
        .alloc_host(
            LEN,
            HostOpts {
                shareable: true,
                ..HostOpts::default()
            },
        )
        .unwrap();
    let RegionInfo::Host {
        shareable: true,
        locked: true,
        ..
    } = region.info()
    else {
        panic!("{:?}", region.info())
    };
    Rng::new(30).fill(&mut bytes(&region)[..(LEN / 2) as usize]);

    // Socket paths are limited to 108 bytes; the scratch directory may be deeper.
    let path = std::env::temp_dir().join(format!("keel-share-{}.sock", std::process::id()));
    let _ = std::fs::remove_file(&path);
    let listener = UnixListener::bind(&path).unwrap();
    let mut child = Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "shared_child",
            "--ignored",
            "--nocapture",
            "--test-threads=1",
        ])
        .env(SOCKET_ENV, &path)
        .spawn()
        .unwrap();
    let (sock, _) = listener.accept().unwrap();
    let _ = std::fs::remove_file(&path);
    let fd = f.share_host(&region).unwrap();
    send_fds(&sock, &LEN.to_le_bytes(), &[fd.as_raw_fd()]).unwrap();
    drop(fd);
    let mut ack = [0u8; 1];
    let (n, _) = recv_fds(&sock, &mut ack).unwrap();
    assert_eq!((n, ack[0]), (1, 1), "child reported a mismatch");
    assert!(child.wait().unwrap().success());

    // The child wrote the second half with its own fabric.
    let mut expect = vec![0u8; (LEN / 2) as usize];
    Rng::new(31).fill(&mut expect);
    assert!(bytes(&region)[(LEN / 2) as usize..] == expect[..]);
}

#[test]
#[ignore = "run by shared_memory_crosses_processes in a child process"]
fn shared_child() {
    let Some(path) = std::env::var_os(SOCKET_ENV) else {
        return;
    };
    let sock = UnixStream::connect(path).unwrap();
    let mut buf = [0u8; 8];
    let (n, mut fds) = recv_fds(&sock, &mut buf).unwrap();
    assert_eq!((n, fds.len()), (8, 1));
    let len = u64::from_le_bytes(buf);
    let f = fabric("share-child");
    let shared = f
        .import_host(fds.pop().unwrap(), len, HostOpts::default())
        .unwrap();
    let mut expect = vec![0u8; (len / 2) as usize];
    Rng::new(30).fill(&mut expect);

    // Read the parent's half through the transport, write ours the same way.
    let mine = f.alloc_host(len / 2, HostOpts::default()).unwrap();
    assert_ok(&run(
        &f,
        single(Loc::span(&shared, 0, len / 2), Loc::span(&mine, 0, len / 2)),
    ));
    let same = bytes(&mine) == expect.as_slice();
    Rng::new(31).fill(bytes(&mine));
    assert_ok(&run(
        &f,
        single(
            Loc::span(&mine, 0, len / 2),
            Loc::span(&shared, len / 2, len / 2),
        ),
    ));
    // The imported region can be shared again.
    assert!(f.share_host(&shared).is_ok());
    send_fds(&sock, &[same as u8], &[]).unwrap();
}

#[test]
fn unix_copy_distinguishes_prefix_views_of_one_memfd() {
    let path = std::env::temp_dir().join(format!("keel-views-{}.sock", std::process::id()));
    let mut cfg = config("views-server");
    cfg.control = Some(ControlConfig {
        unix: Some(path.clone()),
        ..Default::default()
    });
    let server = Fabric::new(cfg).unwrap();
    let client = fabric("views-client");
    let peer = client.connect(&PeerAddr::Unix(path)).unwrap();
    let mem = server.alloc_host(8192, HostOpts::default()).unwrap();
    let remote = client
        .import(&peer, &server.export_local(&mem).unwrap())
        .unwrap();
    let local = client
        .alloc_host(
            8192,
            HostOpts {
                shareable: true,
                ..Default::default()
            },
        )
        .unwrap();
    assert!(server.share_host(&local).is_err());
    bytes(&local)[..4096].fill(10);
    bytes(&local)[4096..].fill(20);
    let ts = vec![
        Transfer::new(
            Loc::span(local.slice(0, 4096).unwrap(), 0, 4096),
            Loc::span(&remote, 0, 4096),
        ),
        Transfer::new(
            Loc::span(&local, 4096, 4096),
            Loc::span(&remote, 4096, 4096),
        ),
    ];
    assert_ok(&run(&client, Batch::new(vec![Op::remote_copy(peer, ts)])));
    // The assertion accesses the server's raw allocation in the same process.
    assert!(server.wait_idle(std::time::Duration::from_secs(5)));
    assert_eq!(bytes(&mem), bytes(&local));
}

#[test]
fn unix_listener_preserves_active_and_replaced_paths() {
    let path = std::env::temp_dir().join(format!("keel-bound-{}.sock", std::process::id()));
    let mut cfg = config("unix-owner");
    cfg.control = Some(ControlConfig {
        unix: Some(path.clone()),
        ..Default::default()
    });
    drop(UnixListener::bind(&path).unwrap());
    let server = Fabric::new(cfg.clone()).unwrap();
    cfg.name.push_str("-other");
    assert!(Fabric::new(cfg).is_err());
    let client = fabric("unix-client");
    let peer = client.connect(&PeerAddr::Unix(path.clone())).unwrap();
    assert_eq!(peer.name(), server.name());
    std::fs::remove_file(&path).unwrap();
    std::fs::write(&path, b"replacement").unwrap();
    drop(server);
    assert_eq!(std::fs::read(&path).unwrap(), b"replacement");
    std::fs::remove_file(&path).unwrap();
}
