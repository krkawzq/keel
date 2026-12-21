//! `keel-runtime::Source` adapter driving [`crate::NodeMaster`] natively inside a
//! `keel-runtime` epoll event loop.

use std::io;
use std::os::fd::{AsRawFd, RawFd};
use std::time::Duration;

use keel_runtime::{Cx, FdKey, Flow, Interest, Registrar, Source};

use crate::NodeMaster;

#[derive(Default)]
struct ReplicaWatches {
    generation: Option<u64>,
    keys: Vec<FdKey>,
}

impl ReplicaWatches {
    fn clear(&mut self, reg: &mut Registrar<'_>) {
        self.generation = None;
        for key in self.keys.drain(..) {
            // Closing an old replica can already have removed its epoll entry.
            let _ = reg.deregister(key);
        }
    }

    fn replace(
        &mut self,
        reg: &mut Registrar<'_>,
        generation: u64,
        fds: impl IntoIterator<Item = RawFd>,
    ) -> io::Result<()> {
        // Reusing a descriptor number after close does not preserve the
        // kernel watch. Rebuild even when the set of numbers is unchanged.
        self.clear(reg);
        for fd in fds {
            self.keys.push(reg.register(fd, Interest::READABLE)?);
        }
        self.generation = Some(generation);
        Ok(())
    }
}

/// Poll-driven `keel-runtime::Source` wrapping a [`NodeMaster`].
///
/// Attaches the Node Master's `keel-link::Endpoint`, `KvMover`, and every `Replica`
/// wait descriptor to the runtime loop, installs the source's `Waker` on `StreamTable`
/// and `ChunkQueue`, and arms loop deadlines for stream flush timers and heartbeats.
pub struct NodeMasterSource {
    master: NodeMaster,
    fd_keys: Vec<FdKey>,
    replicas: ReplicaWatches,
}

impl NodeMasterSource {
    pub fn new(master: NodeMaster) -> Self {
        Self {
            master,
            fd_keys: Vec::new(),
            replicas: ReplicaWatches::default(),
        }
    }

    pub fn inner(&self) -> &NodeMaster {
        &self.master
    }

    pub fn inner_mut(&mut self) -> &mut NodeMaster {
        &mut self.master
    }

    pub fn into_inner(self) -> NodeMaster {
        self.master
    }
}

impl Source for NodeMasterSource {
    fn name(&self) -> &str {
        "keel-node-master"
    }

    fn attach(&mut self, reg: &mut Registrar<'_>) -> io::Result<()> {
        self.fd_keys.clear();

        let ep_fd = self.master.endpoint().wait_fd().as_raw_fd();
        self.fd_keys.push(reg.register(ep_fd, Interest::READABLE)?);

        let mover_fd = self.master.mover().wait_fd();
        self.fd_keys
            .push(reg.register(mover_fd, Interest::READABLE)?);

        self.replicas.replace(
            reg,
            self.master.replica_fds_generation(),
            self.master.replica_wait_fds(),
        )?;

        let waker = reg.waker();
        self.master.set_waker(Some(waker.clone()));
        waker.wake();
        Ok(())
    }

    fn drive(&mut self, cx: &mut Cx<'_>) -> Flow {
        let (_, more) = self.master.poll_until(cx.remaining_budget(), || {
            cx.consume(1);
            cx.should_yield()
        });
        let generation = self.master.replica_fds_generation();
        if self.master.kv_access_lost() {
            // Keep the control endpoint for shutdown and loss-report retries.
            // Fenced replicas no longer consume their device completion queues.
            if self.fd_keys.len() > 1 {
                self.master.set_waker(None);
                for key in self.fd_keys.drain(1..) {
                    let _ = cx.deregister(key);
                }
                self.replicas.clear(cx);
            }
        } else if self.replicas.generation != Some(generation) {
            let first_attempt = self.replicas.generation.is_some();
            if let Err(err) = self
                .replicas
                .replace(cx, generation, self.master.replica_wait_fds())
                && first_attempt
            {
                keel_observability::Event::new("node", "node.replica_watch_failed")
                    .num("generation", generation)
                    .text("error", &err.to_string())
                    .error()
                    .emit();
            }
        }
        if let Some(deadline) = self.master.next_deadline() {
            cx.set_deadline(deadline);
        } else {
            cx.clear_deadline();
        }
        if self.replicas.generation.is_none() && !self.master.kv_access_lost() {
            let retry = cx.now() + Duration::from_millis(10);
            cx.set_earlier_deadline(retry);
        }
        if more { Flow::Again } else { Flow::Idle }
    }

    fn detach(&mut self, reg: &mut Registrar<'_>) {
        self.master.set_waker(None);
        for key in self.fd_keys.drain(..) {
            let _ = reg.deregister(key);
        }
        self.replicas.clear(reg);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use keel_runtime::{LoopConfig, LoopId, Ready, Runtime};
    use std::io::Write;
    use std::os::unix::net::UnixStream;

    #[test]
    fn replacement_with_reused_fd_wakes_after_partial_registration_failure() {
        struct Probe {
            reader: UnixStream,
            writer: UnixStream,
            watches: ReplicaWatches,
        }
        impl Source for Probe {
            fn attach(&mut self, reg: &mut Registrar<'_>) -> io::Result<()> {
                let fd = self.reader.as_raw_fd();
                self.watches.replace(reg, 0, [fd])?;
                let (next, writer) = UnixStream::pair()?;
                // SAFETY: both sockets are exclusively owned here. dup3 atomically
                // replaces the watched descriptor with a different open file.
                if unsafe { libc::dup3(next.as_raw_fd(), fd, libc::O_CLOEXEC) } < 0 {
                    return Err(io::Error::last_os_error());
                }
                self.writer = writer;
                assert!(self.watches.replace(reg, 1, [fd, -1]).is_err());
                assert_eq!(self.watches.generation, None);
                self.watches.replace(reg, 1, [fd])?;
                reg.set_deadline(reg.now() + Duration::from_secs(3));
                self.writer.write_all(b"x")
            }

            fn drive(&mut self, cx: &mut Cx<'_>) -> Flow {
                if cx.is_ready(self.watches.keys[0]).contains(Ready::READABLE) {
                    return Flow::Done;
                }
                assert!(!cx.expired(), "no readiness for replacement descriptor");
                Flow::Idle
            }
        }

        let rt = Runtime::builder()
            .add_loop(LoopConfig::current("fd-replacement"))
            .build()
            .unwrap();
        let (reader, writer) = UnixStream::pair().unwrap();
        let handle = rt.loop_handle(LoopId(0)).attach(Probe {
            reader,
            writer,
            watches: ReplicaWatches::default(),
        });
        rt.block_on(LoopId(0), handle.finished()).unwrap().unwrap();
        rt.shutdown();
    }
}
