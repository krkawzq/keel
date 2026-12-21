//! Each control connection owns its RC queues. Connection replacement never
//! changes the keys or queues of another connection, even to the same node.
mod rail;
pub(crate) use keel_rdma::topology as topo;
#[cfg(feature = "rdma-mock")]
pub(crate) mod mock;

use super::{Backend, Side, Step, mapped_pieces};
use crate::config::RdmaConfig;
use crate::fabric::{DeviceRegistrationFailure, ImportedVramRegistration, NicCaps, RdmaCaps};
use crate::metrics::{self, Metrics};
use crate::region::{Link, Owner, RegionKind};
use crate::threads::Threads;
use crate::wire::{NetHello, RailHello};
use crate::{Error, Result};
use keel_rdma::{Address, Key, Queue, Registration};
use parking_lot::Mutex;
use rail::{Job, Pair, Rail, RailEnv};
use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

/// Upper bound on a peer's first repair delay. Repeated failures back off
/// exponentially up to eight times this bound until a data transfer succeeds.
pub const REPAIR_AFTER: Duration = Duration::from_secs(5);

const REGISTRATION_FAILURES: usize = 32;

/// Memory kind of a registration or descriptor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mem {
    Dram,
    /// GPU memory of the given ordinal.
    Vram(u32),
}

fn io(e: std::io::Error) -> Error {
    Error::os("verbs", e)
}

type Keys = Vec<Arc<[Key]>>;

/// Rail choice is independent of the logical view. All rails must name
/// exactly the same mapped segments even though the keys are port-local.
fn decode_keys(md: &[Vec<u8>]) -> Result<Keys> {
    use serde::Deserialize;
    let mut keys = Keys::with_capacity(md.len());
    for bytes in md {
        let mut reader = std::io::Cursor::new(bytes);
        let ranges = Vec::<Key>::deserialize(&mut rmp_serde::Deserializer::new(&mut reader))
            .map_err(|e| Error::invalid(e.to_string()))?;
        if reader.position() != bytes.len() as u64 || ranges.is_empty() {
            return Err(Error::invalid("invalid RDMA key list"));
        }
        let mut end = 0;
        for range in &ranges {
            if range.base < end || range.base == 0 {
                return Err(Error::invalid("invalid RDMA key address"));
            }
            end = range.end().map_err(|e| Error::invalid(e.to_string()))?;
        }
        if let Some(first) = keys.first()
            && (first.len() != ranges.len()
                || first
                    .iter()
                    .zip(&ranges)
                    .any(|(a, b)| a.base != b.base || a.len != b.len))
        {
            return Err(Error::invalid(
                "inconsistent RDMA segment geometry across rails",
            ));
        }
        keys.push(Arc::from(ranges));
    }
    Ok(keys)
}

#[test]
fn key_geometry_is_stable_across_rails() {
    let key = |base, len, key| Key { base, len, key };
    let encode = |xs: &[Key]| rmp_serde::to_vec(xs).unwrap();
    let ok = encode(&[key(32, 32, 1), key(128, 32, 3)]);
    let second = encode(&[key(32, 32, 2), key(128, 32, 4)]);
    assert!(decode_keys(&[ok.clone(), second]).is_ok());
    for bad in [
        encode(&[]),
        encode(&[key(32, 32, 4)]),
        encode(&[key(32, 32, 1), key(63, 32, 3)]),
        encode(&[key(32, 32, 1), key(127, 32, 3)]),
        encode(&[key(u64::MAX, 2, 1)]),
        [ok.clone(), vec![0]].concat(),
    ] {
        assert!(decode_keys(&[ok.clone(), bad]).is_err());
    }
}

pub(crate) struct NetPeer {
    name: String,
    alive: AtomicBool,
    rails: Vec<Arc<Rail>>,
    hello: NetHello,
    pairs: Vec<Option<Arc<Pair>>>,
    remote_index: Vec<usize>,
    // The initiator alone posts work. The passive half has no local sends.
    inbound: Mutex<HashMap<u32, Inbound>>,
    regions: Mutex<HashMap<u64, Keys>>,
}

struct Inbound {
    rail: Arc<Rail>,
    queue: Queue,
}
impl Inbound {
    /// A passive QP can still receive one-sided access until destruction
    /// succeeds. Never acknowledge replacement if its retirement failed.
    fn retire(mut self) -> Result<()> {
        if let Err(e) = self.queue.close() {
            self.rail.retire(&e.to_string());
            std::mem::forget(self.queue);
            return Err(io(e));
        }
        Ok(())
    }
}

impl NetPeer {
    pub fn alive(&self) -> bool {
        self.alive.load(Ordering::Acquire)
    }

    pub fn accept(&self, source: u32, target: u32, address: Address) -> Result<Address> {
        let src = self
            .hello
            .rails
            .get(source as usize)
            .ok_or_else(|| Error::invalid("unknown initiator rail"))?;
        let rail = self
            .rails
            .get(target as usize)
            .filter(|r| r.enabled())
            .ok_or_else(|| Error::invalid("inactive target rail"))?;
        let port = rail
            .port
            .as_ref()
            .filter(|p| !src.simulated && p.ethernet() == src.ethernet)
            .ok_or_else(|| Error::invalid("incompatible RDMA port"))?;
        if !self.alive() {
            return Err(Error::PeerUnreachable(self.name.clone()));
        }
        let mut q = Inbound {
            rail: rail.clone(),
            queue: port.queue().map_err(io)?,
        };
        if let Err(e) = q.queue.connect(address) {
            if q.retire().is_err() {
                self.alive.store(false, Ordering::Release);
            }
            return Err(io(e));
        }
        let reply = q.queue.address();
        let old = {
            let mut inbound = self.inbound.lock();
            if !self.alive() || !rail.enabled() {
                drop(inbound);
                if q.retire().is_err() {
                    self.alive.store(false, Ordering::Release);
                }
                return Err(Error::PeerUnreachable(self.name.clone()));
            }
            inbound.insert(source, q)
        };
        if let Some(old) = old
            && let Err(e) = old.retire()
        {
            self.alive.store(false, Ordering::Release);
            return Err(e);
        }
        if !self.alive() {
            return Err(Error::PeerUnreachable(self.name.clone()));
        }
        Ok(reply)
    }
    pub fn revoke_region(&self, id: u64) {
        self.regions.lock().remove(&id);
    }
    pub fn forget_region(&self, id: u64) {
        self.revoke_region(id)
    }
}

struct Binding {
    rail: Arc<Rail>,
    registered: Vec<Registration>,
    local: Arc<[Key]>,
    remote: Arc<[Key]>,
    backing: Option<Owner>,
}
impl Binding {
    fn release(&mut self) -> bool {
        let mut success = true;
        for mut mr in self.registered.drain(..) {
            if let Err(error) = mr.deregister() {
                self.rail.retire(&error.to_string());
                std::mem::forget(self.backing.take());
                std::mem::forget(mr);
                success = false;
            }
        }
        success
    }
}
impl Drop for Binding {
    fn drop(&mut self) {
        self.release();
    }
}
pub(crate) struct Reg(Vec<Binding>);
impl Reg {
    pub fn deregister(&mut self) -> bool {
        let mut ok = true;
        for b in &mut self.0 {
            ok &= b.release();
        }
        ok
    }
}

pub(crate) type GpuPlaces = Vec<(Option<PathBuf>, Option<u16>)>;

struct DeviceRegistrations {
    imported: Vec<ImportedVramRegistration>,
    failures: VecDeque<DeviceRegistrationFailure>,
}

pub(crate) struct Rdma {
    provider: String,
    rails: Vec<Arc<Rail>>,
    nics: Vec<NicCaps>,
    /// Kernel mechanism for GPUDirect RDMA, when present.
    gpudirect: Option<String>,
    /// Register device memory for direct RDMA (configured and probed).
    direct: bool,
    device_registrations: Mutex<DeviceRegistrations>,
    metrics: Arc<Metrics>,
    /// Per local GPU, the rails closest to it.
    gpu_rails: Vec<Vec<u32>>,
    statics: Mutex<Vec<Reg>>,
}
impl Rdma {
    pub fn start(
        cfg: &RdmaConfig,
        gpus: &GpuPlaces,
        threads: Arc<Threads>,
        limit: Option<u64>,
        metrics: Arc<Metrics>,
    ) -> Result<Arc<Self>> {
        if !cfg!(feature = "rdma") {
            return Err(Error::Unsupported("built without rdma".into()));
        }
        let found = topo::nics();
        let names = topo::rails(&cfg.nics, &found);
        if names.is_empty() {
            return Err(Error::Unsupported("no active RDMA ports".into()));
        }
        let simulated = names.iter().any(|name| topo::simulated(name));
        if !simulated && !keel_rdma::NATIVE {
            return Err(Error::Unsupported(
                "native verbs unavailable at build time".into(),
            ));
        }
        if simulated
            && (!cfg!(feature = "rdma-mock") || !names.iter().all(|name| topo::simulated(name)))
        {
            return Err(Error::Unsupported(
                "mock ports need rdma-mock and cannot mix with verbs".into(),
            ));
        }
        let env = RailEnv {
            threads,
            limit,
            metrics: metrics.clone(),
            inflight: cfg.inflight_per_rail,
        };
        let mut rails = Vec::new();
        let mut nics = Vec::new();
        let mut down = Vec::new();
        for name in names {
            let info = found.iter().find(|n| n.name == name);
            let gid = cfg
                .gid_index
                .or_else(|| topo::gid_index(&name))
                .unwrap_or(0);
            match Rail::new(rails.len(), &name, gid, info.and_then(|n| n.numa), &env) {
                Ok(r) => {
                    rails.push(r);
                    nics.push(info);
                }
                Err(e) => down.push(format!("{name}: {e}")),
            }
        }
        if rails.is_empty() || (!down.is_empty() && cfg.nics.iter().any(|n| n != "auto")) {
            for r in rails {
                r.close();
            }
            return Err(Error::Unsupported(down.join("; ")));
        }
        let gpu_rails = topo::gpu_rails(gpus, &nics);
        let gpudirect = (!simulated).then(topo::gpudirect).flatten();
        let direct = cfg.gpudirect && gpudirect.is_some() && !gpus.is_empty();
        let caps = rails
            .iter()
            .zip(&nics)
            .enumerate()
            .map(|(i, (r, n))| NicCaps {
                name: r.nic.clone(),
                gbps: n.map_or(0.0, |n| n.gbps),
                link_layer: n.map_or_else(String::new, |n| n.link_layer.clone()),
                gpus: (0..gpu_rails.len() as u32)
                    .filter(|&g| gpu_rails[g as usize].contains(&(i as u32)))
                    .collect(),
                numa: r.numa,
            })
            .collect();
        Ok(Arc::new(Rdma {
            provider: if simulated {
                "mock".into()
            } else {
                "libibverbs".into()
            },
            rails,
            nics: caps,
            gpudirect,
            direct,
            device_registrations: Mutex::new(DeviceRegistrations {
                imported: vec![ImportedVramRegistration::Untested; gpus.len()],
                failures: VecDeque::new(),
            }),
            metrics,
            gpu_rails,
            statics: Mutex::new(Vec::new()),
        }))
    }

    pub fn caps(&self) -> RdmaCaps {
        let mut nics = self.nics.clone();
        for (n, r) in nics.iter_mut().zip(&self.rails) {
            if !r.enabled() {
                n.gbps = 0.0;
            }
        }
        let registrations = self.device_registrations.lock();
        RdmaCaps {
            provider: self.provider.clone(),
            nics,
            enabled: self.rails.iter().map(|r| r.enabled()).collect(),
            gpudirect_rdma: self.direct,
            gpudirect: self.gpudirect.clone(),
            imported_vram: registrations.imported.clone(),
            registration_failures: registrations.failures.iter().cloned().collect(),
        }
    }

    pub fn rail_count(&self) -> usize {
        self.rails.iter().filter(|r| r.enabled()).count().max(1)
    }

    /// Whether device memory is registered for direct RDMA.
    pub fn direct(&self) -> bool {
        self.direct
    }

    /// Turns a NIC's rail on or off for new transfers.
    pub fn set_enabled(&self, nic: &str, on: bool) -> Result<()> {
        let mut hit = false;
        for r in self.rails.iter().filter(|r| r.nic == nic) {
            r.set_enabled(on)?;
            hit = true;
        }
        if hit {
            Ok(())
        } else {
            Err(Error::invalid(format!("no rail on NIC {nic:?}")))
        }
    }

    #[cfg(all(test, feature = "rdma-mock"))]
    pub fn fail_fence(&self) {
        self.rails[0].fail_fence.store(true, Ordering::Release);
    }

    #[cfg(all(test, feature = "rdma-mock"))]
    pub fn fail_write(&self) {
        self.rails[0].fail_write.store(true, Ordering::Release);
    }

    pub fn break_rail(&self, nic: &str) {
        for r in self.rails.iter().filter(|r| r.nic == nic) {
            r.inject.store(true, Ordering::Release);
        }
    }
    pub fn register(&self, mem: Mem, addr: u64, len: u64, backing: Option<Owner>) -> Result<Reg> {
        self.register_segments(mem, &[(addr, len)], None, backing)
    }
    pub(crate) fn register_segments(
        &self,
        mem: Mem,
        ranges: &[(u64, u64)],
        base: Option<&Reg>,
        backing: Option<Owner>,
    ) -> Result<Reg> {
        // The owner of a segmented view also owns its base registration.
        let bind = |rail: &Arc<Rail>| -> Result<Binding> {
            if rail.retired() {
                return Err(Error::Io(format!("{} retired", rail.nic)));
            }
            let mut b = Binding {
                rail: rail.clone(),
                registered: Vec::new(),
                local: Arc::default(),
                remote: Arc::default(),
                backing: backing.clone(),
            };
            let mut local = Vec::new();
            let mut remote = Vec::new();
            if let Some(base) = base {
                local.extend_from_slice(&base.0[rail.index].local);
                remote.extend_from_slice(&base.0[rail.index].remote);
            }
            for &(addr, len) in ranges {
                if let Some(port) = &rail.port {
                    // SAFETY: the owning Region or staging pool retains the mapping
                    // through deregistration, including partial registration rollback.
                    let mr = unsafe {
                        port.register(
                            addr,
                            len,
                            match mem {
                                Mem::Vram(gpu) => Some(gpu),
                                Mem::Dram => None,
                            },
                        )
                    }
                    .map_err(|e| Error::os(format!("register memory on {}", rail.nic), e))?;
                    local.push(mr.local());
                    remote.push(mr.remote());
                    b.registered.push(mr);
                } else {
                    let key = Key {
                        base: addr,
                        len,
                        key: 0,
                    };
                    key.end().map_err(io)?;
                    local.push(key);
                    remote.push(key);
                }
            }
            local.sort_unstable_by_key(|k| k.base);
            remote.sort_unstable_by_key(|k| k.base);
            b.local = local.into();
            b.remote = remote.into();
            Ok(b)
        };
        if self.rails.len() == 1 {
            return Ok(Reg(vec![bind(&self.rails[0])?]));
        }
        std::thread::scope(|scope| {
            let handles: Vec<_> = self
                .rails
                .iter()
                .map(|rail| std::thread::Builder::new().spawn_scoped(scope, || bind(rail)))
                .collect();
            let results: Vec<_> = handles
                .into_iter()
                .map(|h| {
                    h.map_err(io).and_then(|h| {
                        h.join().unwrap_or_else(|_| {
                            Err(Error::Io("registration worker panicked".into()))
                        })
                    })
                })
                .collect();
            results.into_iter().collect::<Result<Vec<_>>>().map(Reg)
        })
    }
    /// Registers VRAM and records the result independently of the mapping's lifetime.
    pub fn register_device(
        &self,
        gpu: u32,
        addr: u64,
        len: u64,
        imported: bool,
        backing: Option<Owner>,
    ) -> Result<Reg> {
        let result = self.register(Mem::Vram(gpu), addr, len, backing);
        let mut registrations = self.device_registrations.lock();
        if imported {
            registrations.imported[gpu as usize] =
                ImportedVramRegistration::from_registered(result.is_ok());
        }
        if let Err(e) = &result {
            metrics::add(&self.metrics.net_register_failed, 1);
            if registrations.failures.len() == REGISTRATION_FAILURES {
                registrations.failures.pop_front();
            }
            registrations.failures.push_back(DeviceRegistrationFailure {
                gpu,
                imported,
                reason: e.to_string(),
            });
        }
        result
    }

    /// Registers fabric-owned memory for the life of the backend.
    pub fn register_static(&self, addr: u64, len: u64, backing: Owner) -> Result<()> {
        let reg = self.register(Mem::Dram, addr, len, Some(backing))?;
        self.statics.lock().push(reg);
        Ok(())
    }

    pub fn hello(&self) -> Result<NetHello> {
        Ok(NetHello {
            rails: self
                .rails
                .iter()
                .map(|r| RailHello {
                    nic: r.nic.clone(),
                    ethernet: r.port.as_ref().is_some_and(|p| p.ethernet()),
                    simulated: r.port.is_none(),
                })
                .collect(),
            gpu_rails: self.gpu_rails.clone(),
        })
    }
    pub fn attach(&self, peer: &str, h: &NetHello) -> Result<Arc<NetPeer>> {
        let mut pairs = Vec::new();
        let mut remote_index = Vec::new();
        for (i, r) in self.rails.iter().enumerate() {
            let compatible = |v: &RailHello| {
                v.simulated == r.port.is_none()
                    && v.ethernet == r.port.as_ref().is_some_and(|p| p.ethernet())
            };
            let j = h
                .rails
                .iter()
                .position(|v| v.nic == r.nic && compatible(v))
                .or_else(|| {
                    (0..h.rails.len())
                        .map(|k| (k + i) % h.rails.len())
                        .find(|&k| compatible(&h.rails[k]))
                });
            remote_index.push(j.unwrap_or(0));
            pairs.push(j.map(|target| Arc::new(Pair::new(target))));
        }
        if pairs.iter().all(Option::is_none) {
            return Err(Error::Unsupported(format!(
                "no compatible RDMA ports to {peer}"
            )));
        }
        Ok(Arc::new(NetPeer {
            name: peer.to_owned(),
            alive: AtomicBool::new(true),
            rails: self.rails.clone(),
            hello: h.clone(),
            pairs,
            remote_index,
            inbound: Mutex::default(),
            regions: Mutex::default(),
        }))
    }
    pub fn detach(&self, np: &NetPeer) {
        np.alive.store(false, Ordering::Release);
        let inbound = std::mem::take(&mut *np.inbound.lock());
        let regions = std::mem::take(&mut *np.regions.lock());
        drop(regions);
        for q in inbound.into_values() {
            let _ = q.retire();
        }
        for (rail, pair) in np.rails.iter().zip(&np.pairs) {
            if let Some(pair) = pair
                && !pair.disconnect()
            {
                rail.retire("QP destruction failed during disconnect");
            }
        }
    }
    pub fn region_md(&self, reg: &Reg) -> Result<Vec<Vec<u8>>> {
        reg.0
            .iter()
            .map(|b| rmp_serde::to_vec(&*b.remote).map_err(|e| Error::Io(e.to_string())))
            .collect()
    }
    pub fn load_region_md(&self, np: &NetPeer, id: u64, md: &[Vec<u8>]) -> Result<()> {
        if md.len() != np.hello.rails.len() {
            return Err(Error::invalid("wrong RDMA rail count"));
        }
        let keys = decode_keys(md)?;
        let mut regions = np.regions.lock();
        if !np.alive.load(Ordering::Acquire) {
            return Err(Error::PeerUnreachable(np.name.clone()));
        }
        if let Some(old) = regions.get(&id) {
            if old != &keys {
                return Err(Error::RegistrationInvalid(
                    "remote keys changed without a new region".into(),
                ));
            }
        } else {
            regions.insert(id, keys);
        }
        Ok(())
    }
    fn pick(
        &self,
        np: &NetPeer,
        local: Mem,
        remote: Mem,
        numa: Option<u16>,
    ) -> Option<(&Arc<Rail>, Arc<Pair>)> {
        // Keep the PCI and NUMA affinity decisions local to the endpoints.
        let local_rails = match local {
            Mem::Vram(g) => self.gpu_rails.get(g as usize),
            Mem::Dram => None,
        };
        let remote_rails = match remote {
            Mem::Vram(g) => np.hello.gpu_rails.get(g as usize),
            Mem::Dram => None,
        };
        let now = Instant::now();
        // Keep normal striping and locality while the peer is making progress.
        // Under a stall, prefer an established sibling to a second cold probe.
        let stalled = np.pairs.iter().flatten().any(|pair| pair.slow(now));
        let i = (0..self.rails.len())
            .filter(|&i| {
                self.rails[i].enabled() && np.pairs[i].as_ref().is_some_and(|p| p.available())
            })
            .min_by_key(|&i| {
                let rail = &self.rails[i];
                let local = local_rails.is_some_and(|w| w.contains(&(i as u32)));
                let remote = remote_rails.is_some_and(|w| w.contains(&(np.remote_index[i] as u32)));
                let near = numa.is_some() && rail.numa == numa;
                (
                    stalled && np.pairs[i].as_ref().unwrap().slow(now),
                    stalled && !np.pairs[i].as_ref().unwrap().proven(),
                    !local,
                    !remote,
                    !near,
                    rail.queued_bytes.load(Ordering::Relaxed),
                )
            })?;
        Some((&self.rails[i], np.pairs[i].as_ref()?.clone()))
    }

    pub fn expire(&self) {
        for rail in &self.rails {
            rail.expire();
        }
    }

    /// Finishes queued and posted transfers, stops the rails and drops the
    /// fabric's own registrations.
    pub fn close(&self) {
        for r in &self.rails {
            r.close();
        }
        // A slot quarantine blocks reuse. A failed QP fence additionally
        // requires keeping the pool and its keys live past Fabric teardown.
        let statics = std::mem::take(&mut *self.statics.lock());
        if self.metrics.dma_unconfirmed() {
            for reg in statics {
                for binding in reg.0 {
                    if binding.rail.retired() {
                        std::mem::forget(binding);
                    }
                }
            }
        }
    }
}

impl Backend for Rdma {
    fn submit(&self, step: Step) {
        let prepared = (|| -> Result<_> {
            let (read, rr, roff, local) = match (&step.src, &step.dst) {
                (Side::Remote(rr, off), local) => (true, rr, off, local),
                (local, Side::Remote(rr, off)) => (false, rr, off, local),
                _ => return Err(Error::invalid("the network backend needs a remote side")),
            };
            let Link::Net(conn) = &rr.peer.0.link else {
                return Err(Error::invalid("not a network peer"));
            };
            let np = conn.net().ok_or_else(|| {
                Error::Unsupported(format!("{} has no RDMA rails", rr.peer.name()))
            })?;
            let rmem = match rr.desc.kind {
                RegionKind::Host => Mem::Dram,
                RegionKind::Device if rr.desc.addr == 0 => {
                    return Err(Error::Unsupported(
                        "remote device region is not registered for GPUDirect RDMA".into(),
                    ));
                }
                RegionKind::Device => Mem::Vram(rr.desc.gpu.unwrap_or(0)),
                RegionKind::File => {
                    return Err(Error::invalid(
                        "a remote file region is reachable only through RemoteCopy",
                    ));
                }
            };
            let (lmem, pieces, gpu) = match local {
                Side::Mem(ext) => (
                    Mem::Dram,
                    mapped_pieces(ext, roff, |&(a, l)| (a as u64, l as u64), rr.desc.addr),
                    None,
                ),
                Side::Device(d) => (
                    Mem::Vram(d.gpu),
                    mapped_pieces(&d.extents(), roff, |&e| e, rr.desc.addr),
                    Some(d.after.clone()),
                ),
                _ => {
                    return Err(Error::invalid(
                        "the network backend moves between memory and a peer",
                    ));
                }
            };
            let breaks = match local {
                Side::Device(d) => d.breaks.as_ref(),
                _ => &[],
            };
            let pieces = split_segments(pieces, breaks, rr.desc.addr, &rr.desc.segment_breaks);

            let (rail, pair) = self.pick(&np, lmem, rmem, step.numa).ok_or_else(|| {
                Error::PeerUnreachable(format!("no RDMA rail available for {}", np.name))
            })?;
            let generation = pair.admit_generation()?;
            let remote =
                np.regions.lock().get(&rr.desc.id).ok_or_else(|| {
                    Error::RegistrationInvalid("missing remote registration".into())
                })?[pair.target]
                    .clone();
            let addr = pieces
                .first()
                .ok_or_else(|| Error::invalid("empty RDMA step"))?
                .0;
            let local = if let Some(r) = step.gate.registration(addr) {
                r.0[rail.index].local.clone()
            } else {
                self.statics
                    .lock()
                    .iter()
                    .map(|r| &r.0[rail.index].local)
                    .find(|ks| ks.iter().any(|k| addr >= k.base && addr - k.base < k.len))
                    .cloned()
                    .ok_or_else(|| {
                        Error::RegistrationInvalid("missing local registration".into())
                    })?
            };
            let plan = keel_rdma::plan(&pieces, &local, &remote)
                .map_err(|e| Error::RegistrationInvalid(e.to_string()))?;
            Ok((
                rail.clone(),
                pair,
                generation,
                read,
                plan,
                gpu,
                conn.clone(),
            ))
        })();
        match prepared {
            Ok((rail, pair, generation, read, plan, gpu, conn)) => rail.push(Job {
                step,
                generation,
                order: 0,
                pair,
                read,
                plan,
                gpu,
                conn,
            }),
            Err(e) => step.finish(Err(e)),
        }
    }
}
fn split_segments(
    pieces: Vec<(u64, u64, u64)>,
    local: &[u64],
    remote_base: u64,
    remote: &[u64],
) -> Vec<(u64, u64, u64)> {
    if local.is_empty() && remote.is_empty() {
        return pieces;
    }
    let mut out = Vec::with_capacity(pieces.len());
    for (mut l, mut r, mut n) in pieces {
        while n > 0 {
            let mut size = n;
            for (a, cuts) in [(l, local), (r - remote_base, remote)] {
                if let Some(&b) = cuts.get(cuts.partition_point(|&v| v <= a)) {
                    size = size.min(b - a);
                }
            }
            out.push((l, r, size));
            l += size;
            r += size;
            n -= size;
        }
    }
    out
}
#[test]
fn split_both_registrations() {
    assert_eq!(
        split_segments(vec![(98, 201, 10)], &[100, 105], 200, &[4, 8]),
        [(98, 201, 2), (100, 203, 1), (101, 204, 4), (105, 208, 3)]
    );
}
