use super::*;
use std::sync::atomic::{AtomicBool, Ordering};

type Places = Vec<(KindId, Vec<RankPlace>)>;
impl RankAttachment {
    fn expanded_view(
        &self,
        fabric: &Fabric,
        probes: &mut Vec<ReleaseProbe>,
    ) -> Result<Region, KvPoolError> {
        let base = self
            .base
            .as_ref()
            .ok_or_else(|| invalid("missing base view"))?;
        let Some(owner) = &self.buffer else {
            return Ok(base.slice(0, base.len())?);
        };
        let RegionInfo::Device { gpu, addr, .. } = base.info() else {
            return Err(invalid("missing base device"));
        };
        let ranges = owner.active_segments();
        // A failed native deregistration pins its registration owner even
        // when registration fails before Fabric can publish a Region.
        let guard = Arc::new(owner.clone());
        let weak = Arc::downgrade(&guard);
        probes.push(Arc::new(move || weak.upgrade().is_none()));
        let rdma = matches!(
            self.spec.backing,
            KvBacking::CudaDevice {
                gpu_direct_rdma: true
            }
        );
        // SAFETY: base and extension have independent rail registrations. Unmap
        // waits for the expanded view's registration release receipt.
        Ok(unsafe {
            fabric.register_device_segmented(
                gpu,
                addr,
                base.len(),
                &ranges,
                guard,
                rdma,
                Some(base),
            )?
        })
    }
}

impl KvPool {
    pub fn total_every_page_slots(&self) -> u32 {
        self.total_every_page_slots
    }
    pub fn base_every_page_slots(&self) -> u32 {
        self.base_every_page_slots
    }
    pub fn segmented(&self) -> bool {
        self.base_every_page_slots < self.total_every_page_slots
    }
    pub fn extent_generation(&self) -> u64 {
        self.mapping_gen
    }
    pub fn extent_slots(&self, base: bool) -> Vec<u32> {
        if !self.segmented() {
            return vec![];
        }
        let spec = &self.attachments[0].spec;
        self.caps
            .kv_kinds
            .iter()
            .map(|k| {
                memory::slots(
                    k,
                    if base {
                        self.base_every_page_slots
                    } else {
                        self.active_every_page_slots
                    },
                    spec,
                )
            })
            .collect()
    }

    fn publish_views(
        &mut self,
        views: Vec<(usize, Region)>,
        expanded: bool,
        generation: u64,
    ) -> Result<Places, KvPoolError> {
        // Resolve every view before publishing any new rank or mapping.
        if views.iter().any(|(i, _)| {
            self.attachments
                .get(*i)
                .is_none_or(|a| a.binding.segmented.is_none())
        }) {
            return Err(invalid("missing segmented attachment"));
        }
        let mut updates = vec![];
        for kind in self
            .caps
            .kv_kinds
            .iter()
            .filter(|k| k.coverage == keel_engine_protocol::Coverage::EveryPage)
        {
            let rid = *self
                .layout_regions
                .get(kind.id.0 as usize)
                .ok_or_else(|| invalid("missing extent region"))?;
            let mut ranks = self
                .layouts
                .ranks(rid)
                .ok_or_else(|| invalid("missing extent layout"))?;
            for rank in &mut ranks {
                let (_, region) = views
                    .iter()
                    .find(|(i, _)| {
                        let b = &self.attachments[*i].binding;
                        b.kind == kind.id && b.rank == rank.rank
                    })
                    .ok_or_else(|| invalid("missing extent rank"))?;
                rank.region = keel_transport::RegionRef::Local(region.clone());
            }
            updates.push((kind.id, ranks));
        }
        self.layouts
            .replace_extent(
                updates
                    .iter()
                    .map(|(kind, ranks)| (self.layout_regions[kind.0 as usize], ranks.clone()))
                    .collect(),
            )
            .map_err(|_| invalid("lost extent layout"))?;
        for (i, region) in views {
            let a = &mut self.attachments[i];
            // Peers may still be importing the base descriptor while the router
            // processes the expansion. Keep that exact view alive through shrink.
            if expanded {
                a.base = Some(a.region.clone());
            }
            a.region = region;
            a.binding
                .segmented
                .as_mut()
                .expect("validated segmented view")
                .ext_initially_mapped = expanded;
        }
        self.ext_mapped = expanded;
        self.active_every_page_slots = if expanded {
            self.total_every_page_slots
        } else {
            self.base_every_page_slots
        };
        self.mapping_gen = generation;
        Ok(updates)
    }
    fn base_views(&self) -> Result<Vec<(usize, Region)>, KvPoolError> {
        self.attachments
            .iter()
            .enumerate()
            .filter_map(|(i, a)| {
                a.base
                    .as_ref()
                    .map(|base| Ok((i, base.slice(0, base.len())?)))
            })
            .collect()
    }
    fn release_extension(
        attachments: &[RankAttachment],
        probes: Vec<ReleaseProbe>,
    ) -> Result<(), KvPoolError> {
        // The expanded views may already be gone. A retry cannot reconstruct
        // their receipts from the base views, even with a newer generation.
        Self::try_release_extension(attachments, probes).inspect_err(|_| {
            for a in attachments {
                a.region.mark_quarantined();
            }
        })
    }

    fn try_release_extension(
        attachments: &[RankAttachment],
        probes: Vec<ReleaseProbe>,
    ) -> Result<(), KvPoolError> {
        let until = std::time::Instant::now() + std::time::Duration::from_millis(100);
        while !probes.iter().all(|probe| probe()) {
            if std::time::Instant::now() >= until {
                return Err(invalid("extension registration still in use"));
            }
            std::thread::yield_now();
        }
        let mut by_rank: std::collections::BTreeMap<u32, Vec<&keel_cuda::SegmentedVmmBuffer>> =
            std::collections::BTreeMap::new();
        for a in attachments {
            if let Some(buf) = &a.buffer {
                by_rank
                    .entry(a.binding.rank)
                    .or_default()
                    .push(buf.as_ref());
            }
        }
        if by_rank.len() <= 1 {
            let mut result = Ok(());
            for bufs in by_rank.into_values() {
                for buf in bufs {
                    result = result.and(buf.unmap_extension().map_err(KvPoolError::from));
                }
            }
            return result;
        }
        std::thread::scope(|scope| {
            let handles: Vec<_> = by_rank
                .into_values()
                .map(|bufs| {
                    std::thread::Builder::new().spawn_scoped(scope, move || {
                        let mut res = Ok(());
                        for buf in bufs {
                            res = res.and(buf.unmap_extension().map_err(KvPoolError::from));
                        }
                        res
                    })
                })
                .collect();
            let mut result = Ok(());
            for handle in handles {
                let res = handle
                    .map_err(|_| invalid("cannot start extension unmap worker"))
                    .and_then(|h| {
                        h.join()
                            .unwrap_or_else(|_| Err(invalid("extension unmap worker panicked")))
                    });
                result = result.and(res);
            }
            result
        })
    }
    fn check_expansion(&self, generation: u64) -> Result<(), KvPoolError> {
        if !self.segmented()
            || self.ext_mapped
            || self.expansion_pending()
            || generation <= self.mapping_gen
            || self.retired.is_some()
            || self.binding_fenced()
        {
            return Err(invalid("unsafe expansion"));
        }
        Ok(())
    }

    pub(crate) fn start_expansion(
        &mut self,
        fabric: Arc<Fabric>,
        generation: u64,
        role: u64,
        epoch: u64,
        wake: Arc<crate::planning::Notifier>,
        client: &EngineClient,
    ) -> Result<(), KvPoolError> {
        self.check_expansion(generation)?;
        let deadline = std::time::Instant::now()
            .checked_add(client.control_timeout())
            .ok_or_else(|| invalid("extent preparation deadline overflow"))?;
        let attachments = self.attachments.clone();
        let (commit, consent) = std::sync::mpsc::channel();
        let ready = Arc::new(AtomicBool::new(false));
        let signal = ready.clone();
        let worker = std::thread::Builder::new()
            .name("kv-extent".into())
            .spawn(move || {
                let result = Prepared::prepare(&attachments, &fabric).and_then(|prepared| {
                    let Some(prepared) = prepared else {
                        return Ok(None);
                    };
                    signal.store(true, Ordering::Release);
                    wake.notify();
                    if consent.recv().is_err() {
                        prepared.discard(&attachments)?;
                        return Ok(None);
                    }
                    Ok(Some(prepared))
                });
                wake.notify();
                result
            })
            .map_err(|_| invalid("cannot start extent worker"))?;
        self.expansion = Some(Expansion {
            role,
            epoch,
            session: client.session_id(),
            deadline,
            previous: self.mapping_gen,
            generation,
            timeout: client.control_timeout(),
            commit: Some(commit),
            cancelled: false,
            ready,
            worker,
        });
        Ok(())
    }

    pub fn expansion_pending(&self) -> bool {
        self.expansion.is_some() || self.mutation.is_some()
    }

    /// The engine mutation lane is reserved once the owner authorizes an
    /// expansion or starts a contraction. Physical preparation stays concurrent.
    pub fn extent_mutating(&self) -> bool {
        self.mutation.is_some()
            || self
                .expansion
                .as_ref()
                .is_some_and(|job| !job.cancelled && job.commit.is_none())
    }

    pub(crate) fn expansion_ready(&self) -> bool {
        self.expansion
            .as_ref()
            .is_some_and(|job| job.commit.is_some() && job.ready.load(Ordering::Acquire))
    }

    pub(crate) fn cancel_expansion(&mut self) {
        if let Some(job) = &mut self.mutation
            && job.prepared.is_some()
        {
            job.cancelled = true;
        }
        if let Some(job) = &mut self.expansion {
            job.cancel();
        }
    }

    pub(crate) fn retarget_decode_expansion(&mut self, old: u64, new: u64, epoch: u64) {
        if let Some(job) = &mut self.mutation
            && job.role == old
            && job.epoch == epoch
            && old.checked_add(1) == Some(new)
        {
            job.role = new;
        }
        if let Some(job) = &mut self.expansion
            && job.role == old
            && job.epoch == epoch
            && old.checked_add(1) == Some(new)
        {
            job.role = new;
        }
    }

    pub(crate) fn poll_expansion(
        &mut self,
        role: u64,
        epoch: u64,
        idle: bool,
        can_publish: bool,
        client: Option<&mut EngineClient>,
    ) -> Result<Option<Places>, KvPoolError> {
        if self.mutation.is_some() {
            let Some(client) = client else {
                self.quarantine_regions();
                if let Some(job) = self.mutation.take() {
                    let _ = std::thread::Builder::new()
                        .name("kv-retire".into())
                        .spawn(move || drop(job));
                }
                return Err(invalid("extent mutation lost session"));
            };
            return self.poll_mutation(client, role, epoch, can_publish);
        }
        let unsafe_pool = self.retired.is_some() || self.binding_fenced();
        let Some(job) = &mut self.expansion else {
            return Ok(None);
        };
        if unsafe_pool
            || job.role != role
            || job.epoch != epoch
            || job.previous != self.mapping_gen
            || self.ext_mapped
            || client
                .as_ref()
                .is_none_or(|c| c.session_id() != job.session || c.is_lost())
        {
            job.cancel();
        }
        if !job.worker.is_finished() {
            if job.ready.load(Ordering::Acquire)
                && job.commit.is_some()
                && std::time::Instant::now() >= job.deadline
            {
                // No engine mutation was sent. Keep Decode at base capacity
                // while the worker retires the unpublished extension.
                job.cancel();
                return Ok(None);
            }
            if std::time::Instant::now() >= job.deadline {
                // A hung CUDA call may still own mappings. Its worker retains
                // all attachment owners. Revoke consent and fence hot reuse.
                self.expansion.take();
                self.quarantine_regions();
                return Err(invalid("extent preparation timed out"));
            }
            if job.commit.is_none() || !job.ready.load(Ordering::Acquire) || !idle {
                return Ok(None);
            }
            // The worker has finished all device and registration work.
            if let Some(commit) = job.commit.take() {
                job.deadline = std::time::Instant::now()
                    .checked_add(job.timeout)
                    .unwrap_or(job.deadline);
                let _ = commit.send(());
            }
            return Ok(None);
        }
        let job = self
            .expansion
            .take()
            .ok_or_else(|| invalid("missing expansion"))?;
        let Some(prepared) = job
            .worker
            .join()
            .map_err(|_| invalid("extent worker panicked"))??
        else {
            return Ok(Some(vec![]));
        };
        if job.cancelled {
            let attachments = self.attachments.clone();
            // A cancelled worker may have handed off a prepared mapping just
            // before revocation. It must retire before any new mutation.
            self.expansion = Some(Expansion {
                cancelled: true,
                worker: std::thread::Builder::new()
                    .name("kv-discard".into())
                    .spawn(move || prepared.discard(&attachments).map(|()| None))
                    .map_err(|_| invalid("cannot discard extent"))?,
                ..job
            });
            return Ok(None);
        }
        self.check_expansion(job.generation)?;
        let client = client.ok_or_else(|| invalid("lost session"))?;
        self.begin_map(client, job.generation, prepared, role, epoch)?;
        self.poll_mutation(client, role, epoch, can_publish)
    }

    pub fn expand_ext(
        &mut self,
        fabric: &Fabric,
        client: &mut EngineClient,
        generation: u64,
    ) -> Result<Places, KvPoolError> {
        if self.segmented() && self.binding_fenced() {
            return Err(invalid("cannot expand a fenced workspace"));
        }
        if !self.segmented() || self.ext_mapped {
            return Ok(vec![]);
        }
        self.check_expansion(generation)?;
        let Some(prepared) = Prepared::prepare(&self.attachments, fabric)? else {
            return Ok(vec![]);
        };
        self.begin_map(client, generation, prepared, 0, 0)?;
        self.finish_mutation(client)
    }

    fn finish_mutation(&mut self, client: &mut EngineClient) -> Result<Places, KvPoolError> {
        loop {
            if let Some(places) = self.poll_mutation(client, 0, 0, true)? {
                return Ok(places);
            }
            std::thread::sleep(std::time::Duration::from_micros(100));
        }
    }

    fn begin_map(
        &mut self,
        client: &EngineClient,
        generation: u64,
        prepared: Prepared,
        role: u64,
        epoch: u64,
    ) -> Result<(), KvPoolError> {
        let mut job = Mutation::new(client, generation, role, epoch)?;
        for (i, fds) in &prepared.mapped_fds {
            let b = &self.attachments[*i].binding;
            let s = b
                .segmented
                .as_ref()
                .ok_or_else(|| invalid("missing segmented binding"))?;
            if fds.len() != s.planes.len() {
                return Err(invalid("wrong extension plane count"));
            }
            for (index, fd) in fds.iter().enumerate() {
                job.todo.push_back((*i, Some((index, fd.as_raw_fd()))));
            }
        }
        job.prepared = Some(prepared);
        self.mutation = Some(job);
        Ok(())
    }

    pub fn shrink_ext(
        &mut self,
        _fabric: &Fabric,
        client: &mut EngineClient,
        mover: &crate::KvMover,
        generation: u64,
    ) -> Result<Places, KvPoolError> {
        if !self.begin_shrink(client, mover, generation, 0, 0)? {
            return Ok(vec![]);
        }
        self.finish_mutation(client)
    }

    pub(crate) fn begin_shrink(
        &mut self,
        client: &EngineClient,
        mover: &crate::KvMover,
        generation: u64,
        role: u64,
        epoch: u64,
    ) -> Result<bool, KvPoolError> {
        if !self.segmented() {
            return Ok(false);
        }
        if self.binding_fenced() || self.retired.is_some() || self.expansion_pending() {
            return Err(invalid("cannot contract a fenced or busy workspace"));
        }
        if generation == self.mapping_gen && !self.ext_mapped {
            return Ok(false);
        }
        if generation <= self.mapping_gen || !mover.quiescent(&self.layout_regions) {
            return Err(invalid("unsafe contraction"));
        }
        let mut job = Mutation::new(client, generation, role, epoch)?;
        if self.ext_mapped {
            for (i, _) in self
                .attachments
                .iter()
                .enumerate()
                .filter(|(_, a)| a.base.is_some())
            {
                job.todo.push_back((i, None));
            }
        }
        self.mutation = Some(job);
        Ok(true)
    }

    fn poll_mutation(
        &mut self,
        client: &mut EngineClient,
        role: u64,
        epoch: u64,
        can_publish: bool,
    ) -> Result<Option<Places>, KvPoolError> {
        let mut job = self
            .mutation
            .take()
            .ok_or_else(|| invalid("missing mutation"))?;
        let progress = job.poll(self, client, role, epoch, can_publish);
        match progress {
            Ok(false) => {
                self.mutation = Some(job);
                Ok(None)
            }
            Ok(true) => Ok(Some(job.places)),
            Err(err) => {
                client.fence_extent_control(job.session, job.generation);
                self.quarantine_regions();
                // Registration cleanup cannot wait on the owner loop. Keep
                // physical tails mapped until the poisoned workspace retires.
                if let Some(prepared) = job.prepared.take() {
                    let _ = std::thread::Builder::new()
                        .name("kv-retire".into())
                        .spawn(move || drop(prepared));
                }
                Err(err)
            }
        }
    }
}

// A plane map holds its FD in Prepared until the control mutation settles.
// An unmap needs no FD and acknowledges retirement of all planes of one rank.
type Action = (usize, Option<(usize, std::os::fd::RawFd)>);
pub(super) struct Mutation {
    generation: u64,
    epoch: u64,
    role: u64,
    session: keel_engine_protocol::SessionId,
    started: std::time::Instant,
    deadline: std::time::Instant,
    prepared: Option<Prepared>,
    todo: std::collections::VecDeque<Action>,
    pending: Option<Action>,
    touched: Vec<usize>,
    cancelled: bool,
    retiring: Option<std::thread::JoinHandle<Result<(), KvPoolError>>>,
    places: Places,
    rpc_us: u64,
}
impl Mutation {
    fn new(
        client: &EngineClient,
        generation: u64,
        role: u64,
        epoch: u64,
    ) -> Result<Self, KvPoolError> {
        let started = std::time::Instant::now();
        let deadline = started
            .checked_add(client.control_timeout())
            .ok_or_else(|| invalid("extent deadline overflow"))?;
        Ok(Self {
            generation,
            epoch,
            role,
            session: client.session_id(),
            started,
            deadline,
            prepared: None,
            todo: Default::default(),
            pending: None,
            touched: Vec::new(),
            cancelled: false,
            retiring: None,
            places: Vec::new(),
            rpc_us: 0,
        })
    }

    // The owner advances at most one reply and one publication per pass.
    fn poll(
        &mut self,
        pool: &mut KvPool,
        client: &mut EngineClient,
        role: u64,
        epoch: u64,
        can_publish: bool,
    ) -> Result<bool, KvPoolError> {
        if self.epoch != epoch
            || self.role != role
            || self.session != client.session_id()
            || pool.retired.is_some()
            || pool.binding_fenced()
            || client.is_lost()
        {
            return Err(invalid("fenced extent transaction"));
        }
        if std::time::Instant::now() >= self.deadline {
            return Err(invalid("extent mutation timed out"));
        }
        if let Some(worker) = self.retiring.as_ref() {
            if !worker.is_finished() {
                return Ok(false);
            }
            self.retiring
                .take()
                .unwrap()
                .join()
                .map_err(|_| invalid("extent retirement panicked"))??;
            if !self.cancelled {
                keel_observability::Event::new("kv", "kv.extent_shrunk")
                    .num("generation", self.generation)
                    .num("duration_us", self.started.elapsed().as_micros() as u64)
                    .num("rpc_us", self.rpc_us)
                    .emit();
            }
            return Ok(true);
        }
        if self.generation <= pool.mapping_gen {
            return Err(invalid("stale extent transaction"));
        }
        if let Some((i, map)) = self.pending {
            match client.poll_extent_control() {
                Ok(None) => return Ok(false),
                Ok(Some(ack)) => {
                    let s = pool.attachments[i]
                        .binding
                        .segmented
                        .as_ref()
                        .ok_or_else(|| invalid("lost extent binding"))?;
                    let complete = map.is_some_and(|(plane, _)| plane + 1 == s.planes.len());
                    let slots = if complete {
                        s.total_slots
                    } else {
                        s.base_slots
                    };
                    if ack.ext_mapped != complete || ack.active_slots != slots {
                        return Err(invalid("invalid extent capacity"));
                    }
                    if map.is_some_and(|(plane, _)| plane == 0) {
                        self.touched.push(i)
                    }
                }
                Err(OpenError::Remote(f))
                    if map.is_some()
                        && f.mutation_status == keel_engine_protocol::MutationStatus::Unapplied =>
                {
                    report_failure(&KvPoolError::Engine(OpenError::Remote(f)));
                    self.cancelled = true;
                }
                Err(e) => return Err(e.into()),
            }
            self.pending = None;
        }
        // Only confirmed ranks need an unmap. Do not publish another plane
        // after cancellation, even when a map completed in this pass.
        if self.cancelled && self.todo.front().is_none_or(|a| a.1.is_some()) {
            self.todo.clear();
            self.todo
                .extend(self.touched.drain(..).rev().map(|i| (i, None)));
        }
        if let Some(action @ (i, map)) = self.todo.pop_front() {
            let binding = &pool.attachments[i].binding;
            let (plane, bytes, fd) = match map {
                Some((index, fd)) => {
                    let layout = binding
                        .segmented
                        .as_ref()
                        .ok_or_else(|| invalid("missing segmented binding"))?;
                    (
                        u32::try_from(index).map_err(|_| invalid("plane index overflow"))?,
                        layout.planes[index].ext_len,
                        Some(fd),
                    )
                }
                None => (0, 0, None),
            };
            client.start_extent_control(
                keel_engine_protocol::KvExtentMap {
                    region_id: binding.region_id.0,
                    region_gen: binding.region_gen,
                    rank: binding.rank,
                    mapping_gen: self.generation,
                    plane_index: plane,
                    ext_alloc_len: bytes,
                },
                fd,
                self.deadline,
            )?;
            self.pending = Some(action);
            return Ok(false);
        }
        // A prefix transfer can start after physical preparation while an
        // engine receipt is pending. Keep the confirmed transaction off the
        // published layout until those readers release the old mapping.
        if !can_publish && !self.cancelled {
            return Ok(false);
        }
        self.rpc_us = self.started.elapsed().as_micros() as u64;
        if let Some(prepared) = self.prepared.take() {
            if self.cancelled {
                let cloned = pool.attachments.clone();
                self.retiring = Some(spawn_release(move || prepared.discard(&cloned))?);
                pool.mapping_gen = self.generation;
                return Ok(false);
            }
            self.places = pool.publish_views(prepared.views, true, self.generation)?;
            keel_observability::Event::new("kv", "kv.extent_expanded")
                .num("generation", self.generation)
                .num("duration_us", prepared.started.elapsed().as_micros() as u64)
                .num("prepare_us", prepared.prepare_us)
                .num("map_us", prepared.map_us)
                .num("reg_us", prepared.reg_us)
                .num("rpc_us", self.rpc_us)
                .emit();
            return Ok(true);
        }
        let mut probes = vec![];
        // Keep an extra owner for each expanded view through publication.
        // Only the retirement worker may drop the final registration.
        let mut old = Vec::new();
        let was_mapped = pool.ext_mapped;
        if was_mapped {
            for a in pool.attachments.iter().filter(|a| a.base.is_some()) {
                if a.buffer.is_some() {
                    probes.push(Arc::new(a.region.released_probe()) as ReleaseProbe);
                }
                old.push(a.region.clone());
            }
        }
        self.places = pool.publish_views(pool.base_views()?, false, self.generation)?;
        if !was_mapped {
            return Ok(true);
        }
        let cloned = pool.attachments.clone();
        self.retiring = Some(spawn_release(move || {
            drop_registrations(old);
            KvPool::release_extension(&cloned, probes)
        })?);
        Ok(false)
    }
}
fn spawn_release(
    job: impl FnOnce() -> Result<(), KvPoolError> + Send + 'static,
) -> Result<std::thread::JoinHandle<Result<(), KvPoolError>>, KvPoolError> {
    std::thread::Builder::new()
        .name("kv-retire".into())
        .spawn(job)
        .map_err(|_| invalid("cannot start extent retirement"))
}

#[test]
fn unconfirmed_release_blocks_same_and_new_generation_retries() {
    exercise_fence(false);
}

#[test]
fn busy_decode_discards_expired_preparation_without_fencing() {
    let config = keel_engine_mock::MockConfig {
        has_boundary: false,
        has_handoff: false,
        extensions: keel_engine_protocol::ext::elastic_descriptors()
            .into_iter()
            .filter(|d| d.name.starts_with("kv_extent"))
            .collect(),
        ..Default::default()
    };
    let mut client =
        crate::SessionDriver::step(config.spawn(keel_engine_mock::mock_binary_path()).unwrap())
            .unwrap();
    let fabric = Fabric::new(Default::default()).unwrap();
    let layouts = Arc::new(Layouts::default());
    let cache = crate::LocalCache::new(Domain::of(client.capabilities()));
    let mut pool = KvPool::alloc_and_attach(
        &fabric,
        &cache,
        &layouts,
        &mut client,
        &KvPoolSpec {
            every_page_slots: 128,
            elastic_base_slots: Some(64),
            ..Default::default()
        },
    )
    .unwrap();
    let wake = Arc::new(crate::planning::Notifier::new().unwrap());
    pool.start_expansion(fabric.clone(), 3, 2, 7, wake, &client)
        .unwrap();
    let until = std::time::Instant::now() + std::time::Duration::from_secs(5);
    while !pool.expansion_ready() {
        assert!(std::time::Instant::now() < until);
        std::thread::yield_now();
    }
    pool.expansion.as_mut().unwrap().deadline = std::time::Instant::now();
    while pool.expansion_pending() {
        assert!(
            pool.poll_expansion(2, 7, false, true, Some(&mut client))
                .unwrap()
                .is_none_or(|v| v.is_empty())
        );
        assert!(std::time::Instant::now() < until);
        std::thread::yield_now();
    }
    assert!(!pool.has_quarantined_region());
    assert!(!client.is_lost());
    assert_eq!(pool.extent_generation(), 0);
    pool.start_expansion(
        fabric,
        4,
        2,
        7,
        Arc::new(crate::planning::Notifier::new().unwrap()),
        &client,
    )
    .unwrap();
    while !pool
        .mutation
        .as_ref()
        .is_some_and(|m| m.todo.is_empty() && m.pending.is_none())
    {
        assert!(
            pool.poll_expansion(2, 7, true, false, Some(&mut client))
                .unwrap()
                .is_none()
        );
        assert!(std::time::Instant::now() < until);
        std::thread::yield_now();
    }
    assert!(
        pool.poll_expansion(2, 7, false, false, Some(&mut client))
            .unwrap()
            .is_none()
    );
    assert_eq!(pool.extent_generation(), 0);
    assert!(
        pool.poll_expansion(2, 7, false, true, Some(&mut client))
            .unwrap()
            .is_some()
    );
    assert_eq!(pool.extent_generation(), 4);
}

#[test]
fn expired_extent_transaction_fences_before_publishing() {
    exercise_fence(true);
}

#[cfg(test)]
fn exercise_fence(expire: bool) {
    use keel_engine_mock::{MockConfig, mock_binary_path};
    let config = MockConfig {
        has_boundary: false,
        has_handoff: false,
        extensions: keel_engine_protocol::ext::elastic_descriptors()
            .into_iter()
            .filter(|d| d.name.starts_with("kv_extent"))
            .collect(),
        ..Default::default()
    };
    let mut client = crate::SessionDriver::step(config.spawn(mock_binary_path()).unwrap()).unwrap();
    let fabric = Fabric::new(Default::default()).unwrap();
    let layouts = Arc::new(Layouts::default());
    let cache = crate::LocalCache::new(Domain::of(client.capabilities()));
    let mut pool = KvPool::alloc_and_attach(
        &fabric,
        &cache,
        &layouts,
        &mut client,
        &KvPoolSpec {
            every_page_slots: 128,
            elastic_base_slots: Some(64),
            ..Default::default()
        },
    )
    .unwrap();
    let mover = crate::KvMover::new(fabric.clone(), layouts).unwrap();
    if expire {
        pool.expand_ext(&fabric, &mut client, 1).unwrap();
        assert!(pool.begin_shrink(&client, &mover, 3, 7, 8).unwrap());
        assert!(
            pool.poll_mutation(&mut client, 7, 8, true)
                .unwrap()
                .is_none()
        );
        use keel_engine_protocol::{CacheSync, CacheSyncOp, RingCommand, SubmitError};
        assert!(matches!(
            client.submit_command(&RingCommand::CacheSync(CacheSync {
                feed_incarnation: 1,
                after_sequence: 0,
                op: CacheSyncOp::RequestSnapshot,
                scope: String::new(),
                ext: vec![],
            })),
            Err(SubmitError::Full)
        ));
        let session = client.session_id();
        client.fence_extent_control(session, 4);
        assert!(!client.is_lost());
        pool.mutation.as_mut().unwrap().deadline = std::time::Instant::now();
        assert!(pool.poll_mutation(&mut client, 7, 8, true).is_err());
        assert!(client.is_lost());
        assert!(client.control_deadline().is_none());
        assert!(client.poll_extent_control().is_err());
        assert_eq!(pool.extent_generation(), 1);
        assert!(pool.has_quarantined_region());
        assert!(pool.begin_shrink(&client, &mover, 4, 7, 8).is_err());
        return;
    }
    pool.shrink_ext(&fabric, &mut client, &mover, 3).unwrap();
    let outstanding: ReleaseProbe = Arc::new(pool.attachments[0].region.released_probe());
    assert!(KvPool::release_extension(&pool.attachments, vec![outstanding]).is_err());
    assert!(pool.has_quarantined_region());
    for generation in [3, 4] {
        assert!(
            pool.shrink_ext(&fabric, &mut client, &mover, generation)
                .is_err()
        );
    }
    assert!(pool.expand_ext(&fabric, &mut client, 4).is_err());
    assert_eq!(pool.extent_generation(), 3);
}

// Each GPU can release its registration independently. Join before probing
// the last registration owners and unmapping the VMM planes.
fn drop_registrations(regions: impl IntoIterator<Item = Region>) {
    std::thread::scope(|scope| {
        for region in regions {
            if matches!(region.info(), RegionInfo::Device { .. }) {
                // A failed spawn drops the closure and its region synchronously.
                let _ = std::thread::Builder::new().spawn_scoped(scope, move || drop(region));
            }
        }
    });
}

pub(super) struct Expansion {
    role: u64,
    epoch: u64,
    timeout: std::time::Duration,
    previous: u64,
    session: keel_engine_protocol::SessionId,
    deadline: std::time::Instant,
    generation: u64,
    commit: Option<std::sync::mpsc::Sender<()>>,
    cancelled: bool,
    ready: Arc<AtomicBool>,
    worker: std::thread::JoinHandle<Result<Option<Prepared>, KvPoolError>>,
}

impl Expansion {
    fn cancel(&mut self) {
        if !self.cancelled {
            self.cancelled = true;
            self.commit.take();
            self.deadline = std::time::Instant::now()
                .checked_add(self.timeout)
                .unwrap_or(self.deadline);
        }
    }
}

struct Prepared {
    mapped_fds: Vec<(usize, Vec<OwnedFd>)>,
    views: Vec<(usize, Region)>,
    probes: Vec<ReleaseProbe>,
    started: std::time::Instant,
    prepare_us: u64,
    map_us: u64,
    reg_us: u64,
}

#[derive(Default)]
struct RankPreparation {
    entries: Vec<(usize, Vec<OwnedFd>, Region)>,
    probes: Vec<ReleaseProbe>,
    map_us: u64,
    reg_us: u64,
}

fn report_failure(error: &KvPoolError) {
    keel_observability::Event::new("kv", "kv.extent_expand_failed")
        .text("error", &error.to_string())
        .warn()
        .emit();
}

impl Prepared {
    fn discard(self, attachments: &[RankAttachment]) -> Result<(), KvPoolError> {
        drop(self.mapped_fds);
        drop_registrations(self.views.into_iter().map(|(_, r)| r));
        KvPool::release_extension(attachments, self.probes)
    }

    fn prepare(
        attachments: &[RankAttachment],
        fabric: &Fabric,
    ) -> Result<Option<Self>, KvPoolError> {
        let started = std::time::Instant::now();
        let mut by_rank = std::collections::BTreeMap::<u32, Vec<usize>>::new();
        for (i, a) in attachments.iter().enumerate() {
            if a.base.is_some() {
                by_rank.entry(a.binding.rank).or_default().push(i);
            }
        }
        // Keep every release probe, including probes from partially failed ranks.
        let mut ranks: Vec<_> = by_rank
            .into_values()
            .map(|indices| (indices, RankPreparation::default()))
            .collect();
        let result = std::thread::scope(|scope| {
            let handles: Vec<_> = ranks
                .iter_mut()
                .map(|(indices, rank)| {
                    std::thread::Builder::new().spawn_scoped(
                        scope,
                        move || -> Result<(), KvPoolError> {
                            for &i in indices.iter() {
                                let a = &attachments[i];
                                let map = std::time::Instant::now();
                                let fds = if let Some(buf) = &a.buffer {
                                    plane_fds(buf.map_extension_planes()?)?
                                } else {
                                    let base = a
                                        .base
                                        .as_ref()
                                        .ok_or_else(|| invalid("missing base view"))?;
                                    a.binding
                                        .segmented
                                        .as_ref()
                                        .ok_or_else(|| invalid("missing segmented binding"))?
                                        .planes
                                        .iter()
                                        .map(|_| fabric.share_host(base))
                                        .collect::<Result<Vec<_>, _>>()?
                                };
                                rank.map_us += map.elapsed().as_micros() as u64;
                                let reg = std::time::Instant::now();
                                let view = a.expanded_view(fabric, &mut rank.probes)?;
                                rank.reg_us += reg.elapsed().as_micros() as u64;
                                rank.entries.push((i, fds, view));
                            }
                            Ok(())
                        },
                    )
                })
                .collect();
            handles.into_iter().fold(Ok(()), |result, h| {
                result.and(
                    h.map_err(|_| invalid("cannot start extent rank worker"))
                        .and_then(|h| {
                            h.join()
                                .unwrap_or_else(|_| Err(invalid("extent rank panicked")))
                        }),
                )
            })
        });
        let mut out = Self {
            started,
            prepare_us: started.elapsed().as_micros() as u64,
            map_us: 0,
            reg_us: 0,
            mapped_fds: vec![],
            views: vec![],
            probes: vec![],
        };
        for (_, rank) in ranks {
            out.map_us = out.map_us.max(rank.map_us);
            out.reg_us = out.reg_us.max(rank.reg_us);
            out.probes.extend(rank.probes);
            for (i, fds, view) in rank.entries {
                out.mapped_fds.push((i, fds));
                out.views.push((i, view));
            }
        }
        if let Err(e) = result {
            out.discard(attachments)?;
            if matches!(
                e,
                KvPoolError::Cuda(keel_cuda::Error::Cuda { code: 2, .. })
                    | KvPoolError::Transport(_)
            ) {
                report_failure(&e);
                return Ok(None);
            }
            return Err(e);
        }
        out.mapped_fds.sort_unstable_by_key(|(i, _)| *i);
        Ok(Some(out))
    }
}
