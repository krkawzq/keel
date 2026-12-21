//! Sequence-parallel CPU reference execution. Each ordinary sequence's
//! rolling KV signature is computed by one remote member. Sampling, region
//! ownership, speculative actions and page-group snapshots stay local.
use super::*;
use keel_engine_protocol::distributed::{StepAbort, StepCoordinator, run_step_member};
use std::sync::mpsc::{self, Receiver, SyncSender, TryRecvError};
use std::thread::JoinHandle;

#[derive(Clone, Copy)]
struct Seed {
    hash: u64,
    position: u64,
    last: Option<u32>,
}
type Seeds = HashMap<SlotRef, Seed>;
type Results = HashMap<SlotRef, (Seed, u64)>;

fn seeds(slave: &MockSlave, cmd: &StepSubmit) -> Seeds {
    let mut seeds = Seeds::new();
    let Some(step) = &cmd.step else { return seeds };
    if !slave.cfg.page_groups.is_empty() {
        return seeds;
    }
    for row in &step.members {
        if let Some(st) = slave.slots.get(&row.slot_ref.slot) {
            seeds.insert(
                row.slot_ref,
                Seed {
                    hash: st.rolling_hash,
                    position: st.position,
                    last: st.last_token,
                },
            );
        }
    }
    for op in &cmd.ops {
        let slot = op.slot_ref();
        match op {
            SlotOp::Acquire { spec, .. } => {
                let seed = if slave.cfg.reusable_frontier {
                    0
                } else {
                    spec.seed
                };
                seeds.insert(
                    slot,
                    Seed {
                        hash: initial_hash(seed),
                        position: 0,
                        last: None,
                    },
                );
            }
            SlotOp::Release { .. } | SlotOp::Restore { .. } => {
                seeds.remove(&slot);
            }
            _ => {}
        }
    }
    seeds
}

const SEED_BYTES: usize = 21;
fn distributed_row(row: &StepMember, seed: Option<&Seed>) -> bool {
    matches!(row.action, StepAction::Decode | StepAction::Prefill)
        && row.spec_width == 0
        && seed.is_some_and(|s| match row.input_source {
            InputSource::Chained => s.last.is_some(),
            InputSource::Tokens => row.tokens_len > 0,
        })
}

fn context(cmd: &StepSubmit, seeds: &Seeds) -> Vec<u8> {
    let mut data = vec![];
    if let Some(step) = &cmd.step {
        for row in &step.members {
            let seed = seeds.get(&row.slot_ref);
            if distributed_row(row, seed) {
                let seed = seed.unwrap();
                data.push(1);
                data.extend(seed.hash.to_le_bytes());
                data.extend(seed.position.to_le_bytes());
                data.extend(seed.last.unwrap_or_default().to_le_bytes());
            } else {
                data.extend([0; SEED_BYTES]);
            }
        }
    }
    data
}

fn shard(
    cfg: &DistributedConfig,
    cmd: &StepSubmit,
    data: &[u8],
    reply: &mut Vec<u8>,
) -> io::Result<()> {
    let rows = cmd.step.as_ref().map_or(0, |step| step.members.len());
    if data.len() != rows * SEED_BYTES {
        return Err(io::Error::other("wrong mock step context length"));
    }
    let Some(step) = &cmd.step else { return Ok(()) };
    let workers = cfg.members as usize - 1;
    for index in (cfg.member as usize - 1..rows).step_by(workers) {
        let row = &step.members[index];
        let seed = &data[index * SEED_BYTES..][..SEED_BYTES];
        if seed[0] == 0 {
            continue;
        }
        let mut hash = u64::from_le_bytes(seed[1..9].try_into().unwrap());
        let position = u64::from_le_bytes(seed[9..17].try_into().unwrap());
        let last = u32::from_le_bytes(seed[17..21].try_into().unwrap());
        let tokens = match row.input_source {
            InputSource::Chained => std::slice::from_ref(&last),
            InputSource::Tokens => {
                let offset = row.tokens_offset as usize;
                &step.tokens[offset..offset + row.tokens_len as usize]
            }
        };
        for (i, &token) in tokens.iter().enumerate() {
            let p = position
                .checked_add(i as u64)
                .ok_or_else(|| io::Error::other("mock position overflow"))?;
            hash = token_hash(hash, token, p);
        }
        reply.extend(hash.to_le_bytes());
    }
    Ok(())
}

pub fn run_member(cfg: DistributedConfig) -> io::Result<()> {
    run_step_member(&cfg, |cmd, data, reply| shard(&cfg, cmd, data, reply))
}

fn execute(
    coordinator: &mut StepCoordinator,
    workers: usize,
    cmd: &StepSubmit,
    seeds: &Seeds,
) -> io::Result<Results> {
    let mut results = Results::new();
    let data = context(cmd, seeds);
    coordinator.execute(cmd, &data, |peer, mut result| {
        if let Some(step) = &cmd.step {
            for row in step.members.iter().skip(peer as usize - 1).step_by(workers) {
                let seed = seeds.get(&row.slot_ref);
                if distributed_row(row, seed) {
                    let Some((bytes, tail)) = result.split_first_chunk::<8>() else {
                        return Err(io::Error::other("missing remote sequence result"));
                    };
                    result = tail;
                    if results
                        .insert(row.slot_ref, (*seed.unwrap(), u64::from_le_bytes(*bytes)))
                        .is_some()
                    {
                        return Err(io::Error::other("duplicate remote sequence result"));
                    }
                }
            }
        }
        if !result.is_empty() {
            return Err(io::Error::other("excess remote sequence results"));
        }
        Ok(())
    })?;
    Ok(results)
}

/// A single outstanding collective preserves rolling-state dependencies.
/// The local IPC loop must remain available for control, shutdown and ring
/// credit while this worker waits for a peer.
pub(super) struct Dispatcher {
    queue: Option<SyncSender<(StepSubmit, Seeds)>>,
    reply: Receiver<io::Result<(StepSubmit, Results)>>,
    worker: Option<JoinHandle<()>>,
    abort: StepAbort,
    pending: bool,
    results: Results,
}

impl Dispatcher {
    fn new(mut coordinator: StepCoordinator, workers: usize) -> io::Result<Self> {
        let abort = coordinator.abort_handle();
        let (tx, rx) = mpsc::sync_channel(1);
        let (send, reply) = mpsc::sync_channel(1);
        let worker = std::thread::Builder::new()
            .name("mock-step".into())
            .spawn(move || {
                loop {
                    let (cmd, seeds) = match rx.recv_timeout(std::time::Duration::from_millis(100))
                    {
                        Ok(work) => work,
                        Err(mpsc::RecvTimeoutError::Disconnected) => break,
                        Err(mpsc::RecvTimeoutError::Timeout) => {
                            if coordinator.check_idle().is_err() {
                                return;
                            }
                            continue;
                        }
                    };
                    match execute(&mut coordinator, workers, &cmd, &seeds) {
                        Ok(results) => {
                            if send.send(Ok((cmd, results))).is_err() {
                                return;
                            }
                        }
                        Err(e) => {
                            let _ = send.send(Err(e));
                            return;
                        }
                    }
                }
                let _ = coordinator.finish();
            })?;
        Ok(Self {
            queue: Some(tx),
            reply,
            worker: Some(worker),
            abort,
            pending: false,
            results: Results::new(),
        })
    }

    fn submit(&mut self, cmd: StepSubmit, seeds: Seeds) -> io::Result<()> {
        self.queue
            .as_ref()
            .unwrap()
            .try_send((cmd, seeds))
            .map_err(|_| io::Error::other("mock worker unavailable"))?;
        self.pending = true;
        Ok(())
    }

    fn poll(&mut self) -> io::Result<Option<RingCommand>> {
        match self.reply.try_recv() {
            Ok(msg) => {
                let (cmd, results) = msg?;
                self.pending = false;
                self.results = results;
                Ok(Some(RingCommand::StepSubmit(cmd)))
            }
            Err(TryRecvError::Empty) => Ok(None),
            Err(TryRecvError::Disconnected) => Err(io::Error::other("mock worker disconnected")),
        }
    }

    pub(super) fn apply(
        &mut self,
        row: &StepMember,
        st: &mut SlotState,
        step: &StepBatch,
    ) -> Result<bool, u32> {
        let Some((seed, hash)) = self.results.remove(&row.slot_ref) else {
            return Ok(false);
        };
        if (seed.hash, seed.position, seed.last) != (st.rolling_hash, st.position, st.last_token) {
            return Err(21);
        }
        let count = match row.input_source {
            InputSource::Chained => 1,
            InputSource::Tokens => {
                let n = row.tokens_len as usize;
                st.last_token = Some(step.tokens[row.tokens_offset as usize + n - 1]);
                n as u64
            }
        };
        st.position = st.position.checked_add(count).ok_or(21u32)?;
        st.rolling_hash = hash;
        Ok(true)
    }
}
impl Drop for Dispatcher {
    fn drop(&mut self) {
        if self.pending {
            self.abort.cancel();
        }
        drop(self.queue.take());
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

impl MockSlave {
    pub(super) fn next_command(&mut self, conn: &mut SlaveConn) -> io::Result<Option<RingCommand>> {
        if let Some(d) = &mut self.dispatch
            && d.pending
        {
            return d.poll();
        }
        match conn.try_pop_command()? {
            Some(RingCommand::StepSubmit(cmd)) if self.dispatch.is_some() => {
                let seeds = seeds(self, &cmd);
                self.dispatch.as_mut().unwrap().submit(cmd, seeds)?;
                Ok(None)
            }
            other => Ok(other),
        }
    }
    pub(super) fn check_distributed_worker(&self) -> io::Result<()> {
        if self
            .dispatch
            .as_ref()
            .is_some_and(|d| !d.pending && d.worker.as_ref().is_some_and(JoinHandle::is_finished))
        {
            return Err(io::Error::other("distributed mock member lost"));
        }
        Ok(())
    }
    pub(super) fn waiting(&self) -> bool {
        self.dispatch.as_ref().is_some_and(|d| d.pending)
    }
}

pub fn run_distributed_slave(
    cfg: MockConfig,
    conn: SlaveConn,
    distribution: DistributedConfig,
) -> io::Result<()> {
    cfg.validate().map_err(io::Error::other)?;
    if cfg.request_mode {
        return Err(io::Error::other("distributed mock requires Step execution"));
    }
    let coordinator = StepCoordinator::bind(&distribution, || conn.master_closed())?;
    let dispatch = Dispatcher::new(coordinator, distribution.members as usize - 1)?;
    serve(cfg, conn, || {}, None, Some(dispatch))
}
