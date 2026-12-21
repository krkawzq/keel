//! The scheduling layer: which queued task an idle worker runs next.
//!
//! The pool owns the queue state through a [`Schedule`] and calls it under its single lock.
//! [`LaneScheduler`] is the built-in policy: strict tiers, CPU-time weighted fairness between
//! lanes of a tier, per-lane thread caps and reservations, and groups ordered by creation or by
//! the service they received ([`GroupOrder`]), with a per-group parallelism cap and aging.

use std::collections::{BTreeSet, HashMap, VecDeque};
use std::fmt;
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::pool::{GroupInner, PoolError};
use crate::scope::ScopeState;
use crate::stats::{Histogram, LaneStats, PoolPressure, PoolStats};
use crate::task::Action;

/// Identifies a queued task: its id, the group it belongs to, and the lane it was submitted to.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct JobKey {
    pub id: u64,
    /// Groups are numbered in creation order.
    pub group: u64,
    /// Index into the schedule's lanes.
    pub lane: usize,
}

/// A queued task as seen by a schedule: opaque work plus its scheduling metadata.
pub struct Job {
    pub(crate) key: JobKey,
    pub(crate) queued_at: Instant,
    pub(crate) group: Arc<GroupInner>,
    pub(crate) action: Box<dyn Action>,
    pub(crate) scope: Option<Arc<ScopeState>>,
    pub(crate) estimate: Option<Estimate>,
}

/// The expected worker time of a batch, carried by each of its jobs.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Estimate {
    /// Identifies the batch within its group: the id of its first job.
    pub batch: u64,
    /// Jobs in the batch.
    pub units: usize,
    /// Expected worker time of all its jobs together.
    pub work: Duration,
}

impl Job {
    pub fn key(&self) -> JobKey {
        self.key
    }

    pub fn queued_at(&self) -> Instant {
        self.queued_at
    }

    /// When the job's group was created.
    pub fn group_created(&self) -> Instant {
        self.group.created()
    }

    /// The estimate of the batch the job belongs to, if it was submitted with one.
    pub fn estimate(&self) -> Option<Estimate> {
        self.estimate
    }
}

impl fmt::Debug for Job {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Job")
            .field("key", &self.key)
            .field("queued_at", &self.queued_at)
            .finish_non_exhaustive()
    }
}

/// What a waiting worker asks for: the awaited task if it is still queued, otherwise the next
/// queued task of the same group and lane.
#[derive(Clone, Copy, Debug)]
pub struct Help {
    pub job: Option<JobKey>,
    pub group: u64,
    pub lane: usize,
}

/// A scheduling policy.
///
/// The pool calls every method with its state lock held. `now` is read just before or under that
/// lock (in `push`, it is the job's queue time), so it can be slightly older than times already
/// seen; implementations should use saturating arithmetic. Implementations must not block, run
/// jobs, call back into the pool, or drop a [`Job`]: a job's captures may run arbitrary code
/// when dropped, so jobs are always handed back to the pool.
///
/// Contract:
/// - `next` serves an idle worker and may refuse to start anything (limits); the pool parks
///   the worker until `push` or `runnable` says otherwise.
/// - `help` serves a worker that waits inside a running task. It must return the requested job
///   or a queued job of the same group and lane whenever one exists, regardless of limits:
///   that is what makes nested waiting deadlock-free.
/// - Every job returned by `next` or `help` is followed by exactly one `finish` on the same
///   worker. Jobs started on a worker nest: `finish` ends the most recent one.
pub trait Schedule: Send + 'static {
    /// Lane names, indexed by [`JobKey::lane`].
    fn lanes(&self) -> Vec<Arc<str>>;

    /// Called once before any other method.
    fn init(&mut self, threads: usize) -> Result<(), PoolError>;

    /// Queues a job. Returns whether an idle worker could start a job now.
    fn push(&mut self, job: Job, now: Instant) -> bool;

    /// Picks a job for an idle worker.
    fn next(&mut self, worker: usize, now: Instant) -> Option<Job>;

    /// Whether an idle worker could start a job now.
    fn runnable(&self) -> bool;

    /// Picks a job for a worker waiting inside a running job. Jobs of the awaited group and
    /// lane ignore limits; a policy may also return other work.
    fn help(&mut self, worker: usize, want: Help, now: Instant) -> Option<Job>;

    /// The innermost job started on this worker has finished.
    fn finish(&mut self, worker: usize, now: Instant);

    /// Pause the innermost segment and return its worker's compute permit.
    /// Custom policies may leave work charged and return false. A true result
    /// is paired with one successful `try_resume` before help or finish.
    fn suspend(&mut self, _worker: usize, _now: Instant) -> bool {
        false
    }

    /// Try to reclaim a permit for a suspended worker under the pool lock.
    fn try_resume(&mut self, _worker: usize, _now: Instant) -> bool {
        true
    }

    /// Whether the schedule participates in external compute admission.
    fn supports_external(&self) -> bool {
        false
    }

    /// Return true after charging a permit, false when full. Each grant
    /// receives exactly one release, possibly after pool shutdown.
    fn try_external(&mut self) -> bool {
        false
    }

    fn release_external(&mut self) {}

    /// Collect worker occupancy, worker time, and queue length without
    /// scanning queued tasks. The pool adds external counters separately.
    fn pressure(&self, _now: Instant) -> Option<PoolPressure> {
        None
    }

    /// Removes a queued job.
    fn remove(&mut self, key: JobKey, now: Instant) -> Option<Job>;

    /// Removes every queued job of a group. The group was cancelled or released and submits
    /// nothing more; its running jobs still finish.
    fn remove_group(&mut self, group: u64, out: &mut Vec<Job>);

    /// Removes every queued job.
    fn remove_all(&mut self, out: &mut Vec<Job>);

    /// Whether no job is queued.
    fn is_empty(&self) -> bool;

    /// Fills `busy`, `active_groups` and `lanes`.
    fn stats(&self, now: Instant, out: &mut PoolStats);
}

/// How a lane orders its groups.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum GroupOrder {
    /// By group creation.
    Fifo,
    /// By virtual arrival. Each task is keyed when submitted: its group's creation time plus
    /// `stretch` × the worker time the group has used in this lane (including the elapsed
    /// part of its running tasks, and the part of its open batches' estimates their measured
    /// time has not yet covered) ÷ the pool's threads. The lane runs the group whose oldest
    /// queued task has the least key; ties go by submission. A group that has used much of the
    /// machine moves back by a bounded amount, so groups that arrived in the meantime go first.
    /// `stretch = 0` is creation order.
    Service { stretch: f32 },
}

/// One lane of [`LaneScheduler`].
#[derive(Clone, Debug)]
pub struct LaneConfig {
    pub name: String,
    /// Strict priority: a runnable task of a higher tier always starts first.
    pub tier: u8,
    /// Share of worker time among runnable lanes of the same tier; at least 1.
    pub weight: u32,
    /// At most this many of the lane's tasks run at once.
    pub max_threads: Option<usize>,
    /// Workers kept available for this lane while it runs fewer tasks than this.
    pub reserved: usize,
    /// At most this many tasks of one group run at once in this lane.
    pub group_parallel: Option<usize>,
    /// Which group of the lane runs next.
    pub order: GroupOrder,
    /// A group whose oldest queued task waited longer than this goes ahead of the groups that
    /// have not. `Duration::MAX` disables aging.
    pub aging: Duration,
    /// Tasks running longer than this are counted in [`LaneStats::long_tasks`].
    pub long_task: Duration,
}

impl LaneConfig {
    /// Tier 0, weight 1, no limits, no reservation, groups in creation order, no aging, no
    /// long-task threshold.
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            tier: 0,
            weight: 1,
            max_threads: None,
            reserved: 0,
            group_parallel: None,
            order: GroupOrder::Fifo,
            aging: Duration::MAX,
            long_task: Duration::MAX,
        }
    }
}

/// The built-in schedule. See the crate documentation for its rules.
pub struct LaneScheduler {
    lanes: Vec<LaneState>,
    /// Lane indices by tier, highest tier first.
    tiers: Vec<Vec<usize>>,
    /// Groups that submitted and have not been removed. A group's state lives until it is
    /// cancelled or released, so the service it received carries over between its bursts.
    groups: HashMap<u64, GroupState, BuildHasherDefault<IdHasher>>,
    /// Groups with pending work.
    active: usize,
    workers: Vec<Vec<Segment>>,
    /// Maximum number of simultaneous compute segments.
    parallelism: usize,
    suspended: usize,
    /// Compute slots reserved by lanes that are below their active target.
    compute_unmet: usize,
    /// Workers running a job they took through `next`.
    busy: usize,
    /// Σ max(reserved − picked, 0) over lanes; never exceeds `workers.len() − busy`.
    unmet: usize,
    lend: bool,
    epoch: Instant,
}

struct LaneState {
    name: Arc<str>,
    tier: u8,
    inverse_weight: f64,
    max_threads: usize,
    reserved: usize,
    group_parallel: usize,
    order: Order,
    aging: Option<u64>,
    long_task: u64,
    queued: usize,
    /// Jobs started through `next`; reservations count these.
    picked: usize,
    /// Picked workers currently yielding a compute permit.
    suspended: usize,
    /// Picked plus lent jobs; `max_threads` counts these.
    running: usize,
    /// Started jobs of every kind, paused or not.
    executing: usize,
    /// Eligible groups (queued work, below `group_parallel`) whose oldest job has not aged,
    /// by rank.
    fresh: BTreeSet<Rank>,
    /// `fresh` keyed by the queue time of each group's oldest job, to find aging groups.
    by_age: BTreeSet<(u64, u64)>,
    /// Eligible groups whose oldest job has aged, by rank.
    aged: BTreeSet<Rank>,
    /// Virtual time: completed worker time divided by weight.
    vtime: f64,
    /// Segments currently being timed, and the sum of their start times.
    live: u64,
    live_since: u128,
    completed: u64,
    run: u128,
    long: u64,
    wait: Histogram,
}

#[derive(Clone, Copy)]
enum Order {
    Fifo,
    /// Nanoseconds of delay per nanosecond of service: stretch ÷ threads.
    Service(f64),
}

/// A group's position in a lane: (key, sequence, group). Creation order uses the group id as
/// key; service order uses the key and submission sequence of the group's oldest job.
type Rank = (u64, u64, u64);

#[derive(Clone, Copy, Eq, PartialEq)]
enum Slot {
    Out,
    Fresh { rank: Rank, since: u64 },
    Aged { rank: Rank },
}

struct Queued {
    /// The service-order key, fixed at submission.
    key: u64,
    job: Job,
}

struct GroupLane {
    queue: VecDeque<Queued>,
    running: usize,
    slot: Slot,
    /// Worker time the group's finished or paused jobs have used in this lane.
    service: u64,
    /// The group's segments being timed in this lane, and the sum of their start times.
    live: u64,
    live_since: u128,
    /// Batches submitted with an estimate that still have jobs queued or running.
    batches: Vec<Charge>,
    /// Keep the sum exact so removing one estimate cannot erase another.
    credit: u128,
    /// The subset of `live` that belongs to `batches`, and the sum of their start times.
    batch_live: u64,
    batch_live_since: u128,
}

/// An open batch's estimate.
struct Charge {
    batch: u64,
    /// The part of the estimate that the batch's finished or paused segments have not covered.
    credit: u64,
    /// Jobs not yet finished or removed.
    units: usize,
}

fn elapsed(live: u64, live_since: u128, now: u64) -> u64 {
    let running = (u128::from(live) * u128::from(now)).saturating_sub(live_since);
    u64::try_from(running).unwrap_or(u64::MAX)
}

impl GroupLane {
    /// Worker time used so far, counting the elapsed part of running jobs (a job submitted
    /// by a running pass, or right after one published its result, sees that pass's time) and
    /// the estimates of open batches. A running batch job's elapsed time is taken out of the
    /// credit, so it counts once: a single batch contributes the larger of its estimate and
    /// its time so far.
    fn used(&self, now: u64) -> u64 {
        let credit = self.credit.saturating_sub(u128::from(elapsed(
            self.batch_live,
            self.batch_live_since,
            now,
        )));
        self.service
            .saturating_add(elapsed(self.live, self.live_since, now))
            .saturating_add(u64::try_from(credit).unwrap_or(u64::MAX))
    }

    fn open(&mut self, estimate: &Estimate) {
        if self
            .batches
            .iter()
            .all(|charge| charge.batch != estimate.batch)
        {
            let work = u64::try_from(estimate.work.as_nanos()).unwrap_or(u64::MAX);
            self.batches.push(Charge {
                batch: estimate.batch,
                credit: work,
                units: estimate.units,
            });
            self.credit += u128::from(work);
        }
    }

    /// One job of a batch finished or was removed. The batch closes with its last job and
    /// drops whatever of its estimate is still uncovered.
    fn close_unit(&mut self, batch: u64) {
        let Some(index) = self.batches.iter().position(|charge| charge.batch == batch) else {
            return;
        };
        let charge = &mut self.batches[index];
        charge.units -= 1;
        if charge.units == 0 {
            self.credit -= u128::from(charge.credit);
            self.batches.swap_remove(index);
        }
    }

    fn start_timing(&mut self, now: u64, batch: Option<u64>) {
        self.live += 1;
        self.live_since += u128::from(now);
        if batch.is_some() {
            self.batch_live += 1;
            self.batch_live_since += u128::from(now);
        }
    }

    fn stop_timing(&mut self, since: u64, ran: u64, batch: Option<u64>) {
        self.live -= 1;
        self.live_since -= u128::from(since);
        self.service = self.service.saturating_add(ran);
        let Some(batch) = batch else { return };
        self.batch_live -= 1;
        self.batch_live_since -= u128::from(since);
        if let Some(charge) = self.batches.iter_mut().find(|charge| charge.batch == batch) {
            let covered = charge.credit.min(ran);
            charge.credit -= covered;
            self.credit -= u128::from(covered);
        }
    }
}

struct GroupState {
    lanes: Box<[GroupLane]>,
    /// Queued plus executing jobs over all lanes.
    pending: usize,
    /// Group creation time.
    created: u64,
    /// Cancelled or released: the state goes once nothing of the group is pending.
    closed: bool,
}

/// How a job came to run on a worker.
#[derive(Clone, Copy, Eq, PartialEq)]
enum Start {
    /// Taken by an idle worker through `next`: occupies the worker, counts against all limits.
    Picked,
    /// Taken by a waiting worker from the awaited group and lane: counts against no limit.
    Helped,
    /// Taken by a waiting worker from another group (see `lend_waiting_workers`): counts
    /// against `max_threads` and `group_parallel` but not reservations, as the worker is
    /// already occupied.
    Lent,
}

/// A job started on a worker. Only the innermost segment of a worker is timed.
struct Segment {
    lane: usize,
    group: u64,
    since: u64,
    own: u64,
    start: Start,
    /// The estimated batch the job belongs to.
    batch: Option<u64>,
}

impl LaneScheduler {
    pub fn new(lanes: Vec<LaneConfig>) -> Result<Self, PoolError> {
        let invalid = |message: String| Err(PoolError::InvalidConfig(message));
        if lanes.is_empty() {
            return invalid("at least one lane is required".into());
        }
        for (index, lane) in lanes.iter().enumerate() {
            let name = &lane.name;
            if name.is_empty() {
                return invalid(format!("lane {index} has no name"));
            }
            if lanes[..index].iter().any(|other| &other.name == name) {
                return invalid(format!("lane {name} is defined twice"));
            }
            if lane.weight == 0 {
                return invalid(format!("lane {name}: weight must be positive"));
            }
            if lane.max_threads == Some(0) || lane.group_parallel == Some(0) {
                return invalid(format!("lane {name}: limits must be positive"));
            }
            if lane.max_threads.is_some_and(|max| lane.reserved > max) {
                return invalid(format!("lane {name}: reserved exceeds max_threads"));
            }
            if let GroupOrder::Service { stretch } = lane.order
                && !(stretch.is_finite() && stretch >= 0.0)
            {
                return invalid(format!(
                    "lane {name}: stretch must be finite and non-negative"
                ));
            }
        }
        let mut tiers: Vec<u8> = lanes.iter().map(|lane| lane.tier).collect();
        tiers.sort_unstable_by(|a, b| b.cmp(a));
        tiers.dedup();
        let tiers = tiers
            .into_iter()
            .map(|tier| {
                (0..lanes.len())
                    .filter(|&l| lanes[l].tier == tier)
                    .collect()
            })
            .collect();
        let nanos = |duration: Duration| u64::try_from(duration.as_nanos()).unwrap_or(u64::MAX);
        let lanes = lanes
            .into_iter()
            .map(|lane| LaneState {
                name: lane.name.into(),
                tier: lane.tier,
                inverse_weight: 1.0 / f64::from(lane.weight),
                max_threads: lane.max_threads.unwrap_or(usize::MAX),
                reserved: lane.reserved,
                group_parallel: lane.group_parallel.unwrap_or(usize::MAX),
                // Scaled by the thread count in `init`.
                order: match lane.order {
                    GroupOrder::Fifo => Order::Fifo,
                    GroupOrder::Service { stretch } => Order::Service(f64::from(stretch)),
                },
                aging: (lane.aging != Duration::MAX).then(|| nanos(lane.aging)),
                long_task: nanos(lane.long_task),
                queued: 0,
                picked: 0,
                suspended: 0,
                running: 0,
                executing: 0,
                fresh: BTreeSet::new(),
                by_age: BTreeSet::new(),
                aged: BTreeSet::new(),
                vtime: 0.0,
                live: 0,
                live_since: 0,
                completed: 0,
                run: 0,
                long: 0,
                wait: Histogram::default(),
            })
            .collect();
        Ok(Self {
            lanes,
            tiers,
            groups: HashMap::default(),
            active: 0,
            workers: Vec::new(),
            parallelism: 0,
            suspended: 0,
            compute_unmet: 0,
            busy: 0,
            unmet: 0,
            lend: false,
            epoch: Instant::now(),
        })
    }

    /// Lets a worker that waits inside a task, with nothing left to help in the awaited group,
    /// run a queued task of another group in the same lane instead of blocking. The task is
    /// chosen and limited as by `next`, except that reservations do not apply. Off by default:
    /// it keeps the worker busy, but the waiting task may resume later than its work finished.
    pub fn lend_waiting_workers(mut self, lend: bool) -> Self {
        self.lend = lend;
        self
    }

    fn nanos(&self, at: Instant) -> u64 {
        u64::try_from(at.saturating_duration_since(self.epoch).as_nanos()).unwrap_or(u64::MAX)
    }

    pub(crate) fn with_parallelism(mut self, parallelism: usize) -> Self {
        self.parallelism = parallelism;
        self
    }

    /// Physical reservations and compute reservations are independent. A wait
    /// retains its OS thread and lane/group admission, but yields one permit.
    fn permit_available(&self, lane: &LaneState) -> bool {
        let free = self.parallelism - (self.busy - self.suspended);
        free > 0 && (lane.picked - lane.suspended < lane.reserved || free > self.compute_unmet)
    }

    /// Whether `next` may start a task of this lane now, ignoring tiers and fairness.
    fn startable(&self, l: usize) -> bool {
        let lane = &self.lanes[l];
        let idle = self.workers.len() - self.busy;
        // Starting above the reservation consumes an idle worker that no reservation needs.
        idle > 0
            && lane.has_ready()
            && lane.running < lane.max_threads
            && (lane.picked < lane.reserved || idle > self.unmet)
            && self.permit_available(lane)
    }

    /// A lane that becomes active resumes at the tier's progress, without credit for idling.
    fn activate(&mut self, l: usize, now: u64) {
        let tier = self.lanes[l].tier;
        let floor = self
            .lanes
            .iter()
            .enumerate()
            .filter(|&(other, lane)| other != l && lane.tier == tier && lane.is_active())
            .map(|(_, lane)| lane.effective(now))
            .min_by(f64::total_cmp);
        if let Some(floor) = floor {
            let lane = &mut self.lanes[l];
            lane.vtime = lane.vtime.max(floor);
        }
    }

    fn promote(&mut self, l: usize, now: u64) {
        let lane = &mut self.lanes[l];
        let Some(aging) = lane.aging else { return };
        while let Some(&(since, group)) = lane.by_age.first() {
            if now.saturating_sub(since) <= aging {
                break;
            }
            lane.by_age.pop_first();
            let entry = &mut self.groups.get_mut(&group).unwrap().lanes[l];
            let Slot::Fresh { rank, .. } = entry.slot else {
                unreachable!("an aging group is fresh");
            };
            lane.fresh.remove(&rank);
            lane.aged.insert(rank);
            entry.slot = Slot::Aged { rank };
        }
    }

    /// Pops the oldest job of a group in a lane and re-files the group by its new oldest job.
    fn take_front(&mut self, l: usize, group: u64, now: u64, counted: bool) -> Job {
        let epoch = self.epoch;
        let lane = &mut self.lanes[l];
        let entry = &mut self.groups.get_mut(&group).unwrap().lanes[l];
        let job = entry.queue.pop_front().unwrap().job;
        lane.queued -= 1;
        entry.running += usize::from(counted);
        lane.refile(group, entry, now, epoch);
        job
    }

    /// Removes a specific queued job; the group keeps counting it as pending.
    fn extract(&mut self, key: JobKey, now: u64) -> Option<Job> {
        let epoch = self.epoch;
        let lane = &mut self.lanes[key.lane];
        let entry = &mut self.groups.get_mut(&key.group)?.lanes[key.lane];
        let index = entry
            .queue
            .iter()
            .position(|queued| queued.job.key.id == key.id)?;
        let queued = if index == 0 {
            let queued = entry.queue.pop_front();
            lane.refile(key.group, entry, now, epoch);
            queued
        } else {
            entry.queue.remove(index)
        };
        lane.queued -= 1;
        queued.map(|queued| queued.job)
    }

    fn begin(&mut self, worker: usize, job: &Job, now: u64, start: Start) {
        if let Some(outer) = self.workers[worker].last_mut() {
            let lane = &mut self.lanes[outer.lane];
            let ran = now.saturating_sub(outer.since);
            lane.charge(ran);
            lane.stop_timing(outer.since);
            outer.own += ran;
            self.groups.get_mut(&outer.group).unwrap().lanes[outer.lane].stop_timing(
                outer.since,
                ran,
                outer.batch,
            );
        }
        let batch = job.estimate.map(|estimate| estimate.batch);
        self.groups.get_mut(&job.key.group).unwrap().lanes[job.key.lane].start_timing(now, batch);
        let waited = now.saturating_sub(self.nanos(job.queued_at));
        let lane = &mut self.lanes[job.key.lane];
        lane.wait.record(waited);
        lane.executing += 1;
        lane.start_timing(now);
        if start == Start::Picked {
            if lane.picked < lane.reserved {
                self.unmet -= 1;
            }
            if lane.picked - lane.suspended < lane.reserved {
                self.compute_unmet -= 1;
            }
            lane.picked += 1;
            self.busy += 1;
        }
        lane.running += usize::from(start != Start::Helped);
        self.workers[worker].push(Segment {
            lane: job.key.lane,
            group: job.key.group,
            since: now,
            own: 0,
            start,
            batch,
        });
    }

    /// Called when a group's pending count reaches zero.
    fn settle(&mut self, group: u64) {
        self.active -= 1;
        if self.groups[&group].closed {
            self.groups.remove(&group);
        }
    }
}

impl LaneState {
    fn is_active(&self) -> bool {
        self.queued > 0 || self.executing > 0
    }

    fn has_ready(&self) -> bool {
        !self.fresh.is_empty() || !self.aged.is_empty()
    }

    fn in_progress(&self, now: u64) -> u128 {
        (u128::from(self.live) * u128::from(now)).saturating_sub(self.live_since)
    }

    /// Virtual time counting the elapsed part of running tasks.
    fn effective(&self, now: u64) -> f64 {
        self.vtime + self.in_progress(now) as f64 * self.inverse_weight
    }

    fn charge(&mut self, nanos: u64) {
        self.vtime += nanos as f64 * self.inverse_weight;
        self.run += u128::from(nanos);
    }

    fn start_timing(&mut self, now: u64) {
        self.live += 1;
        self.live_since += u128::from(now);
    }

    fn stop_timing(&mut self, since: u64) {
        self.live -= 1;
        self.live_since -= u128::from(since);
    }

    /// Files a group under the slot its queue and parallelism now call for, touching the
    /// sets only when the slot changes.
    fn refile(&mut self, group: u64, entry: &mut GroupLane, now: u64, epoch: Instant) {
        let slot = match entry.queue.front() {
            Some(front) if entry.running < self.group_parallel => {
                let rank = match self.order {
                    Order::Fifo => (group, 0, group),
                    Order::Service(_) => (front.key, front.job.key.id, group),
                };
                match self.aging {
                    // Without aging the queue time is never consulted.
                    None => Slot::Fresh { rank, since: 0 },
                    Some(aging) => {
                        let since = u64::try_from(
                            front
                                .job
                                .queued_at
                                .saturating_duration_since(epoch)
                                .as_nanos(),
                        )
                        .unwrap_or(u64::MAX);
                        if now.saturating_sub(since) > aging {
                            Slot::Aged { rank }
                        } else {
                            Slot::Fresh { rank, since }
                        }
                    }
                }
            }
            _ => Slot::Out,
        };
        let old = std::mem::replace(&mut entry.slot, slot);
        if old == slot {
            return;
        }
        match old {
            Slot::Out => {}
            Slot::Aged { rank } => {
                self.aged.remove(&rank);
            }
            Slot::Fresh { rank, since } => {
                self.fresh.remove(&rank);
                if self.aging.is_some() {
                    self.by_age.remove(&(since, group));
                }
            }
        }
        match slot {
            Slot::Out => {}
            Slot::Aged { rank } => {
                self.aged.insert(rank);
            }
            Slot::Fresh { rank, since } => {
                self.fresh.insert(rank);
                if self.aging.is_some() {
                    self.by_age.insert((since, group));
                }
            }
        }
    }

    /// The group to run next: aged groups first, then the least rank.
    fn first(&self) -> u64 {
        self.aged.first().or_else(|| self.fresh.first()).unwrap().2
    }
}

impl Schedule for LaneScheduler {
    fn lanes(&self) -> Vec<Arc<str>> {
        self.lanes.iter().map(|lane| lane.name.clone()).collect()
    }

    fn init(&mut self, threads: usize) -> Result<(), PoolError> {
        if self.parallelism == 0 {
            self.parallelism = threads;
        }
        let total = self.lanes.iter().try_fold(0usize, |sum, lane| {
            sum.checked_add(lane.reserved)
                .ok_or_else(|| PoolError::InvalidConfig("reservation total overflow".into()))
        })?;
        if total > self.parallelism {
            return Err(PoolError::InvalidConfig(
                "reservations exceed compute parallelism".into(),
            ));
        }
        for lane in &self.lanes {
            // Every lane must be able to start a task while all other reservations are idle.
            if total - lane.reserved >= self.parallelism {
                return Err(PoolError::InvalidConfig(format!(
                    "lane {}: reservations of other lanes leave it no worker",
                    lane.name
                )));
            }
        }
        for lane in &mut self.lanes {
            if let Order::Service(stretch) = &mut lane.order {
                *stretch /= self.parallelism as f64;
            }
        }
        self.compute_unmet = total;
        self.unmet = total;
        self.workers = (0..threads).map(|_| Vec::with_capacity(4)).collect();
        Ok(())
    }

    fn push(&mut self, job: Job, now: Instant) -> bool {
        let now = self.nanos(now);
        let JobKey { group, lane: l, .. } = job.key;
        if !self.lanes[l].is_active() {
            self.activate(l, now);
        }
        let count = self.lanes.len();
        let created = self.nanos(job.group_created());
        let state = self.groups.entry(group).or_insert_with(|| GroupState {
            lanes: (0..count)
                .map(|_| GroupLane {
                    queue: VecDeque::new(),
                    running: 0,
                    slot: Slot::Out,
                    service: 0,
                    live: 0,
                    live_since: 0,
                    batches: Vec::new(),
                    credit: 0,
                    batch_live: 0,
                    batch_live_since: 0,
                })
                .collect(),
            pending: 0,
            created,
            closed: false,
        });
        self.active += usize::from(state.pending == 0);
        state.pending += 1;
        let entry = &mut state.lanes[l];
        if let Some(estimate) = &job.estimate {
            entry.open(estimate);
        }
        let lane = &mut self.lanes[l];
        let key = match lane.order {
            Order::Fifo => 0,
            // Saturating conversion: an enormous delay stays at the end of the order.
            Order::Service(scale) => state
                .created
                .saturating_add((scale * entry.used(now) as f64) as u64),
        };
        entry.queue.push_back(Queued { key, job });
        lane.queued += 1;
        if entry.slot == Slot::Out {
            lane.refile(group, entry, now, self.epoch);
        }
        self.startable(l)
    }

    fn next(&mut self, worker: usize, now: Instant) -> Option<Job> {
        let now = self.nanos(now);
        let mut choice = None;
        for tier in &self.tiers {
            choice = tier
                .iter()
                .copied()
                .filter(|&l| self.startable(l))
                .map(|l| (self.lanes[l].effective(now), l))
                .min_by(|a, b| a.0.total_cmp(&b.0));
            if choice.is_some() {
                break;
            }
        }
        let (_, l) = choice?;
        self.promote(l, now);
        let group = self.lanes[l].first();
        let job = self.take_front(l, group, now, true);
        self.begin(worker, &job, now, Start::Picked);
        Some(job)
    }

    fn runnable(&self) -> bool {
        (0..self.lanes.len()).any(|l| self.startable(l))
    }

    fn help(&mut self, worker: usize, want: Help, now: Instant) -> Option<Job> {
        let now = self.nanos(now);
        if let Some(job) = want.job.and_then(|key| self.extract(key, now)) {
            self.begin(worker, &job, now, Start::Helped);
            return Some(job);
        }
        let own = self
            .groups
            .get(&want.group)
            .and_then(|state| state.lanes.get(want.lane))
            .is_some_and(|entry| !entry.queue.is_empty());
        if own {
            // Pending is unchanged: the job moves from queued to executing.
            let job = self.take_front(want.lane, want.group, now, false);
            self.begin(worker, &job, now, Start::Helped);
            return Some(job);
        }
        let l = want.lane;
        let lane = self.lanes.get(l)?;
        if !self.lend || !lane.has_ready() || lane.running >= lane.max_threads {
            return None;
        }
        self.promote(l, now);
        let group = self.lanes[l].first();
        let job = self.take_front(l, group, now, true);
        self.begin(worker, &job, now, Start::Lent);
        Some(job)
    }

    fn supports_external(&self) -> bool {
        true
    }

    fn try_external(&mut self) -> bool {
        // External work has no OS worker or lane. Borrow only a compute
        // slot above every unmet reservation, including suspended output.
        if self.parallelism - (self.busy - self.suspended) <= self.compute_unmet {
            return false;
        }
        self.parallelism -= 1;
        true
    }

    fn release_external(&mut self) {
        self.parallelism += 1;
    }

    fn pressure(&self, now: Instant) -> Option<PoolPressure> {
        let now = self.nanos(now);
        let mut p = PoolPressure {
            computing_workers: self.busy - self.suspended,
            ..Default::default()
        };
        let mut nanos = 0u128;
        for lane in &self.lanes {
            p.queued_tasks += lane.queued;
            nanos += lane.run + lane.in_progress(now);
        }
        p.compute_duration = Duration::from_nanos(nanos.try_into().unwrap_or(u64::MAX));
        Some(p)
    }

    fn suspend(&mut self, worker: usize, now: Instant) -> bool {
        let now = self.nanos(now);
        let stack = &mut self.workers[worker];
        let Some(root) = stack.first() else {
            return false;
        };
        if root.start != Start::Picked {
            return false;
        }
        let lane = &mut self.lanes[root.lane];
        lane.suspended += 1;
        self.suspended += 1;
        if lane.picked - lane.suspended < lane.reserved {
            self.compute_unmet += 1;
        }
        // The outermost job owns the reservation, but a nested helper in a
        // different lane may be doing the work for which time is charged.
        let current = stack.last_mut().unwrap();
        let ran = now.saturating_sub(current.since);
        current.own += ran;
        self.lanes[current.lane].charge(ran);
        self.lanes[current.lane].stop_timing(current.since);
        self.groups.get_mut(&current.group).unwrap().lanes[current.lane].stop_timing(
            current.since,
            ran,
            current.batch,
        );
        true
    }

    fn try_resume(&mut self, worker: usize, now: Instant) -> bool {
        let now = self.nanos(now);
        let root = self.workers[worker][0].lane;
        if !self.permit_available(&self.lanes[root]) {
            return false;
        }
        let lane = &mut self.lanes[root];
        if lane.picked - lane.suspended < lane.reserved {
            self.compute_unmet -= 1;
        }
        lane.suspended -= 1;
        self.suspended -= 1;
        let current = self.workers[worker].last_mut().unwrap();
        current.since = now;
        self.lanes[current.lane].start_timing(now);
        self.groups.get_mut(&current.group).unwrap().lanes[current.lane]
            .start_timing(now, current.batch);
        true
    }

    fn finish(&mut self, worker: usize, now: Instant) {
        let now = self.nanos(now);
        let epoch = self.epoch;
        let segment = self.workers[worker]
            .pop()
            .expect("finish without a started job");
        let lane = &mut self.lanes[segment.lane];
        let ran = now.saturating_sub(segment.since);
        lane.charge(ran);
        lane.stop_timing(segment.since);
        lane.completed += 1;
        lane.long += u64::from(segment.own + ran > lane.long_task);
        lane.executing -= 1;
        let state = self.groups.get_mut(&segment.group).unwrap();
        state.pending -= 1;
        let entry = &mut state.lanes[segment.lane];
        entry.stop_timing(segment.since, ran, segment.batch);
        if let Some(batch) = segment.batch {
            entry.close_unit(batch);
        }
        if segment.start == Start::Picked {
            lane.picked -= 1;
            if lane.picked < lane.reserved {
                self.unmet += 1;
            }
            if lane.picked - lane.suspended < lane.reserved {
                self.compute_unmet += 1;
            }
            self.busy -= 1;
        }
        if segment.start != Start::Helped {
            lane.running -= 1;
            let entry = &mut state.lanes[segment.lane];
            entry.running -= 1;
            lane.refile(segment.group, entry, now, epoch);
        }
        if state.pending == 0 {
            self.settle(segment.group);
        }
        if let Some(outer) = self.workers[worker].last_mut() {
            outer.since = now;
            self.lanes[outer.lane].start_timing(now);
            self.groups.get_mut(&outer.group).unwrap().lanes[outer.lane]
                .start_timing(now, outer.batch);
        }
    }

    fn remove(&mut self, key: JobKey, now: Instant) -> Option<Job> {
        let now = self.nanos(now);
        let job = self.extract(key, now)?;
        let state = self.groups.get_mut(&key.group).unwrap();
        if let Some(estimate) = &job.estimate {
            state.lanes[key.lane].close_unit(estimate.batch);
        }
        state.pending -= 1;
        if state.pending == 0 {
            self.settle(key.group);
        }
        Some(job)
    }

    fn remove_group(&mut self, group: u64, out: &mut Vec<Job>) {
        let epoch = self.epoch;
        let Some(state) = self.groups.get_mut(&group) else {
            return;
        };
        let before = state.pending;
        for (l, entry) in state.lanes.iter_mut().enumerate() {
            let lane = &mut self.lanes[l];
            lane.queued -= entry.queue.len();
            state.pending -= entry.queue.len();
            out.extend(entry.queue.drain(..).map(|queued| queued.job));
            // A closed group submits nothing more, so its keys no longer matter.
            entry.batches.clear();
            entry.credit = 0;
            lane.refile(group, entry, 0, epoch);
        }
        state.closed = true;
        if state.pending == 0 {
            self.active -= usize::from(before > 0);
            self.groups.remove(&group);
        }
    }

    fn remove_all(&mut self, out: &mut Vec<Job>) {
        let groups: Vec<u64> = self.groups.keys().copied().collect();
        for group in groups {
            self.remove_group(group, out);
        }
    }

    fn is_empty(&self) -> bool {
        self.lanes.iter().all(|lane| lane.queued == 0)
    }

    fn stats(&self, now: Instant, out: &mut PoolStats) {
        let now = self.nanos(now);
        let runs: Vec<u128> = self
            .lanes
            .iter()
            .map(|lane| lane.run + lane.in_progress(now))
            .collect();
        let total: u128 = runs.iter().sum();
        out.busy = self.busy;
        out.computing_workers = self.busy - self.suspended;
        out.helping_workers = self.workers.iter().filter(|stack| stack.len() > 1).count();
        out.compute_duration = Duration::from_nanos(u64::try_from(total).unwrap_or(u64::MAX));
        out.active_groups = self.active;
        out.lanes = self
            .lanes
            .iter()
            .zip(runs)
            .map(|(lane, run)| LaneStats {
                name: lane.name.clone(),
                queued: lane.queued,
                running: lane.executing,
                completed: lane.completed,
                run_time: Duration::from_nanos(u64::try_from(run).unwrap_or(u64::MAX)),
                wait_p50: lane.wait.quantile(0.5),
                wait_p99: lane.wait.quantile(0.99),
                long_tasks: lane.long,
                share: if total == 0 {
                    0.0
                } else {
                    run as f64 / total as f64
                },
            })
            .collect();
    }
}

/// Group ids are sequential; a multiplicative hash spreads them over the table.
#[derive(Default)]
struct IdHasher(u64);

impl Hasher for IdHasher {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.0 = (self.0.rotate_left(8) ^ u64::from(byte)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        }
    }

    fn write_u64(&mut self, value: u64) {
        self.0 = value.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    }
}
