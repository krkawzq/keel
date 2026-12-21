# CPU thread pool

`keel-multithread` runs synchronous closures on a fixed set of worker threads.
A `Pool` owns the workers. A **lane** groups related work under one scheduling
policy. A **group** carries a request's submission order, service history,
and cancellation state across tasks. A group can submit to several lanes.

Use this pool for CPU-intensive work such as [tokenization](../concepts/tokenization.md)
or image decoding. Await its results from an [event loop](runtime.md) so
other requests can advance while the workers compute.

## Dedicated synchronous batches

[IndexedPool](../../crates/keel-multithread/src/indexed.rs) runs short batches
on dedicated helpers. The thread budget includes one caller. Each concurrent
caller runs its own index zero and waits for all borrowed work in that batch,
including during unwinding. Submit independent indices. Large batches use
up to four queued ranges per helper, so two indices in one range may run
serially. A worker panic is reported after all published ranges drain.
Nested work on helpers runs inline. Use this mode
for blocking callers that can dedicate threads and need no scheduling lanes
or cancellation. Use `Group::scope` when tasks share a scheduled pool.

## Submit a request

Create a lane once with `LaneConfig`, look it up with `Pool::lane`, and
create a group with `Pool::group` for each request. Use `group.with_lane`
for another stage of the same request. Both lanes must belong to the pool
that created the group.

| Operation | Use case | Result |
| --- | --- | --- |
| `spawn` | One closure | `Task<R>` |
| `spawn_batch` | Independent items in one submission | `Batch<R>`, preserving input order |
| `spawn_batch_estimated` | A batch with an estimate of total worker time | Same ordering, with an advance service charge |
| `scope` | Tasks that borrow from the enclosing environment | The scope waits for all children before returning |

Submit a stage when its inputs are ready. A tokenizer can plan a request,
submit the independent encoding units as a batch, then assemble the
ordered results. The asynchronous caller holds no worker between stages.
Submitting another stage to the same group preserves its service history.

## How a worker selects a task

The [lane scheduler](../../crates/keel-multithread/src/sched.rs) makes the
following decisions under the pool lock. The worker runs the closure outside
the lock.

1. **Check eligibility.** A lane needs a ready group, room below
   `max_threads`, a free worker, and a compute permit. Starting a task
   above its lane's reservation must leave enough workers and permits
   for every other lane's unmet reservation.
2. **Choose a tier.** The highest tier with an eligible lane wins.
   A continuously runnable high tier can starve a lower tier.
3. **Choose a lane.** Within the tier, the smallest virtual time wins.
   The scheduler divides charged worker time by `weight` and includes
   elapsed time in running tasks. A lane returning from idle starts at
   least at the minimum active virtual time in its tier.
4. **Choose a group.** Exclude groups at their `group_parallel` limit in
   this lane. A group whose oldest item has waited longer than `aging`
   precedes fresh groups. The configured group order breaks ties within
   each class.
5. **Take the group's oldest queued task.** Completion order can differ
   when more than one worker runs the group.

`GroupOrder::Fifo` uses group creation order. With
`GroupOrder::Service { stretch }`, each task receives a key on submission.
The smallest key among eligible queue heads wins.

```text
key = group creation time + stretch × charged worker time in lane / compute parallelism
```

Charged time includes completed work, elapsed work, and the outstanding
portion of open batch estimates. Supply the sum of worker durations across
all items. A batch shares one key. As its jobs run, measured service replaces
the estimate. Finishing the batch removes any unused estimate. For example,
a new group submitting an estimated 8 ms of work at parallelism 4 with
`stretch = 2` receives a key 4 ms after creation. Later small requests can
start first without continually moving the original batch back.

## Serving defaults

The [node's serving configuration](../../crates/keel-node/src/execution.rs)
uses three lanes at the same tier with FIFO group order. Let `N` be the
effective compute ceiling. For an explicitly pinned serving pool this is
the smaller of the configured worker count and the number of unique logical
CPUs in its compute masks. Extra OS workers can cover blocked tasks without
increasing this ceiling.

| Lane | Weight | Reservation | Lane cap |
| --- | ---: | --- | --- |
| `preprocess` | 1 | 0 | Pool capacity |
| `media` | 1 | 0 | `max(1, floor(N / 2))` |
| `stream` | 4 | 1 when running decode with `N > 1`, otherwise 0 | Pool capacity |

A reservation can leave a worker idle during a prompt burst so output
processing can start promptly. With a single worker all lanes compete by
weighted service time. A long closure keeps its worker until it returns or
cooperatively waits. Split long operations at natural boundaries when
latency matters.

## Shared compute permits

Each node schedules tokenization, media, output and
[external constraint compilation](constraints.md) against one local
compute ceiling. The Router places a request on one worker node. Work
already running in that pool stays there.

The built-in scheduler also accepts independent supervisors through
`Pool::acquire_external(deadline, cancelled)`. Hold its `ExternalPermit`
until the external computation finishes or the child has retired. Each
permit charges one unit of CPU concurrency. A process can still create
threads, so bound its internal parallelism separately. Only running helpers
hold credits. Releasing a permit restores capacity to the other lanes.
Supervisors can use `Pool::worker_cpus()` to bind their helpers to the
union of the configured compute masks. Inherited affinity returns `None`.

A supervisor waits on its own thread until a worker yields capacity, the
absolute deadline expires, cancellation is observed, or shutdown begins.
Cancellation checks run outside the scheduling lock at intervals of up
to 10 ms while queued. A runtime loop must never call this blocking API.
The pool refuses requests from its own workers. A worker waiting for a
supervisor should use `blocking` around the wait. Wake suspended workers
first, then offer spare credits to supervisors in arrival order before
starting new tasks. A returning external credit gives eligible Rust work
the next turn. Unmet lane reservations remain available to their owners.
Custom schedules opt in via `Schedule::supports_external` and implement
the paired `try_external` and `release_external` operations.

For example, with 24 permits, four active helpers and one reserved output
slot, up to 19 other CPU tasks can compute while output remains idle.
When the helpers finish, that number returns to 23. The controller and
transport loops keep their own CPU bindings.

`Pool::try_pressure()` samples outstanding compute and wait counts without
blocking on the scheduler lock. The built-in sampler visits each lane once
without walking the request queues. A busy lock or unsupported schedule
returns `None`. Estimate occupancy from the difference in
`PoolPressure::compute_duration` between two samples divided by the elapsed
time and `Pool::parallelism()`. This measures time holding a permit,
including external permits. `PoolStats::compute_duration` covers only Rust
lanes. Both snapshots expose `external_duration` separately.

## Nested work and external waits

Await a task or batch in asynchronous code. Use `join` in synchronous code.
When a worker joins work from the same pool, it first tries the requested
job and then queued work of the same group and lane. This helping path
bypasses ordinary lane and group limits so nested joins can advance even
with one worker. Time accrues to the innermost active task. Enabling
`LaneScheduler::lend_waiting_workers` also lets an otherwise waiting worker
help other groups in the lane.

`Pool::with_parallelism(config, parallelism)` allows extra OS threads while
limiting the number of concurrent computations. Wrap an unavoidable external
wait in `keel_multithread::blocking` only if it can complete independently
of this pool. With the built-in scheduler the call retains the physical
thread and lane admission, yields a compute permit, and reacquires one
before returning, even during unwinding. Release locks needed by other
workers **inside** the closure. Reacquiring the permit can itself block.

## Cancellation and resource limits

- `Group::cancel` cancels queued and future submissions across the group's
  lanes. Running code can check `Group::is_cancelled` at safe points.
- Dropping a `Task` skips its queued job. `Task::detach` leaves it eligible.
  Losing the last `Group`, `Task`, or `Batch` handle cancels the group's
  remaining queue, including detached jobs.
- Dropping a batch skips unstarted items. On cancellation or panic a batch
  retains the first error and skips remaining queued work. Already running
  closures can still produce side effects.
- A scope drains even if its body panics. An unhandled child panic propagates
  after draining. Check cancellation before using partially filled buffers.
- Use a separate byte `Budget` for memory. Positive acquisitions wait in FIFO
  order. `try_acquire` returns `Ok(None)` for temporary pressure and an error
  for requests larger than capacity. Keep the permit until the last consumer
  releases the memory.

`Shutdown::Drain` rejects new groups while letting existing groups submit
more stages. Release their handles before waiting for shutdown.
`Shutdown::Cancel` discards queued jobs and waits for running work. On a
runtime loop, use `shutdown_async` to keep the loop responsive. A compute
worker can request shutdown of any pool without waiting for worker exit.
Call `shutdown` from an external owner when teardown must be complete
before proceeding.

## Diagnose queue delays

Compare two [pool snapshots](../../crates/keel-multithread/src/stats.rs).
Use differences in cumulative run time and completions for the interval.
Lane wait percentiles are lifetime histogram bucket bounds. High queue
depth with idle workers can reflect reservations or group limits. Inspect
`blocked_workers` and `resuming_workers` separately from compute occupancy.

Custom `Schedule` implementations run under the pool lock. Return jobs to
the pool for execution or disposal. Even dropping a closure can reenter the
pool through a destructor. Every job returned from `next` or `help` must
receive one `finish` on its worker, in stack order. See the
[scheduling tests](../../crates/keel-multithread/tests/sched.rs) and
[permit tests](../../crates/keel-multithread/tests/blocking.rs).
