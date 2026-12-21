# Event loops and service lifecycle

`keel-runtime` drives Linux file descriptors, timers, futures, and poll-based
components on explicitly assigned threads. A loop owns its task table, ready
queues, timer wheel, and epoll registrations. Once a loop adopts a task, that
loop polls and destroys its body. A remote thread can submit work, wake a
task, or request cancellation.

Use a future for a sequence of asynchronous operations. Implement
[`Source`](../../crates/keel-runtime/src/source.rs) for a component that
already has a progress function, such as a [Link](link.md) driver. Move CPU
work to the [compute pool](thread-pool.md) and synchronous waits to the
blocking pool.

## Choose a loop

Build a runtime with `Runtime::builder().add_loop(...).build()`. Loop IDs
follow insertion order. A dedicated loop (`LoopConfig::thread`) starts its own
driver. A current-thread loop (`LoopConfig::current`) progresses only while
the caller runs `block_on` or `run_on_current`.

| Caller | Operation | Ownership |
| --- | --- | --- |
| Any thread | `LoopHandle::spawn` | Transfer a `Send` future to the target loop. |
| Any thread | `LoopHandle::spawn_local` | Transfer a `Send` factory. Construct a potentially non-`Send` future on the target loop and return a `Send` result. |
| Loop thread | `Local::spawn_local` | Keep both the future and its result local. |
| Any thread | `LoopHandle::attach` or `attach_with` | Transfer a source or a factory that builds it on the target loop. |

Dropping a future's `JoinHandle` detaches the task. Call `abort` to request
cancellation. A running callback keeps control until it returns. An unwinding
task panic becomes a join error. The runtime can report the task name through
the panic hook.

## Implement a source

1. In `attach`, register nonblocking descriptors with the `Registrar` and
   retain each `FdKey`. Keep the descriptors open throughout registration.
   Install a deadline or save a waker if the source can progress without I/O.
   Wake the source explicitly if work may already be queued.
2. In `drive`, inspect `Cx::ready()`, `expired()`, and `woken()`. Several causes
   can arrive together. Drain work in bounded units, call `consume`, and check
   `should_yield()` after progress. Keep any unfinished batch in source state.
3. In `detach`, return resources to their owner and release external
   registrations. The registrar cleans up remaining loop registrations.
   An error returned from `attach` rolls back registrations and skips `detach`,
   so partially acquired resources need their own cleanup path.

| Return value | Next action |
| --- | --- |
| `Flow::Idle` | Wait for descriptor readiness, a deadline, or a wake. Ensure at least one can occur. |
| `Flow::Again` | Requeue runnable work. Another entry may occur in the same round with a fresh source budget. |
| `Flow::Done` | Finish normally and release the source. |

A synchronous owner can use `attach_blocking` on a dedicated loop. For a
current-thread loop, await `SourceHandle::attached()` inside `block_on`.
Successful attachment confirms registration. Check service readiness
separately. `SourceHandle::detach()` requests cancellation, and `finished()`
waits through destruction. Only normal completion returns `Ok(())`.

For future-based I/O, construct `AsyncFd` on the owning loop. It borrows a raw
descriptor and retains the latest waiting waker per direction. Try the
nonblocking operation after readiness and call `ReadyGuard::clear_ready()`
when it returns `WouldBlock`. Handle EOF and hangup explicitly. Leaving a
permanently writable descriptor armed in a level-triggered source can keep
the loop busy.

## Round and wakeup protocol

Each [round](../../crates/keel-runtime/src/event_loop.rs) advances timers,
processes I/O, takes remote submissions, recycles returned task storage, and
dispatches ready tasks. Futures and sources share the same queues. A waiting
normal-priority task gets a turn after at most 32 consecutive high-priority
dispatches, even across round boundaries.

| Loop setting | Default | Scope |
| --- | ---: | --- |
| `Budget::timers` | 1,024 | Timer expirations per round, plus up to eight slot migrations per unit |
| `Budget::fd_events` | 256 | Events per epoll batch |
| `Budget::tasks` | 512 | Ready task entries per round |
| `remote_budget` | 512 | Each of batch reversal and adoption per round |
| `source_budget` | 256 | Work units per `drive` call |
| `round_budget` | 0 | Soft monotonic time limit, disabled at zero |
| `io_interval` | 10 µs | Minimum spacing of nonblocking checks during busy rounds |

The loop takes remote submissions in batches and reverses each batch to
restore FIFO order. It finishes the current batch before taking another.
Pending reversal or adoption keeps the loop runnable. When another thread
releases the last reference to a pooled task, it can return the empty block
to its owner. Each size class accepts at most one cache capacity of returns
at once. The releasing thread frees excess blocks directly. A burst of
completed handles therefore leaves at most 3,328 blocks to recycle per round.

Repeated wakes can coalesce into one dispatch, so the producer must publish
the data before waking the consumer.

An idle loop probes registered descriptors independently of the busy I/O
interval. It can spin briefly, arm a timerfd for the next deadline, then wait
in epoll. The default adaptive spin policy caps the window at 50 µs.
`LoopConfig::spin(Duration::ZERO)` disables spinning.

The loop sets its sleeping flag and checks for work again before blocking.
After publishing work, a producer clears the flag and writes to eventfd if
it observed a sleeping loop. This ordering ensures that either the recheck
finds the work or the producer wakes the loop. A hard notifier error closes
the loop. Check the loop failure indicator before treating silence as idle.

## Time and deadlines

The [timer wheel](../../crates/keel-runtime/src/wheel.rs) uses eight levels of
64 slots at a base resolution of 1 µs. Generation numbers prevent a stale
timer key from canceling a reused entry. Scheduling delay can still exceed
the wheel resolution.

When a slot spans many deadlines, the loop redistributes its entries in
bounded slices. It resumes the unfinished slot in the next round, even
when no timer fired. Between slices, the loop still services I/O, remote
work and ready tasks. A timer inserted into the interrupted range or at a
past deadline joins an ordered list for its tick. This keeps the pending
slice finite and avoids reordering the full backlog. Earlier deadlines
fire first, with FIFO order at equal ticks. Canceling or resetting a timer
remains valid until expiry.

- `Cx::now()` uses the round's time sample. Relative sleeps read the clock
  when constructed. An expired source deadline is cleared before `drive`.
- A source owns one deadline. Use `set_earlier_deadline` when composing
  independent timers. Use `set_deadline` to replace it and `clear_deadline`
  to cancel it. Recompute the earliest pending deadline after every expiry.
- `interval` skips missed ticks. `timeout` polls the wrapped future first,
  so completion wins if both are ready on the same poll.
- Manual auto-advance requires exactly one loop. It can skip idle time to
  the next deadline once blocking work is quiescent. Round time budgets
  still use the system monotonic clock.

## Coordinate across loops

The [synchronization primitives](../../crates/keel-runtime/src/sync/mod.rs)
use wakers and work across loop, compute, and blocking threads.

| Need | Primitive | Behavior |
| --- | --- | --- |
| One result | `oneshot` | Dropping the sender lets the receiver observe closure. |
| Many producers, one consumer | Bounded `mpsc` | A full channel makes senders wait. Closing the receiver still allows draining accepted messages. |
| Batch delivery to a source | `mailbox()` | Install the source waker with `Mailbox::set_waker`. Posts coalesce wakes, and `drain` processes a snapshot outside the lock. |
| A state change | `Notify` | `notify_one` can store a single permit. `notify_waiters` includes already-created futures even before their first poll. |
| A concurrency limit | `Semaphore` | FIFO acquisition lets a large request delay smaller requests. Dropping a permit releases capacity. |

## CPU placement and blocking calls

`Topology::detect` enumerates the caller's affinity mask.
[`CpuPlan::new`](../../crates/keel-runtime/src/cpu.rs) allocates CPU sets for
loops, engine hosts, transport, compute workers, and blocking workers. The
default `ExclusiveCore` policy reserves the siblings of each loop CPU.
The builder applies the loop and blocking sets. Pass the other sets to the
components that create those threads.

Use `assert_may_block` at synchronous boundaries. On a loop it panics in
debug builds and records a violation in release builds, warning once per
call site. Never wait for a worker while holding a lock needed by its
completion path.

The [blocking pool](../../crates/keel-runtime/src/blocking.rs) grows to 16
threads by default and retires idle workers after 10 seconds. Set
`blocking_queue_limit` to bound queued jobs. `try_spawn_blocking` reports
`Full`, `Closed`, `Expired`, or `SpawnFailed` at admission. The optional
deadline bounds the latest start time. Dropping a queued handle skips the
job. Once a job starts, abandoning the result leaves the job running.

## Shutdown and diagnostics

`Runtime::shutdown` closes loop and blocking admission and cancels queued
work. Calls on a runtime loop or blocking worker return without joining
threads, including when stopping a different runtime. An external owner
can call `shutdown` again to join dedicated loops and wait for blocking
workers within their configured grace period.

[`Services`](../../crates/keel-runtime/src/service.rs) starts services in
dependency order and stops successful starts in reverse order, including
after a startup failure. Each stop deadline is capped by the remaining
global shutdown budget (30 seconds by default). A timed-out service must
release resources in its nonblocking `force` hook. Block signals before
starting worker threads if using signalfd shutdown.

Track `Runtime::stats()` for queue pressure, budget yields, callback latency,
and loop failures. Enable `latency_stats(true)` to separate remote intake,
dispatch, and timer delays. A time budget cannot preempt a long callback.
Use `yield_now().await` at bounded intervals when processing a stream of
immediately ready operations. It requeues the current task without a timer.
If timer delays rise alongside slow callbacks, split the callback before
tuning idle spin.

See [source lifecycle tests](../../crates/keel-runtime/tests/rt_source.rs),
[concurrent wakeups](../../crates/keel-runtime/tests/rt_wake.rs), and
[service shutdown](../../crates/keel-runtime/tests/svc_lifecycle.rs).

## Process telemetry

Serving processes sample [weak metric sources](../../crates/keel-observability/src/sources.rs)
on the observability worker every five seconds. Runtime, Link, pool and
fabric constructors register their existing counters automatically. Each
process accepts up to 256 samplers. Multiple instances contribute to the
same process totals. A busy lock defers its sample, preserving the previous
gauges and including accumulated counter changes on the next successful
read. The collector drops retired sources, so short-lived objects can
disappear before their final sample. Check
`keel_observability_source_skips_total`,
`keel_observability_source_rejections_total` and
`keel_observability_source_panics_total` when the sample is incomplete.

| Signal | Scope |
| --- | --- |
| `keel_runtime_loop_busy_nanoseconds_total`, `keel_runtime_loop_sleep_nanoseconds_total` | Cumulative time summed over loops. Divide the busy delta by the combined busy and sleeping deltas for a sampled ratio. |
| `keel_runtime_slow_callbacks_total`, `keel_runtime_task_panics_total`, `keel_runtime_blocking_calls_total` | Callback threshold crossings, isolated task panics and release-build blocking violations. |
| `keel_runtime_blocking_queued`, `keel_runtime_blocking_running` | Blocking pool pressure. |
| `keel_runtime_loop_worst_wake_p99_seconds`, `keel_runtime_loop_worst_timer_p99_seconds` | Maximum of the per-loop lifetime p99 values among loops with latency tracking enabled and at least one sample. |
| `keel_pool_queued_tasks`, `keel_pool_blocked_workers`, `keel_pool_worst_lane_wait_p99_seconds` | Compute pool backlog, explicit external waits and worst lifetime lane p99. |
| `keel_link_worst_rpc_p99_seconds`, `keel_link_round_trips_total` | Maximum of the lifetime RPC p99 across Links, after merging tracked method histograms within each Link, and their total observations. |
| `keel_link_normal_queued_bytes`, `keel_link_urgent_queued_bytes`, `keel_link_receive_paused` | Queued bytes by priority and number of Links with paused reads. |

Treat the worst p99 gauges as local diagnostics. They cannot be averaged
into a cluster percentile. The default runtime hooks emit structured events
for slow callbacks, blocking sites, loop or attach failures and task panics.
A slow callback logs once per task name for up to 256 names per runtime.
Use short, non-sensitive task and loop names. Custom warning or panic hooks
replace the corresponding default hook. Link session transitions include
local peer and session identifiers. Enable debug for receive pressure
transitions. The first and exhausted attempts of a dial report the failure
class and available OS error number.
