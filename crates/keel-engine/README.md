# Driving a Keel engine

Use `keel_engine_protocol::EngineClient::spawn` or `connect` on a launch
worker. Inspect the returned offer and call `select_plan` with the required
scheduler owner and restart policy. The convenience selector chooses the
first legal combination, preferring a live handoff route for split-capable sessions. A deployment can narrow the roles and limits,
select a different offered backing or movement option, and set the required
shape policy before passing the plan to `EngineSession::bind`. Use
`bind_with_buffers` or `bind_selected` for component storage that must be attached before
preparation. These calls perform blocking control RPCs.

Use the session's accepted registration to advertise an endpoint. Keep
the extension table, device mappings and memory inventory on the node.
The in-process `Capabilities` view serves the managed scheduler and cache.
Cluster placement uses `keel_engine_protocol::Registration`.

## Storage

Set the per-device ceiling on `KvPoolSpec.memory.kv_cap`. The planner
includes every enabled kind and rank in that ceiling. Zero
`every_page_slots` selects binary search between the configured page
bounds. A nonzero value must fit the same physical budget. For a CUDA
workspace each rank must report a visible GPU UUID. Setting
`gpu_direct_rdma` requires successful direct registration.

Internal sessions have no workspace. A leased export supplies
`EngineSession.leased` with local layout IDs. Managed exports supply
a workspace and delegate slot assignment to the step scheduler.
An export must match the selected slot counts and part placements.
Host descriptors must be size-sealed writable memfds. Device descriptors
must describe whole POSIX-FD VMM allocations. Use
`RegionCatalog::export_versioned` with the owning node incarnation and
region generation when advertising a mapping to a peer.

## Reactor

Build a `RequestReplica` with `RequestReplica::new(session)` or a
`StepReplica` with `session.into_step(...)`. For custom step components,
use `Replica::builder(...).component(...).build_runtime()`. Both implement
`ReplicaRuntime` and can run through `ReplicaSource` or a single-owner
reactor holding `Box<dyn ReplicaRuntime>`.

1. Register `wait_fd()` once. On readiness or the earliest
   `next_deadline()`, call `poll` with a finite `PollBudget`. Schedule
   another turn immediately on `ReadyAgain`.
2. Submit `Command::Admit` with the attempt, authorized execution role and
   resource grant. `Admission::local` creates a local Generate admission.
   A rejection retains the complete command in `Rejected.command`.
3. Route output feedback by attempt and epoch. For externally admitted
   native streams, send `Command::Consumed` as downstream capacity returns.
   Both boundaries are cumulative. Local native streams replenish credit
   after a successful append. Exact native retries require the negotiated
   counter-by-output-index RNG mapping and complete retained history.
4. Handle managed `Notice::Move` through the authorized local mover and
   return `Command::TransferResult` after completion. Leased commands use
   the engine rings. Acknowledge a final disposition with
   `Command::AcknowledgeTransfer`. Retain quarantined grants.
5. Settle service accounting once on `Notice::Terminal`. Wait for
   `Notice::Retired` before returning request resources. Keep explicit
   transfer pins through their own release. Loss can withhold retirement.
   `Command::Drain` stops admission. `Command::Shutdown` cancels remaining
   streams and moves control teardown to a worker once references drain.

The executable examples in [contract.rs](tests/contract.rs) cover the
common runtime. [python_e2e.rs](tests/python_e2e.rs) exercises Python dummy
engines when both `KEEL_VLLM_REPO` and `KEEL_VLLM_PYTHON` are set.
Build the standalone mock in the same target directory before running
individual integration tests.
