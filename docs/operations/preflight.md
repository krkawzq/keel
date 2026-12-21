# Launch preflight

Run [the inventory checker](../../scripts/preflight.py) as the intended
service user before launching a candidate or switching traffic. It reads
local files without sourcing shell code, starting the binary, contacting
peers or changing configuration. Use Python 3.11 or newer.

```sh
uv run --offline --no-project --python 3.12 python scripts/preflight.py \
  --master candidate/master.toml \
  --node west=candidate/west.toml \
  --worker east=candidate/east.toml \
  --gateway candidate/gateway.toml \
  --require-pool --require-pacing --check-local-commands \
  --max-template-bytes 900GiB \
  --cuda-bin candidate/bin/keel-deepseek-v41-serve
```

Use only the options relevant to this host. Exit 1 indicates the first
failed check. Exit 2 indicates invalid arguments. Resolve warnings before
proceeding. The checks complement the service's own TOML validation.

- Use the final rendered files and actual launch identities. Supply each
  node once, including existing owners that will overlap the new workers.
  Use `--worker NAME=FILE` for each managed preprocessor and `--node NAME=FILE`
  for the rest. A named role override with preprocessing enabled also
  requires a pool in strict mode. Repeated group membership and role templates
  sharing a host do not create additional node identities. Compare the inventory
  against the live master before allowing joins. When dynamic joins are
  disabled, or with `--require-named`, each name must appear under
  `roles.nodes` or in an explicit group member.
- A launcher may substitute an instance ID into a shared template. For
  example, a scheduler can set `NODE_NAME` to a physical host while the
  wrapper takes its logical name from `KEEL_NODE_NAME`. Use
  `--template-names` only for a source inventory where the launcher replaces
  every `node.name`. Pass the final logical names to the checker. It still
  rejects duplicate instances. Rerun without this flag on the rendered files
  before admitting a worker and verify that implicit host names resolve to
  the intended IDs.
- `--require-pool` checks router enforcement, presence of a listed preprocessor,
  and [local pool settings](../reference/configuration.md#constraint-compiler-pool).
  Automatic future assignments cannot be inferred from templates. Recheck
  the effective assignment and run a cold compile. Use `--check-local-commands`
  only when all listed commands should resolve on this machine.
- Each template reports local and pooled byte limits in that order. The
  example ceiling applies independently to each template. Use measured
  capacity for each host class. For example, 278 + 556 GiB of KV and
  22 + 44 GiB of Frontier consume 900 GiB before other overhead. Review
  allocations where Frontier equals or exceeds KV. Convert slot counts
  using actual page geometry and account for combined roles, staging,
  compiler memory, Engram and pinned buffers before comparing with the host
  budget. See [tier configuration](configuration.md).
- For delegated output pacing, set `KEEL_OUTPUT_PACING_KEY_FILE` in the
  service environment and add `--require-pacing`. This reads up to 4,097
  bytes, checks the 4,096-byte raw limit and requires at least 32 graphic
  ASCII bytes after trimming trailing CR/LF. Never pass a key on the command
  line. Confirm the actual gateway and relay agree through a private canary.
- Use `--cuda-bin` on the serving ELF to check embedded PTX entries for
  gather, scatter and page copies. Unset `KEEL_CUDA_NO_KERNELS` even when
  its value is zero. Run `scripts/check-release.sh` separately on the trusted
  release directory to check its manifest and verbs dependency. Check for
  empty driver files or toolkit stubs shadowing the real driver on the worker.
  Confirm runtime CUDA initialization and hardware copies on an isolated test
  worker. Embedded entry checks alone cannot certify device operation.

## Handoff checklist

1. Record the current revision, engine package, configuration, launch
   environment references and routing weights in protected rollback storage.
   Validate the candidate's complete version set, including IPC schema,
   compiler and vocabulary. Keep the current backend serving.
2. Inspect listener ownership on the target host using `ss -ltnp`. Resolve
   stale listeners by verifying supervisor, parent process and incarnation.
   Compiler helpers and resource trackers may outlive a failed worker.
   Never terminate a process based only on its name or port.
3. Check the container's PID 1 and supervisor restart policy. A node with
   `node.lifecycle.on_sigterm = "graceful_shutdown"` can exit successfully.
   A supervisor that restarts only on failure can then exit and lose the pod.
   Keep PID 1 alive. Use [managed workload drain](administration.md), wait
   for the workload-stopped receipt and use the approved in-place supervisor
   procedure. Do not signal a supervisor or assume SIGTERM restarts a worker.
4. Verify assigned replicas and healthy P and D capacity. Check readiness
   and run the [synthetic workload](../development/serving-soak.md) against
   an isolated endpoint, including a new strict schema, tools, ordinary
   generation, streaming cancellation and recovery. Verify pacing separately
   if enabled. Check a live role change with unique output and accounting.
5. Shift traffic only after those checks pass. Monitor error rate, first
   token latency, queue growth, compiler saturation and Link heartbeats.
   Restore the prior routing weights on failure. Keep the old backend available
   until the new path is stable and old requests have finished.
