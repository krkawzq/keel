# Measure serving observability overhead

The [comparison driver](../../scripts/observability/compare.py) starts a fresh
`custom_text all-in-one --mock` process for each measurement. Requests use
loopback HTTP/1.1, Chat SSE, a synthetic byte tokenizer, and a fixed user
message. The server runs its gateway, preprocessing, router and separate
prefill and decode replicas in one process. Repeating the same input exercises
a warm prefix. This isolates host costs at a high request rate. Measure
cross-host telemetry, database ingestion and GPU execution separately.

## Prepare two builds

Use Linux, Python 3.10 or later, Go 1.22 or later and `taskset`. Build the
same example in each checkout using the same Rust toolchain, profile, feature
selection and build environment. Give each binary a separate path. For
example, run this in each checkout, changing the destination on the second run.

```sh
KEEL_CUDA_NO_KERNELS=1 cargo build --locked --release -p keel-models \
  --no-default-features --example custom_text
cp "${CARGO_TARGET_DIR:-target}/release/examples/custom_text" /tmp/keel-baseline
```

Check your CPU allocation and SMT sibling lists using `lscpu -e`. Select two
disjoint physical core groups for the server and load generator. Leave room
for the background writer. Pick idle cores and avoid sharing them with
unrelated workloads. The following example assumes CPUs 0–9 are available on
different physical cores.

```sh
uv run --no-project python scripts/observability/compare.py \
  --baseline /tmp/keel-baseline --candidate /tmp/keel-candidate \
  --server-cpus 0-7 --client-cpus 8-9 --rounds 6 \
  --modes default off trace > comparison.jsonl
```

Omit `--candidate` to check the baseline's variation. The driver clears
`KEEL_OBSERVABILITY` for the baseline and default runs. The other modes set it
to `off` or `trace`. Remaining process settings are inherited. Keep them fixed
across comparisons. Output logs go to temporary files on the local filesystem.
Specify `--logs <new-directory>` to retain them.

## Workload and checks

Each run waits for readiness and sends 128 warmup requests. The Go client
reuses connections. The default workloads are

| Concurrent clients | User bytes | Output tokens | Measured requests |
|---:|---:|---:|---:|
| 1 | 64 | 8 | 1,000 |
| 8 | 64 | 8 | 4,000 |
| 8 | 1,024 | 256 | 1,000 |

Pass one or more `--workload CLIENTS BYTES TOKENS REQUESTS` groups to change
the matrix. The example has a 4,096 token context, including the template.
The client requires a successful SSE response, visible content, a length
finish, matching completion usage and a final `[DONE]`. An incomplete request
fails the run. After shutdown, the driver also counts unique start and
completion records in the JSON logs. For default and trace modes, check both
counts against measured plus warmup requests. Check `duplicate`, `unmatched`
and `malformed` for missing or invalid records.

## Interpret the results

The first JSONL row contains the binary digests and parameters. Each following
row covers one measurement.

- `qps` divides successful measured requests by client wall time. The workload
  is closed loop. At fixed output length, multiply by `completion_tokens` to
  obtain aggregate generated tokens per second.
- `ttft_p99_us` measures client elapsed time from starting the HTTP exchange
  until reading the first data line with visible content. A role-only delta
  does not qualify. This interval includes request transport and upload.
  [Gateway TTFT](../reference/metrics.md) uses its own start and end points.
- `total_p99_us` measures until the body ends. Percentiles use nearest rank.
- `preflight_pct` and `busy_pct` show per-CPU use, including visible SMT
  siblings, over 250 ms before startup and over warmup plus measurement
  respectively. `load` records system load averages at readiness. CPU usage
  includes other processes and can reveal interference.

The driver reverses launch order on alternate rounds. Its stderr summary
reports the median and range for each metric, then the median of per-round
percentage changes against the baseline. Positive QPS change means higher
throughput. Positive latency change means slower responses. Inspect individual
rounds, CPU contention, and the baseline's own variation before interpreting
a small difference. Repeat on an isolated machine if variation is larger
than the intended overhead budget.
