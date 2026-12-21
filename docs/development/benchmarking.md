# Benchmark Keel

Each crate owns its benchmarks under `benches/`. Run Cargo from the workspace
root with benchmark arguments after `--`. Use `--no-run` before the separator
to build a benchmark without measuring it.

```sh
cargo bench -p keel-link --bench messaging -- --help
cargo bench -p keel-link --bench messaging -- rpc --transport unix --body 64
cargo bench -p keel-runtime --bench event_loop -- wake --wake-samples 5000
```

## Benchmark targets

The last column gives example arguments. Small samples are useful for a
functional check. Fix the workload and sampling plan for a comparison.

| Crate | Target | Measurement | Example |
| --- | --- | --- | --- |
| keel-link | `messaging` | RPC, local delivery, one-way messages, streams, raw sockets | `rpc --samples 2000 --warmup 200` |
| keel-runtime | `event_loop` | Wake-ups, file descriptors, timers, callbacks, task creation | `pressure` |
| keel-multithread | `task_pool` | Scheduling overhead, task throughput, hashing versus Rayon | `--threads 4 --samples 5 --rounds 9` |
| keel-multithread | `blocking` | Tail completion under external waits | `--samples 100 --warmup 5` |
| keel-multithread | `fork_join` | Bursty and Poisson request arrivals | `--threads 4 --rounds 3` |
| keel-media | `image_pipeline` | Decode, resize, parallel throughput | `--samples 8 --threads 1,4` |
| keel-models | `output_parser` | Incremental output parsing, median ns per token for text, mixed prefixes and escaping | `--tokens 4096` |
| keel-models | `cache_usage` | Accounting hooks, prepared keys and job codec | `--branch` or `--wire` |
| keel-models | `request_scheduling` | Conversion, rendering, tokenization, mixed workloads | `mixed --checkpoint /path/to/checkpoint --cycles 1` |
| keel-pages | `directory` | Page keys, lookup, eviction, recovery | `mixed --roots 4` |
| keel-pages | `billing_salt` | Independent coverage, physical splits, memory and mixed traffic | `mixed --roots 4 --policy share` |
| keel-transport | `host_io` | Host memory and optional direct file I/O | `--samples 3` |
| keel-transport | `completion` | Time from submission to completion observation | `host --samples 5000` |
| keel-transport | `qos` | Urgent transfers under background traffic | `--samples 2000` |
| keel-transport | `gpu_transfer` | Host, device, peer, and fan-out copies | `sweep,small --device 0 --samples 20` |
| keel-transport | `network` | Remote RDMA correctness, throughput, latency | `run --info /shared/peer.info --check-only` |

## Prepare comparable runs

- Pin CPUs and record competing load on both hardware threads of each physical
  core. `messaging` checks sibling activity. Set `KEEL_LINK_BENCH_SOCKET_DIR`
  to a local directory for Unix sockets. Allow an extra driver CPU for `fork_join`.
- For `event_loop`, select `gap`, `pressure`, or `fd` explicitly when comparing
  intermittent wake-ups, sustained callbacks, or spaced round trips.
- The default page workload has 2,048 roots and over ten million pages.
  Reduce `--roots` or `KEEL_PAGES_BENCH_ROOTS` on smaller hosts. Compare
  `billing_salt mixed --policy share` with `--policy none` to preserve the
  same hot-root distribution. `directory mixed` uses uniform sampling.
  The scoped workload records full requested prefixes independently of
  physical admission. Its operation total includes index maintenance and
  observations. Compare the same workload definition across builds.
  `billing_salt snapshot --salts 100000` measures in-memory export and
  restore of 128 blocks and two ranges per scope, then checks every restored
  scope. The timing excludes the file checksum, storage and service drain.
- `request_scheduling` reads a model configuration and tokenizer. Provide
  `--checkpoint` or set the model path environment variable expected by the
  benchmark. Select `calibrate`, `solo`, or `mixed`.
- File workloads require a writable directory supporting `O_DIRECT`. Device
  workloads require CUDA. The network target requires CUDA and RDMA features
  and a working network backend. On the serving peer, start `serve --info
  /shared/peer.info --advertise <address>` before running the client with the
  same information file. Add `--gpus N --owned-vmm` to both commands to
  require direct RDMA registration of the original CUDA VMM allocations.
  For a separate client-side IPC import check use `--local-vmm` on the
  client. Inspect registration failures and H2D/D2H counters because the
  imported mapping may require host staging even when its owner supports
  direct access.

## Read results

[keel-bench](../../tools/keel-bench/src/) reports sample counts and latency
units in field suffixes. Percentiles use nearest rank, with `p999` denoting
99.9%. For even sample counts the median is the lower middle observation.

Throughput uses decimal GB/s. MiB and GiB are binary units. `host_io` reports
the best round, `gpu_transfer` uses median elapsed time, and `network` uses the
full interval. For fan-out, distinguish source bytes from total destination
bytes. Compare [serving metrics](../reference/metrics.md) separately.

## Prefill queue selection

Run `cargo bench --locked -p keel-qos --bench prefill_queue` to measure one
policy call selecting 16 prompts from 64, 512 or 4,096 candidates across
three tiers. The benchmark warms up for 20 rounds and reports the median,
p99 and request ID checksum over 500 rounds. It uses a synthetic worker and
excludes physical KV probes, network traffic, lease acquisition and execution.
Use the same CPU affinity and alternate builds when comparing revisions.
