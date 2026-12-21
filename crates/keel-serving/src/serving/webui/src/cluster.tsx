import { Share } from "./occupancy";
import { Loans } from "./loans";
import { Hierarchy } from "./hierarchy";
import { clusterNodes, masterHost, tierName } from "./fleet";
import { memo, useMemo, useState } from "react";
import { ChevronRight } from "lucide-react";
import {
  type Cluster,
  type Replica,
  type Machine,
  type Group,
  type Delivery,
} from "./api";
import {
  Panel,
  Stats,
  Pill,
  Grid,
  Empty,
  Gauge,
  RingGauge,
  StackedBar,
} from "./components";
import { bytes, compact, millis, num, pct, sum, show, whole } from "./format";
import { rate, issues, ready, trouble } from "./samples";
import { Capacity, Inspector, replicaStatus } from "./topology";

export const Groups = memo(function Groups({ groups }: { groups: Group[] }) {
  return (
    <Panel
      title="Rate groups"
      note="Select a group to inspect its window, capacity and cumulative counters."
      tools={<a href="#scheduler">Scheduler</a>}
    >
      <Grid
        rows={groups}
        search={false}
        cols={[
          ["Model", "model_id"],
          ["Tier", "tier"],
          [
            "Prefill t/s",
            (g) => rate(g.window_prefill_submitted_tokens, g.window_seconds),
            (g) =>
              whole(rate(g.window_prefill_submitted_tokens, g.window_seconds)),
          ],
          [
            "Output t/s",
            (g) => rate(g.window_finished_tokens, g.window_seconds),
            (g) => whole(rate(g.window_finished_tokens, g.window_seconds)),
          ],
          ["Queued", (g) => g.prefill_queued + g.decode_queued],
          ["Longest wait", "oldest_queue_wait_ms"],
          ["Prefilling", "active_prefills"],
          [
            "Decoding",
            "active_decodes",
            (g) => <Gauge value={g.active_decodes} total={g.decode_capacity} />,
          ],
        ]}
      />
    </Panel>
  );
});

const Rates = memo(function Rates({
  groups,
  output,
}: {
  groups: Group[];
  output: boolean;
}) {
  const rows = useMemo(
    () =>
      groups.map((g) => ({
        group: g,
        value: rate(
          output ? g.window_finished_tokens : g.window_prefill_submitted_tokens,
          g.window_seconds,
        ),
      })),
    [groups, output],
  );
  const max = Math.max(1, ...rows.map((r) => r.value ?? 0));
  const totalRate = sum(rows, (r) => r.value ?? 0);
  return (
    <Panel
      title={output ? "Completed output" : "Submitted prefill"}
      note="Tokens per second and share by model and tier"
    >
      <div className="rate-stack">
        {!rows.length && <Empty>No rate groups</Empty>}
        {rows.map(({ group: g, value }) => {
          const ratio = Math.min(1, Math.max(0, (value ?? 0) / max));
          const share =
            totalRate > 0 && value != null ? pct(value, totalRate) : null;
          return (
            <div key={JSON.stringify([g.model_id, g.tier])}>
              <div className="bar-label">
                <b>{g.tier ?? "(default)"}</b>
                <span>{g.model_id}</span>
                <small>
                  {g.window_seconds > 0
                    ? g.window_seconds + " s window"
                    : "No window"}
                </small>
                <b title={whole(value)}>{whole(value)} t/s</b>
                {share && <span className="rate-share">{share}</span>}
              </div>
              <div
                className={"rate-bar" + (output ? " output" : " prefill")}
                role="progressbar"
                aria-label={
                  (output ? "Output" : "Prefill") +
                  " rate for " +
                  g.model_id +
                  " · " +
                  g.tier
                }
                aria-valuemin={0}
                aria-valuemax={max}
                aria-valuenow={value ?? 0}
              >
                <i style={{ transform: `scaleX(${ratio})` }} />
              </div>
            </div>
          );
        })}
      </div>
    </Panel>
  );
});

export const Scheduler = memo(function Scheduler({ c }: { c: Cluster }) {
  return (
    <>
      <Loans c={c} />
      <Stats
        items={[
          [
            "Prefill queue",
            num(c.prefill_queue_len),
            num(sum(c.group_load, (g) => g.active_prefills)) +
              " active prefills",
          ],
          [
            "Decode queue",
            num(c.decode_queue_len),
            num(sum(c.group_load, (g) => g.active_decodes)) + " active decodes",
          ],
          [
            "Longest wait",
            millis(
              Math.max(0, ...c.group_load.map((g) => g.oldest_queue_wait_ms)),
            ),
            "Queue only",
          ],
          [
            "Queue timeouts",
            num(
              sum(c.group_load, (g) => g.prefill_timeouts + g.decode_timeouts),
            ),
            "Cumulative across tiers",
          ],
        ]}
      />
      <div className="overview">
        <Rates groups={c.group_load} output={false} />
        <Rates groups={c.group_load} output />
      </div>
      <Groups groups={c.group_load} />
      <Panel title="Queue pressure" note="Waiting time excludes execution.">
        <Grid
          rows={c.group_load}
          cols={[
            ["Model", "model_id"],
            ["Tier", "tier"],
            ["Prefill", "prefill_queued"],
            ["Wait P", "prefill_wait_ms"],
            ["Decode", "decode_queued"],
            ["Wait D", "decode_wait_ms"],
            ["Unbound", "unbound_prefills"],
            ["Input tokens", "prefill_queued_tokens"],
            ["Rejected", "prefill_queue_rejected"],
            ["Degraded", "degraded_decode_admissions"],
          ]}
        />
      </Panel>
      <Panel
        title="Prefill planning"
        tools={
          <a href="#investigate?view=scheduler/decisions">Decision history →</a>
        }
        note="A request can count in multiple evaluations. Select a tier to inspect its latest sampled proposal."
      >
        <Grid
          rows={c.prefill_planning}
          cols={[
            ["Tier", "tier"],
            ["Proposed", "proposed"],
            ["No route", "no_route"],
            ["Prefill full", "prefill_full"],
            ["Quota blocked", "quota_blocked"],
            ["Handoff blocked", "handoff_blocked"],
          ]}
        />
      </Panel>
    </>
  );
});

const id = (n: Machine) => (
  <>
    <b>{n.name}</b>
    <small>
      #{n.node_id} · {n.incarnation}
    </small>
  </>
);

function health(r: Replica) {
  return <Pill>{replicaStatus(r)}</Pill>;
}

export const Nodes = memo(function Nodes({ c }: { c: Cluster }) {
  const [role, setRole] = useState("");
  const [selected, inspect] = useState<Machine>();
  const master = useMemo(() => masterHost(c), [c]);
  const nodes = useMemo(() => clusterNodes(c), [c]);
  const filtered = useMemo(
    () => nodes.filter((n) => !role || n.replicas.some((r) => r.role === role)),
    [nodes, role],
  );
  const replicaRows = useMemo(
    () =>
      filtered.flatMap((n) =>
        n.replicas
          .filter((r) => !role || role === r.role)
          .map((r) => ({ ...r, node: n.name })),
      ),
    [filtered, role],
  );
  return (
    <>
      <Panel title="Fleet capacity">
        <Capacity c={c} />
        {master && (
          <div
            className={"master-strip" + (issues(master) ? " attention" : "")}
          >
            <i className={"signal" + (issues(master) ? " fault" : "")} />
            <b>Master</b>
            {master.name !== "master" && (
              <span className="master-proc">{master.name}</span>
            )}
            <Pill>
              {master.preprocess_draining
                ? "Preprocess draining"
                : ready(master)
                  ? "Embedded preprocessing"
                  : master.lifecycle}
            </Pill>
            <span className="master-meta">
              {num(master.active_requests)} active · #{master.node_id}
            </span>
            <button
              type="button"
              className="master-inspect"
              onClick={() => inspect(master)}
            >
              Inspect <ChevronRight />
            </button>
          </div>
        )}
      </Panel>
      <Panel
        title="Nodes"
        tools={
          <select
            aria-label="Role"
            value={role}
            onChange={(e) => setRole(e.target.value)}
          >
            <option value="">All roles</option>
            {["Prefill", "Decode", "Hybrid"].map((r) => (
              <option key={r}>{r}</option>
            ))}
          </select>
        }
        note="Open a node to inspect labels, workloads and runtime resources."
      >
        <Grid
          rows={filtered}
          attention={issues}
          cols={[
            ["Node", "name", id],
            ["Lifecycle", "lifecycle", (n) => <Pill>{n.lifecycle}</Pill>],
            ["Connectivity", (n) => n.state.connectivity],
            [
              "Health",
              (n) => n.state.health,
              (n) => <Pill>{n.state.health}</Pill>,
            ],
            ["Blockers", (n) => n.state.blockers.join(", ")],
            ["Generation", "assignment_generation"],
            ["Active", "active_requests"],
            ["Replicas", (n) => n.replicas.length],
            ["Pending I/O", "unfenced_operations"],
            [
              "Preprocess",
              (n) =>
                n.preprocess_draining
                  ? "Draining"
                  : n.has_preprocess
                    ? "Enabled"
                    : "—",
            ],
          ]}
        />
      </Panel>
      <Panel
        title="Replicas"
        tools={<a href="#pressure">Compare replica pressure</a>}
        note="Inspect a replica for admission limits, execution profiles, scheduling and rank budgets."
      >
        <Grid
          rows={replicaRows}
          attention={trouble}
          cols={[
            ["Node", "node"],
            ["Replica", "replica_id"],
            ["Role", "role"],
            ["Tier", "tier", (r) => r.tier ?? "Shared"],
            ["Health", "healthy", health],
            [
              "Sequences",
              "active_seqs",
              (r) => (
                <Gauge
                  value={r.active_seqs + r.reserved_seqs}
                  total={r.max_seqs}
                />
              ),
            ],
            ["Free KV", "free_kv_slots"],
            ["Free handoff", "free_handoff_slots"],
            ["Checkpoints", "retained_checkpoints"],
          ]}
        />
      </Panel>
      {selected && (
        <Inspector
          c={c}
          target={{ node: selected }}
          close={() => inspect(undefined)}
        />
      )}
    </>
  );
});

export const KV = memo(function KV({ c }: { c: Cluster }) {
  const { prompt, cached, physical, pools, arenas, frontierRows, checkpoints } =
    useMemo(() => {
      const prompt = sum(c.cache_usage, (g) => Number(g.prompt_tokens));
      const cached = sum(c.cache_usage, (g) => Number(g.cached_tokens));
      const physical = sum(c.cache_usage, (g) => Number(g.physical_tokens));
      const pools = (c.cache_pools ?? []).flatMap((pool) =>
        pool.occupancy.map((entry) => ({ ...pool, ...entry })),
      );
      const arenas = c.nodes.flatMap((n) =>
        n.replicas.flatMap((r) =>
          r.arenas.map((a) => ({
            ...a,
            node: n.name,
            replica: r.replica_id,
            largest_free: a.largest_free,
          })),
        ),
      );
      const frontierRows = c.frontier_metrics
        ? Object.entries(c.frontier_metrics).flatMap(([name, value]) =>
            typeof value === "object" && value !== null
              ? Object.entries(value).map(([field, v]) => ({
                  name: name + "." + field,
                  value: v,
                }))
              : [{ name, value }],
          )
        : [];
      const checkpoints = sum(c.nodes, (n) =>
        sum(n.replicas, (r) => r.retained_checkpoints),
      );
      return {
        prompt,
        cached,
        physical,
        pools,
        arenas,
        frontierRows,
        checkpoints,
      };
    }, [c]);

  return (
    <>
      <Hierarchy c={c} />
      <Stats
        items={[
          [
            "Credited hit rate",
            pct(cached, prompt),
            compact(cached) + " cached tokens",
            <RingGauge
              value={prompt > 0 ? (100 * cached) / prompt : null}
              max={100}
              size={38}
              tone={
                prompt > 0 && cached / prompt >= 0.75
                  ? "good"
                  : prompt > 0 && cached / prompt >= 0.4
                    ? "warn"
                    : "neutral"
              }
            />,
          ],
          [
            "Physical hit rate",
            pct(physical, prompt),
            compact(physical) + " physical hit tokens",
            <RingGauge
              value={prompt > 0 ? (100 * physical) / prompt : null}
              max={100}
              size={38}
              tone="blue"
            />,
          ],
          ["Prompt tokens", compact(prompt), "Successful requests"],
          ["Retained checkpoints", num(checkpoints), "Across replicas"],
        ]}
      />
      {pools.length > 0 && (
        <Panel
          title="Cache pools"
          note="Hover for slot counts. Inspect a row for members and reclamation counters."
        >
          <Grid
            rows={pools}
            cols={[
              ["Pool", "pool"],
              ["Tier", (p) => tierName(p.tier)],
              ["Kind", "kind"],
              ["Members", (p) => p.members.length],
              [
                "Kind usage",
                (p) => (p.quota ? p.used / p.quota : null),
                (p) => (
                  <Share label="Writable slots" used={p.used} total={p.quota} />
                ),
              ],
              ["Available", "available"],
              ["Evacuating", "evacuating"],
              ["Blocked scans", (p) => p.reclaim?.blocked],
            ]}
          />
        </Panel>
      )}
      <Panel
        title="KV arenas"
        note="Capacity per rank. Evacuating space is still reserved."
      >
        <Grid
          rows={arenas}
          cols={[
            ["Node", "node"],
            ["Replica", "replica"],
            ["Kind", "kind"],
            ["Capacity", "capacity_bytes"],
            ["Reserved", "reserved_bytes"],
            ["Valid", "valid_bytes"],
            ["Largest free", (r) => bytes(r["largest_free"])],
            ["Evacuating", "evacuating_bytes"],
          ]}
          empty="No variable-size arenas reported."
        />
      </Panel>
      <Panel
        title="Cache accounting"
        note="Physical placement and logical cache credit are measured separately."
      >
        <Grid
          rows={c.cache_usage}
          cols={[
            ["Model", "model"],
            ["Tier", "tier"],
            ["Domain", "domain"],
            ["Admitted", "admitted"],
            ["In flight", "inflight"],
            ["Prompt tokens", "prompt_tokens"],
            ["Physical hit", "physical_tokens"],
            ["Best candidate", "best_candidate_tokens"],
            ["Cached", "cached_tokens"],
            ["Retries", "retries"],
          ]}
        />
      </Panel>
      {c.frontier_metrics && (
        <Panel
          title="Request frontiers"
          note="Host checkpoints, replay and transfer counters"
        >
          <Grid
            rows={frontierRows}
            cols={[
              ["Counter", "name"],
              ["Value", "value"],
            ]}
          />
        </Panel>
      )}
      <Panel title="History partitions">
        <Grid
          rows={c.history}
          cols={[
            ["Model", "model"],
            ["Domain", "domain"],
            ["Partitions", "partitions"],
            ["Records", "records"],
            ["Active", "active_bytes"],
            ["Allocated", "allocated_bytes"],
            ["Pending", "pending_bytes"],
            ["Evicted pages", "evicted_pages"],
          ]}
        />
      </Panel>
    </>
  );
});

export const Outcomes = memo(function Outcomes({ d }: { d: Delivery }) {
  const segments = useMemo(
    () => [
      {
        label: "Streamed",
        value: sum(d.groups, (g) => g.completed_streams),
        color: "var(--teal)",
      },
      {
        label: "Buffered",
        value: sum(d.groups, (g) => g.completed_buffered),
        color: "var(--blue)",
      },
      {
        label: "Cancelled",
        value: sum(d.groups, (g) => g.cancelled),
        color: "var(--orange)",
      },
      {
        label: "Failed",
        value: sum(d.groups, (g) => g.failed),
        color: "var(--bad)",
      },
      {
        label: "Rejected",
        value: sum(d.groups, (g) => g.rejected ?? 0),
        color: "var(--violet)",
      },
      {
        label: "Abandoned",
        value: sum(d.groups, (g) => g.abandoned ?? 0),
        color: "var(--muted)",
      },
    ],
    [d.groups],
  );
  return (
    <Panel
      title="Gateway delivery"
      note="Cumulative outcomes at the embedded gateway."
      tools={<a href="#delivery">Distributions</a>}
    >
      <div className="panel-strip">
        <StackedBar
          segments={segments}
          ariaLabel="Cumulative gateway outcomes"
        />
      </div>
      <Grid
        rows={d.groups}
        search={false}
        cols={[
          ["Tier", "tier", (g) => g.tier ?? "(default)"],
          ["Started", "started"],
          ["Active", "active"],
          [
            "Success",
            (g) => {
              const ok = g.completed_streams + g.completed_buffered;
              const end =
                ok +
                g.failed +
                g.cancelled +
                (g.rejected ?? 0) +
                (g.abandoned ?? 0);
              return end > 0 ? ok / end : null;
            },
            (g) => {
              const ok = g.completed_streams + g.completed_buffered;
              const end =
                ok +
                g.failed +
                g.cancelled +
                (g.rejected ?? 0) +
                (g.abandoned ?? 0);
              const text = pct(ok, end);
              const bad = end > 0 && g.failed / end >= 0.05;
              return <b className={bad ? "danger" : undefined}>{text}</b>;
            },
          ],
          ["Streamed", "completed_streams"],
          ["Buffered", "completed_buffered"],
          ["Failed", "failed"],
          ["Rejected", "rejected"],
          ["Abandoned", "abandoned"],
          ["Cancelled", "cancelled"],
          ["Unaligned", "unaligned_streams"],
          ["Short spans", "insufficient_span_streams"],
        ]}
      />
    </Panel>
  );
});

export const DeliveryView = memo(function DeliveryView({
  d,
}: {
  d: Delivery | null;
}) {
  if (!d) return <Empty>This master has no embedded gateway.</Empty>;
  const done = sum(d.groups, (g) => g.completed_streams + g.completed_buffered);
  const ended =
    done +
    sum(
      d.groups,
      (g) => g.failed + g.cancelled + (g.rejected ?? 0) + (g.abandoned ?? 0),
    );
  return (
    <>
      <Stats
        items={[
          ["Active", num(sum(d.groups, (g) => g.active)), "At the gateway"],
          ["Completed", num(done), "Streamed and buffered"],
          [
            "Success rate",
            pct(done, ended),
            num(ended) + " finished",
            <RingGauge
              value={ended > 0 ? (100 * done) / ended : null}
              max={100}
              size={38}
              tone={
                ended > 0 && done / ended >= 0.98
                  ? "good"
                  : ended > 0 && done / ended >= 0.9
                    ? "warn"
                    : ended > 0
                      ? "bad"
                      : "neutral"
              }
            />,
          ],
          [
            "Sample window",
            d.window_seconds + " s",
            "Up to " + d.max_samples_per_tier + " streams per tier",
          ],
        ]}
      />
      <Outcomes d={d} />
      <Panel
        title="Delivery coverage"
        note="Successful streams in the same rolling window. Rates exclude unaligned output and streams with insufficient span."
      >
        <Grid
          rows={d.groups}
          search={false}
          cols={[
            ["Tier", "tier", (g) => g.tier ?? "(default)"],
            ["Streams", "recent_streams"],
            ["Measured", (g) => g.output_tokens_per_second.samples],
            [
              "Coverage",
              (g) =>
                g.output_tokens_per_second.samples / (g.recent_streams || 1),
              (g) =>
                pct(g.output_tokens_per_second.samples, g.recent_streams ?? 0),
            ],
            ["Unaligned", "recent_unaligned"],
            ["Short spans", "recent_short_spans"],
            [
              "Tail P95",
              (g) => g.output_tail_us?.p95,
              (g) =>
                g.output_tail_us?.p95 != null
                  ? millis(g.output_tail_us.p95 / 1000)
                  : "—",
            ],
            [
              "Tail max",
              (g) => g.output_tail_us?.max,
              (g) =>
                g.output_tail_us?.max != null
                  ? millis(g.output_tail_us.max / 1000)
                  : "—",
            ],
          ]}
        />
      </Panel>
      {(
        ["ttft_us", "output_tokens_per_second", "max_output_gap_us"] as const
      ).map((k, i) => {
        const unit = i === 1 ? "tokens/s" : "ms";
        const data = d.groups.map((g) => ({
          tier: g.tier ?? "(default)",
          ...g[k],
        }));
        const fmt = (v: unknown) =>
          typeof v === "number"
            ? i === 1
              ? whole(v)
              : num(v / 1000)
            : show(v);
        const max = Math.max(1, ...data.map((r) => r.max ?? 0));
        return (
          <Panel
            key={k}
            title={
              [
                "Time to first visible output",
                "Delivery rate",
                "Longest visible output gap",
              ][i]
            }
            note={"Successful streams · " + unit}
          >
            <Grid
              rows={data}
              search={false}
              cols={[
                ["Tier", "tier"],
                ["Samples", "samples"],
                ["P05", "p05", (g) => fmt(g.p05)],
                ["P50", "p50", (g) => fmt(g.p50)],
                ["P95", "p95", (g) => fmt(g.p95)],
                ["P99", "p99", (g) => fmt(g.p99)],
                ["Max", "max", (g) => fmt(g.max)],
                [
                  "P05–P99",
                  "p99",
                  (g) =>
                    g.samples ? (
                      <div
                        className="range"
                        title={`P05 ${fmt(g.p05)} · P50 ${fmt(g.p50)} · P95 ${fmt(g.p95)} · P99 ${fmt(g.p99)} · Max ${fmt(g.max)} ${unit}`}
                      >
                        <i
                          style={{
                            left: (100 * (g.p05 ?? 0)) / max + "%",
                            width:
                              (100 * ((g.p99 ?? 0) - (g.p05 ?? 0))) / max + "%",
                          }}
                        />
                        <b style={{ left: (100 * (g.p50 ?? 0)) / max + "%" }} />
                      </div>
                    ) : (
                      "—"
                    ),
                ],
              ]}
            />
          </Panel>
        );
      })}
    </>
  );
});

export const Engines = memo(function Engines({ c }: { c: Cluster }) {
  const { resources, steps } = useMemo(
    () => ({
      resources: c.nodes.flatMap((n) =>
        n.runtime_resources.flatMap((r) =>
          Object.entries(r).map(([authority, v]) => ({
            ...v,
            node: n.name,
            authority,
          })),
        ),
      ),
      steps: c.nodes.flatMap((n) =>
        n.replicas
          .filter((r) => r.sched)
          .map((r) => ({
            ...r.sched,
            node: n.name,
            replica: r.replica_id,
            role: r.role,
          })),
      ),
    }),
    [c.nodes],
  );
  return (
    <>
      <Panel
        title="Runtime resources"
        note="Permits reflect current availability. Open a request runtime to inspect the last usage and pressure report."
      >
        <Grid
          rows={resources}
          cols={[
            ["Node", "node"],
            ["Replica", "replica"],
            ["KV authority", "authority"],
            ["Workspace", "workspace"],
            ["Permits", "permits"],
            ["Reserved", "reserved"],
            ["Predicted hit tokens", "predicted_tokens"],
          ]}
        />
      </Panel>
      <Panel
        title="Step scheduling"
        note="Managed replica telemetry. The draft-to-verify gap measures host time."
      >
        <Grid
          rows={steps}
          cols={[
            ["Node", "node"],
            ["Replica", "replica"],
            ["Role", "role"],
            ["Peak pipeline", "spec_pipeline_depth_max"],
            ["Draft to verify", "gap_d2v_ema_us"],
            ["Coalescing waits", "handoff_coalesce_waits"],
            ["Ops only", "ops_only_batches"],
            ["Piggybacked", "piggybacked_ops_batches"],
          ]}
        />
      </Panel>
    </>
  );
});
