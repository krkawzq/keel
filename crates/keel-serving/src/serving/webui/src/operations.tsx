import { memo, useContext, useMemo } from "react";
import { useQuery } from "@tanstack/react-query";
import { type Snapshot, useSnapshot, read, PollInterval } from "./api";
import {
  Gauge,
  Grid,
  Panel,
  RingGauge,
  Stats,
  Pill,
  Loading,
  Notice,
} from "./components";
import { bytes, num, pct, show, sum } from "./format";

interface Operation extends Snapshot {
  id: number;
  kind: string;
  origin: string;
  state: string;
  phase: string;
  incarnation: string;
  node_id: number;
  kv_migration: {
    target_node?: number;
    target_pool?: number;
    target_policy: unknown;
    blocked_reason?: string;
    active: boolean;
    regions_done: number;
    regions_total: number;
    moves_completed: number;
    moves_scheduled: number;
    moves_failed: number;
    bytes_known: boolean;
    bytes_completed: number;
    elapsed_ms: number;
    in_flight_batches: number;
  };
}
type Worker = Snapshot & {
  stats: Record<string, number>;
  capacity: Record<string, number>;
  capacity_bytes: number;
  mode: string;
  revision_lag: number;
  drain_timed_out: boolean;
};
interface Directory {
  workers: Worker[];
  revision: number;
  used_bytes: number;
  budget_bytes: number;
  directory_entries: number;
  stale_reports_rejected: number;
  router_epoch: number;
  log_bytes: number;
}
const denied = (o: Operation) =>
  ["Failed", "TimedOut", "Blocked"].includes(o.state);
const running = (o: Operation) =>
  ["Pending", "Blocked", "Running", "Cancelling"].includes(o.state);
const instance = (r: Snapshot) => (
  <>
    #{show(r.node_id)}
    <small>{show(r.incarnation)}</small>
  </>
);
const op = (r: Operation) => (
  <>
    <b>
      #{r.id} · {r.kind}
    </b>
    <small>{r.origin}</small>
  </>
);
const state = (r: Operation) => <Pill>{r.state}</Pill>;

export const Operations = memo(function Operations({
  migrations,
}: {
  migrations: boolean;
}) {
  const q = useSnapshot<Operation[]>(migrations ? "migrations" : "operations");
  const rows = useMemo(
    () =>
      q.data
        ?.slice()
        .sort(
          (a, b) => Number(running(b)) - Number(running(a)) || b.id - a.id,
        ) ?? [],
    [q.data],
  );
  return (
    <>
      <Loading query={q} />
      {q.data &&
        (migrations ? (
          <>
            <Stats
              items={[
                [
                  "Active",
                  num(rows.filter((o) => o.kv_migration.active).length),
                  "Across all sources",
                ],
                [
                  "In flight",
                  num(sum(rows, (o) => o.kv_migration.in_flight_batches)),
                  "Batches",
                ],
                [
                  "Moves completed",
                  num(sum(rows, (o) => o.kv_migration.moves_completed)),
                  "Confirmed",
                ],
                [
                  "Moves failed",
                  num(sum(rows, (o) => o.kv_migration.moves_failed)),
                  "Across listed operations",
                ],
              ]}
            />
            <Panel
              title="KV migrations"
              note="Region scans can skip pinned data. Check operation state before releasing a source."
            >
              <Grid
                rows={rows}
                attention={(o) =>
                  denied(o) ||
                  o.kv_migration.moves_failed ||
                  o.kv_migration.blocked_reason
                }
                cols={[
                  ["Operation", "id", op],
                  ["Source", "node_id", instance],
                  [
                    "Target",
                    (o) => {
                      const m = o.kv_migration;
                      return (
                        [
                          m.target_node != null ? "Node #" + m.target_node : "",
                          m.target_pool != null ? "Pool #" + m.target_pool : "",
                        ]
                          .filter(Boolean)
                          .join(" · ") || show(m.target_policy)
                      );
                    },
                  ],
                  ["State", "state", state],
                  [
                    "Regions",
                    (o) =>
                      o.kv_migration.regions_total > 0
                        ? o.kv_migration.regions_done /
                          o.kv_migration.regions_total
                        : 0,
                    (o) => (
                      <Gauge
                        label="Regions scanned"
                        value={o.kv_migration.regions_done}
                        total={o.kv_migration.regions_total}
                        invert
                        animated={o.kv_migration.active}
                      />
                    ),
                  ],
                  [
                    "Moves",
                    (o) =>
                      o.kv_migration.moves_scheduled > 0
                        ? o.kv_migration.moves_completed /
                          o.kv_migration.moves_scheduled
                        : 0,
                    (o) => (
                      <Gauge
                        label="Moves completed"
                        value={o.kv_migration.moves_completed}
                        total={o.kv_migration.moves_scheduled}
                        invert
                        animated={o.kv_migration.active}
                      />
                    ),
                  ],
                  ["Failed", (o) => o.kv_migration.moves_failed],
                  [
                    "Transferred",
                    (o) =>
                      o.kv_migration.bytes_known
                        ? bytes(o.kv_migration.bytes_completed)
                        : null,
                  ],
                  [
                    "Average",
                    (o) =>
                      o.kv_migration.elapsed_ms && o.kv_migration.bytes_known
                        ? bytes(
                            (1000 * o.kv_migration.bytes_completed) /
                              o.kv_migration.elapsed_ms,
                          ) + "/s"
                        : null,
                  ],
                  ["Blocked", (o) => o.kv_migration.blocked_reason],
                ]}
              />
            </Panel>
          </>
        ) : (
          <>
            <Stats
              items={[
                [
                  "In progress",
                  num(rows.filter(running).length),
                  "Includes blocked work",
                ],
                [
                  "Blocked",
                  num(rows.filter((o) => o.state === "Blocked").length),
                  "Waiting for a condition",
                ],
                [
                  "Succeeded",
                  num(rows.filter((o) => o.state === "Succeeded").length),
                  "Confirmed by master",
                ],
                [
                  "Failed or timed out",
                  num(
                    rows.filter((o) => denied(o) && o.state !== "Blocked")
                      .length,
                  ),
                  "Across listed operations",
                ],
              ]}
            />
            <Panel
              title="Node operations"
              note="Each operation targets one workload generation."
            >
              <Grid
                rows={rows}
                attention={denied}
                cols={[
                  ["Operation", "id", op],
                  ["Node", "node_id", instance],
                  ["Generation", "generation"],
                  ["State", "state", state],
                  ["Phase", "phase"],
                  ["Active", "active_requests"],
                  ["Created", "created_ms"],
                  ["Deadline", "deadline_ms"],
                  ["Detail", "detail"],
                ]}
              />
            </Panel>
          </>
        ))}
    </>
  );
});

export const Retired = memo(function Retired() {
  const q = useSnapshot<Snapshot[]>("retired-nodes");
  const rows = useMemo(
    () =>
      q.data
        ?.slice()
        .sort(
          (a, b) =>
            Number(Number(b.pending_io) > 0) -
              Number(Number(a.pending_io) > 0) ||
            Number(b.retired_at_ms) - Number(a.retired_at_ms),
        ) ?? [],
    [q.data],
  );
  const total = (k: string) => num(sum(rows, (r) => Number(r[k])));
  return (
    <>
      <Loading query={q} />
      {q.data && (
        <>
          <Stats
            items={[
              ["Retired", num(rows.length), "Retained by the master"],
              ["Pending I/O", total("pending_io"), "Waiting for fences"],
              ["Retried", total("requests_retried"), "Requests"],
              ["Failed", total("requests_failed"), "Requests"],
            ]}
          />
          <Panel
            title="Retired instances"
            note="Pending I/O can keep reservations on surviving nodes protected."
          >
            <Grid
              rows={rows}
              attention={(r) => Number(r.pending_io) > 0}
              cols={[
                ["Name", "name"],
                ["Node", "node_id", instance],
                ["Retired", "retired_at_ms"],
                ["Reason", "reason"],
                ["Pending I/O", "pending_io"],
                ["Retried", "requests_retried"],
                ["Failed", "requests_failed"],
                ["Cancelled", "requests_cancelled"],
                ["Broken leases", "leases_broken"],
              ]}
            />
          </Panel>
        </>
      )}
    </>
  );
});

type Journal = {
  epoch: string;
  sequence: number;
  reset: boolean;
  events: Snapshot[];
};
const alertEvent = (r: Snapshot) =>
  /Fail|Lost|Reject|Block|Timeout|TimedOut|Suspect|FencePending/.test(
    show(r.kind),
  );

export const Events = memo(function Events() {
  const interval = useContext(PollInterval);
  const q = useQuery<Journal>({
    queryKey: ["events"],
    refetchInterval: interval || false,
    refetchIntervalInBackground: false,
    refetchOnWindowFocus: !!interval,
    queryFn: async ({ client, signal }) => {
      const prev = client.getQueryData<Journal>(["events"]);
      const last = await read<Journal>(
        "events" +
          (prev
            ? "?" +
              new URLSearchParams({
                after: String(prev.sequence),
                epoch: prev.epoch,
              })
            : ""),
        signal,
      );
      if (prev && (last.epoch !== prev.epoch || last.reset))
        return { ...(await read<Journal>("events", signal)), reset: true };
      return {
        ...last,
        events: [...(prev?.events ?? []), ...last.events].slice(-500),
        reset: !!(last.reset || prev?.reset),
      };
    },
  });
  const rows = useMemo(
    () => q.data?.events.slice().reverse() ?? [],
    [q.data?.events],
  );
  const { distinctNodes, attentionCount } = useMemo(
    () => ({
      distinctNodes: new Set(rows.map((r) => r.node_id)).size,
      attentionCount: rows.filter(alertEvent).length,
    }),
    [rows],
  );
  return (
    <>
      <Loading query={q} />
      {q.data && (
        <>
          <Stats
            items={[
              ["Events", num(rows.length), "Up to 500 in this browser"],
              ["Latest sequence", num(q.data.sequence), "Journal cursor"],
              ["Nodes", num(distinctNodes), "Distinct IDs"],
              [
                "Needs attention",
                num(attentionCount),
                "Includes historical failures",
              ],
            ]}
          />
          {q.data.reset && (
            <Notice>
              Journal cursor reset. Earlier events may be missing.
            </Notice>
          )}
          <Panel
            title="Lifecycle and operation events"
            note={"Epoch " + q.data.epoch}
          >
            <Grid
              rows={rows}
              attention={alertEvent}
              cols={[
                ["Sequence", "sequence"],
                ["Time", "timestamp_ms"],
                ["Event", "kind", (r) => <Pill>{show(r.kind)}</Pill>],
                ["Node", "node_id", instance],
                ["Operation", "operation"],
                ["Detail", "detail"],
              ]}
            />
          </Panel>
        </>
      )}
    </>
  );
});

export const Cache = memo(function Cache() {
  const q = useSnapshot<Directory>("chunk-cache");
  const d = q.data;
  const workers = d?.workers ?? [];
  const total = (k: string) => sum(workers, (r) => r.stats[k]);
  const hits = (kind: string) =>
    pct(total(kind + "_hits"), total(kind + "_hits") + total(kind + "_misses"));
  const hitRatio = (kind: string) => {
    const h = total(kind + "_hits");
    const denom = h + total(kind + "_misses");
    return denom > 0 ? (100 * h) / denom : null;
  };
  return (
    <>
      <Loading query={q} />
      {d && (
        <>
          <Stats
            items={[
              [
                "Directory budget",
                pct(d.used_bytes, d.budget_bytes),
                bytes(d.used_bytes) + " / " + bytes(d.budget_bytes),
                <RingGauge
                  value={
                    d.budget_bytes > 0
                      ? (100 * d.used_bytes) / d.budget_bytes
                      : null
                  }
                  max={100}
                  size={38}
                  tone={
                    d.budget_bytes > 0 && d.used_bytes / d.budget_bytes >= 0.9
                      ? "bad"
                      : d.budget_bytes > 0 &&
                          d.used_bytes / d.budget_bytes >= 0.75
                        ? "warn"
                        : "blue"
                  }
                />,
              ],
              [
                "Entries",
                num(d.directory_entries),
                "Revision " + d.revision + " · " + bytes(d.log_bytes) + " log",
              ],
              [
                "Local hit rate",
                hits("local"),
                num(total("local_hits")) + " hits",
                <RingGauge
                  value={hitRatio("local")}
                  max={100}
                  size={38}
                  tone="teal"
                />,
              ],
              [
                "Remote hit rate",
                hits("remote"),
                num(total("remote_timeouts")) + " timeouts",
                <RingGauge
                  value={hitRatio("remote")}
                  max={100}
                  size={38}
                  tone="violet"
                />,
              ],
            ]}
          />
          <Panel
            title="Tokenization cache workers"
            note={
              "Router epoch " +
              d.router_epoch +
              " · " +
              num(d.stale_reports_rejected) +
              " stale reports rejected"
            }
          >
            <Grid
              rows={workers}
              attention={(w) =>
                w.revision_lag || w.drain_timed_out || w.mode !== "Active"
              }
              cols={[
                ["Process", "proc_name"],
                ["Mode", "mode", (r) => <Pill>{r.mode}</Pill>],
                ["Revision", "applied_revision"],
                ["Lag", "revision_lag"],
                [
                  "Used",
                  (r) =>
                    r.capacity_bytes > 0
                      ? r.capacity.live_bytes / r.capacity_bytes
                      : 0,
                  (r) => (
                    <div className="byte-gauge">
                      <div className="gauge-track">
                        <i
                          style={{
                            transform: `scaleX(${Math.min(1, Math.max(0, r.capacity_bytes > 0 ? r.capacity.live_bytes / r.capacity_bytes : 0))})`,
                          }}
                        />
                      </div>
                      <span>
                        {bytes(r.capacity.live_bytes)} /{" "}
                        {bytes(r.capacity_bytes)}
                      </span>
                      <b>{pct(r.capacity.live_bytes, r.capacity_bytes)}</b>
                    </div>
                  ),
                ],
                ["Entries", "entries"],
                ["Local hits", (r) => r.stats.local_hits],
                ["Remote hits", (r) => r.stats.remote_hits],
                ["Timeouts", (r) => r.stats.remote_timeouts],
                ["Spills accepted", (r) => r.stats.spill_accepted],
                ["Rejected", (r) => r.stats.spill_rejected],
              ]}
            />
          </Panel>
        </>
      )}
    </>
  );
});
