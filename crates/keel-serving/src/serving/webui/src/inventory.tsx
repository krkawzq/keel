import { memo, useMemo, useState } from "react";
import {
  Server,
  Cpu,
  ArrowRightLeft,
  Layers,
  ArrowUpRight,
  ChevronRight,
  CircleAlert,
  HardDrive,
  Search,
} from "lucide-react";
import type { Cluster, Machine, Pool, Replica } from "./api";
import { Empty, Pill, RingGauge, severityTone } from "./components";
import { num, pct, compact, bytes, millis, sum } from "./format";
import {
  active,
  base,
  busiest,
  clusterNodes,
  estimatedSize,
  capacity,
  expanded,
  isMasterHost,
  layers,
  limit,
  loan,
  pending,
  placement,
  poolRegions,
  serving,
  tierName,
  workspace,
  type Host,
  type Placement,
  type Selection,
} from "./fleet";
import {
  issues,
  ready,
  replicaHealthDetail,
  replicaHealthLabel,
  trouble,
} from "./samples";

export const FleetSummary = memo(function FleetSummary({ c }: { c: Cluster }) {
  const stats = useMemo(() => {
    const nodes = clusterNodes(c);
    const workers = nodes.filter((n) => n.replicas.length);
    const readyWorkers = workers.filter(ready).length;
    const all = workers.flatMap((n) => n.replicas);
    const servingCount = sum(
      workers,
      (n) => n.replicas.filter((r) => serving(n, r)).length,
    );
    const loans = all.filter(loan).length;
    const switching = all.filter(pending).length;
    const returning = sum(all, (r) => r.draining_other_tier_seqs ?? 0);
    const roleCounts = new Map<string, number>();
    for (const r of all) {
      roleCounts.set(r.role, (roleCounts.get(r.role) ?? 0) + 1);
    }
    const roles = [...roleCounts.entries()]
      .sort(([a], [b]) => b.localeCompare(a))
      .map(([role, count]) => count + " " + role.toLowerCase())
      .join(" · ");
    const peakPool = busiest(c.cache_pools ?? []);
    const peakRatio = peakPool ? (100 * peakPool.used) / peakPool.quota : null;
    const kvTone =
      peakRatio == null
        ? "neutral"
        : peakRatio >= 90
          ? "bad"
          : peakRatio >= 75
            ? "warn"
            : "teal";
    return [
      [
        Server,
        "Workers ready",
        readyWorkers + " / " + workers.length,
        (workers.length
          ? pct(readyWorkers, workers.length) + " ready · "
          : "") +
          nodes.length +
          (nodes.length === 1 ? " node" : " nodes"),
        "nodes",
        "active",
        <RingGauge value={readyWorkers} max={workers.length} size={36} />,
      ],
      [
        Cpu,
        "Serving replicas",
        servingCount + " / " + all.length,
        (all.length ? pct(servingCount, all.length) + " · " : "") +
          (roles || "No assigned roles"),
        "pressure",
        "finished",
        <RingGauge value={servingCount} max={all.length} size={36} />,
      ],
      [
        ArrowRightLeft,
        "Borrowed decode",
        loans,
        switching + " switching · " + returning + " old-tier seqs",
        "scheduler",
        "prefill",
        loans > 0 || switching > 0 || returning > 0 ? (
          <span className="activity-pulse" aria-hidden="true">
            <i />
            <i />
            <i />
          </span>
        ) : null,
      ],
      [
        Layers,
        "KV regions",
        nodes.every((n) => n.region_count != null)
          ? num(sum(nodes, (n) => n.region_count!))
          : "—",
        (c.cache_pools?.length ?? 0) +
          " pools · " +
          layers(c).length +
          " levels" +
          (peakRatio != null ? " · peak " + num(peakRatio) + "%" : ""),
        "kv",
        "hit",
        peakRatio != null ? (
          <RingGauge value={peakRatio} max={100} size={36} tone={kvTone} />
        ) : null,
      ],
    ] as const;
  }, [c]);

  return (
    <div className="stats readouts fleet-stats">
      {stats.map(([Icon, label, value, caption, href, color, visual]) => (
        <a key={label} className={"stat " + color} href={"#" + href}>
          <span>
            <Icon />
            {label}
            <ArrowUpRight />
          </span>
          <div className="stat-value">
            <strong>{value}</strong>
            {visual}
          </div>
          <small>{caption}</small>
        </a>
      ))}
    </div>
  );
});

export interface MeterMarker {
  pct: number;
  label: string;
  kind: "borrow" | "return";
}

export const Meter = memo(function Meter({
  used,
  total,
  label,
  animated = false,
  tone,
  markers,
}: {
  used: number;
  total: number;
  label: string;
  animated?: boolean;
  tone?: "good" | "warn" | "bad" | "neutral";
  markers?: readonly MeterMarker[];
}) {
  const ratio = total > 0 ? Math.min(1, Math.max(0, used / total)) : 0;
  const resolvedTone =
    tone ?? (total > 0 && ratio >= 0.75 ? severityTone(ratio) : undefined);
  return (
    <div
      role="meter"
      aria-label={label}
      aria-valuemin={0}
      aria-valuemax={total || 1}
      aria-valuenow={Math.min(used, total)}
      className={
        "fleet-meter" +
        (animated ? " flow-stripe" : "") +
        (resolvedTone ? " tone-" + resolvedTone : "")
      }
      title={
        label +
        " · " +
        num(used) +
        " / " +
        num(total) +
        (total > 0 ? " (" + pct(used, total) + ")" : "")
      }
    >
      <i
        style={{
          transform: "scaleX(" + ratio + ")",
        }}
      />
      {markers?.map((m) => (
        <span
          key={m.kind + m.pct}
          className={"meter-mark " + m.kind}
          style={{ left: Math.min(100, Math.max(0, m.pct)) + "%" }}
          title={m.label}
        />
      ))}
    </div>
  );
});

const Workload = memo(function Workload({
  node,
  r,
  current,
  inspect,
}: {
  node: Machine;
  r: Replica;
  current?: Placement;
  inspect: (s: Selection) => void;
}) {
  const cap = limit(r),
    load = active(r);
  const label = trouble(r)
    ? (replicaHealthLabel(r) ?? (pending(r) ? "Switching" : "Draining"))
    : r.role === "Prefill"
      ? "Prefill"
      : (r.tier ?? r.role);
  const target = current?.target_tier ?? r.pending_role;
  const transitioning =
    pending(r) ||
    r.draining ||
    r.admin_draining ||
    !!r.draining_other_tier_seqs;
  const pctStr = cap > 0 ? Math.round((100 * load) / cap) + "%" : "";
  const desc =
    r.role +
    " #" +
    r.replica_id +
    " · " +
    label +
    " · " +
    num(load) +
    " / " +
    num(cap) +
    (pctStr ? " (" + pctStr + ")" : "");
  return (
    <button
      type="button"
      className={
        "workload " +
        r.role +
        (trouble(r) ? " issue" : "") +
        (loan(r) ? " borrowed" : "")
      }
      title={desc}
      aria-label={desc}
      onClick={() => inspect({ node, replica: r })}
    >
      <span className="rep-id">
        {r.role[0]}
        {r.replica_id}
      </span>
      <span className="assignment">
        {loan(r) && <ArrowRightLeft />}
        {label}
        {(loan(r) || target || expanded(r) || !!r.draining_other_tier_seqs) && (
          <small>
            {target
              ? "→ " + target
              : loan(r)
                ? "from " + base(r)
                : r.draining_other_tier_seqs
                  ? num(r.draining_other_tier_seqs) + " draining"
                  : "Expanded"}
          </small>
        )}
      </span>
      <Meter
        label={r.role + " active / limit"}
        used={load}
        total={cap}
        animated={transitioning}
      />
      <span className="used">
        {num(load)} <em>/ {num(cap)}</em>
        {pctStr && <i className="used-pct">{pctStr}</i>}
      </span>
    </button>
  );
});

const HostCard = memo(function HostCard({
  node,
  hardware,
  kvPools,
  localPools,
  placementsByReplica,
  inspect,
}: {
  node: Machine;
  hardware?: Host;
  kvPools: Pool[];
  localPools: Pool[];
  placementsByReplica: Map<number, Placement>;
  inspect: (s: Selection) => void;
}) {
  const tp = node.replicas.every((r) => r.preview_tp != null)
    ? sum(node.replicas, (r) => r.preview_tp!)
    : null;
  const gpu = hardware?.gpu_names.length
    ? new Set(hardware.gpu_names).size === 1
      ? hardware.gpu_names.length + " × " + hardware.gpu_names[0]
      : hardware.gpu_names.length + " GPUs"
    : tp
      ? tp + " TP ranks"
      : null;
  const pressure = [
    ["GPU", kvPools],
    ["Host", localPools],
  ] as const;
  const blocked = !!issues(node);
  return (
    <article className={"host-card" + (blocked ? " impaired" : "")}>
      <button
        type="button"
        className="host-heading"
        onClick={() => inspect({ node })}
        aria-label={"Inspect node " + node.name}
      >
        <span className="host-label">
          <Server />
          <b>{node.name}</b>
        </span>
        <span className={"host-health" + (blocked ? " issue" : "")}>
          <i className="signal" />
          {blocked
            ? ready(node)
              ? "Attention"
              : node.state.connectivity !== "Connected"
                ? node.state.connectivity
                : node.lifecycle !== "Active"
                  ? node.lifecycle
                  : node.state.health !== "Healthy"
                    ? node.state.health
                    : node.state.admission && node.state.admission !== "Enabled"
                      ? node.state.admission
                      : "Blocked"
            : "Ready"}
        </span>
        <ChevronRight />
      </button>
      <div className="host-meta">
        {gpu && <span title={gpu}>{gpu}</span>}
        <span>{num(node.region_count)} regions</span>
        {hardware && (
          <span title="Age of last router heartbeat">
            {millis(hardware.heartbeat_age_ms)} ago
          </span>
        )}
        <span>{num(node.active_requests)} active</span>
      </div>
      <div className="workloads">
        {node.replicas.map((r) => (
          <Workload
            key={r.replica_id}
            node={node}
            r={r}
            current={placementsByReplica.get(r.replica_id)}
            inspect={inspect}
          />
        ))}
        {!node.replicas.length && (
          <small>
            {node.has_preprocess
              ? "Preprocessing only"
              : "No assigned replicas"}
          </small>
        )}
      </div>
      <button
        type="button"
        className="local-kv"
        onClick={() => inspect({ node })}
        aria-label={"Cache on " + node.name}
      >
        {pressure.map(([name, pools]) => {
          const peak = busiest(pools);
          return (
            <span
              key={name}
              title={
                peak
                  ? "Highest slot occupancy · kind " +
                    peak.kind +
                    " · " +
                    num(peak.used) +
                    " / " +
                    num(peak.quota)
                  : "No writable quota reported"
              }
            >
              <em>{name}</em>
              {peak && (
                <Meter
                  label={name + " busiest kind"}
                  used={peak.used}
                  total={peak.quota}
                />
              )}
              <b>
                {peak
                  ? peak.used > 0 && peak.used / peak.quota < 0.01
                    ? "<1%"
                    : Math.round((100 * peak.used) / peak.quota) + "%"
                  : "—"}
              </b>
            </span>
          );
        })}
      </button>
    </article>
  );
});

const emptyPools: Pool[] = [];

export const HostBoard = memo(function HostBoard({
  c,
  inspect,
}: {
  c: Cluster;
  inspect: (s: Selection) => void;
}) {
  const [filter, pick] = useState("all");
  const [sort, order] = useState("name");
  const [search, setSearch] = useState("");

  const {
    workers,
    availableRoles,
    counts,
    hostsByNode,
    gpuPoolsByNode,
    hostPoolsByNode,
    placementsByReplica,
  } = useMemo(() => {
    const workers = clusterNodes(c).filter(
      (n) => n.replicas.length || !ready(n),
    );
    const availableRoles = [
      ...new Set(workers.flatMap((n) => n.replicas.map((r) => r.role))),
    ];
    const counts = new Map<string, number>();
    counts.set("all", workers.length);
    for (const role of availableRoles) {
      counts.set(
        role,
        workers.filter((n) => n.replicas.some((r) => r.role === role)).length,
      );
    }
    counts.set("loans", workers.filter((n) => n.replicas.some(loan)).length);
    counts.set("issues", workers.filter(issues).length);

    const hostsByNode = new Map<number, Host>();
    for (const h of c.fleet?.hosts ?? []) hostsByNode.set(h.node, h);

    const gpuPoolsByNode = new Map<number, Pool[]>();
    const hostPoolsByNode = new Map<number, Pool[]>();
    for (const p of c.cache_pools ?? []) {
      const target =
        p.tier === "GpuWorkspace"
          ? gpuPoolsByNode
          : p.tier === "HostLocal"
            ? hostPoolsByNode
            : null;
      if (!target) continue;
      for (const nodeId of p.members) {
        const list = target.get(nodeId) ?? [];
        list.push(p);
        target.set(nodeId, list);
      }
    }

    const placementsByReplica = new Map<number, Placement>();
    for (const pl of c.fleet?.placements ?? [])
      placementsByReplica.set(pl.replica, pl);

    return {
      workers,
      availableRoles,
      counts,
      hostsByNode,
      gpuPoolsByNode,
      hostPoolsByNode,
      placementsByReplica,
    };
  }, [c]);

  const rows = useMemo(() => {
    const q = search.trim().toLowerCase();
    const filtered = workers.filter(
      (n) =>
        (filter === "all" ||
          (filter === "issues"
            ? issues(n)
            : n.replicas.some((r) =>
                filter === "loans" ? loan(r) : r.role === filter,
              ))) &&
        (!q ||
          n.name.toLowerCase().includes(q) ||
          String(n.node_id).includes(q) ||
          n.replicas.some(
            (r) =>
              (r.tier ?? "").toLowerCase().includes(q) ||
              r.role.toLowerCase().includes(q),
          )),
    );
    if (sort === "kv") {
      const peakByNode = new Map<number, number>();
      for (const n of filtered) {
        const k = busiest(gpuPoolsByNode.get(n.node_id) ?? emptyPools);
        peakByNode.set(n.node_id, k ? k.used / k.quota : -1);
      }
      return filtered.sort(
        (a, b) =>
          peakByNode.get(b.node_id)! - peakByNode.get(a.node_id)! ||
          a.name.localeCompare(b.name, undefined, { numeric: true }),
      );
    }
    return filtered.sort(
      (a, b) =>
        (sort === "requests" ? b.active_requests - a.active_requests : 0) ||
        a.name.localeCompare(b.name, undefined, { numeric: true }),
    );
  }, [workers, filter, sort, search, gpuPoolsByNode]);

  const filterChips: [string, string, boolean?][] = [
    ["all", "All"],
    ...availableRoles.map((r): [string, string] => [r, r]),
    ...(counts.get("loans") ? [["loans", "Loans"] as [string, string]] : []),
    ...(counts.get("issues")
      ? [["issues", "Issues", true] as [string, string, boolean]]
      : []),
  ];

  return (
    <>
      <div className="board-controls">
        <div
          className="tabs board-pills"
          role="group"
          aria-label="Filter worker nodes"
        >
          {filterChips.map(([key, label, alert]) => (
            <button
              type="button"
              key={key}
              className={alert ? "pill-alert" : undefined}
              aria-pressed={filter === key}
              onClick={() => pick(key)}
            >
              {label}
              <span className="chip-count">{counts.get(key) ?? 0}</span>
            </button>
          ))}
        </div>
        {workers.length > 3 && (
          <label className="board-search">
            <Search />
            <input
              type="search"
              aria-label="Search nodes"
              placeholder="Filter nodes…"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
            />
          </label>
        )}
        <select
          aria-label="Order worker nodes"
          value={sort}
          onChange={(e) => order(e.target.value)}
        >
          <option value="name">Node name</option>
          <option value="requests">Most active</option>
          <option value="kv">Highest GPU KV</option>
        </select>
        <a href="#pressure">
          Replica pressure <ArrowUpRight />
        </a>
        <small>
          Active / admission limit · GPU and local host KV show peak slot
          occupancy
        </small>
      </div>
      {rows.length ? (
        <div className="host-board">
          {rows.map((node) => (
            <HostCard
              key={node.node_id}
              node={node}
              hardware={hostsByNode.get(node.node_id)}
              kvPools={gpuPoolsByNode.get(node.node_id) ?? emptyPools}
              localPools={hostPoolsByNode.get(node.node_id) ?? emptyPools}
              placementsByReplica={placementsByReplica}
              inspect={inspect}
            />
          ))}
        </div>
      ) : (
        <Empty>
          {filter === "all" && !search.trim()
            ? "No workers registered"
            : "No workers match this filter"}
        </Empty>
      )}
    </>
  );
});

export function NodeFacts({
  c,
  node,
  replica,
}: {
  c: Cluster;
  node: Machine;
  replica?: Replica;
}) {
  const isMaster = isMasterHost(node);
  const hw = c.fleet?.hosts?.find((h) => h.node === node.node_id);
  const hasHardware =
    !!hw &&
    (hw.cpu_cores != null ||
      hw.host_bytes > 0 ||
      hw.gpu_names.length > 0 ||
      hw.rdma_nics.length > 0);
  const w = replica ? workspace(c, node, replica) : undefined;
  const nodeLayers = layers(c).filter((l) => l.members.has(node.node_id));
  const reasons = [...node.state.blockers];
  if (node.unfenced_operations)
    reasons.push(num(node.unfenced_operations) + " outstanding I/O fences");
  const placements = node.replicas.filter(
    (r) => !replica || replica.replica_id === r.replica_id,
  );
  return (
    <div className="node-facts">
      {reasons.map((reason) => (
        <div key={reason} className="gateway-failure">
          <CircleAlert />
          {reason}
        </div>
      ))}
      <div className="trace-summary">
        <div>
          <small>Connectivity</small>
          <b>{node.state.connectivity}</b>
        </div>
        <div>
          <small>Admission</small>
          <b>{node.state.admission ?? node.lifecycle}</b>
        </div>
        {isMaster ? (
          <>
            <div>
              <small>Preprocessing</small>
              <b>{node.preprocess_draining ? "Draining" : "Enabled"}</b>
            </div>
            <div>
              <small>Active requests</small>
              <b>{num(node.active_requests)}</b>
            </div>
          </>
        ) : (
          <>
            <div>
              <small>KV access</small>
              <b>{node.state.cache ?? "—"}</b>
            </div>
            <div>
              <small>KV regions</small>
              <b>{num(node.region_count)}</b>
            </div>
          </>
        )}
        {hw && (
          <div>
            <small>Heartbeat age</small>
            <b>{millis(hw.heartbeat_age_ms)}</b>
          </div>
        )}
        {hasHardware && hw && (
          <>
            <div>
              <small>CPUs</small>
              <b>{num(hw.cpu_cores)}</b>
            </div>
            <div>
              <small>Host RAM</small>
              <b>{bytes(hw.host_bytes)}</b>
            </div>
            <div>
              <small>Host KV budget</small>
              <b>{bytes(hw.host_kv_budget_bytes)}</b>
            </div>
            <div>
              <small>GPUs</small>
              <b>
                {hw.gpu_names.length} · {bytes(sum(hw.gpu_bytes, (x) => x))}
              </b>
            </div>
            <div>
              <small>RDMA NICs</small>
              <b>{num(hw.rdma_nics.length)}</b>
            </div>
          </>
        )}
      </div>
      {hasHardware &&
        hw &&
        (hw.gpu_names.length > 0 || hw.rdma_nics.length > 0) && (
          <p>
            {[...new Set(hw.gpu_names)].join(", ")} {hw.rdma_nics.join(" · ")}
          </p>
        )}
      {placements.length > 0 && (
        <>
          <h3>Placement</h3>
          {placements.map((r) => (
            <div className="node-role" key={r.replica_id}>
              <b>
                {r.role} #{r.replica_id}
              </b>
              <span>
                {loan(r) ? base(r) + " → " : ""}
                {r.tier ?? "Shared"}
                {pending(r) &&
                  " → " +
                    (placement(c, r)?.target_tier ??
                      r.pending_role ??
                      "Pending")}
              </span>
              <Pill>
                {loan(r) ? "Borrowed" : pending(r) ? "Switching" : "Assigned"}
              </Pill>
              <small>
                {num(active(r))} / {num(limit(r))} active ·{" "}
                {num(r.reserved_seqs)} reserved · epoch {num(r.replica_epoch)} ·{" "}
                {num(r.resource?.applied_role_changes)} changes ·{" "}
                {num(r.max_seqs)} physical slots
                {r.resource?.last_role_reason &&
                  " · " + r.resource.last_role_reason}
                {replicaHealthDetail(r) && " · " + replicaHealthDetail(r)}
              </small>
            </div>
          ))}
        </>
      )}
      {nodeLayers.length > 0 && (
        <>
          <h3>Cache membership</h3>
          {nodeLayers.map((l) => {
            const pools = l.pools.filter(
              (p) =>
                p.members.includes(node.node_id) &&
                (w == null || p.tier !== "GpuWorkspace" || p.pool === w),
            );
            const regions = poolRegions(c, pools, node.node_id);
            const sizes = capacity(regions);
            const estimate = pools.every((p) => p.members.length === 1)
              ? estimatedSize(pools)
              : null;
            return (
              <div className="node-role" key={l.name}>
                <b>{l.name}</b>
                <span>{pools.map((p) => "#" + p.pool).join(", ")}</span>
                {!sizes && estimate != null && (
                  <strong>≈ {bytes(estimate)} payload</strong>
                )}
                {sizes && (
                  <strong>
                    {bytes(sizes.used)} / {bytes(sizes.total)}
                  </strong>
                )}
                <small>
                  {pools.some((p) => p.members.length > 1)
                    ? "Shared pool · "
                    : ""}
                  {regions.length
                    ? regions.length + " local regions"
                    : pools.some((p) => p.members.length > 1)
                      ? "Contribution unavailable"
                      : pools
                          .map((p) =>
                            p.occupancy
                              .map(
                                (o) =>
                                  "K" +
                                  o.kind +
                                  " " +
                                  compact(o.used) +
                                  " / " +
                                  compact(o.quota),
                              )
                              .join(" · "),
                          )
                          .join(" · ")}
                </small>
              </div>
            );
          })}
        </>
      )}
      {c.fleet?.frontiers
        ?.filter((f) => f.node === node.node_id)
        .map((f) => (
          <div className="node-role" key={f.regions.join(",")}>
            <b>Frontier · {tierName(f.tier)}</b>
            <span>{bytes(f.allocated_bytes)}</span>
            <small>
              {num(f.free_groups)} / {num(f.groups)} groups free ·{" "}
              {f.writable ? "Writable" : "Not writable"}
            </small>
          </div>
        ))}
      {!isMaster && (
        <div className="stack">
          <a href="#kv">
            <HardDrive />
            Cache inventory
          </a>
          <a href="#scheduler">
            Scheduling policy
            <ArrowUpRight />
          </a>
        </div>
      )}
    </div>
  );
}
