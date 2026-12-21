import { Slots, peakRatio } from "./occupancy";
import { memo, useMemo, useState } from "react";
import {
  ArrowUpRight,
  ChevronRight,
  Cpu,
  HardDrive,
  MemoryStick,
} from "lucide-react";
import type { Cluster } from "./api";
import { Empty, Grid, Panel, Pill } from "./components";
import { bytes, compact, num, pct, sum } from "./format";
import {
  estimatedSize,
  busiest,
  capacity,
  clusterNodes,
  layers,
  poolRegions,
  tierName,
} from "./fleet";
import { Meter } from "./inventory";

export const Hierarchy = memo(function Hierarchy({
  c,
  compactView = false,
}: {
  c: Cluster;
  compactView?: boolean;
}) {
  const [selected, set] = useState("");
  const [nodeId, filter] = useState("");

  const {
    levels,
    nodeNames,
    filterNodes,
    poolCapacities,
    hasEstimatedPayload,
  } = useMemo(() => {
    const levels = layers(c);
    const nodeNames = new Map(c.nodes.map((n) => [n.node_id, n.name]));
    const filterNodes = clusterNodes(c);
    const poolCapacities = new Map<number, number | undefined>();
    for (const l of levels) {
      for (const p of l.pools) {
        poolCapacities.set(p.pool, capacity(poolRegions(c, [p]))?.total);
      }
    }
    const hasEstimatedPayload = !!c.cache_pools?.some(
      (p) => p.estimated_payload_bytes != null,
    );
    return {
      levels,
      nodeNames,
      filterNodes,
      poolCapacities,
      hasEstimatedPayload,
    };
  }, [c]);

  const focus = levels.find((l) => l.name === selected);
  const nodeName = (id: number) => nodeNames.get(id) ?? "#" + id;

  const { pools, regionRows, fronts } = useMemo(() => {
    const nodes = c.nodes.filter(
      (n) => !nodeId || nodeId === String(n.node_id),
    );
    const members = new Set(nodes.map((n) => n.node_id));
    const pools = (focus?.pools ?? levels.flatMap((l) => l.pools)).filter(
      (p) => !nodeId || p.members.some((id) => members.has(id)),
    );
    const regions = c.fleet?.regions?.filter(
      (r) => members.has(r.node) && (!focus || tierName(r.tier) === focus.name),
    );
    const fronts = c.fleet?.frontiers?.filter(
      (f) => members.has(f.node) && (!focus || tierName(f.tier) === focus.name),
    );
    const dedicated = new Set(fronts?.flatMap((f) => f.regions));
    const regionRows = regions?.map((r) => ({
      ...r,
      node_name: nodeNames.get(r.node) ?? "#" + r.node,
      purpose: dedicated.has(r.region)
        ? "Frontier"
        : r.shares.length
          ? "KV"
          : "Other",
      sizes: capacity([r]),
    }));
    return { pools, regionRows, fronts };
  }, [c, nodeId, focus, levels, nodeNames]);

  const global = c.frontier_metrics;
  return (
    <>
      <Panel
        title="Cache hierarchy"
        tools={
          compactView ? (
            <a href="#kv">
              All pools <ArrowUpRight />
            </a>
          ) : (
            <select
              aria-label="Cache node"
              value={nodeId}
              onChange={(e) => filter(e.target.value)}
            >
              <option value="">All nodes</option>
              {filterNodes.map((n) => (
                <option key={n.node_id} value={n.node_id}>
                  {n.name}
                </option>
              ))}
            </select>
          )
        }
      >
        {levels.length ? (
          <div className="levels">
            {levels.map((l, i) => {
              const Icon =
                l.name === "GPU"
                  ? Cpu
                  : l.name.startsWith("Storage")
                    ? HardDrive
                    : MemoryStick;
              const peak = busiest(l.pools);
              const sizes = capacity(poolRegions(c, l.pools));
              const estimate = estimatedSize(l.pools);
              const label = peak
                ? "Kind " +
                  peak.kind +
                  " · " +
                  num(peak.used) +
                  " / " +
                  num(peak.quota) +
                  " slots"
                : "No writable quota";
              const peakRatioVal = peak ? peak.used / peak.quota : 0;
              const highPressure = peakRatioVal >= 0.85;
              return (
                <button
                  type="button"
                  className={"level" + (highPressure ? " pressure-high" : "")}
                  key={l.name}
                  aria-pressed={l.name === selected}
                  onClick={() => set(selected === l.name ? "" : l.name)}
                >
                  <span>
                    <Icon />
                    {l.name}
                    {i !== levels.length - 1 && (
                      <ChevronRight className="tier-flow" />
                    )}
                  </span>
                  <small>
                    {l.pools.length} pool{l.pools.length === 1 ? "" : "s"} ·{" "}
                    {l.members.size} node{l.members.size === 1 ? "" : "s"}
                  </small>
                  <b title={label}>{peak ? pct(peak.used, peak.quota) : "—"}</b>
                  {peak && (
                    <Meter label={label} used={peak.used} total={peak.quota} />
                  )}
                  <small
                    title={
                      sizes && sizes.used != null && sizes.total > 0
                        ? pct(sizes.used, sizes.total) + " occupied"
                        : undefined
                    }
                  >
                    {sizes
                      ? bytes(sizes.used) + " / " + bytes(sizes.total)
                      : estimate
                        ? "≈ " + bytes(estimate) + " payload"
                        : peak
                          ? compact(peak.used) +
                            " / " +
                            compact(peak.quota) +
                            " slots · K" +
                            peak.kind
                          : "No quota"}
                  </small>
                </button>
              );
            })}
          </div>
        ) : (
          <Empty>No pools reported by the master.</Empty>
        )}
        <p className="caveat">
          Cluster-wide peak occupancy of a single pool and kind. Sort slot usage
          by the busiest kind. Select a level to inspect its pools. Shared
          capacity is counted once.
          {hasEstimatedPayload
            ? " Approximate payload uses writable slot quotas and registered rank layouts."
            : " Byte figures show occupied and registered capacity."}
        </p>
        {(!compactView || focus) && (
          <Grid
            rows={pools}
            search={!compactView}
            empty="No matching cache pools."
            cols={[
              ["Pool", "pool"],
              ["Level", (p) => tierName(p.tier)],
              ["Next", (p) => (p.next == null ? "End" : "#" + p.next)],
              ["Members", (p) => p.members.map(nodeName).join(", ")],
              [
                "Pool capacity",
                (p) => poolCapacities.get(p.pool) ?? p.estimated_payload_bytes,
                (p) => (
                  <span>
                    {p.estimated_payload_bytes != null
                      ? "≈ " + bytes(p.estimated_payload_bytes)
                      : bytes(poolCapacities.get(p.pool))}
                  </span>
                ),
              ],
              ["Slot usage", (p) => peakRatio(p), (p) => <Slots pool={p} />],
              ["Blocked scans", (p) => p.reclaim?.blocked],
              ["Aborts", (p) => p.reclaim?.tickets_aborted],
            ]}
          />
        )}
      </Panel>
      {!compactView && (
        <>
          {regionRows ? (
            <Panel
              title="Registered regions"
              note="Per-node region inventory. Fixed slots show exported payload bytes. Variable arenas show capacity and reserved bytes."
            >
              <Grid
                rows={regionRows}
                attention={(r) =>
                  r.draining || r.shares.some((s) => s.used == null)
                }
                cols={[
                  ["Node", "node_name"],
                  ["Region", "region"],
                  ["Level", (r) => tierName(r.tier)],
                  ["Use", "purpose"],
                  ["Kind", (r) => r.name ?? r.kind],
                  ["Slots", "slots"],
                  [
                    "Capacity",
                    (r) => r.sizes?.total,
                    (r) => bytes(r.sizes?.total),
                  ],
                  [
                    "Occupied",
                    (r) => r.sizes?.used,
                    (r) => bytes(r.sizes?.used),
                  ],
                  ["Exports", "exports"],
                  ["Scope", "scope"],
                  [
                    "State",
                    (r) =>
                      r.draining
                        ? "Draining"
                        : r.shares.some((s) => s.used == null)
                          ? "Unavailable"
                          : "Registered",
                  ],
                ]}
              />
            </Panel>
          ) : (
            <p className="caveat">
              This master reports pool slots and membership only. Per-node
              registration sizes require a fleet snapshot.
            </p>
          )}
          {fronts && (
            <Panel
              title="Frontier registrations"
              note="Dedicated host groups are separate from KV slot quotas."
            >
              <Grid
                rows={fronts}
                attention={(f) => !f.writable}
                cols={[
                  ["Node", (f) => nodeName(f.node)],
                  ["Level", "tier"],
                  ["Groups", "groups"],
                  ["Free", "free_groups"],
                  ["Group bytes", "group_bytes"],
                  ["Allocated", "allocated_bytes"],
                  [
                    "Available",
                    (f) => f.writable,
                    (f) => <Pill>{f.writable ? "Enabled" : "Disabled"}</Pill>,
                  ],
                ]}
              />
            </Panel>
          )}
          {global && (
            <Panel
              title="Frontier capacity"
              note="Cluster totals for dedicated snapshot and tail storage."
            >
              <div className="frontier-totals">
                {["host_local", "host_pool"].map((t) => (
                  <div key={t}>
                    <small>
                      {t === "host_local" ? "Host local" : "Host pool"}
                    </small>
                    <b>{bytes(global["allocated_frontier_bytes_" + t])}</b>
                    <small>
                      {num(global["allocated_frontier_groups_" + t])} groups
                    </small>
                  </div>
                ))}
                <div>
                  <small>Registered regions</small>
                  <b>
                    {filterNodes.every((n) => n.region_count != null)
                      ? num(sum(filterNodes, (n) => n.region_count!))
                      : "—"}
                  </b>
                  <small>All purposes</small>
                </div>
              </div>
            </Panel>
          )}
        </>
      )}
    </>
  );
});
