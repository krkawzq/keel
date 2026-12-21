import { HostBoard, NodeFacts } from "./inventory";
import { requestsLink } from "./routes";
import { memo, useMemo, useState } from "react";
import {
  ArrowUpRight,
  Boxes,
  CircleAlert,
  GitFork,
  LayoutList,
  Network,
  Server,
  ChevronRight,
  Workflow,
} from "lucide-react";
import { type Cluster, type Machine, type Replica, useSnapshot } from "./api";
import { Drawer, Description, Empty, Pill, Loading, Gauge } from "./components";
import { clusterNodes, isMasterHost } from "./fleet";
import {
  admitting,
  issues,
  ready,
  replicaHealthLabel,
  trouble,
} from "./samples";
import { num, pct, show, sum } from "./format";

type Target = { node: Machine; replica?: Replica };
type Placement = { node: Machine; replicas: Replica[] };
export const replicaStatus = (r: Replica) =>
  replicaHealthLabel(r) ??
  (r.restart_pending
    ? "Restart pending"
    : r.pending_role
      ? "Switching to " + r.pending_role
      : r.draining || r.admin_draining
        ? "Draining"
        : "Healthy");

export function Inspector({
  c,
  target,
  close,
}: {
  c: Cluster;
  target: Target;
  close: () => void;
}) {
  const query = useSnapshot<Cluster>("cluster");
  const node = query.data?.nodes.find(
    (n) =>
      n.node_id === target.node.node_id &&
      n.incarnation === target.node.incarnation,
  );
  const rep = node?.replicas.find(
    (r) => r.replica_id === target.replica?.replica_id,
  );
  const data = target.replica ? rep : node;
  const master = isMasterHost(target.node);
  const title = target.replica
    ? target.node.name + " / Replica #" + target.replica.replica_id
    : master
      ? target.node.name === "master"
        ? "Master"
        : "Master · " + target.node.name
      : target.node.name;
  return (
    <Drawer title={title} close={close}>
      <Loading query={query} />
      {query.data && !data && (
        <Empty>This instance has left the cluster.</Empty>
      )}
      {node && data && (
        <>
          <div className="stack">
            <Pill>{rep ? replicaStatus(rep) : node.state.health}</Pill>
            <Pill>
              {rep
                ? rep.role
                : master
                  ? "Embedded preprocessing"
                  : node.lifecycle}
            </Pill>
            <span>
              {rep ? (rep.tier ?? "Shared") : node.state.connectivity}
            </span>
            {!master && (
              <>
                <a href="#pressure" onClick={close}>
                  Replica pressure <ArrowUpRight />
                </a>
                <a href="#nodes" onClick={close}>
                  All nodes <ArrowUpRight />
                </a>
              </>
            )}
          </div>
          <NodeFacts c={c} node={node} replica={rep} />
          {rep && (
            <div className="trace-summary">
              <div>
                <small>Active sequences</small>
                <b>{num(rep.active_seqs)}</b>
              </div>
              <div>
                <small>Reserved</small>
                <b>{num(rep.reserved_seqs)}</b>
              </div>
              <div>
                <small>Free KV slots</small>
                <b>{num(rep.free_kv_slots)}</b>
              </div>
              <div>
                <small>Replica epoch</small>
                <b>{show(rep.replica_epoch)}</b>
              </div>
            </div>
          )}
          {!master && (
            <div className="stack">
              <a
                href={requestsLink({ active: true, node: node.node_id })}
                onClick={close}
              >
                Active requests on this node <ArrowUpRight />
              </a>
              {rep?.tier && (
                <a
                  href={requestsLink({ tier: rep.tier, outcome: "failed" })}
                  onClick={close}
                >
                  Failures in {rep.tier}
                  <ArrowUpRight />
                </a>
              )}
            </div>
          )}
          <Description data={data} />
        </>
      )}
    </Drawer>
  );
}

const MachineRow = memo(function MachineRow({
  row,
  inspect,
}: {
  row: Placement;
  inspect: (t: Target) => void;
}) {
  const { node, replicas } = row;
  const problem = !ready(node);
  return (
    <div className={"machine" + (problem ? " offline" : "")}>
      <button
        type="button"
        className="machine-name"
        onClick={() => inspect({ node })}
        title={node.name + " · " + node.lifecycle + " · " + node.state.health}
      >
        <i className={problem ? "signal fault" : "signal"} />
        <span>{node.name}</span>
      </button>
      <div className="chips">
        {replicas.map((r) => {
          const label =
            r.role +
            " #" +
            r.replica_id +
            " · " +
            (r.tier ?? "Shared") +
            " · " +
            replicaStatus(r) +
            " · " +
            num(r.active_seqs) +
            " active sequences";
          return (
            <button
              type="button"
              key={r.replica_id}
              title={label}
              aria-label={label}
              className={"chip " + r.role + (trouble(r) ? " fault" : "")}
              onClick={() => inspect({ node, replica: r })}
            >
              {trouble(r) && <CircleAlert />}
              <span>
                {r.role[0]}
                {r.replica_id}
              </span>
              <strong>{num(r.active_seqs)}</strong>
            </button>
          );
        })}
      </div>
    </div>
  );
});

// The two halves meet at a shared bus. No request-to-request pairing is implied.
const Bus = memo(function Bus({
  left,
  right,
  role,
}: {
  left: Placement[];
  right: Placement[];
  role: string;
}) {
  const active = (r: Placement) =>
    admitting(r.node) &&
    r.replicas.some((v) => !trouble(v) && v.active_seqs > 0);
  return (
    <svg
      className={"bus " + role}
      viewBox="0 0 100 100"
      preserveAspectRatio="none"
      aria-hidden="true"
    >
      {[left, right].map((rows, side) =>
        rows.map((row, i) => {
          const y = ((i + 0.5) * 100) / rows.length;
          const d = !left.length
            ? "M0 50 C55 50 45 " + y + " 100 " + y
            : side
              ? "M50 50 C72 50 72 " + y + " 100 " + y
              : "M0 " + y + " C28 " + y + " 28 50 50 50";
          const running = active(row);
          return (
            <g key={side + "-" + i} className={running ? "flowing" : ""}>
              <path d={d} vectorEffect="non-scaling-stroke" />
              {running && (
                <path
                  d={d}
                  className="packet"
                  pathLength={100}
                  vectorEffect="non-scaling-stroke"
                />
              )}
            </g>
          );
        }),
      )}
    </svg>
  );
});

const Stage = memo(function Stage({
  rows,
  title,
  inspect,
  queued,
}: {
  rows: Placement[];
  title: string;
  queued: number;
  inspect: (t: Target) => void;
}) {
  const count = sum(rows, (r) => r.replicas.length);
  const usedSeqs = sum(rows, (r) => sum(r.replicas, (v) => v.active_seqs));
  const maxSeqs = sum(rows, (r) => sum(r.replicas, (v) => v.max_seqs));
  return (
    <section className={"stage " + title}>
      <header>
        <span>{title}</span>
        <b>{count}</b>
        {maxSeqs > 0 && (
          <em
            className="stage-util"
            title={`${num(usedSeqs)} / ${num(maxSeqs)} active sequences`}
          >
            {pct(usedSeqs, maxSeqs)}
          </em>
        )}
        <small>{num(queued)} queued</small>
      </header>
      <div>
        {rows.map((row) => (
          <MachineRow key={row.node.node_id} row={row} inspect={inspect} />
        ))}
      </div>
    </section>
  );
});

export const Topology = memo(function Topology({ c }: { c: Cluster }) {
  const [view, switchView] = useState<"nodes" | "list" | "flow">("nodes");
  const [selected, inspect] = useState<Target>();

  const summary = useMemo(() => {
    const machines = clusterNodes(c).sort((a, b) =>
      a.name.localeCompare(b.name, undefined, { numeric: true }),
    );
    const workers = machines.filter((n) => n.replicas.length);
    const standalone = machines.filter((n) => !n.replicas.length);
    const placements = (role: string) =>
      workers
        .map((node) => ({
          node,
          replicas: node.replicas.filter((r) => r.role === role),
        }))
        .filter((p) => p.replicas.length);
    const pre = placements("Prefill"),
      dec = placements("Decode"),
      hybrid = placements("Hybrid");
    const replicas = workers.flatMap((n) => n.replicas);
    const split =
      pre.length > 0 &&
      dec.length > 0 &&
      !hybrid.length &&
      pre.length <= 8 &&
      dec.length <= 8 &&
      replicas.every((r) => r.role === "Prefill" || r.role === "Decode") &&
      [...pre, ...dec].every((p) => p.replicas.length <= 2);
    const total = replicas.length;
    const healthyCount = replicas.filter((r) => r.healthy).length;
    const models = [...new Set(replicas.map((r) => r.model_id))].join(", ");
    const attention = machines.filter(issues);
    return {
      machines,
      workers,
      standalone,
      pre,
      dec,
      split,
      total,
      healthyCount,
      models,
      attention,
    };
  }, [c]);

  const {
    machines,
    workers,
    standalone,
    pre,
    dec,
    split,
    total,
    healthyCount,
    models,
    attention,
  } = summary;

  const picker = (
    <div className="tabs">
      <button
        type="button"
        aria-label="Node cards"
        title="Node cards"
        aria-pressed={view === "nodes"}
        onClick={() => switchView("nodes")}
      >
        <Server /> Nodes
      </button>
      {split && (
        <button
          type="button"
          aria-label="Flow view"
          title="Flow view"
          aria-pressed={view === "flow"}
          onClick={() => switchView("flow")}
        >
          <Workflow /> Flow
        </button>
      )}
      <button
        type="button"
        aria-label="List view"
        title="List view"
        aria-pressed={view === "list"}
        onClick={() => switchView("list")}
      >
        <LayoutList /> List
      </button>
    </div>
  );
  return (
    <section className="panel topology">
      <header className="panel-title">
        <div className="map-title">
          <h2>Node status</h2>
          {total > 0 && (
            <span
              title={attention.map((n) => n.name).join(", ")}
              className={"availability" + (attention.length ? " check" : "")}
            >
              <i className="signal" />
              {healthyCount}/{total} healthy
            </span>
          )}
        </div>
        {picker}
      </header>
      {view === "nodes" || (!split && view === "flow") ? (
        <HostBoard c={c} inspect={inspect} />
      ) : split && view === "flow" ? (
        <div className="flow-map">
          <section className="stage ingress">
            <header>Routing</header>
            <div>
              <a href="#scheduler" className="router-box">
                <span className="router-icon">
                  <GitFork />
                </span>
                <div>
                  <b>Router</b>
                  <small>{num(c.active_requests)} in flight</small>
                </div>
                <ChevronRight />
              </a>
            </div>
          </section>
          <Bus left={[]} right={pre} role="Prefill" />
          <Stage
            rows={pre}
            title="Prefill"
            queued={c.prefill_queue_len}
            inspect={inspect}
          />
          <Bus left={pre} right={dec} role="Decode" />
          <Stage
            rows={dec}
            title="Decode"
            queued={c.decode_queue_len}
            inspect={inspect}
          />
        </div>
      ) : (
        <div className="placement-list">
          {!machines.length && <Empty>No registered nodes.</Empty>}
          {machines.map((node) => (
            <div className="placement" key={node.node_id}>
              <button
                type="button"
                className="machine-name"
                onClick={() => inspect({ node })}
              >
                <i className={"signal" + (ready(node) ? "" : " fault")} />
                {node.name}
              </button>
              <Pill>{node.lifecycle}</Pill>
              {node.replicas.map((r) => (
                <button
                  type="button"
                  key={r.replica_id}
                  className={"chip " + r.role + (trouble(r) ? " fault" : "")}
                  onClick={() => inspect({ node, replica: r })}
                >
                  {r.role} #{r.replica_id} · {r.tier ?? "Shared"}
                  <strong>{num(r.active_seqs)}</strong>
                  {trouble(r) && replicaStatus(r)}
                </button>
              ))}
              {!node.replicas.length && (
                <small>
                  {node.has_preprocess ? "Preprocessing only" : "No replicas"}
                </small>
              )}
            </div>
          ))}
        </div>
      )}
      <div className="map-foot">
        <span title={models}>
          <Boxes />
          {models || "No model assigned"}
        </span>
        <a href="#nodes">
          <Server />
          {workers.length} worker{workers.length === 1 ? "" : "s"}
        </a>
        {standalone.map((n) => (
          <button
            type="button"
            key={n.node_id}
            onClick={() => inspect({ node: n })}
            title={n.state.health + " · " + n.state.connectivity}
          >
            <Network />
            <i className={ready(n) ? "signal" : "signal fault"} /> {n.name} ·{" "}
            {ready(n) ? "Ready" : n.lifecycle}
          </button>
        ))}
        <small>
          {view === "nodes"
            ? "Select a node or replica for details"
            : (view === "flow" ? "Logical flow · " : "") +
              "Replica ID / active sequences"}
        </small>
      </div>
      {selected && (
        <Inspector c={c} target={selected} close={() => inspect(undefined)} />
      )}
    </section>
  );
});

export const Capacity = memo(function Capacity({ c }: { c: Cluster }) {
  const {
    nodeCount,
    readyNodes,
    healthyCount,
    totalReplicas,
    seqUsed,
    seqTotal,
    decUsed,
    decCap,
  } = useMemo(() => {
    const nodes = clusterNodes(c);
    const all = nodes.flatMap((n) => n.replicas);
    const healthy = all.filter((r) => r.healthy);
    return {
      nodeCount: nodes.length,
      readyNodes: nodes.filter(ready).length,
      healthyCount: healthy.length,
      totalReplicas: all.length,
      seqUsed: sum(healthy, (r) => r.active_seqs + r.reserved_seqs),
      seqTotal: sum(healthy, (r) => r.max_seqs),
      decUsed: sum(c.group_load, (g) => g.active_decodes),
      decCap: sum(c.group_load, (g) => g.decode_capacity),
    };
  }, [c]);
  return (
    <div className="meters">
      <div>
        <span>Serving nodes</span>
        <Gauge
          label="Serving nodes"
          value={readyNodes}
          total={nodeCount}
          invert
        />
      </div>
      <div>
        <span>Healthy replicas</span>
        <Gauge
          label="Healthy replicas"
          value={healthyCount}
          total={totalReplicas}
          invert
        />
      </div>
      <div>
        <span>Active + reserved sequences</span>
        <Gauge
          label="Active + reserved sequences"
          value={seqUsed}
          total={seqTotal}
        />
      </div>
      <div>
        <span>Active decodes</span>
        <Gauge label="Active decodes" value={decUsed} total={decCap} />
      </div>
    </div>
  );
});
