import { memo, useCallback, useEffect, useMemo, useState } from "react";
import {
  ArrowUpRight,
  Bell,
  CheckCheck,
  CircleCheck,
  ChevronRight,
} from "lucide-react";
import { type Cluster, type Records, useSnapshot } from "./api";
import { Drawer, Empty, Panel, Pill, StackedBar } from "./components";
import { millis, num, pct, sum, time } from "./format";
import {
  trafficWindow,
  type ClusterAlert,
  type Counts,
  type Point,
} from "./samples";
import { requestsLink } from "./routes";

function failureRate(t: Counts) {
  return pct(t.failed, t.failed + t.completed);
}

export const Traffic = memo(function Traffic({
  history,
  stale,
}: {
  history: Point[];
  stale: boolean;
}) {
  const [window, select] = useState(1);
  const stats = useMemo(
    () => trafficWindow(history, window * 60),
    [history, window],
  );
  return (
    <Panel
      title="Gateway traffic"
      note={
        stale
          ? "Last successful gateway sample"
          : stats
            ? time(stats.start) +
              " – " +
              time(stats.end) +
              " · " +
              num(stats.seconds) +
              " s observed"
            : "Waiting for consecutive gateway samples"
      }
      tools={
        <div className="tabs">
          {[1, 5, 15].map((n) => (
            <button
              type="button"
              key={n}
              aria-pressed={window === n}
              onClick={() => select(n)}
            >
              {n} min
            </button>
          ))}
        </div>
      }
    >
      {!stats ? (
        <Empty>
          Keep this tab open for two updates. The window grows as samples
          arrive.
        </Empty>
      ) : (
        <>
          <div className="panel-strip">
            <StackedBar
              ariaLabel="Rolling window outcomes"
              segments={[
                {
                  label: "Completed",
                  value: stats.total.completed,
                  color: "var(--teal)",
                },
                {
                  label: "Cancelled",
                  value: stats.total.cancelled,
                  color: "var(--orange)",
                },
                {
                  label: "Failed",
                  value: stats.total.failed,
                  color: "var(--bad)",
                },
                {
                  label: "Rejected",
                  value: stats.total.rejected,
                  color: "var(--violet)",
                },
                {
                  label: "Abandoned",
                  value: stats.total.abandoned,
                  color: "var(--muted)",
                },
              ]}
            />
          </div>
          <div className="table-wrap">
            <table className="traffic-table">
              <thead>
                <tr>
                  {[
                    "Tier",
                    "Requests/s",
                    "Started",
                    "Completed",
                    "Cancelled",
                    "Rejected",
                    "Abandoned",
                    "Failed",
                    "Failure rate",
                  ].map((t) => (
                    <th key={t}>{t}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {[...stats.rows, stats.total].map((t) => {
                  const all = t === stats.total;
                  const name = all ? "All tiers" : (t.tier ?? "(default)");
                  return (
                    <tr key={all ? "all" : JSON.stringify(t.tier)}>
                      <td>{name}</td>
                      <td>{num(t.started / stats.seconds)}</td>
                      <td>{num(t.started)}</td>
                      <td>{num(t.completed)}</td>
                      <td>{num(t.cancelled)}</td>
                      <td>{num(t.rejected)}</td>
                      <td>{num(t.abandoned)}</td>
                      <td>
                        {t.failed > 0 && (all || t.tier) ? (
                          <a
                            className="failed-link"
                            aria-label={"Failed requests for " + name}
                            href={requestsLink({
                              tier: t.tier,
                              outcome: "failed",
                              since: stats.start,
                            })}
                          >
                            {num(t.failed)} <ArrowUpRight />
                          </a>
                        ) : (
                          num(t.failed)
                        )}
                      </td>
                      <td className={t.failed > 0 ? "danger" : undefined}>
                        {failureRate(t)}
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
          <footer>
            Failure rate uses completed and failed requests. Links open retained
            failures since the window started.
          </footer>
        </>
      )}
    </Panel>
  );
});

type AckState = {
  alerts: Record<string, string>;
  failedTotal: number;
};
const EMPTY_ACK: AckState = { alerts: {}, failedTotal: 0 };
const ACK_STORAGE_KEY = "keel-webui-alerts-ack";

function loadAck(epoch: string): AckState {
  try {
    const raw = localStorage.getItem(ACK_STORAGE_KEY);
    if (!raw) return EMPTY_ACK;
    const parsed = JSON.parse(raw) as Partial<AckState> & { epoch?: string };
    if (parsed.epoch !== epoch) return EMPTY_ACK;
    return {
      alerts:
        parsed.alerts && typeof parsed.alerts === "object" ? parsed.alerts : {},
      failedTotal:
        typeof parsed.failedTotal === "number" ? parsed.failedTotal : 0,
    };
  } catch {
    return EMPTY_ACK;
  }
}

function saveAck(epoch: string, ack: AckState) {
  try {
    localStorage.setItem(ACK_STORAGE_KEY, JSON.stringify({ epoch, ...ack }));
  } catch {
    // Ignore storage quota or private-mode restrictions.
  }
}

const ALERT_SECTIONS: {
  key: "infra" | "workload";
  title: string;
  match: (a: ClusterAlert) => boolean;
}[] = [
  {
    key: "infra",
    title: "Nodes & replicas",
    match: (a) => a.category === "nodes" || a.category === "replicas",
  },
  {
    key: "workload",
    title: "KV & scheduler",
    match: (a) => a.category === "cache" || a.category === "scheduler",
  },
];

export const SignalPanel = memo(function SignalPanel({
  epoch,
  alerts,
  history,
  stale,
}: {
  epoch: string;
  stale: boolean;
  alerts: ClusterAlert[];
  history: Point[];
}) {
  const [open, setOpen] = useState(false);
  const [filter, setFilter] = useState<"all" | "critical" | "warning">("all");
  const [ack, setAck] = useState<AckState>(() => loadAck(epoch));
  const [sessionNew, setSessionNew] = useState<Set<string>>(() => new Set());

  useEffect(() => {
    setAck(loadAck(epoch));
    setSessionNew(new Set());
  }, [epoch]);

  const stats = useMemo(() => trafficWindow(history, 300), [history]);
  const failures = stats?.total.failed ?? 0;
  const latestFailedTotal = useMemo(() => {
    const last = history.at(-1);
    return last ? sum(last.tiers, (t) => t.failed) : 0;
  }, [history]);

  // Drop resolved alert IDs from ack so a recurring fault raises a fresh badge.
  useEffect(() => {
    const activeIds = new Set(alerts.map((a) => a.id));
    setAck((prev) => {
      let changed = false;
      const nextAlerts: Record<string, string> = {};
      for (const [id, sig] of Object.entries(prev.alerts)) {
        if (activeIds.has(id)) nextAlerts[id] = sig;
        else changed = true;
      }
      const nextFailed =
        latestFailedTotal < prev.failedTotal
          ? latestFailedTotal
          : prev.failedTotal;
      if (nextFailed !== prev.failedTotal) changed = true;
      if (!changed) return prev;
      const next = { alerts: nextAlerts, failedTotal: nextFailed };
      saveAck(epoch, next);
      return next;
    });
  }, [alerts, epoch, latestFailedTotal]);

  const unreadAlerts = useMemo(
    () => alerts.filter((a) => ack.alerts[a.id] !== a.signature),
    [alerts, ack.alerts],
  );
  const hasUnreadFailures = failures > 0 && latestFailedTotal > ack.failedTotal;
  const unreadCount = unreadAlerts.length + (hasUnreadFailures ? 1 : 0);
  const activeCount = alerts.length + (failures ? 1 : 0);
  const criticalCount = alerts.filter((a) => a.severity === "critical").length;
  const warningCount = alerts.length - criticalCount;

  const markAllRead = useCallback(() => {
    const next: AckState = {
      alerts: Object.fromEntries(alerts.map((a) => [a.id, a.signature])),
      failedTotal: latestFailedTotal,
    };
    setAck(next);
    saveAck(epoch, next);
  }, [alerts, epoch, latestFailedTotal]);

  const openDrawer = useCallback(() => {
    const fresh = new Set(unreadAlerts.map((a) => a.id));
    if (hasUnreadFailures) fresh.add("gateway:failures");
    setSessionNew(fresh);
    markAllRead();
    setOpen(true);
  }, [hasUnreadFailures, markAllRead, unreadAlerts]);

  const closeDrawer = useCallback(() => {
    if (unreadCount > 0) markAllRead();
    setOpen(false);
  }, [markAllRead, unreadCount]);

  const recentIncidents = useSnapshot<Records>(
    "incidents?limit=10",
    open && failures > 0,
    true,
  );
  const failureGroups = useMemo(() => {
    const rows = recentIncidents.data?.records ?? [];
    const grouped = new Map<
      string,
      { code: string; stage: string; count: number }
    >();
    for (const r of rows) {
      const code =
        typeof r.fields.error_code === "string" ? r.fields.error_code : "";
      if (!code) continue;
      const stage =
        typeof r.fields.error_stage === "string"
          ? r.fields.error_stage
          : typeof r.fields.stage === "string"
            ? r.fields.stage
            : "";
      const key = `${code}|${stage}`;
      const cur = grouped.get(key) ?? { code, stage, count: 0 };
      cur.count += 1;
      grouped.set(key, cur);
    }
    return [...grouped.values()].sort((a, b) => b.count - a.count).slice(0, 4);
  }, [recentIncidents.data]);

  const showFilters =
    alerts.length > 0 && criticalCount > 0 && warningCount > 0;
  const activeFilter = showFilters ? filter : "all";
  const filteredAlerts = useMemo(
    () =>
      activeFilter === "all"
        ? alerts
        : alerts.filter((a) => a.severity === activeFilter),
    [alerts, activeFilter],
  );

  const bellTitle =
    unreadCount > 0
      ? `Cluster alerts · ${unreadCount} unread (${activeCount} active)`
      : activeCount > 0
        ? `Cluster alerts · ${activeCount} active (all viewed)`
        : "Cluster alerts";

  return (
    <>
      <button
        type="button"
        className={
          "bell" +
          (unreadCount > 0 ? " flagged" : activeCount > 0 ? " active-read" : "")
        }
        onClick={openDrawer}
        aria-label="Cluster alerts"
        title={bellTitle}
      >
        <Bell />
        {unreadCount > 0 && <span>{unreadCount}</span>}
      </button>
      {open && (
        <Drawer title="Cluster alerts" close={closeDrawer}>
          {stale && (
            <p className="danger">
              Refresh failed. Some values are from a previous sample.
            </p>
          )}
          <div className="alert-toolbar">
            <div className="alert-summary">
              {activeCount === 0 ? (
                <span>All clear</span>
              ) : (
                <>
                  {criticalCount > 0 && (
                    <Pill tone="bad">{num(criticalCount)} critical</Pill>
                  )}
                  {warningCount > 0 && (
                    <Pill tone="warn">{num(warningCount)} warning</Pill>
                  )}
                  {failures > 0 && (
                    <Pill tone="bad">{num(failures)} failed (5m)</Pill>
                  )}
                </>
              )}
            </div>
            {unreadCount > 0 ? (
              <button
                type="button"
                className="alert-ack-btn"
                onClick={markAllRead}
              >
                <CheckCheck />
                Mark {num(unreadCount)} read
              </button>
            ) : (
              activeCount > 0 && (
                <span className="alert-ack-done">
                  <CheckCheck />
                  All read
                </span>
              )
            )}
          </div>
          {showFilters && (
            <div
              className="alert-filters"
              role="tablist"
              aria-label="Filter alerts"
            >
              {(
                [
                  ["all", `All (${alerts.length})`],
                  ["critical", `Critical (${criticalCount})`],
                  ["warning", `Warning (${warningCount})`],
                ] as const
              ).map(([key, label]) => (
                <button
                  key={key}
                  type="button"
                  role="tab"
                  aria-selected={activeFilter === key}
                  className={activeFilter === key ? "active" : undefined}
                  onClick={() => setFilter(key)}
                >
                  {label}
                </button>
              ))}
            </div>
          )}
          {ALERT_SECTIONS.map((sec) => {
            const items = filteredAlerts.filter(sec.match);
            if (!items.length) return null;
            return (
              <div className="alert-section" key={sec.key}>
                <h3>{sec.title}</h3>
                {items.map((a) => {
                  const isNew =
                    sessionNew.has(a.id) || ack.alerts[a.id] !== a.signature;
                  return (
                    <a
                      className={"alert-row severity-" + a.severity}
                      key={a.id}
                      href={a.href}
                      onClick={closeDrawer}
                    >
                      <div className="alert-body">
                        <div className="alert-head">
                          <strong>{a.subject}</strong>
                          <Pill
                            tone={a.severity === "critical" ? "bad" : "warn"}
                          >
                            {a.status}
                          </Pill>
                          {isNew && <span className="alert-new">New</span>}
                        </div>
                        <div className="alert-text">{a.summary}</div>
                        {a.detail && (
                          <div className="alert-detail">{a.detail}</div>
                        )}
                      </div>
                      <ChevronRight />
                    </a>
                  );
                })}
              </div>
            );
          })}
          {!alerts.length && !stale && (
            <div className="stack">
              <CircleCheck className="ok-icon" />
              No active infrastructure alerts
            </div>
          )}
          <div className="alert-section">
            <h3>
              Gateway failures
              {(sessionNew.has("gateway:failures") || hasUnreadFailures) && (
                <span className="alert-new">New</span>
              )}
            </h3>
            {stats ? (
              <>
                <p className="alert-meta">
                  {time(stats.start)} – {time(stats.end)} · {num(failures)}{" "}
                  failed · {failureRate(stats.total)} failure rate
                </p>
                {stats.rows
                  .filter((r) => r.failed > 0)
                  .map((r) => (
                    <a
                      className="alert-row severity-critical"
                      href={requestsLink({
                        tier: r.tier,
                        outcome: "failed",
                        since: stats.start,
                      })}
                      key={r.tier ?? ""}
                      onClick={closeDrawer}
                    >
                      <div className="alert-body">
                        <div className="alert-head">
                          <strong>
                            {r.tier ?? "Unlabelled · show all failed requests"}
                          </strong>
                        </div>
                      </div>
                      <b>{num(r.failed)} failed</b>
                      <ChevronRight />
                    </a>
                  ))}
                {failureGroups.length > 0 && (
                  <div className="alert-reasons">
                    <span>Recent error causes</span>
                    <div>
                      {failureGroups.map((g) => (
                        <a
                          className="alert-reason-chip"
                          key={g.code + g.stage}
                          href={requestsLink({
                            outcome: "failed",
                            errorCode: g.code,
                            since: stats.start,
                          })}
                          onClick={closeDrawer}
                        >
                          <code>{g.code}</code>
                          {g.stage && <small>{g.stage}</small>}
                          <em>×{g.count}</em>
                        </a>
                      ))}
                    </div>
                  </div>
                )}
              </>
            ) : (
              <p className="alert-meta">No complete sample interval yet.</p>
            )}
            <a href="#incidents" className="alert-row" onClick={closeDrawer}>
              <span>View incidents</span>
              <ArrowUpRight />
            </a>
          </div>
        </Drawer>
      )}
    </>
  );
});

export const TrafficLine = memo(function TrafficLine({
  history,
  c,
}: {
  history: Point[];
  c: Cluster;
}) {
  const stats = useMemo(() => trafficWindow(history, 60), [history]);
  const maxWait = useMemo(
    () => Math.max(0, ...c.group_load.map((g) => g.oldest_queue_wait_ms)),
    [c.group_load],
  );
  return (
    <div className="traffic-line">
      <a
        href="#delivery"
        title={
          stats
            ? "Gateway starts over " + num(stats.seconds) + " seconds"
            : "Waiting for gateway samples"
        }
      >
        <b>{stats ? num(stats.total.started / stats.seconds) : "—"}</b> req/s
      </a>
      <a href="#scheduler">
        <b>{num(c.prefill_queue_len + c.decode_queue_len)}</b> queued ·{" "}
        {millis(maxWait)} max wait
      </a>
      {stats && (
        <a
          className={stats.total.failed ? "failed-link" : ""}
          href={requestsLink({ outcome: "failed", since: stats.start })}
        >
          <b>{num(stats.total.failed)}</b> failed in {Math.round(stats.seconds)}{" "}
          s <ArrowUpRight />
        </a>
      )}
    </div>
  );
});
