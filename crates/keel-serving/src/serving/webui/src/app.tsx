import {
  Component,
  memo,
  useCallback,
  useEffect,
  useMemo,
  useRef,
  useState,
  type ReactNode,
} from "react";
import { createRoot } from "react-dom/client";
import {
  QueryClient,
  QueryClientProvider,
  useQueryClient,
  useIsFetching,
} from "@tanstack/react-query";
import {
  RefreshCw,
  Menu,
  Pause,
  Play,
  Clock3,
  ChevronDown,
} from "lucide-react";
import { Navigation, currentView, type View } from "./navigation";
import { useSnapshot, type Cluster, type Delivery, PollInterval } from "./api";
import { time, stored, save, num, pct } from "./format";
import { Notice, Loading, Panel, Stats } from "./components";
import { Requests } from "./requests";
import { SignalPanel, Traffic } from "./traffic";
import { useSamples, useTraffic, warnings } from "./samples";
import {
  Groups,
  Outcomes,
  Nodes,
  DeliveryView,
  KV,
  Scheduler,
  Engines,
} from "./cluster";
import { Cache, Operations, Retired, Events } from "./operations";
import { Metrics } from "./metrics";
import { Pressure, useReplicaHistory } from "./pressure";
import { Overview } from "./overview";
import { Trends, Health, Investigate, Breakdown } from "./diagnostics";
import "./app.css";
import "./fleet.css";

// Synchronously apply persisted theme before first paint to prevent light-mode flash.
document.documentElement.dataset.theme =
  stored("theme") === "dark" ? "dark" : "light";

function isEditable(target: EventTarget | null) {
  if (!(target instanceof HTMLElement)) return false;
  const tag = target.tagName;
  return (
    tag === "INPUT" ||
    tag === "TEXTAREA" ||
    tag === "SELECT" ||
    target.isContentEditable
  );
}

class Boundary extends Component<{ children: ReactNode }> {
  state = { failed: false };
  static getDerivedStateFromError() {
    return { failed: true };
  }
  render() {
    return this.state.failed ? (
      <Notice>
        Could not display the snapshot.{" "}
        <button type="button" onClick={() => this.setState({ failed: false })}>
          Retry
        </button>
      </Notice>
    ) : (
      this.props.children
    );
  }
}

const FetchProgress = memo(function FetchProgress() {
  const busy = useIsFetching() > 0;
  return (
    <div className={"fetch-bar" + (busy ? " active" : "")} aria-hidden="true" />
  );
});

const RefreshButton = memo(function RefreshButton() {
  const client = useQueryClient();
  const busy = useIsFetching() > 0;
  return (
    <button
      type="button"
      title="Refresh now (R)"
      aria-label="Refresh now"
      onClick={() => void client.refetchQueries({ type: "active" })}
    >
      <RefreshCw className={busy ? "spin" : ""} />
    </button>
  );
});

function App() {
  const [hash, navigate] = useState(location.hash);
  const [view, title] = currentView(hash);
  const [menu, toggleMenu] = useState(false);
  const [collapsed, collapse] = useState(() => stored("collapsed") === "yes");
  const [resume, setResume] = useState(5000);
  const [flaggedViews, setFlaggedViews] = useState<ReadonlySet<string>>(
    () => new Set(),
  );
  const [interval, setIntervalMs] = useState(() => {
    const n = Number(stored("interval") ?? 5000);
    return [0, 2000, 5000, 10000, 30000].includes(n) ? n : 5000;
  });
  const client = useQueryClient();

  const stateRef = useRef({ interval, resume, collapsed });
  stateRef.current = { interval, resume, collapsed };

  const setPeriod = useCallback((n: number) => {
    if (!n && stateRef.current.interval) setResume(stateRef.current.interval);
    save("interval", String(n));
    setIntervalMs(n);
  }, []);

  const dismissMenu = useCallback(() => toggleMenu(false), []);
  const toggleSidebar = useCallback(() => {
    const next = !stateRef.current.collapsed;
    save("collapsed", next ? "yes" : "no");
    collapse(next);
  }, []);

  useEffect(() => {
    function change() {
      navigate(location.hash);
      toggleMenu(false);
      window.scrollTo(0, 0);
    }
    const wide = matchMedia("(min-width: 941px)");
    const reset = () => toggleMenu(false);
    wide.addEventListener("change", reset);
    function key(e: KeyboardEvent) {
      if (e.key === "Escape") {
        toggleMenu(false);
        return;
      }
      if (
        e.ctrlKey ||
        e.metaKey ||
        e.altKey ||
        isEditable(e.target) ||
        document.querySelector("dialog[open]")
      ) {
        return;
      }
      const lower = e.key.toLowerCase();
      if (lower === "r") {
        e.preventDefault();
        void client.refetchQueries({ type: "active" });
      } else if (lower === "p") {
        e.preventDefault();
        const cur = stateRef.current;
        setPeriod(cur.interval ? 0 : cur.resume);
      } else if (e.key === "[") {
        e.preventDefault();
        toggleSidebar();
      }
    }
    addEventListener("hashchange", change);
    addEventListener("keydown", key);
    return () => {
      wide.removeEventListener("change", reset);
      removeEventListener("hashchange", change);
      removeEventListener("keydown", key);
    };
  }, [client, setPeriod, toggleSidebar]);

  useEffect(() => {
    document.title = title + " · Keel";
  }, [title]);

  const controls = useMemo(
    () => (
      <>
        <button
          type="button"
          className="mobile"
          aria-label="Toggle navigation"
          onClick={() => toggleMenu(true)}
        >
          <Menu />
        </button>
        <div className="controls">
          <label className="period">
            <Clock3 />
            <select
              aria-label="Auto-refresh interval"
              value={interval}
              onChange={(e) => setPeriod(Number(e.target.value))}
            >
              {[2000, 5000, 10000, 30000, 0].map((n) => (
                <option key={n} value={n}>
                  {n ? n / 1000 + " sec" : "Paused"}
                </option>
              ))}
            </select>
            <ChevronDown />
          </label>
          <button
            type="button"
            title={(interval ? "Pause updates" : "Resume updates") + " (P)"}
            aria-label={interval ? "Pause updates" : "Resume updates"}
            onClick={() => setPeriod(interval ? 0 : resume)}
          >
            {interval ? <Pause /> : <Play />}
          </button>
          <RefreshButton />
        </div>
      </>
    ),
    [interval, resume, setPeriod],
  );

  return (
    <PollInterval.Provider value={interval}>
      <div className={collapsed ? "console compact" : "console"}>
        <a
          className="skip"
          href="#content"
          onClick={(e) => {
            e.preventDefault();
            document.getElementById("content")?.focus();
          }}
        >
          Skip to content
        </a>
        <Navigation
          view={view}
          open={menu}
          dismiss={dismissMenu}
          collapsed={collapsed}
          toggle={toggleSidebar}
          flaggedViews={flaggedViews}
        />
        <main id="content" tabIndex={-1} inert={menu}>
          <Boundary>
            <Body
              view={view}
              hash={hash}
              title={title}
              interval={interval}
              controls={controls}
              onFlaggedChange={setFlaggedViews}
            />
          </Boundary>
        </main>
      </div>
    </PollInterval.Provider>
  );
}

function Body({
  hash,
  view,
  interval,
  controls,
  title,
  onFlaggedChange,
}: {
  hash: string;
  view: View;
  interval: number;
  controls: ReactNode;
  title: string;
  onFlaggedChange: (views: ReadonlySet<string>) => void;
}) {
  const cluster = useSnapshot<Cluster>(
    view === "nodes" ? "cluster" : "cluster?view=summary",
  );
  const delivery = useSnapshot<Delivery | null>("delivery", true, true);
  const c = cluster.data;
  const replicaHistory = useReplicaHistory(c, cluster.dataUpdatedAt);
  const series = useSamples(c, cluster.dataUpdatedAt);
  const history = useTraffic(c?.epoch, delivery.data, delivery.dataUpdatedAt);
  const alerts = useMemo(() => (c ? warnings(c, series) : []), [c, series]);
  const flaggedKey = useMemo(() => {
    const ids = new Set<string>();
    for (const a of alerts) {
      const target = a.href.replace(/^#/, "").split("?")[0];
      if (target) ids.add(target);
    }
    const recentStats = history.length >= 2 ? history.at(-1) : undefined;
    const prevStats = history.length >= 2 ? history[0] : undefined;
    if (
      recentStats &&
      prevStats &&
      recentStats.tiers.some((t) => {
        const before = prevStats.tiers.find((p) => p.tier === t.tier);
        return t.failed > (before?.failed ?? 0);
      })
    ) {
      ids.add("delivery");
      ids.add("incidents");
    }
    return [...ids].sort().join(",");
  }, [alerts, history]);
  useEffect(() => {
    onFlaggedChange(new Set(flaggedKey ? flaggedKey.split(",") : []));
  }, [flaggedKey, onFlaggedChange]);
  const status = cluster.error
    ? "Stale"
    : cluster.isPending
      ? "Connecting"
      : !interval
        ? "Paused"
        : "Live";
  return (
    <>
      <header className="top">
        <FetchProgress />
        <h1>{title}</h1>
        <div className="context">
          <span
            role="status"
            className={"status " + status}
            title={
              status === "Live"
                ? `Auto-refreshing every ${interval / 1000} s`
                : status
            }
          >
            {status === "Live" && interval > 0 && (
              <svg
                key={cluster.dataUpdatedAt + "-" + interval}
                className="poll-ring"
                width={13}
                height={13}
                viewBox="0 0 16 16"
                aria-hidden="true"
              >
                <circle className="poll-ring-bg" cx="8" cy="8" r="6" />
                <circle
                  className="poll-ring-fg"
                  cx="8"
                  cy="8"
                  r="6"
                  style={{ animationDuration: interval + "ms" }}
                />
              </svg>
            )}
            {status}
          </span>
          <span className="updated">
            {cluster.dataUpdatedAt
              ? "Updated " + time(cluster.dataUpdatedAt)
              : "Waiting for master"}
          </span>
        </div>
        {c && (
          <SignalPanel
            epoch={c.epoch}
            alerts={alerts}
            history={history}
            stale={!!cluster.error || !!delivery.error}
          />
        )}
        {controls}
      </header>
      <div className="body" data-live={status === "Live"}>
        <Loading query={cluster} />
        {(view === "delivery" || view === "overview") && (
          <Loading query={delivery} />
        )}
        <Boundary key={view}>
          {view === "overview" && c && (
            <Overview
              c={c}
              d={delivery.data}
              series={series}
              history={delivery.error ? [] : history}
              alerts={alerts}
            >
              <Groups groups={c.group_load} />
              {delivery.data && <Outcomes d={delivery.data} />}
            </Overview>
          )}
          {view === "delivery" && delivery.data !== undefined && (
            <>
              {delivery.data && (
                <Traffic history={history} stale={!!delivery.error} />
              )}
              <DeliveryView d={delivery.data} />
            </>
          )}
          {view === "pressure" && c && (
            <Pressure c={c} history={replicaHistory} />
          )}
          {view === "nodes" && c && <Nodes c={c} />}
          {view === "engines" && c && <Engines c={c} />}
          {view === "scheduler" && c && <Scheduler c={c} />}
          {view === "kv" && c && <KV c={c} />}
          {view === "cache" && <Cache />}
          {view === "events" && <Events />}
          {view === "retired" && <Retired />}
          {(view === "operations" || view === "migrations") && (
            <Operations migrations={view === "migrations"} />
          )}
          {(view === "requests" || view === "logs" || view === "incidents") && (
            <Requests key={hash} view={view} hash={hash} />
          )}
          {view === "trends" && <Trends />}
          {view === "effectiveness" && (
            <>
              <Breakdown cache />
              <FrontierReuse cluster={c} />
            </>
          )}
          {view === "investigate" && <Investigate key={hash} hash={hash} />}
          {view === "health" && <Health />}
          {view === "metrics" && <Metrics />}
        </Boundary>
        {c && (
          <div className="epoch">
            Master epoch <code>{c.epoch}</code>
          </div>
        )}
      </div>
    </>
  );
}

const client = new QueryClient({
  defaultOptions: {
    queries: { retry: false, gcTime: 60000, networkMode: "always" },
  },
});

createRoot(document.getElementById("app")!).render(
  <QueryClientProvider client={client}>
    <App />
  </QueryClientProvider>,
);

const FrontierReuse = memo(function FrontierReuse({
  cluster,
}: {
  cluster?: Cluster;
}) {
  const d = cluster?.frontier_metrics?.directory as
    Record<string, number> | undefined;
  if (!d) return null;
  const evicted = d.evictions_host_local + d.evictions_host_pool;
  return (
    <Panel
      title="Frontier lifetime"
      note="Cumulative directory counters across domains. A group is reused only after a successful restore receipt."
    >
      <Stats
        items={[
          [
            "Published",
            num(d.optional_commits_published),
            "Distinct snapshots",
          ],
          [
            "Restored",
            num(d.restored_groups),
            "At least one successful restore",
          ],
          ["Evicted", num(evicted), "Capacity victims"],
          [
            "Unused victims",
            d.evictions_without_restore != null
              ? pct(d.evictions_without_restore, evicted)
              : "—",
            num(d.evictions_without_restore) + " without a restore",
          ],
        ]}
      />
    </Panel>
  );
});
