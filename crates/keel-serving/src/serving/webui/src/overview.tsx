import { FleetSummary } from "./inventory";
import { Loans } from "./loans";
import { Hierarchy } from "./hierarchy";
import { memo, useId, useMemo, useState } from "react";
import {
  Activity,
  ArrowUpRight,
  CheckCircle2,
  ChevronDown,
  AlertTriangle,
  Database,
  Layers3,
  AudioLines,
} from "lucide-react";
import { type Cluster, type Delivery } from "./api";
import { Panel, Empty, RingGauge, DeltaBadge } from "./components";
import { clusterNodes } from "./fleet";
import { compact, millis, num, time, micros, whole } from "./format";
import { type useSamples } from "./samples";
import { requestsLink } from "./routes";
import { TrafficLine } from "./traffic";
import { type ClusterAlert, type Point } from "./samples";
import { Topology, Capacity } from "./topology";
import { TimeSeriesChart } from "./chart";

type Series = ReturnType<typeof useSamples>;
const trends = {
  Throughput: [
    ["prefill", "Submitted prefill"],
    ["finished", "Completed output"],
  ],
  Requests: [
    ["active", "Active"],
    ["waiting", "Queued"],
  ],
  Wait: [["wait", "Longest wait (ms)"]],
} as const;

const Sparkline = memo(function Sparkline({
  points,
}: {
  points: (number | null)[];
}) {
  const id = useId();
  const values = points.filter((v): v is number => v !== null);
  if (values.length < 2) return null;
  const low = Math.min(...values),
    high = Math.max(...values);
  const y = (n: number) =>
    high === low ? 18 : 30 - (24 * (n - low)) / (high - low);
  const x = (i: number) => (i * 96) / (points.length - 1);
  let line = "",
    area = "";
  points.forEach((v, i) => {
    if (v === null) return;
    const start = i === 0 || points[i - 1] === null;
    const coord = x(i) + "," + y(v);
    line += (start ? "M" : "L") + coord;
    area += (start ? "M" + x(i) + ",36" : "") + "L" + coord;
    if (points[i + 1] == null) area += "L" + x(i) + ",36Z";
  });
  return (
    <svg className="spark" viewBox="0 0 100 36" aria-hidden="true">
      <defs>
        <linearGradient id={id} x2="0" y2="1">
          <stop stopColor="currentColor" stopOpacity=".18" />
          <stop offset="1" stopColor="currentColor" stopOpacity="0" />
        </linearGradient>
      </defs>
      <path d={area} fill={"url(#" + id + ")"} />
      <path
        d={line}
        fill="none"
        stroke="currentColor"
        strokeWidth="1.8"
        strokeLinejoin="round"
      />
      {points.at(-1) != null && (
        <circle cx="96" cy={y(points.at(-1)!)} r="2.6" fill="currentColor" />
      )}
    </svg>
  );
});

const Readouts = memo(function Readouts({
  c,
  series,
}: {
  c: Cluster;
  series: Series;
}) {
  const current = series.at(-1);
  const previous = useMemo(() => {
    for (let i = series.length - 2; i >= 0; i--) {
      if (!series[i].gap) return series[i];
    }
    return undefined;
  }, [series]);
  const window = current?.window
    ? (current.partial ? "Partial · " : "") + current.window + " s window"
    : "Window unavailable";
  const tail = useMemo(() => series.slice(-28), [series]);
  const hitVal = current?.hit ?? null;
  const hitTone =
    hitVal == null
      ? "neutral"
      : hitVal >= 75
        ? "good"
        : hitVal >= 40
          ? "warn"
          : "bad";
  const fields = [
    [
      "active",
      "Active requests",
      Activity,
      "requests?active=true",
      num(c.active_requests),
      num(c.prefill_queue_len) +
        " prefill · " +
        num(c.decode_queue_len) +
        " decode queued",
    ],
    [
      "prefill",
      "Prefill tokens/s",
      Layers3,
      "scheduler",
      whole(current?.prefill),
      "Submitted · " + window,
    ],
    [
      "finished",
      "Output tokens/s",
      AudioLines,
      "delivery",
      whole(current?.finished),
      "Completed · " + window,
    ],
    [
      "hit",
      "KV cache hit",
      Database,
      "kv",
      hitVal != null ? num(hitVal) + "%" : "—",
      "Credited · cumulative",
    ],
  ] as const;
  return (
    <div className="stats readouts">
      {fields.map(([key, name, Icon, view, value, caption]) => (
        <a className={"stat " + key} key={key} href={"#" + view}>
          <span>
            <Icon />
            {name}
            <DeltaBadge
              current={current?.[key]}
              previous={previous?.[key]}
              invert={key === "active"}
            />
            <ArrowUpRight />
          </span>
          <div className="stat-value">
            <strong
              title={
                key === "prefill" || key === "finished"
                  ? whole(current?.[key])
                  : num(current?.[key])
              }
            >
              {value}
            </strong>
            {key === "hit" ? (
              <RingGauge value={hitVal} max={100} size={38} tone={hitTone} />
            ) : (
              <Sparkline points={tail.map((s) => (s.gap ? null : s[key]))} />
            )}
          </div>
          <small>{caption}</small>
        </a>
      ))}
    </div>
  );
});

const chartColors = ["var(--blue)", "var(--teal)"] as const;

const Trend = memo(function Trend({ series }: { series: Series }) {
  const [trend, setTrend] = useState<keyof typeof trends>("Throughput");
  const [hidden, hide] = useState<string>();
  const [minutes, setMinutes] = useState(5);
  const end = series.at(-1)?.at ?? 0;

  const data = useMemo(
    () =>
      series
        .filter((p) => end - p.at <= minutes * 60000)
        .map((p) => (p.gap ? { at: p.at } : p)),
    [series, end, minutes],
  );

  const chartSeries = useMemo(
    () =>
      trends[trend].map(([key, label], i) => ({
        key,
        name: label,
        color: chartColors[i],
        hidden: hidden === key,
      })),
    [trend, hidden],
  );

  return (
    <Panel
      title="Cluster activity"
      tools={
        <div className="tabs">
          {(Object.keys(trends) as (keyof typeof trends)[]).map((t) => (
            <button
              type="button"
              key={t}
              aria-pressed={trend === t}
              onClick={() => {
                setTrend(t);
                hide(undefined);
              }}
            >
              {t}
            </button>
          ))}
        </div>
      }
    >
      <div className="legend">
        {trends[trend].map(([key, label], i) => (
          <button
            type="button"
            key={key}
            aria-label={label}
            aria-pressed={hidden !== key}
            aria-disabled={trends[trend].length === 1}
            title={label + (trend === "Throughput" ? " (tokens/s)" : "")}
            onClick={() => {
              if (trends[trend].length > 1)
                hide(hidden === key ? undefined : key);
            }}
          >
            <i style={{ background: chartColors[i] }} />
            {label}{" "}
            <b>
              {trend === "Throughput"
                ? whole(series.at(-1)?.[key])
                : compact(series.at(-1)?.[key])}
            </b>
          </button>
        ))}
        <select
          aria-label="Chart window"
          value={minutes}
          onChange={(e) => setMinutes(Number(e.target.value))}
        >
          {[1, 5, 15].map((m) => (
            <option key={m} value={m}>
              {m} min
            </option>
          ))}
        </select>
      </div>
      <div className="graph">
        {data.length < 2 ? (
          <div className="sample-wait">
            <Activity />
            Waiting for a second sample
          </div>
        ) : (
          <TimeSeriesChart
            data={data}
            series={chartSeries}
            xFormatter={time}
            yFormatter={trend === "Throughput" ? whole : compact}
            yAxisWidth={trend === "Throughput" ? 64 : 54}
            tooltipLabelFormatter={time}
            tooltipValueFormatter={(v) =>
              trend === "Throughput" ? whole(v) + " t/s" : num(v)
            }
            ariaLabel={"Cluster activity · " + trend}
          />
        )}
      </div>
    </Panel>
  );
});

function ttftTone(us: number | null | undefined) {
  if (typeof us !== "number" || !Number.isFinite(us)) return "blue";
  if (us < 250_000) return "good";
  if (us < 1_000_000) return "blue";
  if (us < 2_500_000) return "warn";
  return "bad";
}

const Latency = memo(function Latency({ d }: { d?: Delivery | null }) {
  const [p, setP] = useState<"p50" | "p95" | "p99">("p95");
  const [expandedTier, setExpandedTier] = useState<string | null>(null);
  const max = Math.max(1, ...(d?.groups ?? []).map((g) => g.ttft_us[p] ?? 0));
  return (
    <Panel
      title="Time to first token"
      tools={
        <div className="tabs">
          {(["p50", "p95", "p99"] as const).map((q) => (
            <button
              type="button"
              key={q}
              aria-pressed={p === q}
              onClick={() => setP(q)}
            >
              {q.toUpperCase()}
            </button>
          ))}
        </div>
      }
    >
      {!d?.groups.length ? (
        <Empty>
          {d === null ? "No embedded gateway" : "No delivery samples"}
        </Empty>
      ) : (
        <div className="latency">
          {d.groups.map((g) => {
            const key = g.tier ?? "";
            const val = g.ttft_us.samples ? (g.ttft_us[p] ?? 0) : 0;
            const p50Pos = g.ttft_us.samples
              ? Math.min(100, (100 * (g.ttft_us.p50 ?? 0)) / max)
              : 0;
            const tone = ttftTone(g.ttft_us.samples ? g.ttft_us[p] : null);
            const open = expandedTier === key;
            return (
              <div
                key={key}
                className={"latency-item" + (open ? " expanded" : "")}
              >
                <div>
                  {g.tier ? (
                    <a
                      href={requestsLink({ tier: g.tier })}
                      title={"Recent requests for " + g.tier}
                    >
                      {g.tier}
                      <ArrowUpRight />
                    </a>
                  ) : (
                    <span>(default)</span>
                  )}
                  <small>{num(g.ttft_us.samples)} samples</small>
                  <button
                    type="button"
                    className="latency-toggle"
                    aria-expanded={open}
                    aria-label={
                      (open ? "Hide" : "Show") +
                      " quantile details for " +
                      (g.tier ?? "default")
                    }
                    onClick={() => setExpandedTier(open ? null : key)}
                  >
                    <b>{g.ttft_us.samples ? micros(g.ttft_us[p]) : "—"}</b>
                    {g.ttft_us.samples > 0 && (
                      <ChevronDown className={open ? "open" : undefined} />
                    )}
                  </button>
                </div>
                <div
                  className={"latency-bar tone-" + tone}
                  title={
                    g.ttft_us.samples
                      ? `P05 ${micros(g.ttft_us.p05)} · P50 ${micros(g.ttft_us.p50)} · P95 ${micros(g.ttft_us.p95)} · P99 ${micros(g.ttft_us.p99)} · Max ${micros(g.ttft_us.max)}`
                      : "No samples"
                  }
                >
                  <i style={{ transform: "scaleX(" + val / max + ")" }} />
                  {p !== "p50" && g.ttft_us.samples > 0 && (
                    <span
                      className="latency-median"
                      style={{ left: p50Pos + "%" }}
                      title={"P50 " + micros(g.ttft_us.p50)}
                    />
                  )}
                </div>
                {open && g.ttft_us.samples > 0 && (
                  <div className="latency-quantiles">
                    {(["p05", "p50", "p95", "p99", "max"] as const).map((k) => (
                      <span key={k} className={k === p ? "active" : ""}>
                        <em>{k.toUpperCase()}</em>
                        <b>{micros(g.ttft_us[k])}</b>
                      </span>
                    ))}
                  </div>
                )}
              </div>
            );
          })}
          <footer>
            {d.window_seconds} s window · Click value for quantiles
            <a href="#delivery">
              Distributions <ArrowUpRight />
            </a>
          </footer>
        </div>
      )}
    </Panel>
  );
});

export const Overview = memo(function Overview({
  c,
  d,
  series,
  history,
  alerts,
  children,
}: {
  history: Point[];
  c: Cluster;
  d?: Delivery | null;
  series: Series;
  alerts: ClusterAlert[];
  children: React.ReactNode;
}) {
  const nodes = useMemo(() => clusterNodes(c), [c]);
  return (
    <>
      <div className="section-line">
        <h2>Traffic and delivery</h2>
        <TrafficLine history={history} c={c} />
      </div>
      <Readouts c={c} series={series} />
      <div className="overview">
        <Trend series={series} />
        <Latency d={d} />
      </div>
      {children}

      <FleetSummary c={c} />
      <Topology c={c} />
      <Loans c={c} compact />
      <Hierarchy c={c} compactView />
      <Panel
        title="Fleet capacity"
        tools={
          <a href="#nodes">
            View nodes <ArrowUpRight />
          </a>
        }
      >
        <Capacity c={c} />
        <div className={"health" + (alerts.length ? " attention" : "")}>
          {alerts.length ? (
            <AlertTriangle />
          ) : nodes.length ? (
            <CheckCircle2 />
          ) : (
            <Activity />
          )}
          <div>
            {alerts.length ? (
              <details>
                <summary>
                  {alerts.length}{" "}
                  {alerts.length === 1 ? "condition needs" : "conditions need"}{" "}
                  attention
                </summary>
                {alerts.map((s) => (
                  <p key={s.id}>
                    <a href={s.href}>
                      {s.label}
                      {s.detail ? " (" + s.detail + ")" : ""}
                    </a>
                  </p>
                ))}
              </details>
            ) : !nodes.length ? (
              "Waiting for nodes"
            ) : (
              "No cluster issues detected"
            )}
          </div>
          <span>
            Longest wait <b>{millis(series.at(-1)?.wait)}</b>
          </span>
          <a href="#incidents">
            Incidents <ArrowUpRight />
          </a>
        </div>
      </Panel>
    </>
  );
});
