import {
  memo,
  useEffect,
  useId,
  useMemo,
  useRef,
  useState,
  type KeyboardEvent,
  type PointerEvent,
} from "react";

export interface ChartSeries {
  key: string;
  name: string;
  color: string;
  hidden?: boolean;
}

export interface ChartMarker {
  at: number;
  label: string;
  color?: string;
}

export interface TimeSeriesChartProps {
  data: Record<string, unknown>[];
  series: readonly ChartSeries[];
  xFormatter: (ms: number) => string;
  yFormatter: (value: number) => string;
  tooltipLabelFormatter?: (ms: number) => string;
  tooltipValueFormatter?: (value: number, seriesName: string) => string;
  markers?: readonly ChartMarker[];
  yAxisWidth?: number;
  ariaLabel?: string;
}

function niceStep(range: number, ticks: number) {
  const rough = range / Math.max(1, ticks);
  const mag = 10 ** Math.floor(Math.log10(rough));
  const norm = rough / mag;
  const step =
    norm <= 1 ? 1 : norm <= 2 ? 2 : norm <= 2.5 ? 2.5 : norm <= 5 ? 5 : 10;
  return step * mag;
}

function computeYTicks(maxValue: number, count = 4) {
  if (!(maxValue > 0)) return { max: 1, ticks: [0, 0.5, 1] };
  const step = niceStep(maxValue * 1.08, count);
  const top = Math.ceil(maxValue / step) * step;
  const ticks: number[] = [];
  for (let v = 0; v <= top + step * 1e-6; v += step) {
    ticks.push(Math.round(v * 1e9) / 1e9);
  }
  return { max: ticks.at(-1) ?? top, ticks };
}

function nearestIndex(times: number[], target: number) {
  let lo = 0;
  let hi = times.length - 1;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (times[mid] < target) lo = mid + 1;
    else hi = mid;
  }
  if (
    lo > 0 &&
    Math.abs(times[lo - 1] - target) <= Math.abs(times[lo] - target)
  ) {
    return lo - 1;
  }
  return lo;
}

function numeric(v: unknown): number | null {
  return typeof v === "number" && Number.isFinite(v) ? v : null;
}

export const TimeSeriesChart = memo(function TimeSeriesChart({
  data,
  series,
  xFormatter,
  yFormatter,
  tooltipLabelFormatter,
  tooltipValueFormatter,
  markers,
  yAxisWidth = 54,
  ariaLabel = "Time series chart",
}: TimeSeriesChartProps) {
  const uid = useId().replaceAll(":", "");
  const hostRef = useRef<HTMLDivElement>(null);
  const [box, setBox] = useState({ width: 640, height: 180 });
  const [activeIndex, setActiveIndex] = useState<number | null>(null);
  const [pinnedAt, setPinnedAt] = useState<number | null>(null);

  useEffect(() => {
    const el = hostRef.current;
    if (!el) return;
    const measure = () => {
      const rect = el.getBoundingClientRect();
      if (rect.width > 0 && rect.height > 0) {
        setBox((prev) =>
          Math.abs(prev.width - rect.width) < 1 &&
          Math.abs(prev.height - rect.height) < 1
            ? prev
            : { width: rect.width, height: rect.height },
        );
      }
    };
    measure();
    if (typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver(measure);
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  const padTop = markers?.length ? 22 : 12;
  const padRight = 18;
  const padBottom = 26;
  const padLeft = yAxisWidth;
  const plotW = Math.max(10, box.width - padLeft - padRight);
  const plotH = Math.max(10, box.height - padTop - padBottom);

  const visibleSeries = useMemo(
    () => series.filter((s) => !s.hidden),
    [series],
  );

  const geometry = useMemo(() => {
    const times = data.map((d) => Number(d.at ?? 0));
    const minT = times[0] ?? 0;
    const maxT = times.at(-1) ?? minT;
    const spanT = maxT - minT;

    let maxVal = 0;
    for (const row of data) {
      for (const s of visibleSeries) {
        const v = numeric(row[s.key]);
        if (v !== null && v > maxVal) maxVal = v;
      }
    }
    const { max: yMax, ticks: yTicks } = computeYTicks(
      maxVal,
      plotH < 140 ? 3 : 4,
    );

    const xOf = (t: number) =>
      spanT > 0 ? padLeft + ((t - minT) / spanT) * plotW : padLeft + plotW / 2;
    const yOf = (v: number) => padTop + plotH - (Math.max(0, v) / yMax) * plotH;

    const xTickCount = Math.max(2, Math.min(6, Math.floor(plotW / 86)));
    const xTicks: number[] = [];
    if (spanT > 0) {
      for (let i = 0; i < xTickCount; i++) {
        xTicks.push(minT + (spanT * i) / (xTickCount - 1));
      }
    } else if (times.length) {
      xTicks.push(minT);
    }

    const baseLine = padTop + plotH;
    const paths = visibleSeries.map((s) => {
      let line = "";
      let area = "";
      const singles: { x: number; y: number }[] = [];
      let segStartX = 0;
      let segCount = 0;
      let lastX = 0;

      const closeSegment = () => {
        if (segCount > 0) {
          area += `L${lastX.toFixed(1)},${baseLine.toFixed(1)}L${segStartX.toFixed(1)},${baseLine.toFixed(1)}Z`;
          segCount = 0;
        }
      };

      for (let i = 0; i < data.length; i++) {
        const v = numeric(data[i][s.key]);
        if (v === null) {
          closeSegment();
          continue;
        }
        const x = xOf(times[i]);
        const y = yOf(v);
        const xs = x.toFixed(1);
        const ys = y.toFixed(1);
        if (segCount === 0) {
          line += `M${xs},${ys}`;
          area += `M${xs},${ys}`;
          segStartX = x;
        } else {
          line += `L${xs},${ys}`;
          area += `L${xs},${ys}`;
        }
        lastX = x;
        segCount++;
        const prevNull = i === 0 || numeric(data[i - 1][s.key]) === null;
        const nextNull =
          i === data.length - 1 || numeric(data[i + 1][s.key]) === null;
        if (data.length < 3 || (prevNull && nextNull)) {
          singles.push({ x, y });
        }
      }
      closeSegment();
      return { series: s, line, area, singles };
    });

    return { times, minT, maxT, spanT, yMax, yTicks, xTicks, xOf, yOf, paths };
  }, [data, visibleSeries, padLeft, padTop, plotW, plotH]);

  const pinnedIndex = useMemo(() => {
    if (pinnedAt === null || !geometry.times.length) return null;
    const idx = nearestIndex(geometry.times, pinnedAt);
    return Math.abs(geometry.times[idx] - pinnedAt) <= 60000 ? idx : null;
  }, [pinnedAt, geometry.times]);

  const rawIndex = pinnedIndex ?? activeIndex;
  const clampedIndex =
    rawIndex !== null && rawIndex >= 0 && rawIndex < data.length
      ? rawIndex
      : null;

  const indexAtPointer = (e: PointerEvent<SVGSVGElement>) => {
    const rect = e.currentTarget.getBoundingClientRect();
    const px = e.clientX - rect.left;
    const ratio = Math.min(1, Math.max(0, (px - padLeft) / plotW));
    const targetT = geometry.minT + ratio * geometry.spanT;
    return nearestIndex(geometry.times, targetT);
  };

  const updatePointer = (e: PointerEvent<SVGSVGElement>) => {
    if (!data.length || pinnedIndex !== null) return;
    const idx = indexAtPointer(e);
    setActiveIndex((prev) => (prev === idx ? prev : idx));
  };

  const togglePin = (e: PointerEvent<SVGSVGElement>) => {
    if (!data.length) return;
    const idx = indexAtPointer(e);
    const t = geometry.times[idx];
    setPinnedAt((prev) => (prev !== null && prev === t ? null : t));
    setActiveIndex(idx);
  };

  const handleKeyDown = (e: KeyboardEvent<HTMLDivElement>) => {
    if (!data.length) return;
    if (e.key === "ArrowRight") {
      e.preventDefault();
      setPinnedAt(null);
      setActiveIndex((i) =>
        i === null ? data.length - 1 : Math.min(data.length - 1, i + 1),
      );
    } else if (e.key === "ArrowLeft") {
      e.preventDefault();
      setPinnedAt(null);
      setActiveIndex((i) =>
        i === null ? data.length - 1 : Math.max(0, i - 1),
      );
    } else if (e.key === "Home") {
      e.preventDefault();
      setPinnedAt(null);
      setActiveIndex(0);
    } else if (e.key === "End") {
      e.preventDefault();
      setPinnedAt(null);
      setActiveIndex(data.length - 1);
    } else if (e.key === "Escape") {
      setPinnedAt(null);
      setActiveIndex(null);
    }
  };

  const activeRow = clampedIndex !== null ? data[clampedIndex] : null;
  const activeTime =
    clampedIndex !== null ? geometry.times[clampedIndex] : null;
  const activeX = activeTime !== null ? geometry.xOf(activeTime) : null;
  const activeValues = useMemo(() => {
    if (!activeRow) return [];
    return visibleSeries
      .map((s) => ({ series: s, value: numeric(activeRow[s.key]) }))
      .filter(
        (item): item is { series: ChartSeries; value: number } =>
          item.value !== null,
      );
  }, [activeRow, visibleSeries]);

  const activeMarker = useMemo(() => {
    if (activeTime === null || !markers?.length) return undefined;
    return markers.find((m) => Math.abs(m.at - activeTime) <= 30000);
  }, [activeTime, markers]);

  const tooltipAlignRight =
    activeX !== null && activeX > padLeft + plotW * 0.58;

  return (
    <div
      ref={hostRef}
      className="ts-chart"
      tabIndex={0}
      role="img"
      aria-label={ariaLabel}
      onKeyDown={handleKeyDown}
      onBlur={() => {
        if (pinnedIndex === null) setActiveIndex(null);
      }}
    >
      <svg
        width={box.width}
        height={box.height}
        viewBox={`0 0 ${box.width} ${box.height}`}
        onPointerMove={updatePointer}
        onPointerDown={togglePin}
        onPointerLeave={() => {
          if (pinnedIndex === null) setActiveIndex(null);
        }}
      >
        <defs>
          {visibleSeries.map((s, i) => (
            <linearGradient
              key={s.key}
              id={`${uid}-grad-${i}`}
              x1="0"
              y1="0"
              x2="0"
              y2="1"
            >
              <stop offset="0%" stopColor={s.color} stopOpacity={0.2} />
              <stop offset="100%" stopColor={s.color} stopOpacity={0.01} />
            </linearGradient>
          ))}
        </defs>

        {geometry.yTicks.map((tick) => {
          const y = geometry.yOf(tick);
          return (
            <g key={tick}>
              <line
                x1={padLeft}
                x2={box.width - padRight}
                y1={y}
                y2={y}
                className="ts-grid"
              />
              <text
                x={padLeft - 8}
                y={y + 3.5}
                textAnchor="end"
                className="ts-tick"
              >
                {yFormatter(tick)}
              </text>
            </g>
          );
        })}

        {geometry.xTicks.map((tick, i) => {
          const x = geometry.xOf(tick);
          const anchor =
            i === 0
              ? "start"
              : i === geometry.xTicks.length - 1
                ? "end"
                : "middle";
          return (
            <text
              key={`${tick}-${i}`}
              x={x}
              y={box.height - 6}
              textAnchor={anchor}
              className="ts-tick"
            >
              {xFormatter(tick)}
            </text>
          );
        })}

        {markers?.map((m) => {
          if (m.at < geometry.minT || m.at > geometry.maxT) return null;
          const x = geometry.xOf(m.at);
          return (
            <g key={`${m.at}-${m.label}`} className="ts-marker">
              <line
                x1={x}
                x2={x}
                y1={padTop}
                y2={padTop + plotH}
                stroke={m.color ?? "var(--orange)"}
                strokeDasharray="4 4"
                strokeWidth={1.3}
              />
              <text
                x={x}
                y={Math.max(11, padTop - 6)}
                textAnchor="middle"
                fill="var(--warn)"
                className="ts-marker-label"
              >
                {m.label}
              </text>
            </g>
          );
        })}

        {geometry.paths.map(({ series: s, line, area, singles }, i) => (
          <g key={s.key}>
            {area && <path d={area} fill={`url(#${uid}-grad-${i})`} />}
            {line && (
              <path
                d={line}
                fill="none"
                stroke={s.color}
                strokeWidth={2}
                strokeLinejoin="round"
                strokeLinecap="round"
              />
            )}
            {singles.map((pt, idx) => (
              <circle
                key={idx}
                cx={pt.x}
                cy={pt.y}
                r={3}
                fill={s.color}
                stroke="var(--surface)"
                strokeWidth={1.5}
              />
            ))}
          </g>
        ))}

        {activeX !== null && (
          <g
            className={"ts-crosshair" + (pinnedIndex !== null ? " pinned" : "")}
            pointerEvents="none"
          >
            <line x1={activeX} x2={activeX} y1={padTop} y2={padTop + plotH} />
            {activeValues.map(({ series: s, value }) => (
              <circle
                key={s.key}
                cx={activeX}
                cy={geometry.yOf(value)}
                r={4}
                fill={s.color}
                stroke="var(--surface)"
                strokeWidth={2}
              />
            ))}
          </g>
        )}
      </svg>

      {activeX !== null &&
        activeTime !== null &&
        (activeValues.length > 0 || activeMarker) && (
          <div
            className={"ts-tooltip" + (tooltipAlignRight ? " align-right" : "")}
            style={{
              left: tooltipAlignRight
                ? Math.max(8, activeX - 12)
                : Math.min(box.width - 12, activeX + 12),
              top: Math.max(8, padTop + 4),
            }}
          >
            <div className="ts-tooltip-time">
              <span>{(tooltipLabelFormatter ?? xFormatter)(activeTime)}</span>
              {pinnedIndex !== null && (
                <span className="ts-tooltip-pin">Pinned</span>
              )}
              {activeMarker && (
                <span className="ts-tooltip-rev">{activeMarker.label}</span>
              )}
            </div>
            {activeValues.map(({ series: s, value }) => (
              <div className="ts-tooltip-row" key={s.key}>
                <i style={{ background: s.color }} />
                <span>{s.name}</span>
                <b>
                  {tooltipValueFormatter
                    ? tooltipValueFormatter(value, s.name)
                    : yFormatter(value)}
                </b>
              </div>
            ))}
          </div>
        )}
    </div>
  );
});
