import { memo, useEffect, useMemo, useRef, useState } from "react";
import {
  ChartNoAxesColumn,
  LayoutDashboard,
  Server,
  Timer,
  Database,
  ArrowLeftRight,
  History,
  Clock3,
  ServerOff,
  Route,
  ScrollText,
  TriangleAlert,
  Activity,
  Layers3,
  Cpu,
  Gauge,
  Moon,
  Sun,
  Search,
  LockKeyhole,
  CornerDownLeft,
  ArrowUp,
  ArrowDown,
  X,
  PanelLeftClose,
  PanelLeftOpen,
} from "lucide-react";
import { Trace, idPattern } from "./requests";
import { save, stored } from "./format";

export const views = [
  [
    "overview",
    "Overview",
    LayoutDashboard,
    "Cluster",
    "home summary dashboard status",
  ],
  ["nodes", "Nodes and replicas", Server, undefined, "workers hosts instances"],
  [
    "pressure",
    "Replica pressure",
    ChartNoAxesColumn,
    undefined,
    "load concurrency pages",
  ],
  [
    "scheduler",
    "Scheduler",
    Gauge,
    undefined,
    "queue prefill decode loans preemption",
  ],
  [
    "kv",
    "KV memory",
    Layers3,
    undefined,
    "pools arenas regions frontier cache",
  ],
  ["engines", "Engines", Cpu, undefined, "runtime permits step"],
  ["cache", "Chunk cache", Database, undefined, "tokenization directory"],
  ["operations", "Operations", Clock3, "Management", "tasks jobs"],
  ["migrations", "KV migrations", ArrowLeftRight, undefined, "moves regions"],
  ["events", "Events", History, undefined, "lifecycle journal"],
  ["retired", "Retired nodes", ServerOff, undefined, "pending io fences"],
  [
    "trends",
    "History & quality",
    ChartNoAxesColumn,
    "Diagnostics",
    "series charts ttft",
  ],
  [
    "investigate",
    "Investigate",
    Search,
    undefined,
    "decisions rebalances transfers changes",
  ],
  [
    "health",
    "Recorder health",
    Activity,
    undefined,
    "observability drops retention",
  ],
  [
    "effectiveness",
    "Cache effectiveness",
    Layers3,
    undefined,
    "reuse frontier hit",
  ],
  ["metrics", "Runtime & metrics", Activity, undefined, "prometheus samples"],
  [
    "incidents",
    "Incidents",
    TriangleAlert,
    undefined,
    "warnings errors faults",
  ],
  ["logs", "Logs", ScrollText, undefined, "structured events"],
  [
    "delivery",
    "Gateway delivery",
    Timer,
    "Traffic",
    "ttft latency tps streams",
  ],
  ["requests", "Requests", Route, undefined, "traces active failed"],
] as const;

export type View = (typeof views)[number][0];

export const currentView = (hash: string) =>
  views.find(([id]) => id === hash.slice(1).split("?")[0]) ?? views[0];

const viewGroups = (() => {
  const map = new Map<View, string>();
  let current = "";
  for (const [id, , , group] of views) {
    if (group) current = group;
    map.set(id, current);
  }
  return map;
})();

function isEditableTarget(target: EventTarget | null) {
  if (!(target instanceof HTMLElement)) return false;
  const tag = target.tagName;
  return (
    tag === "INPUT" ||
    tag === "TEXTAREA" ||
    tag === "SELECT" ||
    target.isContentEditable
  );
}

function Jump({
  close,
  inspect,
}: {
  close: () => void;
  inspect: (id: string) => void;
}) {
  const ref = useRef<HTMLDialogElement>(null);
  const [search, change] = useState("");
  const [index, select] = useState(0);
  const trimmed = search.trim();
  const normalizedHex = trimmed.replace(/^["']|["']$/g, "");
  const trace = idPattern.test(normalizedHex)
    ? normalizedHex.toLowerCase()
    : null;

  const items = useMemo(() => {
    const q = trimmed.toLowerCase();
    if (!q) return [...views];
    const terms = q.split(/\s+/);
    return views.filter(([id, name, , , keywords]) => {
      const hay = (
        name +
        " " +
        id +
        " " +
        (viewGroups.get(id) ?? "") +
        " " +
        keywords
      ).toLowerCase();
      return terms.every((t) => hay.includes(t));
    });
  }, [trimmed]);

  useEffect(() => {
    const dialog = ref.current!;
    dialog.showModal();
    return () => dialog.close();
  }, []);

  useEffect(() => {
    ref.current
      ?.querySelector('[aria-selected="true"]')
      ?.scrollIntoView({ block: "nearest" });
  }, [index, search]);

  function lookup(id: string) {
    close();
    inspect(id);
  }

  function go(id: View) {
    location.hash = id;
    close();
  }

  return (
    <dialog
      ref={ref}
      className="jump"
      aria-label="Find a view"
      onCancel={(e) => {
        e.preventDefault();
        close();
      }}
      onClick={(e) => {
        if (e.target === ref.current) close();
      }}
    >
      <div>
        <label>
          <Search />
          <input
            placeholder="View name, keyword or request ID…"
            aria-label="Find a view"
            role="combobox"
            aria-expanded="true"
            aria-controls="destinations"
            aria-autocomplete="list"
            aria-activedescendant={
              trace
                ? "jump-trace"
                : items[index]
                  ? "jump-" + items[index][0]
                  : undefined
            }
            value={search}
            onChange={(e) => {
              change(e.target.value);
              select(0);
            }}
            onKeyDown={(e) => {
              if (e.nativeEvent.isComposing) return;
              if (trace && e.key === "Enter") {
                e.preventDefault();
                lookup(trace);
                return;
              }
              if (!items.length) return;
              if (e.key === "ArrowDown" || e.key === "ArrowUp") {
                e.preventDefault();
                select(
                  (i) =>
                    (i + items.length + (e.key === "ArrowDown" ? 1 : -1)) %
                    items.length,
                );
              } else if (e.key === "Enter") {
                e.preventDefault();
                go(items[index][0]);
              }
            }}
          />
          <button type="button" onClick={close} aria-label="Close search">
            <X />
          </button>
        </label>
        <div id="destinations" role="listbox" aria-label="Views">
          {items.map(([id, name, Icon], i) => (
            <button
              type="button"
              role="option"
              key={id}
              id={"jump-" + id}
              tabIndex={-1}
              aria-selected={i === index}
              onPointerMove={() => {
                if (i !== index) select(i);
              }}
              onClick={() => go(id)}
            >
              <Icon />
              <span>{name}</span>
              <small className="jump-group">{viewGroups.get(id)}</small>
              {i === index && <CornerDownLeft />}
            </button>
          ))}
          {trace && (
            <button
              type="button"
              role="option"
              id="jump-trace"
              tabIndex={-1}
              aria-selected="true"
              onClick={() => lookup(trace)}
            >
              <Route />
              Open request trace
              <CornerDownLeft />
            </button>
          )}
          {!items.length && !trace && (
            <p>
              No matching views. Paste all 32 hexadecimal digits to open a
              request trace.
            </p>
          )}
        </div>
        <footer>
          <ArrowUp />
          <ArrowDown /> Navigate <CornerDownLeft /> Open <kbd>Esc</kbd> Close
          <span className="jump-shortcuts">
            <kbd>R</kbd> Refresh <kbd>P</kbd> Pause
          </span>
        </footer>
      </div>
    </dialog>
  );
}

export const Navigation = memo(function Navigation({
  view,
  open,
  dismiss,
  collapsed,
  toggle,
  flaggedViews,
}: {
  view: View;
  open: boolean;
  dismiss: () => void;
  collapsed: boolean;
  toggle: () => void;
  flaggedViews?: ReadonlySet<string>;
}) {
  const mark = useRef<HTMLSpanElement>(null);
  const [jump, setJump] = useState(false);
  const [trace, inspect] = useState<string>();
  const [dark, setDark] = useState(() => stored("theme") === "dark");

  useEffect(() => {
    const source = document.querySelector<HTMLTemplateElement>("#mark");
    if (source) mark.current?.replaceChildren(source.content.cloneNode(true));
    const key = (e: KeyboardEvent) => {
      if (document.querySelector("dialog[open]")) return;
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        setJump(true);
      } else if (
        e.key === "/" &&
        !e.ctrlKey &&
        !e.metaKey &&
        !e.altKey &&
        !isEditableTarget(e.target)
      ) {
        e.preventDefault();
        setJump(true);
      }
    };
    window.addEventListener("keydown", key);
    return () => window.removeEventListener("keydown", key);
  }, []);

  useEffect(() => {
    const root = document.documentElement;
    const target = dark ? "dark" : "light";
    if (root.dataset.theme === target) return;
    root.classList.add("theme-switching");
    root.dataset.theme = target;
    const frame = requestAnimationFrame(() =>
      requestAnimationFrame(() => root.classList.remove("theme-switching")),
    );
    return () => {
      cancelAnimationFrame(frame);
      root.classList.remove("theme-switching");
    };
  }, [dark]);

  const rail = useRef<HTMLElement>(null);
  useEffect(() => {
    if (!open) return;
    const trigger = document.activeElement;
    rail.current?.querySelector<HTMLElement>("a[aria-current]")?.focus();
    return () => {
      if (trigger instanceof HTMLElement) trigger.focus();
    };
  }, [open]);

  const title = collapsed ? "Expand sidebar" : "Collapse sidebar";

  return (
    <>
      {open && (
        <button
          type="button"
          aria-label="Dismiss navigation"
          tabIndex={-1}
          className="backdrop"
          onClick={dismiss}
        />
      )}
      <aside ref={rail} className={open ? "open" : ""}>
        <div className="brand-row">
          <a
            href="#overview"
            className="brand"
            aria-label="Keel overview"
            onClick={dismiss}
          >
            <span ref={mark} />
            <b>Keel</b>
          </a>
          <button
            type="button"
            className="collapse"
            aria-label={title}
            title={title + " ([)"}
            onClick={toggle}
          >
            {collapsed ? <PanelLeftOpen /> : <PanelLeftClose />}
          </button>
          <button
            type="button"
            className="mobile"
            aria-label="Close navigation"
            onClick={dismiss}
          >
            <X />
          </button>
        </div>
        <button
          type="button"
          className="find"
          onClick={() => setJump(true)}
          aria-label="Find a view"
          title="Find a view (Ctrl / Cmd + K or /)"
        >
          <Search />
          <span>Find a view</span>
          <kbd>{/Mac/.test(navigator.platform) ? "⌘" : "Ctrl "}K</kbd>
        </button>
        <nav aria-label="Monitoring views">
          {views.map(([id, name, Icon, group]) => (
            <div key={id}>
              {group && <h3>{group}</h3>}
              <a
                href={"#" + id}
                title={name}
                aria-label={name}
                onClick={dismiss}
                aria-current={id === view ? "page" : undefined}
              >
                <Icon />
                <span>{name}</span>
                {flaggedViews?.has(id) && (
                  <i className="nav-alert-dot" aria-label="Needs attention" />
                )}
              </a>
            </div>
          ))}
        </nav>
        <div className="side-foot">
          <LockKeyhole />
          <span>Read-only console</span>
          <button
            type="button"
            aria-label="Toggle theme"
            title={dark ? "Light theme" : "Dark theme"}
            onClick={() => {
              save("theme", dark ? "light" : "dark");
              setDark(!dark);
            }}
          >
            {dark ? <Sun /> : <Moon />}
          </button>
        </div>
      </aside>
      {trace && (
        <Trace row={trace} source="memory" close={() => inspect(undefined)} />
      )}
      {jump && (
        <Jump
          inspect={inspect}
          close={() => {
            setJump(false);
            dismiss();
          }}
        />
      )}
    </>
  );
});
