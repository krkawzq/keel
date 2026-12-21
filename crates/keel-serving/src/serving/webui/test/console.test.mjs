import { test, after, before } from "node:test";
import assert from "node:assert/strict";
import { chromium } from "playwright-core";
import { readFile } from "node:fs/promises";
import { existsSync } from "node:fs";
import path from "node:path";

let browser;
const request_id = "1234567890abcdffaaac987654321000";
const timestamp_us = Date.now() * 1000 - 3_000_000;
const record = {
  request_id,
  req_id: "18446744073709551615",
  timestamp_us,
  sequence: 2,
  source: "compute-01",
  instance: "node-c",
  component: "gateway",
  event: "request.failed",
  level: "warn",
  fields: {
    model: "Text",
    stage: "handoff",
    tier: "default",
    outcome: "failed",
    error_code: "handoff_timeout",
    error_stage: "handoff",
    http_status: 200,
    ttft_us: 83400,
    total_us: 1200000,
    delivery_tps: 108.2,
  },
};
const dist = {
  samples: 3,
  p05: 5000,
  p50: 18300,
  p95: 64000,
  p99: 66000,
  max: 96000,
};
const node = {
  runtime_resources: [
    {
      Managed: {
        replica: 3,
        workspace: 2,
        permits: 11,
        step: { ops_only_batches: 23, gap_d2v_ema_us: 8 },
      },
    },
  ],
  name: "compute-01",
  node_id: 1,
  incarnation: "1000000000000000001",
  active_requests: 2,
  lifecycle: "Active",
  healthy: true,
  state: { health: "Healthy", connectivity: "Connected", blockers: [] },
  replicas: [
    {
      role: "Hybrid",
      replica_id: 3,
      tier: "shared",
      model_id: "Text",
      active_seqs: 3,
      reserved_seqs: 2,
      max_seqs: 16,
      healthy: true,
      free_kv_slots: 9900,
      arenas: [{ kind: 0, capacity_bytes: 8192 }],
    },
  ],
};
const snapshots = {
  cluster: {
    epoch: "10000000000000001",
    sequence: 7,
    nodes: [node],
    active_requests: 5,
    prefill_queue_len: 1,
    decode_queue_len: 0,
    group_load: [
      {
        model_id: "Text",
        tier: "default",
        active_prefills: 1,
        active_decodes: 4,
        decode_capacity: 8,
        prefill_queued: 1,
        decode_queued: 0,
        oldest_queue_wait_ms: 14,
        window_prefill_submitted_tokens: 162980,
        window_finished_tokens: 9940,
        window_seconds: 10,
      },
    ],
    prefill_planning: [],
    cache_usage: [],
    history: [],
  },
  delivery: {
    window_seconds: 60,
    max_samples_per_tier: 1024,
    groups: [
      {
        tier: "default",
        completed_streams: 219,
        completed_buffered: 34,
        active: 3,
        cancelled: 4,
        failed: 3,
        started: 263,
        max_output_gap_us: dist,
        ttft_us: dist,
        output_tokens_per_second: dist,
      },
    ],
  },
  "chunk-cache": {
    workers: [],
    directory_entries: 0,
    budget_bytes: 1024,
    used_bytes: 0,
    log_bytes: 0,
  },
  events: {
    epoch: "245",
    sequence: 3,
    reset: false,
    events: [
      {
        sequence: 3,
        kind: "NodeLost",
        node_id: 1,
        detail: "<script>test</script>",
      },
    ],
  },
  operations: [{ id: 88, state: "Blocked" }],
  migrations: [
    {
      id: 16,
      kv_migration: { active: true, moves_completed: 16, moves_failed: 1 },
    },
  ],
  "retired-nodes": [{ name: "compute-03", pending_io: 29 }],
  observability: {
    enabled: true,
    history_enabled: true,
    received: 7849,
    dropped: 4,
    level: "info",
    sample_ratio: 0.01,
    active: 31,
    retained: 1833,
  },
};
const csp =
  "default-src 'self'; img-src 'self' data:; base-uri 'none'; frame-ancestors 'none'; form-action 'none'; object-src 'none'";
before(async () => {
  const executablePath =
    process.env.CHROMIUM_PATH ||
    ["/usr/local/bin/chromium", "/usr/bin/chromium"].find(existsSync);
  browser = await chromium.launch({ executablePath });
});
after(async () => {
  await browser?.close();
});
async function setup(t, { limited = false } = {}) {
  const page = await browser.newPage({
    viewport: { width: 1420, height: 920 },
  });
  page.setDefaultTimeout(4500);
  const errors = [],
    urls = [];
  page.on("pageerror", (e) => errors.push(e.message));
  page.on("console", (m) => {
    if (m.type() === "error" && !m.text().includes("404"))
      errors.push(m.text());
  });
  t.after(async () => {
    await page.close();
    assert.deepEqual(errors, []);
  });
  await page.route("**/*", async (route) => {
    const request = route.request();
    const url = new URL(request.url());
    urls.push(url);
    if (request.method() !== "GET" || url.origin !== "http://localhost")
      errors.push("Unexpected " + request.url());
    const asset = url.pathname === "/" ? "index.html" : url.pathname.slice(1);
    const mime = {
      "index.html": "text/html",
      "app.css": "text/css",
      "app.js": "text/javascript",
    };
    if (mime[asset])
      return route.fulfill({
        body: await readFile(new URL("../" + asset, import.meta.url)),
        contentType: mime[asset] + "; charset=utf-8",
        headers: { "Content-Security-Policy": csp },
      });
    if (asset === "metrics")
      return route.fulfill({
        body: "keel_runtime_slow_callbacks_total 8\n",
        contentType: "text/plain",
      });
    const key = asset.slice("admin/v1/".length);
    if (limited && ["delivery", "observability"].includes(key))
      return route.fulfill({ status: 404 });
    if (["requests", "incidents", "logs"].includes(key))
      return route.fulfill({
        json: {
          records: [record],
          source: url.searchParams.get("source") || "memory",
          truncated: false,
        },
      });
    if (key === "requests/" + request_id)
      return route.fulfill({
        json: {
          records: [
            {
              ...record,
              timestamp_us: timestamp_us - 16000,
              sequence: 1,
              event: "router.dispatched",
              component: "router",
            },
            record,
          ],
          source: "memory",
          truncated: false,
        },
      });
    if (key === "cluster") {
      // The master writes the incarnation as a JSON number, outside JS's safe integer range.
      return route.fulfill({
        body: JSON.stringify(snapshots.cluster).replace(
          '"' + node.incarnation + '"',
          node.incarnation,
        ),
        contentType: "application/json",
      });
    }
    if (key === "events" && url.search)
      return route.fulfill({ json: { ...snapshots.events, events: [] } });
    if (!snapshots[key]) errors.push("Unexpected endpoint " + asset);
    return route.fulfill({ json: snapshots[key] ?? {} });
  });
  await page.goto("http://localhost/");
  await page.getByText("Cluster activity").waitFor();
  await page.getByLabel("Auto-refresh interval").selectOption("0");
  return { page, urls };
}
async function navigate(page, view, text) {
  await page.locator('nav a[href="#' + view + '"]').click();
  await page.getByText(text).first().waitFor();
}
async function screenshot(page, name) {
  if (process.env.KEEL_UI_SCREENSHOTS)
    await page.screenshot({
      path: path.join(process.env.KEEL_UI_SCREENSHOTS, name + ".png"),
    });
}
test("cluster and management snapshots remain read-only under the admin CSP", async (t) => {
  const { page } = await setup(t);
  await screenshot(page, "overview");
  await page.getByRole("button", { name: "Wait", exact: true }).click();
  for (const [view, text] of Object.entries({
    nodes: "1000000000000000001",
    scheduler: "Queue pressure",
    engines: "Runtime resources",
    delivery: "Longest visible output gap",
    kv: "Cache accounting",
    cache: "Tokenization cache workers",
    operations: "Node operations",
    migrations: "Region scans",
    events: "<script>test</script>",
    retired: "compute-03",
    metrics: "keel_runtime_slow_callbacks_total",
    logs: "System and request logs",
    incidents: "Warnings, errors",
  })) {
    await navigate(page, view, text);
    assert.equal(await page.locator(".notice").count(), 0);
  }
});
test("queries, validation, detail history and responsive navigation", async (t) => {
  const { page, urls } = await setup(t);
  await navigate(page, "requests", "handoff_timeout");
  await page.getByRole("button", { name: "History", exact: true }).click();
  await page.getByLabel("Request ID", { exact: true }).fill("bad");
  await page.getByRole("button", { name: "Filter" }).click();
  await page.getByText("Enter all 32").waitFor();
  await page.getByLabel("Request ID", { exact: true }).fill(request_id);
  await page.getByLabel("Model", { exact: true }).fill("Text/QA + B");
  await page.getByRole("button", { name: "Filter" }).click();
  await page.getByText("handoff_timeout").waitFor();
  await page.getByRole("button", { name: "Inspect row 1" }).click();
  await page.getByText("router.dispatched").waitFor();
  await page.getByText("router.dispatched").click();
  await page.getByText("timestamp us").first().waitFor();
  await screenshot(page, "trace");
  await page.getByText("18446744073709551615").first().waitFor();
  assert.ok(
    urls.some(
      (u) =>
        u.searchParams.get("model") === "Text/QA + B" &&
        u.searchParams.get("source") === "history",
    ),
  );
  assert.ok(
    urls.some(
      (u) =>
        u.pathname.endsWith(request_id) &&
        u.searchParams.get("source") === "history",
    ),
  );
  await page.getByRole("button", { name: "Close details" }).click();
  await page.getByRole("button", { name: "Active", exact: true }).click();
  await page.getByLabel("Stalled for (seconds)").fill("2.001");
  await page.getByRole("button", { name: "Filter" }).click();
  await page.getByText("Since progress").waitFor();
  assert.ok(
    urls.some((u) => u.searchParams.get("stalled_for_us") === "2001000"),
  );
  await page.getByLabel("Toggle theme").click();
  await page.setViewportSize({ width: 375, height: 800 });
  assert.equal(await page.evaluate(() => document.body.scrollWidth), 375);
  await screenshot(page, "mobile");
  await page.getByLabel("Toggle navigation").click();
  await navigate(page, "logs", "System and request logs");
});
test("a master without embedded delivery or request diagnostics remains inspectable", async (t) => {
  const { page } = await setup(t, { limited: true });
  await navigate(page, "delivery", "no embedded gateway");
  await navigate(page, "requests", "unavailable on this listener");
  await navigate(page, "nodes", "compute-01");
});
test("refresh keeps the last good snapshot on errors and resumes after recovery", async (t) => {
  const { page } = await setup(t);
  await navigate(page, "requests", "handoff_timeout");
  await page.route(
    "**/admin/v1/requests?**",
    (route) => route.fulfill({ status: 200, body: "not json" }),
    { times: 1 },
  );
  await page.getByLabel("Refresh now").click();
  await page
    .getByText("Showing the last successful snapshot", { exact: false })
    .waitFor();
  assert.equal(await page.getByText("handoff_timeout").count(), 1);
  await page.getByLabel("Refresh now").click();
  await page.locator(".notice").waitFor({ state: "hidden" });
  await page.getByText("handoff_timeout").waitFor();
});

test("inspect placement on demand and filter the mobile dashboard", async (t) => {
  const { page, urls } = await setup(t);
  const split = structuredClone(snapshots.cluster);
  split.cache_usage = [
    { prompt_tokens: 500, cached_tokens: 425, physical_tokens: 400 },
  ];
  split.nodes = ["Prefill", "Decode"].map((role, i) => ({
    ...node,
    node_id: i + 1,
    name: "worker-" + i,
    replicas: [
      { ...node.replicas[0], role, replica_id: i + 1, healthy: i === 0 },
    ],
  }));
  await page.route("**/admin/v1/cluster*", (route) => {
    const full = !new URL(route.request().url()).searchParams.has("view");
    const data = structuredClone(split);
    if (full)
      data.nodes[0].replicas[0].execution = {
        identity: { engine_name: "test-engine" },
      };
    return route.fulfill({ json: data });
  });
  assert.ok(
    urls.some(
      (u) =>
        u.pathname === "/admin/v1/cluster" &&
        u.searchParams.get("view") === "summary",
    ),
  );
  await page.getByLabel("Refresh now").click();
  await page.getByText("1/2 healthy").waitFor();
  await page.getByText("85%").waitFor();
  await page.getByRole("button", { name: /Decode #2 .*Unhealthy/ }).waitFor();
  await page.getByRole("button", { name: /Prefill #1/ }).click();
  const dlg = page.getByRole("dialog");
  await dlg.getByLabel("Find field").fill("execution");
  await dlg.locator("summary").click();
  await dlg.getByText(/test-engine/).waitFor();
  await page.keyboard.press("Escape");
  await page.getByLabel("List view").click();
  await page.getByText("Unhealthy", { exact: false }).first().waitFor();
  await page.getByLabel("Flow view").click();
  await page.getByRole("button", { name: "P99" }).click();
  await page.getByText("66 ms", { exact: true }).waitFor();
  await page.getByLabel("Chart window").selectOption("1");
  await page.getByLabel("Submitted prefill", { exact: true }).click();
  assert.equal(
    await page
      .getByLabel("Submitted prefill", { exact: true })
      .getAttribute("aria-pressed"),
    "false",
  );
  await page.emulateMedia({ reducedMotion: "reduce" });
  for (const width of [320, 375, 768, 1024, 1280]) {
    await page.setViewportSize({ width, height: 810 });
    assert.equal(await page.evaluate(() => document.body.scrollWidth), width);
  }
  await page.getByLabel("Resume updates").click();
  assert.equal(
    await page
      .locator(".packet")
      .first()
      .evaluate((x) => getComputedStyle(x).display),
    "none",
  );
});
test("view search supports keyboard navigation and trace filtering preserves timestamps", async (t) => {
  const { page } = await setup(t);
  await page.getByLabel("Collapse sidebar").click();
  await page.keyboard.press("Control+k");
  const search = page.getByRole("combobox", { name: "Find a view" });
  await search.fill("requests");
  await page.keyboard.press("Enter");
  await page.getByRole("heading", { name: "Requests", level: 1 }).waitFor();
  await page.getByRole("button", { name: "Inspect row 1" }).click();
  await page.getByText(/stream failed after HTTP 200/).waitFor();
  await page.getByLabel("Filter trace").fill("router");
  assert.equal(await page.locator(".timeline li").count(), 1);
  await page.locator(".timeline b").click();
  await page.getByText("timestamp us").first().waitFor();
  await page.getByLabel("Filter trace").fill("gateway");
  await page.locator(".timeline .offset").getByText("+16 ms").waitFor();
  await page.keyboard.press("Escape");
  await page.getByLabel("Expand sidebar").click();
});

test("look up a trace from any view without putting the ID in browser history", async (t) => {
  const { page } = await setup(t);
  await page.keyboard.press("Control+k");
  await page
    .getByRole("combobox", { name: "Find a view" })
    .fill(request_id.toUpperCase());
  await page.getByRole("option", { name: "Open request trace" }).click();
  const trace = page.getByRole("dialog", { name: "Request trace" });
  await trace.getByText(/stream failed after HTTP 200/).waitFor();
  await trace.getByText("router.dispatched").waitFor();
  assert.ok(!page.url().includes(request_id));
  await page.keyboard.press("Escape");
  await page.locator("h1").getByText("Overview").waitFor();
});

test("traffic uses counter deltas, filters recent failures and discards resets", async (t) => {
  const { page, urls } = await setup(t);
  let values = {
    started: 273,
    completed_streams: 227,
    failed: 5,
    cancelled: 5,
  };
  await page.route("**/admin/v1/delivery", (route) =>
    route.fulfill({
      json: {
        ...snapshots.delivery,
        groups: [{ ...snapshots.delivery.groups[0], ...values }],
      },
    }),
  );
  await page.waitForTimeout(1100);
  await page.getByLabel("Refresh now").click();
  await page
    .locator(".traffic-line")
    .getByText(/2 failed/)
    .waitFor();
  await page.getByLabel("Cluster alerts").click();
  await page
    .getByRole("dialog")
    .getByText(/20% failure rate/)
    .waitFor();
  await page.locator(".alert-row").filter({ hasText: "default" }).click();
  await page.getByText("handoff_timeout").waitFor();
  assert.equal(
    await page.getByLabel("Tier", { exact: true }).inputValue(),
    "default",
  );
  assert.equal(await page.getByLabel("Outcome").inputValue(), "failed");
  assert.ok(
    urls.some(
      (u) =>
        u.searchParams.has("since_us") &&
        u.searchParams.get("outcome") === "failed" &&
        u.searchParams.get("tier") === "default",
    ),
  );
  await page.getByRole("button", { name: "Clear" }).click();
  assert.equal(await page.getByLabel("Outcome").inputValue(), "");
  assert.equal(await page.getByLabel("Tier", { exact: true }).inputValue(), "");
  assert.equal(
    await page.getByLabel("Since", { exact: true }).inputValue(),
    "",
  );
  await navigate(page, "delivery", "Gateway traffic");
  await page.locator(".traffic-table").getByText("20%").first().waitFor();
  values = {
    started: 1,
    completed_streams: 0,
    completed_buffered: 0,
    failed: 0,
    cancelled: 0,
  };
  await page.getByLabel("Refresh now").click();
  await page.getByText("Waiting for consecutive gateway samples").waitFor();
  assert.equal(await page.locator(".traffic-table").count(), 0);
});

test("active node link, local table density and page size", async (t) => {
  const { page, urls } = await setup(t);
  await page.route("**/admin/v1/requests?**", (route) => {
    urls.push(new URL(route.request().url()));
    return route.fulfill({
      json: {
        records: Array.from({ length: 60 }, (_, i) => ({
          ...record,
          request_id: i.toString(16).padStart(32, "0"),
        })),
        source: "memory",
        truncated: false,
      },
    });
  });
  await page.getByLabel("Inspect node compute-01").click();
  await page.getByText("Active requests on this node").click();
  await page.getByLabel("Rows per page").selectOption("25");
  assert.ok(
    urls.some(
      (u) =>
        u.searchParams.get("node") === "1" &&
        u.searchParams.get("active") === "true",
    ),
  );
  assert.equal(await page.locator("tbody tr").count(), 25);
  await page.getByRole("button", { name: "Compact rows" }).click();
  await page.locator(".grid-rows.dense").waitFor();
  await page.getByRole("button", { name: "Next", exact: true }).click();
  await page.getByLabel("Inspect row 26").waitFor();
});
test("request phases use distinct ordered boundaries and error chips filter the trace", async (t) => {
  const { page } = await setup(t);
  const events = [
    "request.started",
    "router.dispatched",
    "node.handoff_ready",
    "stream.failed",
    "request.failed",
  ].map((event, i) => ({
    ...record,
    sequence: i + 1,
    event,
    timestamp_us: timestamp_us + i * 10000,
    fields:
      i === 3 ? { parser_code: "invalid_dsml" } : i === 4 ? record.fields : {},
  }));
  await page.route("**/admin/v1/requests/*", (route) =>
    route.fulfill({
      json: { records: events, truncated: false, source: "memory" },
    }),
  );
  await navigate(page, "requests", "handoff_timeout");
  await page.getByLabel("Inspect row 1", { exact: true }).click();
  await page.locator(".phases").getByText("20 ms").waitFor();
  await page.getByRole("button", { name: "invalid_dsml" }).click();
  assert.equal(await page.locator(".timeline li").count(), 1);
  await page.locator(".timeline b").getByText("stream.failed").waitFor();
  await page.getByLabel("Close details").click();
  events.splice(2, 0, { ...events[1], sequence: 10 });
  await page.getByLabel("Inspect row 1", { exact: true }).click();
  await page.getByText("Timeline · 6 records").waitFor();
  assert.equal(await page.locator(".phases").count(), 0);
});

test("fleet distinguishes applied loans, pending returns and previous-tier work", async (t) => {
  const { page } = await setup(t);
  const cluster = structuredClone(snapshots.cluster);
  const replica = {
    ...node.replicas[0],
    role: "Decode",
    tier: "fast",
    home_tier: "initial",
    preempted: true,
    decode_batch_limit: 64,
    resource: {
      base_tier: "standard",
      normal_decode_limit: 32,
      active_decodes: 12,
      active_decodes_by_tier: { standard: 2, fast: 10 },
      last_role_reason: "borrow",
    },
    draining_other_tier_seqs: 2,
  };
  cluster.nodes[0].replicas = [replica];
  const rule = {
    priority: 20,
    preempt_batch: 64,
    queue_batch: 128,
    borrow_at_percent: 100,
    return_below_percent: 75,
    return_hold_ms: 10000,
    min_replicas: 1,
    allow_borrow: true,
    allow_lend: false,
    preempt_order: ["standard"],
    borrow_from: [],
    prefill_share: 3,
    max_borrowed_replicas: 4,
  };
  cluster.fleet = {
    placements: [{ replica: 3, workspace: 1, target_tier: null }],
    policy: {
      enabled: true,
      pd_balance: false,
      tier_sustain_ms: 2000,
      tier_cooldown_ms: 30000,
      groups: [
        { tier: "fast", ...rule },
        { tier: "standard", ...rule, allow_borrow: false, allow_lend: true },
      ],
    },
  };
  await page.route("**/admin/v1/cluster*", (route) =>
    route.fulfill({ json: cluster }),
  );
  await page.getByLabel("Refresh now").click();
  const fast = page
    .locator(".tier-block")
    .filter({ has: page.getByText("fast", { exact: true }) });
  await fast.getByText("+1 borrowed").waitFor();
  await fast.getByText("12 / 64 active", { exact: false }).waitFor();
  await page
    .locator(".move-row")
    .getByText("2 prior-tier", { exact: false })
    .waitFor();
  await navigate(page, "scheduler", "Decode assignments");
  await page.getByText("75% · 10 s").waitFor();
  await page.getByText("standard 2 · fast 10").waitFor();
  replica.pending_role = "Decode";
  cluster.fleet.placements[0].target_tier = "standard";
  await page.getByLabel("Refresh now").click();
  await page
    .locator(".move-row")
    .getByText("standard → fast → standard")
    .waitFor();
  await fast.getByText("0 / 0 active", { exact: false }).waitFor();
  const standard = page.locator(".tier-block").filter({
    has: page.locator(".tier-name b").getByText("standard", { exact: true }),
  });
  await standard.getByText("1 pending").waitFor();
  await standard.getByText("0 / 0 active", { exact: false }).waitFor();
});
test("shared storage uses each region once and keeps dedicated frontiers separate", async (t) => {
  const { page } = await setup(t);
  const c = structuredClone(snapshots.cluster);
  c.nodes.push({ ...node, node_id: 2, name: "compute-02", replicas: [] });
  const tier = { Storage: { priority: 0 } };
  c.cache_pools = [
    {
      pool: 7,
      tier,
      next: null,
      members: [1, 2],
      occupancy: [{ kind: 0, quota: 32, used: 12, available: 20 }],
    },
  ];
  c.fleet = {
    regions: [1, 2].map((i) => ({
      node: i,
      region: 10 + i,
      tier,
      slots: 16,
      kind: 0,
      name: "Keys",
      exports: 1,
      slot_bytes: 1024,
      shares: [{ pool: 7, used: 6, free: 10 }],
    })),
    frontiers: [
      {
        node: 1,
        tier: "HostPool",
        regions: [77],
        allocated_bytes: 4096,
        group_bytes: 1024,
        groups: 4,
        free_groups: 2,
        writable: true,
      },
    ],
  };
  await page.route("**/admin/v1/cluster*", (route) =>
    route.fulfill({ json: c }),
  );
  await page.getByLabel("Refresh now").click();
  await navigate(page, "kv", "Registered regions");
  await page.locator(".level").getByText("12 KiB / 32 KiB").waitFor();
  await page.getByLabel("Cache node").selectOption("2");
  const inventory = page
    .locator("section")
    .filter({ has: page.getByRole("heading", { name: "Registered regions" }) });
  assert.equal(await inventory.locator("tbody tr").count(), 1);
  await inventory.getByText("16 KiB").waitFor();
  await page.locator(".level").getByText("12 KiB / 32 KiB").waitFor();
  await page.getByLabel("Cache node").selectOption("1");
  await page.getByRole("heading", { name: "Frontier registrations" }).waitFor();
  await page.getByText("4 KiB", { exact: true }).first().waitFor();
});

test("replica pressure separates concurrency, prefill pages and each workspace kind", async (t) => {
  const { page } = await setup(t);
  let prefillSubmitted = 201;
  let decodeTokens = 1000;
  let hybridSubmitted = 500;
  let hybridDecoded = 400;
  const makeCluster = () => {
    const c = structuredClone(snapshots.cluster);
    c.nodes[0].replicas = [
      {
        ...node.replicas[0],
        replica_id: 3,
        role: "Prefill",
        resource: {
          active_prefills: 1,
          limits: { prefill: 8, prefill_pages: 1024 },
          active_prefill_pages: 768,
          usage: [{ id: 1, submitted: prefillSubmitted }],
        },
      },
      {
        ...node.replicas[0],
        replica_id: 4,
        role: "Decode",
        tier: "fast",
        active_seqs: 12,
        decode_batch_limit: 32,
        decoded_tokens: decodeTokens,
        resource: {
          active_decodes: 12,
        },
      },
      {
        ...node.replicas[0],
        replica_id: 5,
        role: "Hybrid",
        active_seqs: 4,
        max_seqs: 16,
        decoded_tokens: hybridDecoded,
        resource: {
          usage: [{ id: 1, submitted: hybridSubmitted }],
        },
      },
    ];
    c.cache_pools = [
      {
        pool: 2,
        tier: "GpuWorkspace",
        members: [1],
        occupancy: [
          { kind: 0, used: 1, quota: 3 },
          { kind: 1, used: 0, quota: 0 },
          { kind: 2, used: 1, quota: 1000000 },
        ],
      },
    ];
    return c;
  };
  await page.route("**/admin/v1/cluster*", (route) =>
    route.fulfill({ json: makeCluster() }),
  );
  await page.getByLabel("Refresh now").click();
  await navigate(page, "pressure", "Prefill · 1");
  const prefillPanel = page.locator(".pressure-section.Prefill");
  const decodePanel = page.locator(".pressure-section.Decode");
  const hybridPanel = page.locator(".pressure-section.Hybrid");

  const headers = async (panel) =>
    (await panel.locator("thead th").allTextContents()).filter(Boolean);
  assert.deepEqual((await headers(prefillPanel)).slice(0, 6), [
    "Replica",
    "Node",
    "Status",
    "Active / limit",
    "Prefill t/s",
    "Admission",
  ]);
  assert.deepEqual((await headers(decodePanel)).slice(0, 6), [
    "Replica",
    "Node",
    "Status",
    "Active / limit",
    "Decode t/s",
    "Admission",
  ]);
  assert.deepEqual((await headers(hybridPanel)).slice(0, 7), [
    "Replica",
    "Node",
    "Status",
    "Active / limit",
    "Prefill t/s",
    "Decode t/s",
    "Physical",
  ]);

  await page.waitForTimeout(1100);
  prefillSubmitted += 1500;
  decodeTokens += 2400;
  hybridSubmitted += 800;
  hybridDecoded += 600;
  await page.getByLabel("Refresh now").click();

  const rateCells = [
    prefillPanel.locator("tbody tr td").nth(4),
    decodePanel.locator("tbody tr td").nth(4),
    hybridPanel.locator("tbody tr td").nth(4),
    hybridPanel.locator("tbody tr td").nth(5),
  ];
  for (const cell of rateCells) {
    await cell.getByText(/^[\d,]+$/).waitFor();
    const text = (await cell.textContent())?.trim() ?? "";
    assert.match(text, /^[\d,]+$/);
    assert.ok(Number(text.replaceAll(",", "")) > 0);
  }

  await prefillPanel
    .locator(".share")
    .getByText("12.5%", { exact: true })
    .waitFor();
  await prefillPanel.getByText("75%", { exact: true }).waitFor();
  const cells = prefillPanel.locator(".kind-shares b");
  assert.deepEqual(await cells.allTextContents(), ["33.33%", "—", "<0.01%"]);
  await prefillPanel.locator("tbody tr").click();
  await page.getByRole("dialog", { name: "compute-01 / Replica #3" }).waitFor();
  await page.keyboard.press("Escape");
  await navigate(page, "kv", "Cache hierarchy");
  assert.equal(
    await page.locator(".kind-shares .share").first().getAttribute("title"),
    "K0 slots · 1 / 3",
  );
});

test("all t/s displays round to whole integers without decimal points", async (t) => {
  const { page } = await setup(t);
  const c = structuredClone(snapshots.cluster);
  c.group_load[0].window_prefill_submitted_tokens = 162987;
  c.group_load[0].window_finished_tokens = 9946;
  c.group_load[0].window_seconds = 10;
  const d = structuredClone(snapshots.delivery);
  d.groups[0].output_tokens_per_second = {
    samples: 5,
    p05: 42.4,
    p50: 88.6,
    p95: 120.5,
    p99: 140.2,
    max: 199.7,
  };
  await page.route("**/admin/v1/cluster*", (route) =>
    route.fulfill({ json: c }),
  );
  await page.route("**/admin/v1/delivery", (route) =>
    route.fulfill({ json: d }),
  );
  await page.getByLabel("Refresh now").click();
  await page
    .locator(".stat.prefill strong")
    .getByText("16,299", { exact: true })
    .waitFor();
  await page
    .locator(".stat.finished strong")
    .getByText("995", { exact: true })
    .waitFor();

  await navigate(page, "scheduler", "Submitted prefill");
  await page
    .locator(".rate-stack")
    .getByText("16,299 t/s", { exact: true })
    .waitFor();
  await page
    .locator(".rate-stack")
    .getByText("995 t/s", { exact: true })
    .waitFor();

  await navigate(page, "delivery", "Delivery rate");
  const deliveryPanel = page
    .locator("section.panel")
    .filter({ has: page.getByRole("heading", { name: "Delivery rate" }) });
  const deliveryCells = (
    await deliveryPanel.locator("tbody tr td").allTextContents()
  ).slice(2, 7);
  assert.deepEqual(deliveryCells, ["42", "89", "121", "140", "200"]);

  await navigate(page, "requests", "handoff_timeout");
  const reqHeaders = await page.locator("thead th").allTextContents();
  const tpsCol = reqHeaders.findIndex((h) => h.trim() === "Delivery t/s");
  assert.ok(tpsCol >= 0);
  assert.equal(
    (await page.locator("tbody tr td").nth(tpsCol).textContent())?.trim(),
    "108",
  );
});

test("master history, retained incidents and recorder loss are independently visible", async (t) => {
  const { page } = await setup(t);
  const now = Date.now() * 1000;
  await page.route("**/admin/v1/series", (route) =>
    route.fulfill({
      json: {
        now_us: now,
        points: [
          {
            timestamp_us: now - 60e6,
            started: 20,
            streams: 16,
            measured: 4,
            revision: 3,
            after_200: 2,
            failed: 2,
            retries: 3,
          },
        ],
      },
    }),
  );
  const total = {
    streams: 16,
    measured: 4,
    failed: 2,
    physical_hit_tokens: 500,
    prompt_tokens: 1000,
    frontier_reads: 4,
    frontier_hits: 3,
  };
  for (const path of ["cache/stats", "requests/stats"])
    await page.route("**/admin/v1/" + path + "?**", (route) =>
      route.fulfill({
        json: {
          total,
          oldest_us: now - 60e6,
          groups: [
            {
              tier: "test",
              parser_code: "bad_format",
              surface: "chat",
              output_length: "129–1024",
              frontier_source: "local",
              stats: total,
            },
          ],
          unaligned: { piece_boundary: 12 },
        },
      }),
    );
  await page.route("**/admin/v1/incidents/groups?**", (route) =>
    route.fulfill({
      json: {
        records: [
          {
            ...record,
            fields: {
              ...record.fields,
              event_count: 7,
              parser_code: "bad_format",
            },
          },
        ],
        truncated: false,
      },
    }),
  );
  await page.route("**/admin/v1/observability", (route) =>
    route.fulfill({
      json: {
        ...snapshots.observability,
        output_dropped: 18172,
        loss: { terminals: 84 },
        retention: { summaries: { records: 421, oldest_us: now - 60e6 } },
      },
    }),
  );
  await navigate(page, "trends", "Master history");
  await page.getByText("4 of 16 streams").waitFor();
  await page.getByRole("button", { name: "TTFT", exact: true }).click();
  await page.getByText("Slowest first output · ms").waitFor();
  await screenshot(page, "master-history");
  await navigate(page, "effectiveness", "Frontier receipts");
  await page.getByText("75% of selected").waitFor();
  await navigate(page, "investigate", "Incidents by request");
  await page.getByText("bad_format").first().click();
  await page.getByRole("dialog", { name: "Request trace" }).waitFor();
  await page.keyboard.press("Escape");
  await navigate(page, "health", "18,172");
  await page.getByText("Terminal losses").waitFor();
  await screenshot(page, "recorder-health");
});

test("interactive chart inspection, shortcuts, trace bulk expand and filter badge", async (t) => {
  const { page } = await setup(t);
  await page.waitForTimeout(50);
  await page.getByLabel("Refresh now").click();
  await page.waitForTimeout(50);
  await page.getByLabel("Refresh now").click();
  const chart = page.getByRole("img", {
    name: "Cluster activity · Throughput",
  });
  await chart.waitFor();
  await chart.focus();
  await page.keyboard.press("ArrowLeft");
  await page.locator(".ts-tooltip").waitFor();
  await page.keyboard.press("Escape");
  await page.locator(".ts-tooltip").waitFor({ state: "hidden" });

  await page.keyboard.press("/");
  const search = page.getByRole("combobox", { name: "Find a view" });
  await search.fill("ttft");
  await page.getByRole("option", { name: /Gateway delivery/ }).waitFor();
  await page.keyboard.press("Escape");

  await page.keyboard.press("p");
  await page.locator(".status.Live").waitFor();
  await page.keyboard.press("p");
  await page.locator(".status.Paused").waitFor();

  await navigate(page, "requests", "handoff_timeout");
  await page.locator(".extra-filters summary").click();
  await page.locator('.extra-filters input[name="error_code"]').fill("timeout");
  await page.getByRole("button", { name: "Filter" }).click();
  await page.locator(".filter-badge").getByText("1").waitFor();

  const row = page.locator("tbody tr").first();
  await row.focus();
  await page.keyboard.press("Enter");
  const trace = page.getByRole("dialog", { name: "Request trace" });
  await trace.getByRole("button", { name: "Expand all" }).click();
  await trace.getByRole("button", { name: "Collapse all" }).waitFor();
  await trace.getByText("timestamp us").first().waitFor();
  await trace.getByRole("button", { name: "Collapse all" }).click();
  await trace.getByRole("button", { name: "Expand all" }).waitFor();
  await page.keyboard.press("Escape");
});

test("operator visual telemetry: percentages, quantile expand, stacked bars and node pills", async (t) => {
  const { page } = await setup(t);
  await page.locator(".stacked-bar").first().waitFor();
  await page.locator(".gauge-pct").first().waitFor();

  await page
    .getByRole("button", { name: /Show quantile details for default/ })
    .click();
  await page.locator(".latency-quantiles").getByText("P05").waitFor();
  await page.locator(".latency-quantiles").getByText("MAX").waitFor();

  await page.getByLabel("Resume updates").click();
  await page.locator(".poll-ring").waitFor();
  await page.getByLabel("Pause updates").click();

  await page
    .getByRole("group", { name: "Filter worker nodes" })
    .getByRole("button", { name: /Hybrid/ })
    .click();
  await page.getByLabel("Inspect node compute-01").waitFor();

  await navigate(page, "requests", "handoff_timeout");
  await page
    .getByRole("group", { name: "Quick time range" })
    .getByRole("button", { name: "15m" })
    .click();
  assert.ok(
    (await page.getByLabel("Since", { exact: true }).inputValue()) !== "",
  );
  await page.getByLabel("Search rows").fill("no-such-row-xyz");
  await page.getByRole("button", { name: "Reset table filters" }).click();
  await page.getByText("handoff_timeout").waitFor();

  await navigate(page, "metrics", "keel_runtime_slow_callbacks_total");
  await page
    .getByLabel("Metric group")
    .locator("option", { hasText: "runtime (1)" })
    .waitFor({ state: "attached" });
});

test("embedded master preprocess is excluded from node counts and shown separately", async (t) => {
  const { page } = await setup(t);
  const masterNode = {
    runtime_resources: [],
    name: "keel-master",
    proc_name: "keel-master",
    node_id: 99,
    incarnation: "9001",
    active_requests: 0,
    lifecycle: "Active",
    healthy: true,
    has_preprocess: true,
    preprocess_draining: false,
    local: true,
    region_count: 0,
    unfenced_operations: 0,
    state: { health: "Healthy", connectivity: "Connected", blockers: [] },
    replicas: [],
  };
  const workers = Array.from({ length: 8 }, (_, i) => ({
    ...node,
    node_id: i + 1,
    name: `worker-0${i + 1}`,
    proc_name: `worker-0${i + 1}`,
    local: false,
    region_count: 2,
    replicas: [
      {
        ...node.replicas[0],
        replica_id: i + 1,
      },
    ],
  }));
  let current = {
    ...structuredClone(snapshots.cluster),
    nodes: [masterNode, ...workers],
  };
  await page.route("**/admin/v1/cluster*", (route) =>
    route.fulfill({ json: current }),
  );

  await page.getByLabel("Refresh now").click();
  const workersStat = page
    .locator(".fleet-stats a")
    .filter({ hasText: "Workers ready" });
  await workersStat.getByText("8 / 8").waitFor();
  await workersStat.getByText("100% ready · 8 nodes").waitFor();
  assert.equal(await page.locator(".host-card").count(), 8);
  assert.equal(
    await page.locator(".map-foot").getByText("keel-master").count(),
    0,
  );
  await page.locator(".map-foot").getByText("8 workers").waitFor();
  await page
    .locator(".meters")
    .getByText("8 / 8", { exact: false })
    .first()
    .waitFor();

  await page.getByLabel("List view").click();
  assert.equal(await page.locator(".placement").count(), 8);
  assert.equal(
    await page.locator(".placement-list").getByText("keel-master").count(),
    0,
  );
  await page.getByLabel("Node cards").click();

  await navigate(page, "nodes", "Embedded preprocessing");
  const nodesPanel = page
    .locator("section.panel")
    .filter({ has: page.getByRole("heading", { name: "Nodes", exact: true }) });
  assert.equal(await nodesPanel.locator("tbody tr").count(), 8);
  assert.equal(await nodesPanel.getByText("keel-master").count(), 0);
  await page.locator(".master-strip").getByText("keel-master").waitFor();
  await page
    .locator(".master-strip")
    .getByRole("button", { name: "Inspect" })
    .click();
  const dlg = page.getByRole("dialog", { name: "Master · keel-master" });
  await dlg.getByText("Embedded preprocessing").waitFor();
  await page.keyboard.press("Escape");

  await navigate(page, "kv", "Cache hierarchy");
  assert.equal(
    await page
      .getByLabel("Cache node")
      .locator("option", { hasText: "keel-master" })
      .count(),
    0,
  );
  assert.equal(
    await page.getByLabel("Cache node").locator("option").count(),
    9,
  );

  current = {
    ...structuredClone(snapshots.cluster),
    nodes: [{ ...masterNode, preprocess_draining: true }],
  };
  await navigate(page, "overview", "Cluster activity");
  await page.getByLabel("Refresh now").click();
  await page
    .locator(".health.attention")
    .getByText("1 condition needs attention")
    .waitFor();
  assert.equal(await page.locator(".host-card").count(), 0);

  current = {
    ...structuredClone(snapshots.cluster),
    nodes: [masterNode],
  };
  await page.getByLabel("Refresh now").click();
  await page.locator(".health").getByText("Waiting for nodes").waitFor();
});

test("degraded host keeps healthy sibling replicas serving while cordoned host marks them blocked", async (t) => {
  const { page } = await setup(t);
  const degradedNode = {
    ...structuredClone(node),
    node_id: 2,
    name: "worker-degraded",
    incarnation: "2001",
    lifecycle: "Active",
    healthy: true,
    state: {
      health: "Degraded",
      connectivity: "Connected",
      admission: "Enabled",
      workload: "Running",
      blockers: [],
    },
    replicas: [
      {
        ...structuredClone(node.replicas[0]),
        role: "Prefill",
        replica_id: 17,
        tier: null,
        healthy: false,
        active_seqs: 0,
        reserved_seqs: 0,
        health_state: {
          Recovering: {
            epoch: 1,
            mode: "HotReattach",
            attempt: 1,
            reason: "no engine completion before progress deadline",
          },
        },
      },
      {
        ...structuredClone(node.replicas[0]),
        role: "Decode",
        replica_id: 18,
        tier: "fast",
        healthy: true,
        active_seqs: 5,
        reserved_seqs: 0,
        decode_batch_limit: 48,
        health_state: { Online: { epoch: 0 } },
      },
    ],
  };
  const cordonedNode = {
    ...structuredClone(node),
    node_id: 3,
    name: "worker-cordoned",
    incarnation: "2002",
    lifecycle: "Cordoned",
    healthy: true,
    state: {
      health: "Degraded",
      connectivity: "Connected",
      admission: "Cordoned",
      workload: "Running",
      blockers: ["Cordoned"],
    },
    replicas: [
      {
        ...structuredClone(node.replicas[0]),
        role: "Prefill",
        replica_id: 21,
        tier: null,
        healthy: false,
        active_seqs: 0,
        reserved_seqs: 0,
        health_state: {
          Quarantined: {
            epoch: 1,
            reason: "CUDA_ERROR_ECC_UNCORRECTABLE",
            failures_in_window: 3,
            hardware_fault: true,
          },
        },
      },
      {
        ...structuredClone(node.replicas[0]),
        role: "Decode",
        replica_id: 22,
        tier: "fast",
        healthy: true,
        active_seqs: 0,
        reserved_seqs: 0,
        decode_batch_limit: 48,
        health_state: { Online: { epoch: 0 } },
      },
    ],
  };
  const current = {
    ...structuredClone(snapshots.cluster),
    nodes: [degradedNode, cordonedNode],
  };
  await page.route("**/admin/v1/cluster*", (route) =>
    route.fulfill({ json: current }),
  );

  await page.getByLabel("Refresh now").click();
  await page
    .locator(".fleet-stats a")
    .filter({ hasText: "Workers ready" })
    .getByText("0 / 2")
    .waitFor();
  await page
    .locator(".fleet-stats a")
    .filter({ hasText: "Serving replicas" })
    .getByText("1 / 4")
    .waitFor();
  const degradedCard = page
    .locator(".host-card")
    .filter({ hasText: "worker-degraded" });
  await degradedCard.locator(".host-health").getByText("Degraded").waitFor();
  await degradedCard.getByText("Recovering", { exact: true }).waitFor();

  await navigate(page, "pressure", "Prefill · 2");
  const prefillPanel = page.locator(".pressure-section.Prefill");
  const decodePanel = page.locator(".pressure-section.Decode");
  await prefillPanel
    .locator("tbody tr")
    .filter({ hasText: "P17" })
    .getByText("Recovering")
    .waitFor();
  await prefillPanel
    .locator("tbody tr")
    .filter({ hasText: "P21" })
    .getByText("Quarantined")
    .waitFor();
  await decodePanel
    .locator("tbody tr")
    .filter({ hasText: "D18" })
    .getByText("Healthy")
    .waitFor();
  await decodePanel
    .locator("tbody tr")
    .filter({ hasText: "D22" })
    .getByText("Blocked")
    .waitFor();
});

test("cluster alerts show structured details, avoid duplicate host noise, and clear badge when viewed", async (t) => {
  const { page } = await setup(t);
  let attempt = 1;
  let drainingSeqs = 2;
  const makeCluster = () => ({
    ...structuredClone(snapshots.cluster),
    nodes: [
      {
        ...structuredClone(node),
        node_id: 3,
        name: "node-s2",
        incarnation: "3001",
        lifecycle: "Active",
        healthy: true,
        active_requests: 4,
        state: {
          health: "Degraded",
          connectivity: "Connected",
          admission: "Enabled",
          workload: "Running",
          blockers: [],
        },
        replicas: [
          {
            ...structuredClone(node.replicas[0]),
            role: "Prefill",
            replica_id: 2,
            tier: null,
            healthy: false,
            active_seqs: 0,
            reserved_seqs: 0,
            health_state: {
              Recovering: {
                epoch: 1,
                mode: "HotReattach",
                attempt,
                reason: "no engine completion before progress deadline",
              },
            },
          },
          {
            ...structuredClone(node.replicas[0]),
            role: "Decode",
            replica_id: 1,
            tier: "fast",
            healthy: true,
            active_seqs: 4,
            reserved_seqs: 0,
            health_state: { Online: { epoch: 0 } },
          },
        ],
      },
      {
        ...structuredClone(node),
        node_id: 6,
        name: "node-p1",
        incarnation: "3002",
        lifecycle: "Draining",
        healthy: true,
        active_requests: 2,
        preprocess_draining: true,
        state: {
          health: "Degraded",
          connectivity: "Connected",
          admission: "Draining",
          workload: "Running",
          blockers: ["Draining"],
        },
        replicas: [
          {
            ...structuredClone(node.replicas[0]),
            role: "Prefill",
            replica_id: 11,
            tier: null,
            healthy: false,
            active_seqs: 0,
            reserved_seqs: 0,
            health_state: {
              Quarantined: {
                epoch: 2,
                reason: "engine IPC I/O error: socket disconnected",
                failures_in_window: 3,
                hardware_fault: false,
              },
            },
          },
          {
            ...structuredClone(node.replicas[0]),
            role: "Decode",
            replica_id: 12,
            tier: "fast",
            healthy: true,
            draining: true,
            active_seqs: drainingSeqs,
            reserved_seqs: 1,
            health_state: { Online: { epoch: 0 } },
          },
        ],
      },
    ],
  });
  await page.route("**/admin/v1/cluster*", (route) =>
    route.fulfill({ json: makeCluster() }),
  );

  await page.getByLabel("Refresh now").click();
  const bell = page.getByRole("button", { name: "Cluster alerts" });
  // 4 distinct alerts: node-p1 draining + 3 troubled replicas (no noisy node-s2 host line).
  await bell.locator("span").getByText("4", { exact: true }).waitFor();

  await bell.click();
  // Viewing alerts immediately clears the unread badge counter on the bell.
  assert.equal(await bell.locator("span").count(), 0);

  const dlg = page.getByRole("dialog", { name: "Cluster alerts" });
  await dlg.getByText("1 critical").waitFor();
  await dlg.getByText("3 warning").waitFor();
  await dlg.getByText("All read").waitFor();
  await dlg
    .getByText("no engine completion before progress deadline")
    .waitFor();
  await dlg.getByText("engine IPC I/O error: socket disconnected").waitFor();
  await dlg.getByText("HotReattach · attempt 1 · epoch 1").waitFor();
  await dlg.getByText(/preprocessing draining/).waitFor();
  await dlg.getByText(/2 active, 1 reserved remaining/).waitFor();
  assert.equal(await dlg.getByText(/Active \/ Degraded/).count(), 0);
  assert.equal(await dlg.getByText(/Draining \/ Draining/).count(), 0);

  // Severity tabs filter visible alert rows.
  await dlg.getByRole("tab", { name: /Critical \(1\)/ }).click();
  assert.equal(
    await dlg.locator(".alert-section").first().locator(".alert-row").count(),
    1,
  );
  await dlg.getByRole("tab", { name: /All \(4\)/ }).click();

  await page.keyboard.press("Escape");
  // Counter ticks during draining must not re-raise the viewed badge.
  drainingSeqs = 1;
  await page.getByLabel("Refresh now").click();
  assert.equal(await bell.locator("span").count(), 0);

  // A semantic state change on an existing alert re-raises the unread count for only that alert.
  attempt = 2;
  await page.getByLabel("Refresh now").click();
  await bell.locator("span").getByText("1", { exact: true }).waitFor();
});
