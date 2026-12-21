"""Generate Keel's architecture diagram.

    python3 scripts/fig_architecture.py          # write assets/diagrams/*.svg
    python3 scripts/fig_architecture.py --png    # also render PNG previews
    python3 scripts/fig_architecture.py --check  # exit 1 when any generated output is stale

Produces light and dark SVG variants for:
  - assets/diagrams/keel-pd-architecture{,-dark}.svg

``--png`` needs ``rsvg-convert`` on PATH. Standard library only otherwise;
Python 3.9+.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from html import escape
import math
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Callable

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "assets" / "diagrams"

SANS = "'Inter', 'Liberation Sans', 'DejaVu Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif"
MONO = "'JetBrains Mono', 'DejaVu Sans Mono', 'Liberation Mono', ui-monospace, SFMono-Regular, monospace"


@dataclass(frozen=True)
class Theme:
    name: str
    bg: str
    frame: str
    hull: str
    tile: str
    tile_stroke: str
    ink: str
    muted: str
    faint: str
    teal: str
    teal_soft: str
    teal_border: str
    mint: str
    data: str
    data_soft: str
    data_border: str
    ipc: str
    ipc_soft: str
    ipc_border: str
    on_accent: str


LIGHT = Theme(
    name="light",
    bg="#FFFFFF",
    frame="#DCE6EE",
    hull="#F2F7FA",
    tile="#FFFFFF",
    tile_stroke="#C9D8E4",
    ink="#17384B",
    muted="#5B7487",
    faint="#C3D2DD",
    teal="#059E90",
    teal_soft="#E8F7F5",
    teal_border="#8FD6CE",
    mint="#4FCFB5",
    data="#CE5634",
    data_soft="#FDF0EC",
    data_border="#E9A896",
    ipc="#3B5C73",
    ipc_soft="#EEF3F7",
    ipc_border="#B7C9D6",
    on_accent="#FFFFFF",
)

DARK = Theme(
    name="dark",
    bg="#0D1117",
    frame="#243140",
    hull="#131B25",
    tile="#1B2533",
    tile_stroke="#2E4054",
    ink="#E6EEF6",
    muted="#93A8BC",
    faint="#33475C",
    teal="#29C2B1",
    teal_soft="#102F33",
    teal_border="#226863",
    mint="#67DAC3",
    data="#E97553",
    data_soft="#321C17",
    data_border="#7D3E2D",
    ipc="#85A7C2",
    ipc_soft="#172230",
    ipc_border="#31475E",
    on_accent="#0D1117",
)


# ----------------------------------------------------------------------
# Primitives
# ----------------------------------------------------------------------


def rect(
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    fill: str,
    stroke: str = "none",
    sw: float = 1.2,
    rx: float = 10,
    fill_opacity: float | None = None,
    dash: str | None = None,
) -> str:
    extra = f' fill-opacity="{fill_opacity}"' if fill_opacity is not None else ""
    if dash:
        extra += f' stroke-dasharray="{dash}"'
    return (
        f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" rx="{rx:g}" '
        f'fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{extra}/>'
    )


def circle(cx: float, cy: float, r: float, *, fill: str, stroke: str = "none", sw: float = 1.2) -> str:
    return f'<circle cx="{cx:g}" cy="{cy:g}" r="{r}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"/>'


def text(
    x: float,
    y: float,
    content: str,
    *,
    size: float = 12,
    weight: int = 400,
    fill: str,
    anchor: str = "start",
    family: str = SANS,
) -> str:
    return (
        f'<text x="{x:g}" y="{y:g}" font-family="{family}" font-size="{size}" '
        f'font-weight="{weight}" fill="{fill}" text-anchor="{anchor}">{escape(content)}</text>'
    )


def path(
    d: str,
    *,
    stroke: str,
    sw: float = 1.8,
    fill: str = "none",
    dash: str | None = None,
    start: str | None = None,
    end: str | None = None,
) -> str:
    attrs = [
        f'd="{d}"',
        f'fill="{fill}"',
        f'stroke="{stroke}"',
        f'stroke-width="{sw}"',
        'stroke-linecap="round"',
        'stroke-linejoin="round"',
    ]
    if dash:
        attrs.append(f'stroke-dasharray="{dash}"')
    if start:
        attrs.append(f'marker-start="url(#{start})"')
    if end:
        attrs.append(f'marker-end="url(#{end})"')
    return f"<path {' '.join(attrs)}/>"


def route(points: list[tuple[float, float]], r: float = 12) -> str:
    """Path data for an orthogonal polyline with rounded corners."""

    def toward(a: tuple[float, float], b: tuple[float, float]) -> tuple[float, float]:
        dist = math.hypot(b[0] - a[0], b[1] - a[1])
        k = min(r, dist / 2) / dist
        return a[0] + (b[0] - a[0]) * k, a[1] + (b[1] - a[1]) * k

    d = [f"M {points[0][0]:g} {points[0][1]:g}"]
    for before, corner, after in zip(points, points[1:], points[2:]):
        ex, ey = toward(corner, before)
        sx, sy = toward(corner, after)
        d.append(f"L {ex:g} {ey:g} Q {corner[0]:g} {corner[1]:g} {sx:g} {sy:g}")
    d.append(f"L {points[-1][0]:g} {points[-1][1]:g}")
    return " ".join(d)


def group(cx: float, cy: float, scale: float, body: str) -> str:
    return f'<g transform="translate({cx:g} {cy:g}) scale({scale})">{body}</g>'


def step(cx: float, cy: float, n: int, t: Theme, *, color: str | None = None) -> str:
    return circle(cx, cy, 10.5, fill=color or t.teal, stroke=t.bg, sw=2.5) + text(
        cx, cy + 4.2, str(n), size=12, weight=700, fill=t.on_accent, anchor="middle"
    )


def marker(mid: str, color: str, *, orient: str = "auto", size: float = 7) -> str:
    return (
        f'<marker id="{mid}" viewBox="0 0 10 10" refX="8" refY="5" '
        f'markerWidth="{size}" markerHeight="{size}" orient="{orient}">'
        f'<path d="M 1 1.5 L 9 5 L 1 8.5 z" fill="{color}"/></marker>'
    )


# ----------------------------------------------------------------------
# Icons: drawn around (0, 0) in a ~48x48 box
# ----------------------------------------------------------------------

Icon = Callable[[Theme], str]


def icon_client(t: Theme) -> str:
    return (
        rect(-19, -18, 38, 27, fill=t.teal_soft, stroke=t.ink, sw=2.6, rx=3)
        + path("M -25 13 H 25 L 21 18 H -21 Z", stroke=t.ink, sw=2.6, fill=t.ink)
        + path("M -11 -10 H 9", stroke=t.teal, sw=3)
        + path("M -11 -3 H 3", stroke=t.teal, sw=3)
    )


def icon_gateway(t: Theme) -> str:
    return (
        path("M -17 19 V -4 A 17 17 0 0 1 17 -4 V 19", stroke=t.ink, sw=2.8)
        + path("M -24 19 H 24", stroke=t.ink, sw=2.8)
        + path("M -9 3 H 9", stroke=t.teal, sw=3)
        + path("M 4 -2 L 9.5 3 L 4 8", stroke=t.teal, sw=3)
        + path("M -9 11 H 9", stroke=t.mint, sw=3)
        + path("M -4 6 L -9.5 11 L -4 16", stroke=t.mint, sw=3)
    )


def icon_preprocess(t: Theme) -> str:
    lines = "".join(
        path(f"M -24 {y} H {-24 + ln}", stroke=t.ink, sw=2.8)
        for y, ln in ((-11, 16), (-3.5, 12), (4, 16), (11.5, 9))
    )
    arrow = path("M -3 -5 L 3 0 L -3 5", stroke=t.muted, sw=2.6)
    cells = []
    for r in range(3):
        for c in range(2):
            fill = t.teal if (r + c) % 2 == 0 else t.mint
            cells.append(rect(8 + c * 9, -13 + r * 9, 7, 7, fill=fill, rx=1.5))
    return lines + arrow + "".join(cells)


def icon_router(t: Theme) -> str:
    return (
        path("M -17 0 H -4 C 6 0 2 -13 13 -13 M -4 0 C 6 0 2 13 13 13", stroke=t.ink, sw=2.8)
        + circle(-17, 0, 6, fill=t.ink)
        + circle(15, -13, 6, fill=t.teal)
        + circle(15, 13, 6, fill=t.mint)
    )


def icon_replica(t: Theme) -> str:
    return (
        path("M -15 -5 A 16 16 0 0 1 11 -12", stroke=t.teal, sw=3)
        + path("M 6 -17 L 12 -12 L 5 -8", stroke=t.teal, sw=3)
        + path("M 15 5 A 16 16 0 0 1 -11 12", stroke=t.teal, sw=3)
        + path("M -6 17 L -12 12 L -5 8", stroke=t.teal, sw=3)
        + rect(-7, -6, 14, 3.4, fill=t.ink, rx=1.5)
        + rect(-7, -1.7, 10, 3.4, fill=t.ink, rx=1.5)
        + rect(-7, 2.6, 12, 3.4, fill=t.ink, rx=1.5)
    )


def icon_engine(t: Theme) -> str:
    pins = " ".join(f"M {k} -15 V -21 M {k} 15 V 21 M -15 {k} H -21 M 15 {k} H 21" for k in (-8, 0, 8))
    return (
        path(pins, stroke=t.ink, sw=2.6)
        + rect(-15, -15, 30, 30, fill=t.tile, stroke=t.ink, sw=2.8, rx=4)
        + rect(-7.5, -7.5, 15, 15, fill=t.teal, rx=2)
    )


# ======================================================================
# 1. System Architecture Diagram (keel-pd-architecture*.svg)
# ======================================================================

ARCH_W = 1244
ARCH_TOP = 84
POOL_W, POOL_H, POOL_GAP = 354, 142, 100
CHIP_W, CHIP_H = 136, 76
CHIP_TOP = 50
ARCH_BOTTOM = ARCH_TOP + 2 * POOL_H + POOL_GAP  # 468

FRONT_X, FRONT_W = 28, 206
ROUTER_X, ROUTER_W = 304, 204
NODES_X = 620
KV_X, KV_W = 1044, 172

PREFILL_Y = ARCH_TOP
DECODE_Y = ARCH_TOP + POOL_H + POOL_GAP
PREFILL_LINE = PREFILL_Y + CHIP_TOP + CHIP_H / 2  # 172
DECODE_LINE = DECODE_Y + CHIP_TOP + CHIP_H / 2    # 414
AXIS = (PREFILL_LINE + DECODE_LINE) / 2           # 293

REPLICA_X = NODES_X + 14
ENGINE_X = NODES_X + POOL_W - 14 - CHIP_W

RETURN_Y = ARCH_BOTTOM + 44   # 512
LEGEND_Y = RETURN_Y + 46      # 558
ARCH_H = LEGEND_Y + 26        # 584


def _chip(x: float, y: float, w: float, icon: Icon, name: str, sub: str, t: Theme, *, stacked: bool = False) -> str:
    out = []
    if stacked:
        out.append(rect(x + 12, y - 10, w - 24, 20, fill=t.tile, stroke=t.tile_stroke, rx=8))
        out.append(rect(x + 6, y - 5, w - 12, 20, fill=t.tile, stroke=t.tile_stroke, rx=9))
    out.append(rect(x, y, w, CHIP_H, fill=t.hull, stroke=t.tile_stroke, rx=10))
    out.append(group(x + 22, y + 25, 0.42, icon(t)))
    out.append(text(x + 40, y + 30, name, size=14, weight=700, fill=t.ink))
    out.append(text(x + 12, y + 56, sub, size=11, fill=t.muted))
    return "".join(out)


def _pool(y: float, name: str, role: str, replica_sub: str, engine_sub: str, t: Theme) -> str:
    x = NODES_X
    line = y + CHIP_TOP + CHIP_H / 2
    ipc_mid = (REPLICA_X + CHIP_W + ENGINE_X) / 2
    return "".join(
        [
            rect(x, y, POOL_W, POOL_H, fill=t.tile, stroke=t.tile_stroke, rx=14),
            text(x + 16, y + 27, name, size=14.5, weight=700, fill=t.ink),
            text(x + POOL_W - 16, y + 27, role, size=11, fill=t.muted, anchor="end"),
            _chip(REPLICA_X, y + CHIP_TOP, CHIP_W, icon_replica, "Replica", replica_sub, t, stacked=True),
            _chip(ENGINE_X, y + CHIP_TOP, CHIP_W, icon_engine, "Engine", engine_sub, t, stacked=True),
            path(
                f"M {REPLICA_X + CHIP_W + 6} {line} H {ENGINE_X - 6}",
                stroke=t.ipc,
                sw=1.6,
                dash="4,3.5",
                start="arr-ipc-rev",
                end="arr-ipc",
            ),
            text(ipc_mid, line - 9, "IPC v1", size=9.5, weight=600, fill=t.muted, anchor="middle", family=MONO),
        ]
    )


def _frontend_and_preprocess(t: Theme) -> str:
    x, w = FRONT_X, FRONT_W
    cx = x + w / 2
    gw_y, gw_h = ARCH_TOP + 68, 162
    pp_y = gw_y + gw_h + 36
    pp_h = ARCH_BOTTOM - pp_y  # 118

    out = [
        # Client pill
        rect(cx - 56, ARCH_TOP, 112, 36, fill=t.tile, stroke=t.tile_stroke, rx=18),
        group(cx - 28, ARCH_TOP + 18, 0.38, icon_client(t)),
        text(cx - 9, ARCH_TOP + 23, "Client", size=13.5, weight=700, fill=t.ink),
        path(f"M {cx} {ARCH_TOP + 41} V {gw_y - 5}", stroke=t.teal, sw=2, start="arr-teal-rev", end="arr-teal"),
        text(cx + 12, (ARCH_TOP + 36 + gw_y) / 2 + 4, "HTTP · SSE", size=11, fill=t.muted),
        # Gateway card
        rect(x, gw_y, w, gw_h, fill=t.tile, stroke=t.tile_stroke, rx=14),
        group(x + 28, gw_y + 26, 0.46, icon_gateway(t)),
        text(x + 50, gw_y + 31, "Gateway", size=15, weight=700, fill=t.ink),
    ]
    py = gw_y + 52
    for api in ("Chat Completions", "Responses API", "Messages API"):
        out.append(rect(x + 14, py, w - 28, 22, fill=t.hull, rx=6))
        out.append(text(cx, py + 15, api, size=10.5, fill=t.muted, anchor="middle", family=MONO))
        py += 28
    out.append(text(cx, gw_y + gw_h - 11, "movable writer ingress", size=10.5, fill=t.teal, anchor="middle", weight=600))

    # Gateway <-> independent Preprocess Pool
    out.append(path(f"M {cx} {gw_y + gw_h + 5} V {pp_y - 12}", stroke=t.teal, sw=1.9, start="arr-teal-rev", end="arr-teal"))
    out.append(text(cx + 12, gw_y + gw_h + 21, "prepare", size=11, fill=t.muted))

    # Stacked Preprocess Pool card (independent CPU worker pool)
    out.append(rect(x + 12, pp_y - 8, w - 24, 18, fill=t.tile, stroke=t.tile_stroke, rx=8))
    out.append(rect(x + 6, pp_y - 4, w - 12, 18, fill=t.tile, stroke=t.tile_stroke, rx=9))
    out.append(rect(x, pp_y, w, pp_h, fill=t.hull, stroke=t.tile_stroke, rx=14))
    out.append(group(x + 26, pp_y + 25, 0.42, icon_preprocess(t)))
    out.append(text(x + 46, pp_y + 24, "Preprocess Pool", size=13.5, weight=700, fill=t.ink))
    out.append(text(x + 46, pp_y + 39, "decoupled CPU workers", size=10.5, fill=t.muted))
    items = [
        "chunk tokenize · SharedChunk",
        "KCP1 grammar precompile",
        "render · media · page keys",
    ]
    iy = pp_y + 60
    for item in items:
        out.append(circle(x + 18, iy - 3.5, 2.3, fill=t.teal))
        out.append(text(x + 27, iy, item, size=10.8, fill=t.muted))
        iy += 19
    return "".join(out)


def _router(t: Theme) -> str:
    x, w = ROUTER_X, ROUTER_W
    out = [
        rect(x, ARCH_TOP, w, ARCH_BOTTOM - ARCH_TOP, fill=t.teal_soft, stroke=t.teal_border, rx=14),
        group(x + 30, ARCH_TOP + 30, 0.48, icon_router(t)),
        text(x + 54, ARCH_TOP + 27, "Router", size=16, weight=700, fill=t.ink),
        text(x + 54, ARCH_TOP + 44, "cluster control plane", size=11, fill=t.muted),
    ]
    rows = [
        ("QoS & Service Tiers", "queues · budgets · cost", t.teal),
        ("Placement & Elastic", "P↔D loans · live transfer", t.mint),
        ("Unified Request Tree", "prefix tree · KV · Frontiers", t.data),
    ]
    row_h, row_gap = 88, 14
    y = ARCH_TOP + 70
    for name, sub, color in rows:
        out.append(rect(x + 12, y, w - 24, row_h, fill=t.tile, stroke=t.teal_border, sw=1, rx=10))
        out.append(rect(x + 24, y + 22, 4, row_h - 44, fill=color, rx=2))
        out.append(text(x + 38, y + 39, name, size=13, weight=700, fill=t.ink))
        out.append(text(x + 38, y + 58, sub, size=11, fill=t.muted))
        y += row_h + row_gap
    return "".join(out)


def _kv_cache(t: Theme) -> str:
    x, w = KV_X, KV_W
    cx = x + w / 2
    tiers = [
        ("GPU Workspace", "VMM · per replica", 1.0),
        ("Host Local", "KV · Frontier · DRAM", 0.45),
        ("Shared Host Pool", "cross-node KV · Frontier", 0.20),
        ("L3 Storage", "file tiers · io_uring", 0.0),
    ]
    row_h = 70
    gap = (ARCH_BOTTOM - ARCH_TOP - 24 - row_h * len(tiers)) / (len(tiers) - 1)
    out = [rect(x, ARCH_TOP, w, ARCH_BOTTOM - ARCH_TOP, fill=t.data_soft, stroke=t.data_border, rx=14)]
    y = ARCH_TOP + 12
    for i, (name, sub, strength) in enumerate(tiers):
        out.append(rect(x + 10, y, w - 20, row_h, fill=t.tile, stroke=t.data_border, sw=1, rx=9))
        if strength:
            out.append(rect(x + 10, y, w - 20, row_h, fill=t.data, fill_opacity=strength, rx=9))
        solid = strength == 1.0
        out.append(text(cx, y + 31, name, size=12.5, weight=700, fill=t.on_accent if solid else t.ink, anchor="middle"))
        out.append(text(cx, y + 49, sub, size=10.8, fill=t.on_accent if solid else t.muted, anchor="middle"))
        if i < len(tiers) - 1:
            my = y + row_h + gap / 2
            out.append(path(f"M {cx - 6} {my - 3} L {cx} {my + 3} L {cx + 6} {my - 3}", stroke=t.data, sw=2))
        y += row_h + gap
    return "".join(out)


def render_architecture(t: Theme) -> str:
    p: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {ARCH_W} {ARCH_H}" '
        f'width="{ARCH_W}" height="{ARCH_H}" role="img" aria-labelledby="keel-arch-title keel-arch-desc">',
        '<title id="keel-arch-title">Keel composable disaggregated serving architecture</title>',
        '<desc id="keel-arch-desc">Four columns: Frontend and decoupled Preprocess Pool, Cluster Master Router, '
        "Execution Nodes with Elastic P/D pools over Engine IPC v1, and the Unified Multi-Tier KV and Frontier Pool. "
        "Requests prepare on CPU workers, submit to Router, dispatch to Prefill and Decode replicas, transfer KV "
        "peer-to-peer over RDMA/CUDA with live elastic P/D switching, and stream directly back to Gateway with "
        "movable writer handover.</desc>",
        "<defs>",
        marker("arr-teal", t.teal, size=7),
        marker("arr-teal-rev", t.teal, orient="auto-start-reverse", size=7),
        marker("arr-data", t.data, size=5.5),
        marker("arr-data-sm", t.data, size=6.5),
        marker("arr-data-sm-rev", t.data, orient="auto-start-reverse", size=6.5),
        marker("arr-ipc", t.ipc, size=6),
        marker("arr-ipc-rev", t.ipc, orient="auto-start-reverse", size=6),
        "</defs>",
        rect(0.75, 0.75, ARCH_W - 1.5, ARCH_H - 1.5, fill=t.bg, stroke=t.frame, sw=1.5, rx=14),
    ]

    heads = [
        (FRONT_X, "Frontend & Preprocess", "HTTP in, CPU prep offloaded", t.muted),
        (ROUTER_X, "Cluster Master", "QoS, placement & state tree", t.teal),
        (NODES_X, "Execution Nodes", "step or request engines via IPC v1", t.ipc),
        (KV_X, "KV & State Pool", "multi-tier LRU chain", t.data),
    ]
    for x, name, question, color in heads:
        p.append(rect(x, 22, 22, 3.5, fill=color, rx=1.75))
        p.append(text(x, 45, name, size=14, weight=700, fill=t.ink))
        p.append(text(x, 62, question, size=11.5, fill=t.muted))

    p.append(_frontend_and_preprocess(t))
    p.append(_router(t))
    p.append(_pool(PREFILL_Y, "Prefill / Hybrid Pool", "prompt · vision → KV", "batch · chunks", "Step / Request", t))
    p.append(_pool(DECODE_Y, "Decode Pool", "KV → tokens · stream", "hybrid MTP · stream", "Step / Request", t))
    p.append(_kv_cache(t))

    # 1: Gateway -> Router (aligns with Gateway midpoint at y=233)
    front_right = FRONT_X + FRONT_W
    submit_y = 232
    p.append(path(f"M {front_right + 4} {submit_y} H {ROUTER_X - 4}", stroke=t.teal, sw=2.2, end="arr-teal"))
    mid1 = (front_right + ROUTER_X) / 2
    p.append(step(mid1, submit_y, 1, t))
    p.append(text(mid1, submit_y - 18, "submit job", size=11.5, weight=600, fill=t.teal, anchor="middle"))

    # 2, 3: Router -> Prefill / Decode pools
    router_right = ROUTER_X + ROUTER_W
    fork_x = router_right + 26
    for line, n, label, label_dy in (
        (PREFILL_LINE, 2, "admit prefill", -18),
        (DECODE_LINE, 3, "reserve / move", 26),
    ):
        p.append(
            path(
                route([(router_right + 4, AXIS), (fork_x, AXIS), (fork_x, line), (NODES_X - 4, line)]),
                stroke=t.teal,
                sw=2.2,
                end="arr-teal",
            )
        )
        p.append(step((fork_x + NODES_X) / 2, line, n, t))
        p.append(text(NODES_X - 8, line + label_dy, label, size=11.5, weight=600, fill=t.teal, anchor="end"))

    # Between Prefill and Decode:
    # Left: Elastic P<->D role switch & live transfer
    replica_cx = REPLICA_X + CHIP_W / 2
    mid_gap_y = (PREFILL_Y + POOL_H + DECODE_Y) / 2
    p.append(
        path(
            f"M {replica_cx} {PREFILL_Y + POOL_H + 7} V {DECODE_Y - 7}",
            stroke=t.teal,
            sw=2.0,
            dash="5,4",
            start="arr-teal-rev",
            end="arr-teal",
        )
    )
    p.append(text(replica_cx + 12, mid_gap_y - 5, "Elastic P↔D", size=11.5, weight=700, fill=t.teal))
    p.append(text(replica_cx + 12, mid_gap_y + 10, "<1s VMM · live cut", size=10.5, fill=t.muted))

    # Right (4): Striped KV Handoff peer-to-peer
    engine_cx = ENGINE_X + CHIP_W / 2
    p.append(path(f"M {engine_cx} {PREFILL_Y + POOL_H + 5} V {DECODE_Y - 7}", stroke=t.data, sw=3.6, end="arr-data"))
    p.append(step(engine_cx - 24, mid_gap_y, 4, t, color=t.data))
    p.append(text(engine_cx + 14, mid_gap_y - 5, "KV handoff", size=12, weight=700, fill=t.data))
    p.append(text(engine_cx + 14, mid_gap_y + 10, "striped RDMA/CUDA", size=10.5, fill=t.muted))

    # Nodes <-> KV & State Pool (Fabric data plane)
    fabric_mid = (NODES_X + POOL_W + KV_X) / 2
    for line in (PREFILL_LINE, DECODE_LINE):
        p.append(
            path(
                f"M {NODES_X + POOL_W + 7} {line} H {KV_X - 7}",
                stroke=t.data,
                sw=2,
                start="arr-data-sm-rev",
                end="arr-data-sm",
            )
        )
        p.append(text(fabric_mid, line - 11, "Fabric", size=9.8, weight=600, fill=t.data, anchor="middle", family=MONO))

    # 5: Decode -> Gateway direct stream (routing cleanly to Gateway's right edge without crossing Preprocess)
    bypass_x = FRONT_X + FRONT_W + 24  # 258 (clean gap between Frontend col and Router col)
    gw_mid_y = 282
    p.append(
        path(
            route(
                [
                    (replica_cx, ARCH_BOTTOM + 4),
                    (replica_cx, RETURN_Y),
                    (bypass_x, RETURN_Y),
                    (bypass_x, gw_mid_y),
                    (front_right + 5, gw_mid_y),
                ],
                r=12,
            ),
            stroke=t.teal,
            sw=2.2,
            end="arr-teal",
        )
    )
    lbl_x = 478
    p.append(rect(lbl_x - 144, RETURN_Y - 12, 288, 24, fill=t.bg, rx=4))
    p.append(step(lbl_x - 126, RETURN_Y, 5, t))
    p.append(text(lbl_x - 108, RETURN_Y + 4, "stream response", size=11.5, weight=600, fill=t.teal))
    p.append(text(lbl_x - 6, RETURN_Y + 4, "· direct SSE & movable writer", size=11, fill=t.muted))

    # Clean legend strip along the bottom
    p.append(path(f"M 28 {LEGEND_Y - 16} H {ARCH_W - 28}", stroke=t.frame, sw=1))
    lx = 36
    p.append(path(f"M {lx} {LEGEND_Y} H {lx + 24}", stroke=t.teal, sw=2.2))
    p.append(text(lx + 32, LEGEND_Y + 4, "Control & stream (keel-link)", size=11, fill=t.muted))

    lx = 278
    p.append(path(f"M {lx} {LEGEND_Y} H {lx + 24}", stroke=t.data, sw=2.6))
    p.append(text(lx + 32, LEGEND_Y + 4, "Data fabric: KV · Frontiers · KCP1 grammars · token chunks (keel-transport · RDMA / CUDA / io_uring)", size=11, fill=t.muted))

    lx = 970
    p.append(path(f"M {lx} {LEGEND_Y} H {lx + 24}", stroke=t.ipc, sw=1.8, dash="4,3.5"))
    p.append(text(lx + 32, LEGEND_Y + 4, "Local Engine IPC v1 (UDS + SHM)", size=11, fill=t.muted))

    p.append("</svg>\n")
    return "".join(p)


def asset_files() -> dict[Path, str]:
    return {
        OUT_DIR / "keel-pd-architecture.svg": render_architecture(LIGHT),
        OUT_DIR / "keel-pd-architecture-dark.svg": render_architecture(DARK),
    }


def render_pngs(paths: list[Path], out_dir: Path | None = None) -> list[Path]:
    rsvg = shutil.which("rsvg-convert")
    if not rsvg:
        raise SystemExit("--png needs rsvg-convert on PATH")
    written: list[Path] = []
    for svg_path in paths:
        target_dir = out_dir if out_dir is not None else svg_path.parent
        target_dir.mkdir(parents=True, exist_ok=True)
        png_path = target_dir / svg_path.with_suffix(".png").name
        subprocess.run([rsvg, "-w", str(ARCH_W * 2), str(svg_path), "-o", str(png_path)], check=True)
        written.append(png_path)
    return written


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate Keel architecture diagrams.")
    parser.add_argument("--png", action="store_true", help="also render 2x PNG previews")
    parser.add_argument("--png-dir", type=Path, default=None, help="optional directory for PNG previews")
    parser.add_argument("--check", action="store_true", help="report stale outputs without writing")
    args = parser.parse_args()

    outputs = asset_files()
    stale = [p for p, text_out in outputs.items() if not p.exists() or p.read_text() != text_out]
    if args.check:
        for p in stale:
            print(f"stale: {p.relative_to(ROOT)}")
        return 1 if stale else 0

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for p in stale:
        p.write_text(outputs[p])
        print(f"wrote {p.relative_to(ROOT)}")
    if args.png:
        for png_path in render_pngs(list(outputs), args.png_dir):
            print(f"wrote {png_path}")
    if not stale and not args.png:
        print("up to date")
    return 0


if __name__ == "__main__":
    sys.exit(main())
