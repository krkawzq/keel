"""Generate the Keel logo and embed it into the serving WebUI.

    python3 scripts/fig_logo.py            # write assets/logo/*.svg and refresh the WebUI
    python3 scripts/fig_logo.py --png      # also render PNG and ICO files
    python3 scripts/fig_logo.py --check    # exit 1 when any generated output is stale

The mark is a sloop: a mainsail and a jib with concave leeches above a
trapezoid hull, drawn on a 32-unit grid. Sail colours are fixed; the hull and the wordmark follow the
background (navy on light, pale on dark). The wordmark is Lato Heavy converted
to outlines so the SVG files render the same without the font installed.

The WebUI receives two generated fragments in ``index.html``, each between a
pair of ``<!-- fig_logo:NAME -->`` / ``<!-- /fig_logo:NAME -->`` markers:

* ``favicon``: an SVG data URI whose hull switches colour with
  ``prefers-color-scheme``, so it stays visible on dark browser tabs.
* ``mark``: inline SVG whose hull uses ``currentColor``, so the page theme
  decides its colour through CSS.

``--png`` needs ``rsvg-convert`` and ImageMagick ``convert``. Standard library
only otherwise; Python 3.9+.
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from urllib.parse import quote

ROOT = Path(__file__).resolve().parent.parent
ASSETS = ROOT / "assets" / "logo"
WEBUI_INDEX = ROOT / "crates" / "keel-serving" / "src" / "serving" / "webui" / "index.html"

MAIN_SAIL = "#059E90"
JIB = "#67DAC3"
INK_LIGHT = "#17384B"  # hull and wordmark on light backgrounds
INK_DARK = "#E6EEF6"  # hull and wordmark on dark backgrounds

# 32 x 32 grid, symmetric about x = 16. The sail feet span x = 4..28 and sit
# 1.5 units above the deck, matching the slot between the sails. The hull is an isosceles trapezoid whose deck
# overhangs the sail feet by 1 unit on each side; its sides drop 7 units while
# moving 6 inward. The jib is shorter than the mainsail and separated from it
# by a 1.5-unit slot. The mainsail leech curves inward by about 4% of its
# length, the jib's by 7%.
MAIN_SAIL_D = "M19.5 1v21H4Q13.4 12.7 19.5 1z"
JIB_D = "M21 8v14h7Q22.5 16 21 8z"
HULL_D = "M3 23.5h26l-6 7h-14z"

# "Keel" in Lato Heavy at 24.6 px, baseline y = 25.6, starting at x = 44.5,
# laid out to sit beside the 32-unit mark.
WORDMARK_D = (
    "m 50.0596,15.1204 h 0.7257 q 0.9102,0 1.3161,-0.5658 l 4.5141,-6.0392999 q 0.3198,-0.4305 0.7011,-0.5904"
    " 0.3813,-0.1722 0.9348,-0.1722 h 3.198 L 55.7668,15.0712 q -0.5535,0.7134 -1.1439,1.0209 0.4305,0.1722"
    " 0.7749,0.4551 0.3444,0.2706 0.6642,0.7257 L 61.8922,25.6 h -3.2841 q -0.3198,0 -0.5535,-0.0492 -0.2214,-0.0492"
    " -0.3936,-0.1353 -0.1722,-0.0861 -0.2952,-0.2091 -0.123,-0.1353 -0.2337,-0.3075 L 52.5442,18.4783 Q 52.3105,18.1462"
    " 51.9907,18.0109 51.6709,17.8633 51.0928,17.8633 H 50.0596 V 25.6 h -3.69 V 7.7527001 h 3.69 z",
    "m 67.39937,12.7219 q 1.2177,0 2.2386,0.3936 1.0332,0.3813 1.7712,1.1193 0.7503,0.738 1.1562,1.8204 0.4182,1.0701"
    " 0.4182,2.4477 0,0.3813 -0.0369,0.6273 -0.0369,0.246 -0.123,0.3936 -0.0861,0.1476 -0.2337,0.2091 -0.1476,0.0492"
    " -0.3813,0.0492 h -7.6137 q 0.1599,1.7835 1.0086,2.6076 0.861,0.8241 2.2509,0.8241 0.7011,0 1.2054,-0.1599"
    " 0.5166,-0.1722 0.8979,-0.369 0.3936,-0.2091 0.7011,-0.369 0.3198,-0.1722 0.6273,-0.1722 0.3936,0 0.615,0.2952"
    " l 0.984,1.23 q -0.5412,0.6273 -1.1931,1.0455 -0.6519,0.4059 -1.353,0.6519 -0.7011,0.2337 -1.4145,0.3198"
    " -0.7134,0.0984 -1.3776,0.0984 -1.3284,0 -2.4846,-0.4305 -1.1439,-0.4428 -2.0049,-1.2915 -0.8487,-0.861"
    " -1.3407,-2.1279 -0.492,-1.2669 -0.492,-2.9397 0,-1.2915 0.4182,-2.4354 0.4305,-1.1439 1.23,-1.9926"
    " 0.7995,-0.8487 1.9434,-1.3407 1.1439,-0.5043 2.583,-0.5043 z m 0.0615,2.3862 q -1.2177,0 -1.9065,0.7011"
    " -0.6888,0.6888 -0.8979,1.9557 h 5.289 q 0,-0.5289 -0.1476,-1.0086 -0.1353,-0.4797 -0.4428,-0.8487"
    " -0.3075,-0.369 -0.7749,-0.5781 -0.4674,-0.2214 -1.1193,-0.2214 z",
    "m 80.384954,12.7219 q 1.2177,0 2.2386,0.3936 1.0332,0.3813 1.7712,1.1193 0.7503,0.738 1.1562,1.8204 0.4182,1.0701"
    " 0.4182,2.4477 0,0.3813 -0.0369,0.6273 -0.0369,0.246 -0.123,0.3936 -0.0861,0.1476 -0.2337,0.2091 -0.1476,0.0492"
    " -0.3813,0.0492 h -7.6137 q 0.1599,1.7835 1.0086,2.6076 0.861,0.8241 2.2509,0.8241 0.7011,0 1.2054,-0.1599"
    " 0.5166,-0.1722 0.8979,-0.369 0.3936,-0.2091 0.7011,-0.369 0.3198,-0.1722 0.6273,-0.1722 0.3936,0 0.615,0.2952"
    " l 0.984,1.23 q -0.5412,0.6273 -1.1931,1.0455 -0.6519,0.4059 -1.353,0.6519 -0.7011,0.2337 -1.4145,0.3198"
    " -0.7134,0.0984 -1.3776,0.0984 -1.3284,0 -2.4846,-0.4305 -1.1439,-0.4428 -2.0049,-1.2915 -0.848701,-0.861"
    " -1.340701,-2.1279 -0.492,-1.2669 -0.492,-2.9397 0,-1.2915 0.4182,-2.4354 0.4305,-1.1439 1.230001,-1.9926"
    " 0.7995,-0.8487 1.9434,-1.3407 1.1439,-0.5043 2.583,-0.5043 z m 0.0615,2.3862 q -1.2177,0 -1.9065,0.7011"
    " -0.6888,0.6888 -0.8979,1.9557 h 5.289 q 0,-0.5289 -0.1476,-1.0086 -0.1353,-0.4797 -0.4428,-0.8487"
    " -0.3075,-0.369 -0.7749,-0.5781 -0.4674,-0.2214 -1.1193,-0.2214 z",
    "M 91.291838,7.2607001 V 25.6 h -3.3948 V 7.2607001 Z",
)
LOCKUP_WIDTH = 92

PNG_SIZES = (180, 512)
ICO_SIZES = (16, 32, 48)


def sails() -> str:
    return f'<path fill="{MAIN_SAIL}" d="{MAIN_SAIL_D}"/><path fill="{JIB}" d="{JIB_D}"/>'


def mark_svg(ink: str) -> str:
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32" width="32" height="32">'
        f'{sails()}<path fill="{ink}" d="{HULL_D}"/></svg>\n'
    )


def lockup_svg(ink: str) -> str:
    words = "".join(f'<path d="{d}"/>' for d in WORDMARK_D)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {LOCKUP_WIDTH} 32"'
        f' width="{LOCKUP_WIDTH}" height="32">'
        f'{sails()}<g fill="{ink}"><path d="{HULL_D}"/>{words}</g></svg>\n'
    )


def favicon_svg() -> str:
    style = f".h{{fill:{INK_LIGHT}}}@media(prefers-color-scheme:dark){{.h{{fill:{INK_DARK}}}}}"
    return (
        "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'>"
        f"<style>{style}</style>"
        f"<path fill='{MAIN_SAIL}' d='{MAIN_SAIL_D}'/><path fill='{JIB}' d='{JIB_D}'/>"
        f"<path class='h' d='{HULL_D}'/></svg>"
    )


def webui_fragments() -> dict[str, str]:
    uri = "data:image/svg+xml," + quote(favicon_svg(), safe=" '=:/(){};,.-")
    return {
        "favicon": f'<link rel="icon" href="{uri}">',
        "mark": (
            '<svg class="logo" viewBox="0 0 32 32" aria-hidden="true">'
            f'{sails()}<path fill="currentColor" d="{HULL_D}"/></svg>'
        ),
    }


def asset_files() -> dict[Path, str]:
    return {
        ASSETS / "keel-mark.svg": mark_svg(INK_LIGHT),
        ASSETS / "keel-mark-dark.svg": mark_svg(INK_DARK),
        ASSETS / "keel-logo.svg": lockup_svg(INK_LIGHT),
        ASSETS / "keel-logo-dark.svg": lockup_svg(INK_DARK),
    }


def embed(html: str, fragments: dict[str, str]) -> str:
    for name, body in fragments.items():
        pattern = re.compile(
            rf"(<!-- fig_logo:{name} -->)(.*?)(<!-- /fig_logo:{name} -->)", re.S
        )
        if len(pattern.findall(html)) != 1:
            raise SystemExit(f"{WEBUI_INDEX}: expected one fig_logo:{name} marker pair")
        html = pattern.sub(lambda m: m.group(1) + body + m.group(3), html)
    return html


def render_png(out_dir: Path) -> dict[Path, bytes]:
    rsvg, convert = shutil.which("rsvg-convert"), shutil.which("convert")
    if not rsvg or not convert:
        raise SystemExit("--png needs rsvg-convert and ImageMagick convert on PATH")
    rendered: dict[Path, bytes] = {}
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        sources = {
            "keel-mark": mark_svg(INK_LIGHT),
            "keel-logo": lockup_svg(INK_LIGHT),
            "keel-logo-dark": lockup_svg(INK_DARK),
        }
        for name, svg in sources.items():
            (tmp_dir / f"{name}.svg").write_text(svg)

        def rsvg_png(name: str, out: Path, *size: str) -> None:
            subprocess.run([rsvg, *size, str(tmp_dir / f"{name}.svg"), "-o", str(out)], check=True)

        for size in PNG_SIZES:
            out = tmp_dir / f"keel-mark-{size}.png"
            rsvg_png("keel-mark", out, "-w", str(size), "-h", str(size))
            rendered[out_dir / out.name] = out.read_bytes()
        for name in ("keel-logo", "keel-logo-dark"):
            out = tmp_dir / f"{name}.png"
            rsvg_png(name, out, "-h", "64")
            rendered[out_dir / out.name] = out.read_bytes()
        icons = []
        for size in ICO_SIZES:
            out = tmp_dir / f"ico-{size}.png"
            rsvg_png("keel-mark", out, "-w", str(size), "-h", str(size))
            icons.append(str(out))
        ico = tmp_dir / "favicon.ico"
        subprocess.run([convert, *icons, str(ico)], check=True)
        rendered[out_dir / "favicon.ico"] = ico.read_bytes()
    return rendered


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate the Keel logo and embed it into the serving WebUI.")
    parser.add_argument("--png", action="store_true", help="also render PNG and ICO files")
    parser.add_argument("--check", action="store_true", help="report stale outputs without writing")
    args = parser.parse_args()

    outputs: dict[Path, str] = dict(asset_files())
    outputs[WEBUI_INDEX] = embed(WEBUI_INDEX.read_text(), webui_fragments())

    stale = [p for p, text in outputs.items() if not p.exists() or p.read_text() != text]
    if args.check:
        for path in stale:
            print(f"stale: {path.relative_to(ROOT)}")
        return 1 if stale else 0

    ASSETS.mkdir(parents=True, exist_ok=True)
    for path in stale:
        path.write_text(outputs[path])
        print(f"wrote {path.relative_to(ROOT)}")
    if args.png:
        for path, data in render_png(ASSETS).items():
            path.write_bytes(data)
            print(f"wrote {path.relative_to(ROOT)}")
    if not stale and not args.png:
        print("up to date")
    return 0


if __name__ == "__main__":
    sys.exit(main())
