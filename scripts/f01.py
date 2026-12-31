#!/usr/bin/env python3
"""F01 | Three-sector regional comparisons, aligned dots and reviewed-source map drafts. Python 3.9+, Matplotlib 3.7+."""
import argparse
import csv
import hashlib
import re
from urllib.parse import urlparse
import itertools
import json
import math
from pathlib import Path
import warnings

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle
from matplotlib.patches import Circle, Wedge
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.transforms import Bbox

ASSETS = Path(__file__).resolve().parents[1] / "assets" / "f01"
INK = "#15171a"
PALETTES = json.loads((ASSETS.parent / "palettes.json").read_text(encoding="utf-8"))
PALETTE = LinearSegmentedColormap.from_list("signed", PALETTES["P01"]["colors"], N=501)
# Matplotlib angles, counterclockwise from 3 o'clock. A left, B right, C bottom.
SECTORS = [(90, 210), (-30, 90), (210, 330)]
R0, DR = 7.45, 6.20
SERIES = list(zip(PALETTES["P02"]["colors"], ("o", "s", "^")))


def settings():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo", action="store_true", help="Use marked synthetic example")
    source.add_argument("--input", type=Path, help="UTF-8 CSV. See references/f01.md")
    p.add_argument("--models", nargs=3, metavar=("A", "B", "C"))
    p.add_argument("--metric", help="Short metric name including sign convention and units")
    p.add_argument("--map-palette", default="P01", help="Diverging colour scale ID")
    p.add_argument("--compare-palette", default="P02", help="Three-category colour set ID")
    p.add_argument("--limit", type=float, help="Symmetric scale limit; default rounds up")
    p.add_argument("--view", choices=["grid", "map", "compare", "both"], default="both",
                   help="both = grid + compare, or draft map + compare with --map-info")
    p.add_argument("--map-info", type=Path, help="Verified official base map metadata. See references/maps.md.")
    p.add_argument("--width-mm", type=float, default=180)
    p.add_argument("--fade", type=float, default=.43, help="Inner white overlay opacity")
    p.add_argument("--formats", nargs="+", choices=["png", "svg", "pdf"], default=["png", "svg", "pdf"])
    p.add_argument("--dpi", type=int, default=300, help="Raster export resolution (default: 300 dpi)")
    p.add_argument("--out", type=Path, required=True, help="Output directory outside the skill")
    args = p.parse_args()
    if args.view == "map" and not args.map_info:
        p.error("Map blocked. Supply verified official map metadata via --map-info, or use --view grid.")
    if args.map_info and (args.view not in ("map", "both") or args.demo):
        p.error("--map-info needs --input with positions measured on the verified map and --view map or both.")
    if args.demo:
        args.input = ASSETS / "example.csv"
        args.metric = args.metric or "O₃ bias (model − observation, ppbv)"
        args.models = args.models or ["Model A", "Model B", "Model C"]
    elif not args.metric or not args.models:
        p.error("For your CSV, specify --metric including units and --models A B C.")
    if args.input.resolve() == (ASSETS / "example.csv").resolve() and not args.demo:
        p.error("Use --demo for the synthetic example.")
    args.models = [m.strip() for m in args.models]
    if len(set(args.models)) != 3 or not all(args.models) or not args.metric.strip():
        p.error("Provide distinct nonempty model names and a metric.")
    if args.limit is not None and not (math.isfinite(args.limit) and args.limit > 0):
        p.error("--limit must be finite and positive.")
    if not (0 <= args.fade < 1 and 60 <= args.width_mm <= 500 and 72 <= args.dpi <= 1200):
        p.error("Expected 0 ≤ fade < 1, 60–500 mm width, 72–1200 dpi.")
    if Path(__file__).resolve().parents[1] in [args.out.resolve(), *args.out.resolve().parents]:
        p.error("Choose a project output directory outside the skill.")
    for code, kind in [(args.map_palette, "diverging"), (args.compare_palette, "categorical")]:
        entry = PALETTES.get(code)
        if not entry or entry.get("type") != kind:
            p.error(f"{code}: expected a {kind} palette from assets/palettes.json.")
        colors = entry["colors"]
        if (kind == "categorical" and len(colors) != 3) or (
            kind == "diverging" and (len(colors) < 3 or len(colors) % 2 != 1)
        ):
            p.error(f"{code}: F01 needs three categories or an odd number of diverging stops.")
        if not all(mpl.colors.is_color_like(c) for c in colors):
            p.error(f"{code}: invalid colour value.")
    return args


def load(a):
    required = {"region", "A", "B", "C"}
    if a.map_info:
        required |= {"x_px", "y_px"}
    rows, seen = [], set()
    with a.input.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        head = reader.fieldnames or []
        if not required <= set(head) or len(head) != len(set(head)):
            raise ValueError("Expected distinct headers including " + ", ".join(sorted(required)))
        for i, row in enumerate(reader, 2):
            name = (row["region"] or "").strip()
            key = name.replace("|", " ").casefold()
            if not name or key in seen or None in row:
                raise ValueError(f"Row {i}: check names, repeated regions or extra columns.")
            seen.add(key)
            def number(k):
                try:
                    v = float(row[k])
                    if not math.isfinite(v):
                        raise ValueError
                    return v
                except (TypeError, ValueError):
                    raise ValueError(f"Row {i} ({name}), {k}: missing or non-finite; do not substitute 0.") from None
            d = dict(name=name, values=[number(k) for k in "ABC"])
            if a.map_info:
                d.update(x_px=number("x_px"), y_px=number("y_px"), side=(row.get("label") or "top").strip())
                if not (d["x_px"] >= 0 and d["y_px"] >= 0 and
                        d["side"] in ("left", "right", "top", "bottom")):
                    raise ValueError(f"Row {i}: check display coordinates and label.")
            rows.append(d)
    if not rows:
        raise ValueError("No data rows.")
    peak = max(abs(v) for r in rows for v in r["values"])
    if a.limit is None:
        step = 10 ** math.floor(math.log10(peak)) if peak else 1
        a.limit = next(t * step for t in (1, 2, 2.5, 5, 7.5, 10) if t * step >= peak)
    if peak > a.limit:
        raise ValueError(f"Data reach {peak:g}. Increase --limit; clipping refused.")
    return rows


def configure(a):
    global PALETTE, SERIES
    PALETTE = LinearSegmentedColormap.from_list("signed", PALETTES[a.map_palette]["colors"], N=501)
    SERIES = list(zip(PALETTES[a.compare_palette]["colors"], ("o", "s", "^")))
    available = {f.name for f in font_manager.fontManager.ttflist}
    names = ["Arial", "Liberation Sans", "DejaVu Sans", "Hiragino Sans GB", "Noto Sans CJK SC",
             "Microsoft YaHei", "SimHei", "Arial Unicode MS", "WenQuanYi Zen Hei"]
    mpl.rcParams.update({"font.family": [f for f in names if f in available], "font.size": 7,
                         "svg.fonttype": "none", "svg.hashsalt": "f01", "pdf.fonttype": 42,
                         "text.color": INK, "axes.labelcolor": INK, "figure.facecolor": "white",
                         "savefig.facecolor": "white", "axes.unicode_minus": True, "text.parse_math": False})


def radius(v, limit):
    return R0 + DR * v / limit


def signed(v):
    return (f"{v:+.6g}" if v else "0").replace("-", "−")


def text(ax, x, y, s, size=7, ha="center", va="center", **kw):
    return ax.text(x, y, s, fontsize=size, ha=ha, va=va, linespacing=1.06, zorder=8, **kw)


def ray(ax, x, y, deg, r):
    theta = math.radians(deg)
    ax.plot([x, x + r * math.cos(theta)], [y, y + r * math.sin(theta)],
            lw=.62, color=INK, ls=(0, (1.75, 2.15)), zorder=4)


def layers(ax, x, y, radii, fade):
    for angle, i, j in ((90, 0, 1), (210, 0, 2), (330, 1, 2)):
        ray(ax, x, y, angle, max(R0, radii[i], radii[j]) + .85)
    ax.add_patch(Circle((x, y), R0, fc="white", ec="none", alpha=fade, zorder=5))
    ax.add_patch(Circle((x, y), R0, fc="none", ec=INK, lw=.68, zorder=6))


def glyph(ax, row, a):
    x, y = row["x"], row["y"]
    radii = [radius(v, a.limit) for v in row["values"]]
    objects = [Circle((x, y), R0, fc="white", ec="none", zorder=2)]
    for bounds, value, r in zip(SECTORS, row["values"], radii):
        objects.append(Wedge((x, y), r, *bounds, fc=PALETTE(.5 + .5 * value / a.limit),
                             ec="none", zorder=3))
    for obj in objects:
        ax.add_patch(obj)
    layers(ax, x, y, radii, a.fade)
    left, right, down = [max(R0, r) for r in radii]
    pos = {"top": (x, y + max(left, right) + 1.9, "center", "bottom"),
           "bottom": (x, y - down - 2, "center", "top"),
           "left": (x - left - 2.3, y, "right", "center"),
           "right": (x + right + 2.3, y, "left", "center")}
    tx, ty, ha, va = pos[row["side"]]
    if row.get("grid"):
        ty = y - 17.4
    t = text(ax, tx, ty, row["name"].replace("|", "\n"), ha=ha, va=va)
    t.set_bbox(dict(fc="white", ec="none", pad=.35, alpha=.93))
    return objects


def header(ax, a, top):
    # A direction key at the same zero radius and a signed colour scale.
    x, y = 156, top-16
    text(ax, 5, top-10, a.metric, 8.45, ha="left", weight="bold")
    text(ax, 5, top-22, "Black circle = zero" + ("    /    Illustrative data" if a.demo else ""),
         6.7, ha="left", color="#465160")
    layers(ax, x, y, [R0]*3, 0)
    for i, (dx, dy, ha) in enumerate([(-10, 3, "right"), (10, 3, "left"), (0, -11.5, "center")]):
        text(ax, x+dx, y+dy, a.models[i], 6.6, ha=ha)
    start, span = 211, 96
    for k in range(80):
        fc = PALETTE((k+.5)/80)
        if k < 40:
            fc = tuple(a.fade + (1-a.fade)*v for v in fc[:3])
        ax.add_patch(Rectangle((start + k*span/80, top-15), span/80+.05, 5, fc=fc, ec="none"))
    for k in range(5):
        xx = start+k*span/4
        ax.plot([xx]*2,[top-15, top-16.5],color=INK,lw=.45)
        text(ax, xx, top-21, signed((k-2)*a.limit/2), 6.45)
    ax.plot([5,311], [top-34]*2, color="#b6c1c8", lw=.55)


def grid_figure(a, rows):
    ncols = min(5, len(rows))
    nrows = math.ceil(len(rows)/ncols)
    top = 39 + nrows*53
    width = a.width_mm/25.4
    fig = plt.figure(figsize=(width, width*top/316), dpi=144)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0,316), ylim=(0,top), aspect="equal")
    ax.set_axis_off()
    objects = []
    for i,d in enumerate(rows):
        row, col = divmod(i,ncols)
        x = 158 + (col-(ncols-1)/2)*61.2
        y = top-55-row*53
        group = glyph(ax,dict(d, x=x, y=y, side="bottom", grid=True),a)
        objects.append((d["name"], group))
    for i in range(1,nrows):
        ax.plot([5,311], [top-34-i*53]*2, color="#d6dfe3", lw=.38)
    before = len(ax.texts)
    header(ax, a, top)
    return fig, ax, objects, before


def read_base(path):
    """Check source records and file identity. These checks cannot confer official approval."""
    import io
    from PIL import Image
    info = json.loads(path.read_text(encoding="utf-8"))
    fields = ("image", "title", "source_url", "review_no", "verified_on", "sha256", "protected_px")
    if not isinstance(info,dict) or not all(info.get(f) for f in fields):
        raise ValueError("Official map metadata incomplete. Read references/maps.md.")
    if not all(isinstance(info[f],str) and info[f].strip() for f in fields[:-1]):
        raise ValueError("Invalid map metadata.")
    link = urlparse(info["source_url"])
    host = link.hostname or ""
    if (link.scheme not in ("http","https") or link.username or link.password
        or (not host.endswith(".gov.cn") and host!="gov.cn")):
        raise ValueError("Source must be an official Chinese government URL.")
    if not re.fullmatch(r"[A-Za-z0-9一-龥]{1,12}\s*[（(]\d{4}[)）]\s*\d+\s*号",info["review_no"].strip()):
        raise ValueError("Provide the exact base-map review number, including year and 号.")
    from datetime import date
    date.fromisoformat(info["verified_on"])
    local = (path.parent/info["image"]).resolve()
    if local.suffix.lower() not in (".png",".jpg",".jpeg") or local.parent != path.resolve().parent:
        raise ValueError("Put the original PNG/JPEG in the manifest's directory.")
    raw = local.read_bytes()
    if hashlib.sha256(raw).hexdigest() != info["sha256"].lower():
        raise ValueError("Source map differs from verified bytes.")
    img = Image.open(io.BytesIO(raw))
    img.load()
    w,h = img.size
    zones = info["protected_px"]
    if not isinstance(zones,list) or len(zones)<2:
        raise ValueError("Mark protected geography and the review imprint separately.")
    for box in zones:
        if not isinstance(box,list) or len(box)!=4 or not all(isinstance(v,(float,int)) for v in box):
            raise ValueError("Invalid protected rectangle.")
        x0,y0,x1,y1=box
        if not (0<=x0<x1<=w and 0<=y0<y1<=h):
            raise ValueError("Protected area outside original image.")
    return info,img


def map_figure(a,rows):
    info,img = read_base(a.map_info)
    w,h = img.size
    scale = 306/w
    height = scale*h
    top = 54 + height
    width = a.width_mm/25.4
    fig = plt.figure(figsize=(width,width*top/316),dpi=144)
    ax=fig.add_axes([0,0,1,1])
    ax.set(xlim=(0,316),ylim=(0,top),aspect="equal")
    ax.set_axis_off()
    # Original extent, native aspect and orientation; no inferred map projection.
    ax.imshow(img,extent=(5,311,15,15+height),origin="upper",interpolation="none",zorder=0)
    objects=[]
    for row in rows:
        x,y = row["x_px"],row["y_px"]
        if not (0<=x<=w and 0<=y<=h):
            raise ValueError("Symbol position outside original image.")
        group=glyph(ax,dict(row,x=5+scale*x,y=15+height-scale*y),a)
        objects.append((row["name"],group))
    before=len(ax.texts)
    header(ax,a,top)
    text(ax,158,7.5,"DRAFT  /  Thematic overlay not reviewed     ·     Base map only: "+info["review_no"],6.4)
    fig.canvas.draw()
    protected=[]
    for x0,y0,x1,y1 in info["protected_px"]:
        protected.append(Bbox.from_extents(5+scale*x0,15+height-scale*y1,5+scale*x1,
                                          15+height-scale*y0).transformed(ax.transData))
    for (name,group),t in zip(objects,ax.texts[:before]):
        box=Bbox.union([o.get_window_extent() for o in group]+[t.get_window_extent()])
        pad=2*abs(ax.transData.transform((1,0))[0]-ax.transData.transform((0,0))[0])
        if any(box.padded(pad).overlaps(zone) for zone in protected):
            raise ValueError(f"Move {name}: it intersects a protected part of the map.")
    a.base_record = {k:info[k] for k in ("title","source_url","review_no","verified_on","sha256","protected_px")}
    a.base_record["status"]="Base map only. The composite is an unreviewed draft."
    return fig,ax,objects,before


def comparison(a, rows):
    # Three slightly offset marks per region, plus an aligned lookup column per model.
    n = len(rows)
    fig = plt.figure(figsize=(a.width_mm/25.4, (30 + n*7.5)/25.4), dpi=144)
    ax = fig.add_axes([.012, .015, .976, .97])
    ax.set(xlim=(0, 1), ylim=(-2.7, n + .95))
    ax.set_axis_off()
    def loc(v):
        return .443 + .177*v/a.limit
    text(ax, .007, n+.48, a.metric, 8.3, ha="left", weight="bold")
    if a.demo:
        text(ax, .987, n+.48, "Illustrative data", 6.7, ha="right", style="italic")
    for k in (-1, -.5, 0, .5, 1):
        x = loc(a.limit*k)
        ax.plot([x, x], [-.52, n-.48], color="#586270" if not k else "#d4dadd", lw=.65 if not k else .42)
        text(ax, x, -1.12, signed(a.limit*k), 6.7)
    for i, label in enumerate(a.models):
        color, marker = SERIES[i]
        x = .706 + .116*i
        text(ax, x, n-.08, label, 6.8, color=color, weight="bold")
        ax.plot(x, n-.43, marker=marker, color=color, ms=3.5)
    for j, d in enumerate(rows):
        y = n - 1 - j
        ax.plot([.007, .99], [y-.5]*2, lw=.36, color="#d7dfe1", zorder=0)
        text(ax, .007, y, d["name"].replace("|", "\n"), 7, ha="left")
        for i, v in enumerate(d["values"]):
            color, marker = SERIES[i]
            ax.plot(loc(v), y + (.228-i*.228), marker=marker, color=color, ms=3.5,
                    markeredgecolor="white", markeredgewidth=.35, zorder=3)
            text(ax, .706+.116*i, y, signed(v), 7, color=color)
    text(ax, .443, -1.98, "←   Negative                  Positive   →", 6.7)
    return fig, ax, [], 0


def inspect_layout(fig, ax, objects, before):
    fig.canvas.draw()
    alerts = []
    bounds = fig.bbox
    boxes = [(t.get_text().replace("\n", " "), t.get_window_extent()) for t in ax.texts]
    def inside(b):
        return bounds.contains(b.x0, b.y0) and bounds.contains(b.x1, b.y1)
    for name, box in boxes:
        if not inside(box):
            alerts.append(f"Text outside canvas: {name}")
    for (u, b), (v, c) in itertools.combinations(boxes, 2):
        if b.overlaps(c):
            alerts.append(f"Check labels: {u} / {v}")
    shapes = [(name, [o.get_path().transformed(o.get_transform()) for o in group])
              for name, group in objects]
    for name, paths in shapes:
        for p in paths:
            if not inside(p.get_extents()):
                alerts.append(f"Symbol outside canvas: {name}")
            for label, b in boxes:
                if p.intersects_bbox(b, filled=True):
                    alerts.append(f"Symbol / text: {name} / {label}")
    for (n1, group1), (n2, group2) in itertools.combinations(shapes, 2):
        if any(p.intersects_path(q, filled=True) for p in group1 for q in group2):
            alerts.append(f"Overlapping symbols: {n1} / {n2}")
    return sorted(set(alerts))


def main():
    args = settings()
    try:
        rows = load(args)
    except (ValueError, OSError) as e:
        raise SystemExit(f"Input error: {e}") from None
    configure(args)
    args.out.mkdir(exist_ok=True, parents=True)
    jobs = {"grid":grid_figure, "map":map_figure, "compare":comparison}
    views = [("map" if args.map_info else "grid"), "compare"] if args.view == "both" else [args.view]
    def filename(v):
        return "f01_map_draft" if v=="map" else "f01_"+v
    output = [args.out / f"{filename(v)}.{s}" for v in views for s in args.formats]
    report = args.out / "f01_run.json"
    if any(p.exists() for p in output + [report]):
        raise SystemExit("Output exists. Use a fresh --out directory to keep previous results.")
    alerts = []
    with warnings.catch_warnings(record=True) as logged:
        warnings.simplefilter("always")
        for view in views:
            try:
                fig, ax, obj, before = jobs[view](args, rows)
            except (ValueError, OSError) as e:
                raise SystemExit(f"Rendering blocked: {e}") from None
            alerts += [f"{view}: {e}" for e in inspect_layout(fig, ax, obj, before)]
            if view == "map" and (alerts or any("glyph" in str(w.message).lower() for w in logged)):
                raise SystemExit("Map blocked: resolve label conflicts and missing glyphs. "+" ".join(alerts))
            for fmt in args.formats:
                fig.savefig(args.out / f"{filename(view)}.{fmt}", dpi=args.dpi)
            plt.close(fig)
        alerts += sorted({str(w.message) for w in logged if "glyph" in str(w.message).lower()})
    data = dict(options={k: v for k, v in vars(args).items() if k not in ("input", "out", "map_info")},
                source=args.input.name, matplotlib=mpl.__version__, rows=rows, warnings=alerts,
                palettes={k: PALETTES[k]["colors"] for k in (args.map_palette, args.compare_palette)})
    report.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{len(rows)} regions, scale ±{args.limit:g}. Results in {args.out}")
    if alerts:
        print("Review draft before use:")
        print("\n".join(alerts[:20]))
    else:
        print("Automated layout checks passed. Inspect the render at final scale.")


if __name__ == "__main__":
    main()
