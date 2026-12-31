#!/usr/bin/env python3
"""F02. Paired log-log scatter with nested thresholds and linked category counts."""
import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
import warnings
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors, font_manager, ticker
from matplotlib.transforms import Bbox

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "assets" / "f02" / "example.csv"
KEYS = ("both_strict", "both_outer", "x_only", "y_only", "neither")
MARKS = ("o", "^", "s", "D")
INK = "#192027"
GREY = "#5A646C"


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--demo", action="store_true", help="Use marked synthetic data")
    g.add_argument("--input", type=Path, help="CSV columns id,x,y plus optional group,region,label")
    p.add_argument("--thresholds", type=float, nargs=2, metavar=("STRICT", "BROAD"))
    p.add_argument("--counts", choices=("cumulative", "exclusive"), default="cumulative",
                   help="Show broad total or just the disjoint outer band on the purple guide")
    p.add_argument("--x-name", help="Short name of the method on the x-axis")
    p.add_argument("--y-name", help="Short name of the method on the y-axis")
    p.add_argument("--metric", help="Shared quantity and units. Smaller values must qualify.")
    p.add_argument("--by", help="Display name for the optional region column")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--width-mm", type=float, default=180)
    p.add_argument("--palette", default="P03")
    p.add_argument("--dpi", type=int, default=300)
    p.add_argument("--formats", nargs="+", choices=["png","pdf","svg"], default=["png","pdf","svg"])
    p.add_argument("--no-bars", action="store_true", help="Omit right bar charts")
    p.add_argument("--no-labels", action="store_true", help="Keep labels in CSV only")
    a = p.parse_args()
    if a.demo:
        a.input = DEMO
        a.by = a.by or "height"
        a.x_name = a.x_name or "Method A"
        a.y_name = a.y_name or "Method B"
        a.metric = a.metric or "absolute wind speed error (m/s)"
        a.thresholds = a.thresholds or [.2, .6]
    elif a.input.resolve() == DEMO.resolve() or (a.input.is_file() and a.input.stat().st_size == DEMO.stat().st_size and a.input.read_bytes() == DEMO.read_bytes()):
        p.error("Use --demo for the supplied synthetic data.")
    a.by = a.by or "region"
    if not a.thresholds or not all(v and v.strip() for v in (a.x_name, a.y_name, a.metric)):
        p.error("Provide --x-name --y-name --metric and --thresholds STRICT BROAD.")
    if a.x_name.strip() == a.y_name.strip():
        p.error("Specify two distinct axis names.")
    if not 0 < a.thresholds[0] < a.thresholds[1] < math.inf:
        p.error("Expected 0 < STRICT < BROAD, both finite.")
    if not (72 <= a.dpi <= 1200 and 100 <= a.width_mm <= 350):
        p.error("Use 72 to 1200 dpi and a width of 100 to 350 mm.")
    if ROOT in (a.out.resolve(), *a.out.resolve().parents):
        p.error("Select an output folder outside the skill.")
    palette = json.loads((ROOT/"assets/palettes.json").read_text(encoding="utf-8")).get(a.palette, {})
    a.inks = palette.get("colors", [])
    if palette.get("type") != "categorical" or len(a.inks) != 5 or not all(map(colors.is_color_like, a.inks)):
        p.error("F02 needs a five-colour categorical palette in P03 order.")
    return a


def classify(x, y, strict, broad):
    if max(x,y) <= strict:
        return KEYS[0]
    if max(x,y) <= broad:
        return KEYS[1]
    if x <= broad:
        return KEYS[2]
    if y <= broad:
        return KEYS[3]
    return KEYS[4]


def read_rows(a):
    rows, seen = [], set()
    with a.input.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        head = reader.fieldnames or []
        if len(set(head)) != len(head) or not {"id","x","y"} <= set(head):
            raise ValueError("CSV needs unique column headers and id,x,y.")
        for i, row in enumerate(reader, 2):
            if None in row:
                raise ValueError(f"Line {i}: too many fields.")
            d = {k:(row.get(k) or "").strip() for k in ("id","x","y","group","region","label")}
            if not d["id"] or d["id"] in seen:
                raise ValueError(f"Line {i}: missing or repeated id.")
            seen.add(d["id"])
            for k in ("x","y"):
                try:
                    v = float(d[k])
                    if not math.isfinite(v) or v <= 0:
                        raise ValueError
                except ValueError:
                    raise ValueError(f"Line {i}, {k}: log axes need a finite positive number. Check zeros, missing and censored values.") from None
                d[k] = v
            d["zone"] = classify(d["x"], d["y"], *a.thresholds)
            rows.append(d)
    if not rows:
        raise ValueError("CSV contains no pairs.")
    for k in ("group", "region"):
        if any(d[k] for d in rows) and not all(d[k] for d in rows):
            raise ValueError(f"Some {k} values are missing. Supply each value or omit the column.")
    if len({d["group"] for d in rows}) > len(MARKS):
        raise ValueError("Use up to four shape groups. Split more groups into panels.")
    return rows


def summarize(rows, *, keep_order=False):
    n = len(rows)
    z = Counter(d["zone"] for d in rows)
    joint = z[KEYS[0]] + z[KEYS[1]]
    assert joint + z[KEYS[2]] + z[KEYS[3]] + z[KEYS[4]] == n
    parts = {k:z[k] for k in KEYS}
    categories = Counter(d["region"] for d in rows)
    bars = {}
    if rows[0]["region"]:
        by = {key:Counter(d["region"] for d in rows if d["zone"]==key) for key in KEYS[2:4]}
        order = list(categories) if keep_order else sorted(categories, key=lambda c:(-sum(t[c] for t in by.values()), c))
        for key, sub in by.items():
            bars[key] = {k:sub[k] for k in order}
            assert sum(sub.values()) == z[key]
    return dict(n=n, groups=dict(Counter(d["group"] or "All pairs" for d in rows)),
                exclusive=parts, cumulative={"strict":z[KEYS[0]],"broad":joint},
                percent={k:100*v/n for k,v in {**parts,"both_broad":joint}.items()},
                bars=bars)


def configure():
    installed = {f.name for f in font_manager.fontManager.ttflist}
    preferred = ["Arial", "Liberation Sans", "DejaVu Sans", "Hiragino Sans GB",
                 "Noto Sans CJK SC","Microsoft YaHei","SimHei","Arial Unicode MS"]
    mpl.rcParams.update({"font.family":[f for f in preferred if f in installed],
        "font.size":8.2,"svg.fonttype":"none","svg.hashsalt":"f02","pdf.fonttype":42,
        "text.color":INK,"axes.edgecolor":INK,"axes.labelcolor":INK,"axes.linewidth":.75,
        "xtick.color":INK,"ytick.color":INK,"text.parse_math":False,
        "figure.facecolor":"white","savefig.facecolor":"white"})


def limits(rows, thresholds):
    u = [math.log10(v) for v in [*thresholds, *(d[k] for d in rows for k in ("x","y"))]]
    left, right = math.floor(min(u)), math.ceil(max(u))
    if right <= left:
        right = left+1
    if right-left > 14 or left < -300 or right > 300:
        raise ValueError("Check units and range. F02 is designed for up to 14 decades.")
    return 10.**(left-.10), 10.**(right+.08)


def short(v):
    return f"{v:g}".replace("e-","e−")


def side(fig, a, stats, notes):
    """Disjoint counts in the key. Both bar charts keep the same order and limits."""
    t1,t2 = map(short,a.thresholds)
    key = fig.add_axes([.762,.607,.218,.313])
    key.set_axis_off()
    key.set(xlim=(0,1),ylim=(0,1))
    key.text(0,1,"Pair classes",va="top",fontsize=9.0,weight="bold")
    key.text(.993,1,"n",ha="right",va="top",fontsize=8.4,style="italic")
    key.plot([0,1],[.885]*2,lw=.5,color="#bac3c9")
    caption = [f"Both ≤ {t1}", f"{t1} < max ≤ {t2}", f"{a.x_name} only", f"{a.y_name} only", "Neither"]
    for j,(k,label,c) in enumerate(zip(KEYS,caption,a.inks)):
        y = .793-j*.142
        key.scatter([.043],[y],s=25,marker="s",fc=c,ec="none",alpha=.9)
        key.text(.126,y,label,fontsize=7.45,va="center")
        key.text(.993,y,f'{stats["exclusive"][k]:,}',fontsize=7.55,ha="right",va="center")
    key.plot([0,1],[.137]*2,lw=.5,color="#bac3c9")
    key.text(0,.049, f"Broad cutoff = {t2}",fontsize=7.4,color=GREY,va="center")
    if not stats["bars"] or a.no_bars:
        return
    categories = list(stats["bars"]["x_only"])
    if len(categories)>6:
        notes.append("Bar charts show the top six categories by combined one-axis counts. JSON retains all.")
    names=categories[:6]
    high=max(1,max(max(v.values()) for v in stats["bars"].values()))
    for j,(keyname,yy) in enumerate([("x_only",.357),("y_only",.103)]):
        c=a.inks[j+2]
        title = f"{[a.x_name,a.y_name][j]} only"
        extra = " · Top 6" if len(categories)>6 else ""
        fig.text(.762,yy+.189,title+extra,fontsize=8.15,weight="bold",color=INK)
        values = [stats["bars"][keyname][k] for k in names]
        ax = fig.add_axes([.838,yy,.142,.158])
        ypos = np.arange(len(names))
        ax.barh(ypos,values,height=.56,facecolor=colors.to_rgba(c,.23),edgecolor=c,linewidth=.7)
        ax.set(xlim=(0,high*1.47),ylim=(len(names)-.45,-.55))
        ax.set_yticks(ypos,names,fontsize=7.05)
        ax.set_xticks([])
        ax.tick_params(left=False,pad=2.5)
        ax.spines[["right","top","bottom"]].set_visible(False)
        ax.spines["left"].set_color("#71808c")
        for y,v in zip(ypos,values):
            ax.text(v+high*.055,y,f"{v:,}",fontsize=6.9,va="center",color=INK)
    fig.text(.762,.044,"Counts by "+a.by,fontsize=7.25,color=GREY)


def annotate(ax,rows,inks,avoid,notes):
    """Choose label positions in display space to handle logarithmic axes."""
    fig=ax.figure
    canvas=fig.canvas
    canvas.draw()
    renderer=canvas.get_renderer()
    scale=fig.dpi/72
    blocks=[t.get_window_extent(renderer).padded(2.8*scale) for t in avoid]
    positions=ax.transData.transform([(r["x"],r["y"]) for r in rows])
    highlights=[i for i,d in enumerate(rows) if d["label"]]
    frame=ax.bbox.padded(-3*scale)
    accepted=[]
    for idx in highlights:
        d=rows[idx]
        c=inks[KEYS.index(d["zone"])]
        dark=tuple(.74*v for v in colors.to_rgb(c))
        ink=np.array(colors.to_rgb(c))
        label=d["label"].replace("|","\n")
        t=ax.annotate(label,(d["x"],d["y"]),xytext=(10,10),textcoords="offset points",
            fontsize=7.3,ha="center",va="center",color=dark,weight="medium",zorder=12,
            bbox=dict(boxstyle="round,pad=0.23",fc=(1,1,1,.95),ec=(*ink,.65),lw=.72),
            arrowprops=dict(arrowstyle="-",color="#4b5257",lw=.72,shrinkA=0,shrinkB=3.3))
        t.update_positions(renderer)
        extent=t.get_bbox_patch()
        t.update_bbox_position_size(renderer)
        w,h=extent.get_window_extent(renderer).size
        choices=[]
        for k,(cx,cy) in enumerate([(0,1),(-1,1),(1,1),(-1,0),(1,0),(0,-1),(-1,-1),(1,-1)]):
            for distance in (10,20,34,48):
                shift=np.array([cx*(w/2+distance*scale),cy*(h/2+distance*scale)])
                x,y=positions[idx]+shift
                b=Bbox.from_bounds(x-w/2,y-h/2,w,h).padded(2*scale)
                if not all(frame.contains(*corner) for corner in b.get_points()):continue
                if any(b.overlaps(bb) for bb in blocks):continue
                covers=(positions[:,0] >= b.x0-2*scale) & (positions[:,0] <= b.x1+2*scale) & (
                        positions[:,1] >= b.y0-2*scale) & (positions[:,1] <= b.y1+2*scale)
                if np.any(covers[highlights]):continue
                walk=positions[idx]+np.linspace(.1,.88,12)[:,None]*shift
                if any(any(bb.contains(*point) for point in walk) for bb in blocks):continue
                score=12*covers.sum()+np.linalg.norm(shift)/scale*.13+k*.14
                choices.append((score,shift,b))
        if not choices:
            t.remove()
            notes.append(f"Label for {d['id']} cannot fit; shorten it or reduce labels. See CSV.")
            continue
        _,shift,b=min(choices,key=lambda z:z[0])
        t.set_position(tuple(shift/scale))
        blocks.append(b)
        accepted.append(d["id"])
    return accepted


def render(a, rows, stats, notes):
    w=a.width_mm/25.4
    fig=plt.figure(figsize=(w,w*.80),dpi=144)
    ax=fig.add_axes([.105,.126,.624,.78])
    lower, upper=limits(rows,a.thresholds)
    ax.set(xscale="log",yscale="log",xlim=(lower,upper),ylim=(lower,upper),aspect="equal")
    ax.spines[["right","top"]].set_visible(False)
    for axis in [ax.xaxis,ax.yaxis]:
        axis.set_major_locator(ticker.LogLocator(10,numticks=10))
        axis.set_major_formatter(ticker.FuncFormatter(lambda v,_:short(v)))
        axis.set_minor_locator(ticker.LogLocator(10,subs=np.arange(2,10)*.1,numticks=18))
        axis.set_minor_formatter(ticker.NullFormatter())
    ax.tick_params(which="major",length=5,width=.77,direction="out",labelsize=8.3,pad=4)
    ax.tick_params(which="minor",length=2.45,width=.56,direction="out")
    ax.set_xlabel(a.x_name+" · "+a.metric,fontsize=9.9,labelpad=7)
    ax.set_ylabel(a.y_name+" · "+a.metric,fontsize=9.9,labelpad=7)
    ax.plot([lower,upper],[lower,upper],ls=(0,(3.8,2.8)),color="#80858B",lw=.95,zorder=1)
    ratio=ax.text(.727,.97,"1:1",transform=ax.transAxes,fontsize=7.7,color=GREY,ha="left",va="center",
            bbox=dict(fc="white",ec="none",pad=.5))
    ax.plot([.654,.713],[.97,.97],transform=ax.transAxes,ls=(0,(3.8,2.8)),color="#80858B",lw=.95,zorder=5)
    groups=list(stats["groups"])
    factor=np.clip((1250/len(rows))**.20,.6,1.18)
    bygroup={g:i for i,g in enumerate(groups)}
    for z in (4,3,2,1,0):
        color=a.inks[z]
        for g,marker in reversed(list(zip(groups,MARKS))):
            subset=[d for d in rows if d["zone"]==KEYS[z] and (d["group"] or "All pairs")==g]
            if not subset:continue
            alpha=(.32 if z==4 else .59)*(1 if marker=="o" else .78)
            if len(rows)>3500:alpha*=.75
            ax.scatter([d["x"] for d in subset],[d["y"] for d in subset],marker=marker,
                       s=(35 if marker=="o" else 31)*factor**2,
                       fc=colors.to_rgba(color,alpha),ec=colors.to_rgba("#18232d",.44),
                       linewidths=.29,zorder=2+(4-z)*.25)
    avoid=[ratio]
    # Keep the shape key clear of threshold labels, even on short logarithmic ranges.
    guides=[math.log(v/lower)/math.log(upper/lower) for v in a.thresholds]
    anchor = .958
    for _ in range(10):
        if all(abs(anchor-.058*i-v)>.078 for i in range(len(groups)) for v in guides):
            break
        anchor-=.06
    for i,(g,marker) in enumerate(zip(groups,MARKS)):
        y=anchor-.058*i
        ax.scatter([.038],[y],s=35,transform=ax.transAxes,marker=marker,
            fc="#c4c8ca",ec="#6b7175",lw=.32,zorder=6)
        avoid.append(ax.text(.07,y,f'{g}  (n = {stats["groups"][g]:,})',transform=ax.transAxes,
                 va="center",fontsize=8.05,zorder=7,bbox=dict(fc="white",ec="none",alpha=.88,pad=1)))
    for i,v in enumerate(a.thresholds):
        c=a.inks[i]
        count=stats["cumulative"][("strict","broad")[i]]
        label=f"Both ≤ {short(v)}"
        if i==1 and a.counts=="exclusive":
            count=stats["exclusive"]["both_outer"]
            label=f"{short(a.thresholds[0])} < max ≤ {short(v)}"
        ax.plot([lower,v,v],[v,v,lower],color=c,ls=(0,(4,2.1)),lw=1.05,zorder=4)
        desc=f"{label}   {100*count/len(rows):.2f}%  (n = {count:,})"
        position=ax.transAxes.inverted().transform(ax.transData.transform((v,v)))[1]
        # Keep borderline labels readable when thresholds nearly coincide.
        dy=-6 if position>.91 else 4
        if guides[1]-guides[0]<.093:
            dy=(-6,4)[i]
            if guides[0]<.055:
                dy=(4,17)[i]
            elif guides[1]>.94:
                dy=(-19,-6)[i]
        tag=ax.annotate(desc,xy=(.019,v),xycoords=("axes fraction","data"),xytext=(0,dy),
                     textcoords="offset points",va="bottom" if dy>0 else "top",fontsize=7.45,
                     color=tuple(.87*t for t in colors.to_rgb(c)),zorder=8,
                     bbox=dict(fc="white",alpha=.88,ec="none",pad=.75))
        avoid.append(tag)
    if not a.no_labels:
        for d in rows:
            if d["label"]:
                c=a.inks[KEYS.index(d["zone"])]
                ax.scatter([d["x"]],[d["y"]],marker=MARKS[bygroup[d["group"] or "All pairs"]],
                           s=41,fc=c,ec=INK,lw=.53,zorder=9)
        stats["shown_labels"]=annotate(ax,rows,a.inks,avoid,notes)
    else:stats["shown_labels"]=[]
    side(fig,a,stats,notes)
    fig.text(.105,.957,f"Paired observations   n = {len(rows):,}",fontsize=8.7,weight="bold",va="center")
    if a.demo:
        fig.text(.729,.957,"Illustrative data",fontsize=7.8,color=GREY,style="italic",ha="right",va="center")
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    boxes=[]
    # Axis locators can retain invisible tick labels several decades outside the limits.
    visible_ticks = []
    for panel in fig.axes:
        if not panel.axison:
            continue
        for axis in (panel.xaxis,panel.yaxis):
            lo,hi = sorted(axis.get_view_interval())
            for tick in axis.get_major_ticks():
                if lo <= tick.get_loc() <= hi:
                    visible_ticks.extend((tick.label1,tick.label2))
            visible_ticks.append(axis.label)
    for artist in [*fig.texts,*visible_ticks,*(t for panel in fig.axes for t in panel.texts)]:
        if not artist.get_visible() or not artist.get_text() or artist.get_text().isspace():continue
        if isinstance(artist,mpl.text.Annotation) and artist.arrow_patch is not None:
            bb=artist.get_bbox_patch().get_window_extent(renderer)
        else:
            bb=artist.get_window_extent(renderer)
        if bb.width<=0 or bb.height<=0:continue
        if not all(fig.bbox.contains(*c) for c in bb.get_points()):
            notes.append("Text outside canvas: "+artist.get_text())
        for text,prev in boxes:
            if prev.overlaps(bb):notes.append("Check label positions: "+text+" / "+artist.get_text())
        boxes.append((artist.get_text(),bb))
    return fig


def main():
    a=arguments()
    configure()
    try:
        rows=read_rows(a)
        stats=summarize(rows, keep_order=a.demo)  # Demo heights follow their order in the CSV.
        notes=[]
        a.out.mkdir(exist_ok=True,parents=True)
        outputs=[a.out/("f02_scatter."+ext) for ext in set(a.formats)]
        report=a.out/"f02_run.json"
        audit=a.out/"f02_pairs.csv"
        if any(p.exists() for p in outputs+[report,audit]):
            raise ValueError("Use a fresh output path to avoid replacing previous results.")
        with warnings.catch_warnings(record=True) as messages:
            warnings.simplefilter("always")
            fig=render(a,rows,stats,notes)
            for path in outputs:
                fig.savefig(path,dpi=a.dpi)
            plt.close(fig)
            notes.extend(str(w.message) for w in messages if "glyph" in str(w.message).lower())
        with audit.open("w",encoding="utf-8-sig",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        stats.update(source=a.input.name,options={k:v for k,v in vars(a).items() if k not in ("out","input")},
                     warnings=sorted(set(notes)),matplotlib=mpl.__version__)
        report.write_text(json.dumps(stats,ensure_ascii=False,indent=2),encoding="utf-8")
        print(f"{len(rows)} pairs. Exclusive counts {stats['exclusive']}. Joint counts {stats['cumulative']}.")
        for warning in stats["warnings"][:10]:print("Review:",warning)
    except (OSError,ValueError) as error:
        raise SystemExit(str(error)) from None


if __name__=="__main__":
    main()
