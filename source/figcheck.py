"""Find overlapping / overflowing text in every matplotlib figure.
python3 figcheck.py [prefix]  -> chk_fig/report.json + annotated PNGs of flagged figures"""
import os, sys, json, importlib, glob, traceback
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import figkit
from figkit import plt, REGISTRY, boost_text
import matplotlib
from matplotlib.text import Text
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle, Ellipse
from matplotlib.legend import Legend

OUTD = os.path.join(os.path.dirname(os.path.abspath(__file__)), "chk_fig")
os.makedirs(OUTD, exist_ok=True)
for m in sorted(glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), "figscripts", "f*.py"))):
    importlib.import_module("figscripts." + os.path.basename(m)[:-3])

only = sys.argv[1] if len(sys.argv) > 1 else ""


def inter(a, b):
    w = min(a.x1, b.x1) - max(a.x0, b.x0); h = min(a.y1, b.y1) - max(a.y0, b.y0)
    return w * h if w > 0 and h > 0 else 0.0


def area(a):
    return max(1e-6, a.width * a.height)


def shrink(b, px=1.5):
    from matplotlib.transforms import Bbox
    return Bbox.from_extents(b.x0 + px, b.y0 + px, b.x1 - px, b.y1 - px)


def analyze(f):
    f.canvas.draw(); r = f.canvas.get_renderer()
    hidden = set()
    for ax in f.axes:
        for axis in [getattr(ax, n) for n in ("xaxis", "yaxis", "zaxis") if hasattr(ax, n)]:
            try:
                drawn = {id(t) for t in axis._update_ticks()}
            except Exception:
                continue
            for tk in axis.get_major_ticks() + axis.get_minor_ticks():
                if id(tk) not in drawn:
                    hidden.add(id(tk.label1)); hidden.add(id(tk.label2))
    texts = []
    for t in f.findobj(Text):
        if id(t) in hidden:
            continue
        s = t.get_text().strip()
        if not t.get_visible() or not s or (t.get_alpha() is not None and t.get_alpha() < 0.05):
            continue
        try:
            e = t.get_window_extent(r)
        except Exception:
            continue
        if e.width < 1 or e.height < 1:
            continue
        texts.append((t, shrink(e, 1.2), s))
    leg = set()
    for L in f.findobj(Legend):
        leg.add(id(L.legendPatch))
    axpatches = {id(a.patch) for a in f.axes} | {id(f.patch)}
    patches = []
    for p in f.findobj(lambda o: isinstance(o, (FancyBboxPatch, Rectangle, Circle, Ellipse))):
        if id(p) in leg or id(p) in axpatches or not p.get_visible():
            continue
        try:
            e = p.get_window_extent(r)
        except Exception:
            continue
        if e.width < 4 or e.height < 4:
            continue
        patches.append((p, e))
    issues = []
    # text vs text
    for i in range(len(texts)):
        for j in range(i + 1, len(texts)):
            a, b = texts[i][1], texts[j][1]
            ov = inter(a, b)
            if ov > 0.12 * min(area(a), area(b)):
                issues.append(("text-text", texts[i][2][:40], texts[j][2][:40], (a, b)))
    # text overflowing the smallest patch that contains its centre
    for t, e, s in texts:
        cx, cy = (e.x0 + e.x1) / 2, (e.y0 + e.y1) / 2
        cont = [(area(pe), p, pe) for p, pe in patches if pe.x0 <= cx <= pe.x1 and pe.y0 <= cy <= pe.y1]
        if not cont:
            continue
        _, p, pe = min(cont, key=lambda z: z[0])
        if area(pe) < area(e) * 0.6:
            continue  # small marker/dot under a label, not a container
        over = max(pe.x0 - e.x0, e.x1 - pe.x1, pe.y0 - e.y0, e.y1 - pe.y1)
        if over > 2.5:
            issues.append(("overflow", s[:40], f"{over:.0f}px", (e, pe)))
    return issues


report, n = {}, 0
for name, run in REGISTRY.items():
    if only and not name.startswith(only):
        continue
    fn = run.__wrapped__
    try:
        res = fn()
    except Exception as ex:
        report[name] = [("error", repr(ex)[:120])]; plt.close("all"); continue
    if isinstance(res, str):
        plt.close("all"); continue
    f = res if res is not None else plt.gcf()
    boost_text(f)
    figkit.polish(f)
    n += 1
    try:
        iss = analyze(f)
    except Exception as ex:
        iss = [("error", repr(ex)[:120], "", None)]
    if iss:
        report[name] = [list(x[:3]) for x in iss]
        for x in iss:
            if x[3] is None:
                continue
            for bb, col in zip(x[3], ["red", "blue"]):
                f.add_artist(Rectangle((bb.x0, bb.y0), bb.width, bb.height, transform=None, fill=False, ec=col, lw=1.5, zorder=100))
        f.savefig(os.path.join(OUTD, name + ".png"), dpi=100)
    plt.close("all")
json.dump(report, open(os.path.join(OUTD, "report.json"), "w"), indent=0)
print("checked", n, "matplotlib figs; flagged", len(report))
for k, v in report.items():
    print(k, len(v), "|", "; ".join(f"{a}:{b}/{c}" for a, b, c in v[:4]))
