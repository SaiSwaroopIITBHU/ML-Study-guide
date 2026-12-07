"""Shared figure toolkit: consistent, friendly style for every diagram in the book."""
import os, glob, subprocess, functools
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch, Rectangle, Polygon, Ellipse

for f in glob.glob(os.path.expanduser("~/.fonts/*.ttf")):
    fm.fontManager.addfont(f)

# ---- palette -------------------------------------------------------------
NAVY = "#1D3557"; CORAL = "#FF6B6B"; TEAL = "#2EC4B6"; SUN = "#FFB703"
PURPLE = "#7B61FF"; GREEN = "#43AA8B"; PINK = "#F72585"; SKY = "#4EA8DE"
GREY = "#8D99AE"; LIGHT = "#EEF2F7"; CREAM = "#FFF8E7"; INK = "#22223B"
SOFT = {CORAL: "#FFE3E3", TEAL: "#D7F5F2", SUN: "#FFF1CC", PURPLE: "#E8E3FF",
        GREEN: "#DDF2EA", SKY: "#DCEEFB", NAVY: "#DDE3EC", PINK: "#FDDDEB", GREY: "#EEF0F4"}
CYCLE = [SKY, CORAL, TEAL, SUN, PURPLE, GREEN, PINK, NAVY]

plt.rcParams.update({
    "font.family": ["Nunito", "DejaVu Sans"], "font.size": 11, "axes.titlesize": 12.5,
    "axes.titleweight": "bold", "axes.labelsize": 11, "axes.edgecolor": "#5C677D",
    "axes.linewidth": 1.0, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#E3E8EF", "grid.linewidth": 0.8,
    "axes.prop_cycle": matplotlib.cycler(color=CYCLE), "lines.linewidth": 2.4,
    "xtick.color": "#4A4E69", "ytick.color": "#4A4E69", "legend.frameon": False,
    "svg.fonttype": "path", "mathtext.fontset": "dejavusans", "figure.dpi": 100,
    "axes.titlepad": 10, "legend.fontsize": 10,
    # legends get a soft white card so curves running under them stay readable
    "legend.frameon": True, "legend.framealpha": 0.92, "legend.facecolor": "white",
    "legend.edgecolor": "#E3E8EF", "legend.fancybox": True, "legend.borderpad": 0.45,
})

OUT = os.path.join(os.path.dirname(__file__), "figs")
os.makedirs(OUT, exist_ok=True)
REGISTRY = {}


def fig(name):
    """Decorator registering a figure-building function under a name."""
    def deco(fn):
        @functools.wraps(fn)
        def run():
            path = os.path.join(OUT, name + ".svg")
            res = fn()
            if isinstance(res, str):  # graphviz source
                gv(res, path)
            else:
                f = res if res is not None else plt.gcf()
                boost_text(f)
                polish(f)
                f.savefig(path, bbox_inches="tight", pad_inches=0.08, transparent=True)
                plt.close("all")
            return path
        REGISTRY[name] = run
        return run
    return deco


def boost_text(f, target=6.0):
    """Figures are shown ~5.4in wide; enlarge text on wide figures so it stays readable."""
    w = f.get_size_inches()[0]
    k = min(1.4, max(1.0, (w / target) ** 0.55))
    if k <= 1.01:
        return
    for t in f.findobj(matplotlib.text.Text):
        t.set_fontsize(t.get_fontsize() * k)


import textwrap
import matplotlib.patheffects as pe
from matplotlib.text import Text as _Text
from matplotlib.legend import Legend as _Legend


def _hidden_ticklabels(f):
    hidden, ticklabels = set(), set()
    for ax in f.axes:
        for axis in [getattr(ax, n) for n in ("xaxis", "yaxis", "zaxis") if hasattr(ax, n)]:
            try:
                drawn = {id(t) for t in axis._update_ticks()}
            except Exception:
                drawn = set()
            for tk in axis.get_major_ticks() + axis.get_minor_ticks():
                ticklabels.add(id(tk.label1)); ticklabels.add(id(tk.label2))
                if id(tk) not in drawn:
                    hidden.add(id(tk.label1)); hidden.add(id(tk.label2))
    return hidden, ticklabels


def _containers(f, r):
    leg = {id(L.legendPatch) for L in f.findobj(_Legend)}
    skip = {id(a.patch) for a in f.axes} | {id(f.patch)} | leg
    out = []
    for p in f.findobj(lambda o: isinstance(o, (FancyBboxPatch, Rectangle, Circle, Ellipse))):
        if id(p) in skip or not p.get_visible():
            continue
        try:
            e = p.get_window_extent(r)
        except Exception:
            continue
        if e.width >= 6 and e.height >= 6:
            out.append((p, e))
    return out


def _owner(e, boxes):
    cx, cy = (e.x0 + e.x1) / 2, (e.y0 + e.y1) / 2
    cand = [(be.width * be.height, p, be) for p, be in boxes if be.x0 <= cx <= be.x1 and be.y0 <= cy <= be.y1]
    if not cand:
        return None
    a, p, be = min(cand, key=lambda z: z[0])
    if a < e.width * e.height * 0.6:
        return None
    return p, be


def fit_texts(f, pad=4.0, min_scale=0.72):
    """Make every label that sits in a box fit inside it: re-wrap first, then shrink a little."""
    f.canvas.draw(); r = f.canvas.get_renderer()
    hidden, tl = _hidden_ticklabels(f)
    boxes = _containers(f, r)
    owned = []
    for t in f.findobj(_Text):
        s = t.get_text()
        if (not s.strip() or not t.get_visible() or id(t) in tl or "$" in s or t.get_rotation() not in (0, 0.0)
                or isinstance(t.axes, type(None)) and t.figure is None):
            continue
        try:
            e = t.get_window_extent(r)
        except Exception:
            continue
        own = _owner(e, boxes)
        if own is None:
            continue
        p, be = own
        # text extents include line leading, so let the block use the full box height
        aw, ah = be.width - 2 * pad, be.height + 2
        owned.append((t, t.get_fontsize(), (round(be.width / 6), round(be.height / 6))))
        if aw <= 0 or ah <= 0 or (e.width <= aw and e.height <= ah):
            continue
        orig, fs0 = s, t.get_fontsize()

        def fits():
            ee = t.get_window_extent(r)
            return ee.width <= aw and ee.height <= ah, ee
        done = False
        words = orig.replace("\n", " ").split()
        if e.width > aw and len(words) > 1:
            n = max(len(l) for l in orig.split("\n"))
            for width in range(n - 1, 5, -1):
                cand = "\n".join(textwrap.fill(l, width, break_long_words=False) if l.strip() else l for l in orig.split("\n"))
                if cand.count("\n") > 5:
                    break
                t.set_text(cand)
                ok, ee = fits()
                if ok:
                    done = True; break
                if ee.width <= aw:  # width fine, height too big: stop wrapping further
                    break
            if not done:
                t.set_text(orig)
        k = 1.0
        while not done and k > min_scale:
            k -= 0.04
            t.set_fontsize(fs0 * k)
            ok, _ = fits()
            if ok:
                done = True
        if not done:  # last try: wrap at the smaller size
            for width in range(max(len(l) for l in orig.split("\n")) - 1, 5, -1):
                if len(words) < 2:
                    break
                t.set_text("\n".join(textwrap.fill(l, width, break_long_words=False) if l.strip() else l for l in orig.split("\n")))
                ok, ee = fits()
                if ok:
                    done = True; break
            if not done:
                t.set_text(orig)
    # keep sibling boxes consistent: same original size -> same final size
    groups = {}
    for t, fs0, size in owned:  # siblings = same font size AND same-sized box
        groups.setdefault((round(fs0, 2), size), []).append((t, fs0))
    for fs0, items in groups.items():
        k = min(t.get_fontsize() / f0 for t, f0 in items)
        if 0.84 <= k < 0.999:  # only harmonise small differences; never drag every sibling down a lot
            for t, f0 in items:
                t.set_fontsize(f0 * k)


def halo(f):
    """White outline on free-floating labels inside plots so lines and points don't cut through them."""
    f.canvas.draw(); r = f.canvas.get_renderer()
    hidden, tl = _hidden_ticklabels(f)
    boxes = _containers(f, r)
    legend_texts = {id(x) for L in f.findobj(_Legend) for x in L.get_texts()} | {id(L.get_title()) for L in f.findobj(_Legend)}
    for ax in f.axes:
        if ax.images or any(type(c).__name__ == "QuadMesh" for c in ax.collections):
            continue  # heatmaps: labels sit on cells on purpose
        special = {id(ax.title), id(ax._left_title), id(ax._right_title), id(ax.xaxis.label), id(ax.yaxis.label)}
        for t in ax.texts:
            if id(t) in tl or id(t) in special or id(t) in legend_texts or t.get_bbox_patch() is not None:
                continue
            if not t.get_text().strip() or t.get_path_effects():
                continue
            rgb = matplotlib.colors.to_rgb(t.get_color())
            if min(rgb) > 0.85:  # white text sits on a coloured fill already
                continue
            e = t.get_window_extent(r)
            if _owner(e, boxes) is not None:
                continue
            t.set_path_effects([pe.withStroke(linewidth=3.2, foreground="white", alpha=0.9)])


def polish(f):
    try:
        fit_texts(f)
    except Exception as ex:
        print("  fit_texts failed:", repr(ex)[:80])
    try:
        halo(f)
    except Exception as ex:
        print("  halo failed:", repr(ex)[:80])


def build_all(only=None):
    for n, f in REGISTRY.items():
        if only and not n.startswith(only):
            continue
        if os.path.exists(os.path.join(OUT, n + ".svg")) and os.environ.get("FORCE") != "1":
            continue
        try:
            f()
        except Exception as e:  # keep going, report
            print("FIG FAIL", n, repr(e))
            plt.close("all")


# ---- graphviz -------------------------------------------------------------
GV_HEAD = '''graph [fontname="Nunito" bgcolor="transparent" pad="0.15" nodesep="0.35" ranksep="0.45"];
node [fontname="Nunito" shape=box style="rounded,filled" fillcolor="#DCEEFB" color="#1D3557" penwidth=1.4 fontsize=15 margin="0.2,0.1"];
edge [fontname="Nunito" color="#1D3557" penwidth=1.3 fontsize=13 arrowsize=0.8];
'''


def gv(src, path):
    src = src.strip()
    kind = "digraph" if src.startswith("digraph") or "->" in src else "graph"
    if not (src.startswith("digraph") or src.startswith("graph")):
        src = f"{kind} G {{\n{GV_HEAD}\n{src}\n}}"
    else:
        i = src.index("{") + 1
        src = src[:i] + "\n" + GV_HEAD + src[i:]
    r = subprocess.run(["dot", "-Tsvg:cairo", "-o", path], input=src.encode(), capture_output=True)
    if r.returncode:
        raise RuntimeError(r.stderr.decode()[:400])


# ---- drawing helpers ------------------------------------------------------
def canvas(w=8, h=4, xlim=(0, 10), ylim=(0, 5)):
    f, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(*xlim); ax.set_ylim(*ylim); ax.axis("off"); ax.set_aspect("auto")
    return f, ax


def box(ax, x, y, w, h, text="", color=SKY, fc=None, fs=11, tc=INK, weight="normal",
        r=0.12, lw=1.6, ls="-", alpha=1, ha="center", family=None, z=2):
    fc = fc or SOFT.get(color, "#FFFFFF")
    p = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                       fc=fc, ec=color, lw=lw, ls=ls, alpha=alpha, zorder=z)
    ax.add_patch(p)
    if text:
        tx = x + w / 2 if ha == "center" else x + 0.12
        ax.text(tx, y + h / 2, text, ha=ha, va="center", fontsize=fs, color=tc,
                weight=weight, zorder=z + 1, family=family or ["Nunito", "DejaVu Sans"], linespacing=1.25)
    return (x, y, w, h)


def arrow(ax, p1, p2, color=NAVY, lw=1.6, style="-|>", ms=14, rad=0.0, ls="-", z=1, text=None,
          fs=9.5, tcolor=None, toff=(0, 0.15)):
    a = FancyArrowPatch(p1, p2, arrowstyle=style, mutation_scale=ms, color=color, lw=lw,
                        connectionstyle=f"arc3,rad={rad}", linestyle=ls, zorder=z,
                        shrinkA=2, shrinkB=2)
    ax.add_patch(a)
    if text:
        mx, my = (p1[0] + p2[0]) / 2 + toff[0], (p1[1] + p2[1]) / 2 + toff[1]
        ax.text(mx, my, text, ha="center", va="center", fontsize=fs, color=tcolor or color,
                zorder=z + 2, bbox=dict(fc="white", ec="none", pad=1.0, alpha=0.85))
    return a


def label(ax, x, y, text, fs=10.5, color=INK, **kw):
    kw.setdefault("ha", "center"); kw.setdefault("va", "center")
    return ax.text(x, y, text, fontsize=fs, color=color, **kw)


def hand(ax, x, y, text, fs=13, color=CORAL, **kw):
    kw.setdefault("ha", "center"); kw.setdefault("va", "center")
    return ax.text(x, y, text, fontsize=fs, color=color, family=["Patrick Hand", "DejaVu Sans"], **kw)


def nn(ax, layers, x0=0.5, x1=9.5, y0=0.4, y1=4.6, colors=None, labels=None, r=0.22,
       edge_color="#9AA5B8", edge_alpha=0.6, layer_names=None, fs=9, node_text=None):
    """Draw a fully connected network. layers=[3,4,4,2]."""
    n = len(layers)
    xs = np.linspace(x0, x1, n)
    pos = []
    colors = colors or [SKY] + [PURPLE] * (n - 2) + [CORAL]
    for i, k in enumerate(layers):
        if k == 1:
            ys = [(y0 + y1) / 2]
        else:
            span = min(y1 - y0, (k - 1) * 0.85)
            mid = (y0 + y1) / 2
            ys = np.linspace(mid + span / 2, mid - span / 2, k)
        pos.append([(xs[i], y) for y in ys])
    for i in range(n - 1):
        for a in pos[i]:
            for b in pos[i + 1]:
                ax.plot([a[0], b[0]], [a[1], b[1]], color=edge_color, lw=0.9, alpha=edge_alpha, zorder=1)
    for i, layer in enumerate(pos):
        for j, (x, y) in enumerate(layer):
            c = colors[i]
            ax.add_patch(Circle((x, y), r, fc=SOFT.get(c, "white"), ec=c, lw=1.8, zorder=3))
            if node_text and node_text[i]:
                t = node_text[i][j] if j < len(node_text[i]) else ""
                ax.text(x, y, t, ha="center", va="center", fontsize=fs, zorder=4, color=INK)
        if layer_names:
            ax.text(xs[i], y0 - 0.35, layer_names[i], ha="center", va="top", fontsize=10, color=NAVY, weight="bold")
    return pos


def grid(ax, M, x, y, cell=0.5, cmap=None, fmt="{:g}", fs=9, color=SKY, hi=None, hicolor=CORAL,
         vmin=None, vmax=None, text=True, lw=1.0):
    """Draw a matrix of numbers as coloured cells. hi = set of (i,j) to highlight."""
    M = np.asarray(M)
    R, C = M.shape
    cm = plt.get_cmap(cmap) if cmap else None
    vmin = M.min() if vmin is None else vmin
    vmax = M.max() if vmax is None else vmax
    for i in range(R):
        for j in range(C):
            fc = SOFT.get(color, "white")
            if cm is not None:
                t = 0.5 if vmax == vmin else (M[i, j] - vmin) / (vmax - vmin)
                fc = cm(0.12 + 0.75 * t)
            ec = "#5C677D"
            if hi and (i, j) in hi:
                fc = SOFT.get(hicolor, "#FFE3E3"); ec = hicolor
            ax.add_patch(Rectangle((x + j * cell, y + (R - 1 - i) * cell), cell, cell, fc=fc, ec=ec, lw=lw, zorder=2))
            if text:
                v = M[i, j]
                ax.text(x + j * cell + cell / 2, y + (R - 1 - i) * cell + cell / 2, fmt.format(v),
                        ha="center", va="center", fontsize=fs, zorder=3, color=INK)
    return (x, y, C * cell, R * cell)


def scatter_blobs(n=60, centers=((0, 0), (3, 3)), std=0.8, seed=0):
    rng = np.random.default_rng(seed)
    X, y = [], []
    for k, c in enumerate(centers):
        X.append(rng.normal(c, std, size=(n, 2))); y += [k] * n
    return np.vstack(X), np.array(y)


def axes_clean(ax, xlabel=None, ylabel=None, title=None, ticks=True):
    if xlabel: ax.set_xlabel(xlabel)
    if ylabel: ax.set_ylabel(ylabel)
    if title: ax.set_title(title)
    if not ticks:
        ax.set_xticks([]); ax.set_yticks([])
