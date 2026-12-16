from figkit import *
from matplotlib.patches import FancyBboxPatch, Circle


def tnode(ax, x, y, text, color=SKY, w=2.6, h=0.9, fs=10, weight="normal"):
    box(ax, x - w / 2, y - h / 2, w, h, text, color, fs=fs, weight=weight, r=0.15)


def tedge(ax, p, c, text=None, color=NAVY, h1=0.45, h2=0.45, fs=9):
    arrow(ax, (p[0], p[1] - h1), (c[0], c[1] + h2), color=color, lw=1.3, ms=10, text=text, fs=fs)


# ------------------------------------------------------------ two trees
@fig("fxgb_two_trees")
def _():
    f, ax = canvas(10, 4.6, (0, 20), (0, 9.2))
    for x0, title, col, crit, leaf in [
            (0.2, "Ordinary decision tree", SKY, "split on: Gini / entropy / MSE", "leaf output = mean of targets"),
            (10.2, "XGBoost tree", CORAL, "split on: gain from similarity scores", "leaf output = −G / (H + λ)")]:
        box(ax, x0, 0.2, 9.6, 8.8, "", col, fc="#FBFCFE", ls="--", lw=1.2, z=0)
        label(ax, x0 + 4.8, 8.45, title, fs=13, weight="bold", color=NAVY)
        tnode(ax, x0 + 4.8, 6.9, "x₁ < 7 ?", col, w=2.4)
        tnode(ax, x0 + 2.4, 5.0, "x₂ < 100 ?", col, w=2.6)
        tnode(ax, x0 + 7.2, 5.0, "leaf", col, w=1.8)
        tnode(ax, x0 + 1.2, 3.1, "leaf", col, w=1.8)
        tnode(ax, x0 + 3.6, 3.1, "leaf", col, w=1.8)
        for p, c in [((4.8, 6.9), (2.4, 5.0)), ((4.8, 6.9), (7.2, 5.0)), ((2.4, 5.0), (1.2, 3.1)), ((2.4, 5.0), (3.6, 3.1))]:
            tedge(ax, (x0 + p[0], p[1]), (x0 + c[0], c[1]))
        box(ax, x0 + 0.5, 1.35, 8.6, 0.85, crit, col, fs=10.5)
        box(ax, x0 + 0.5, 0.4, 8.6, 0.85, leaf, col, fs=10.5, weight="bold")
    return f


# ------------------------------------------------------------ additive
@fig("fxgb_additive")
def _():
    f, ax = canvas(10.4, 3.7, (0, 21), (0, 7.4))
    box(ax, 0.1, 2.3, 3.3, 2.6, "model 1\n(constant)\n13", SUN, fs=11, weight="bold")
    label(ax, 3.8, 3.6, "+", fs=24, color=NAVY, weight="bold")
    # tree 2
    box(ax, 4.3, 0.2, 7.6, 6.9, "", SKY, fc="#FBFCFE", ls="--", lw=1.1, z=0)
    label(ax, 8.1, 6.65, "model 2: a small tree", fs=10.5, color=NAVY, weight="bold")
    tnode(ax, 8.1, 5.5, "CGPA < 6 ?", SKY, w=2.6)
    tnode(ax, 6.3, 3.6, "IQ < 100 ?", SKY, w=2.6)
    tnode(ax, 10.6, 3.6, "+2.1", GREEN, w=1.6, weight="bold")
    tnode(ax, 5.2, 1.4, "−1.3", CORAL, w=1.6, weight="bold")
    tnode(ax, 7.4, 1.4, "+1.7", GREEN, w=1.6, weight="bold")
    tedge(ax, (8.1, 5.5), (6.3, 3.6), "yes"); tedge(ax, (8.1, 5.5), (10.6, 3.6), "no")
    tedge(ax, (6.3, 3.6), (5.2, 1.4), "yes"); tedge(ax, (6.3, 3.6), (7.4, 1.4), "no")
    label(ax, 12.5, 3.6, "+", fs=24, color=NAVY, weight="bold")
    box(ax, 13.0, 2.6, 2.6, 2.0, "model 3\n…", PURPLE, fs=11)
    label(ax, 16.2, 3.6, "=", fs=24, color=NAVY, weight="bold")
    box(ax, 16.8, 2.2, 4.0, 2.8, "prediction\nŷᵢ = Σₖ fₖ(xᵢ)", CORAL, fs=11.5, weight="bold")
    hand(ax, 18.8, 1.2, "each tree adds a\ncorrection per leaf", fs=11.5, color=PURPLE)
    return f


# ------------------------------------------------------------ smooth vs steps
@fig("fxgb_smooth_vs_steps")
def _():
    f, axs = plt.subplots(1, 2, figsize=(9.6, 3.4))
    rng = np.random.default_rng(3)
    x = np.sort(rng.uniform(0, 10, 40)); y = 0.6 * x + rng.normal(0, 0.9, 40)
    ax = axs[0]
    ax.scatter(x, y, s=22, color=GREY, alpha=0.8, label="data")
    xs = np.linspace(0, 10, 200); ax.plot(xs, 0.6 * xs, color=SKY, label="line: w·x + b")
    axes_clean(ax, "x", "y", "Linear model: smooth in its weights")
    ax.legend(loc="upper left")
    ax = axs[1]
    ax.scatter(x, y, s=22, color=GREY, alpha=0.8, label="data")
    th = [2.5, 4.8, 7.1]; vals = [y[x < 2.5].mean(), y[(x >= 2.5) & (x < 4.8)].mean(), y[(x >= 4.8) & (x < 7.1)].mean(), y[x >= 7.1].mean()]
    edges = [0] + th + [10]
    for i in range(4):
        ax.plot([edges[i], edges[i + 1]], [vals[i]] * 2, color=CORAL, lw=2.6, label="tree: steps" if i == 0 else None)
        if i < 3:
            ax.plot([edges[i + 1]] * 2, [vals[i], vals[i + 1]], color=CORAL, lw=1, ls=":")
    axes_clean(ax, "x", None, "Tree: piecewise constant, jumps at thresholds")
    ax.legend(loc="upper left")
    f.tight_layout(); return f


# ------------------------------------------------------------ taylor
@fig("fxgb_taylor")
def _():
    f, ax = plt.subplots(figsize=(7.2, 3.8))
    x = np.linspace(-2.2, 2.2, 300)
    ax.plot(x, np.exp(x), color=NAVY, lw=3, label="eˣ")
    ax.plot(x, 1 + x, color=SKY, ls="--", label="1st order: 1 + x")
    ax.plot(x, 1 + x + x ** 2 / 2, color=CORAL, label="2nd order: 1 + x + x²/2")
    ax.scatter([0], [1], s=60, color=SUN, zorder=5, edgecolor=NAVY)
    ax.annotate("expand around a = 0", (0, 1), (0.35, -0.7), fontsize=10, color=NAVY,
                arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=1.2))
    ax.set_ylim(-1.3, 7.5)
    axes_clean(ax, "x", None, "Taylor approximations of eˣ")
    ax.legend(loc="upper left")
    return f


# ------------------------------------------------------------ newton
@fig("fxgb_newton")
def _():
    f, ax = plt.subplots(figsize=(7.6, 3.9))
    w = np.linspace(-1.2, 3.2, 300)
    L = lambda w: 0.35 * (w - 1.8) ** 2 + 0.008 * (w - 1.8) ** 4 + 0.4
    ax.plot(w, L(w), color=NAVY, lw=3, label="loss")
    a = -0.4; eps = 1e-4
    g = (L(a + eps) - L(a - eps)) / (2 * eps); h = (L(a + eps) - 2 * L(a) + L(a - eps)) / eps ** 2
    q = L(a) + g * (w - a) + 0.5 * h * (w - a) ** 2
    ax.plot(w, q, color=CORAL, ls="--", label="local parabola (uses g and h)")
    ax.scatter([a], [L(a)], s=60, color=SUN, edgecolor=NAVY, zorder=5)
    newton = a - g / h
    ax.scatter([newton], [L(newton)], s=60, color=CORAL, edgecolor=NAVY, zorder=5)
    gd = a - 0.15 * g
    ax.scatter([gd], [L(gd)], s=60, color=SKY, edgecolor=NAVY, zorder=5)
    ax.annotate("", (gd, L(gd) + 0.25), (a, L(a) + 0.25), arrowprops=dict(arrowstyle="-|>", color=SKY, lw=2))
    ax.text(gd + 0.25, L(gd) + 0.45, "gradient step\n(size = your guess)", color=SKY, fontsize=9.5, ha="left", va="bottom")
    ax.annotate("", (newton, L(newton) - 0.25), (a, L(a) - 0.6), arrowprops=dict(arrowstyle="-|>", color=CORAL, lw=2, connectionstyle="arc3,rad=0.25"))
    ax.text(newton, L(newton) - 0.4, "Newton step: w − g/h", color=CORAL, fontsize=9.5, ha="center", va="top")
    ax.set_ylim(-0.3, 4.6); ax.set_xlim(-1.2, 3.2)
    axes_clean(ax, "prediction value", "loss", "First order vs second order")
    ax.legend(loc="upper right")
    return f


# ------------------------------------------------------------ regroup
@fig("fxgb_regroup")
def _():
    f, ax = canvas(10.4, 4.6, (0, 21), (0, 9.2))
    # table
    rows = [("1", "7.4", "4.5"), ("2", "8.2", "6.9"), ("3", "6.5", "5.1"), ("4", "9.1", "10")]
    label(ax, 2.6, 8.6, "rows (row-wise sum)", fs=10.5, weight="bold", color=NAVY)
    for j, h in enumerate(["row i", "CGPA", "package"]):
        box(ax, 0.2 + j * 1.75, 7.4, 1.65, 0.75, h, NAVY, fs=9.5, weight="bold")
    for i, r in enumerate(rows):
        c = SUN if r[0] == "3" else SKY
        for j, v in enumerate(r):
            box(ax, 0.2 + j * 1.75, 6.45 - i * 0.95, 1.65, 0.8, v, c, fs=10)
    # tree
    tnode(ax, 11.0, 7.6, "CGPA < 7 ?", PURPLE, w=2.8)
    tnode(ax, 8.6, 4.9, "leaf 1:  w₁", SUN, w=2.6, weight="bold")
    tnode(ax, 13.4, 4.9, "leaf 2:  w₂", SKY, w=2.6, weight="bold")
    tedge(ax, (11.0, 7.6), (8.6, 4.9), "yes"); tedge(ax, (11.0, 7.6), (13.4, 4.9), "no")
    label(ax, 8.6, 3.95, "I₁ = {3}", fs=11, color="#B7791F", weight="bold")
    label(ax, 13.4, 3.95, "I₂ = {1, 2, 4}", fs=11, color=SKY, weight="bold")
    box(ax, 6.2, 0.3, 14.5, 2.9,
        "row-wise:   g₁f(x₁) + g₂f(x₂) + g₃f(x₃) + g₄f(x₄)  + ½ Σ hᵢ f(xᵢ)²\n"
        "leaf-wise:  (g₃) w₁ + (g₁ + g₂ + g₄) w₂  + ½ (h₃) w₁² + ½ (h₁ + h₂ + h₄) w₂²\n"
        "=  Σⱼ [ Gⱼ wⱼ + ½ Hⱼ wⱼ² ]", GREEN, fs=10.5, ha="left")
    hand(ax, 17.9, 7.2, "same total,\nsummed by leaf", fs=12.5, color=PURPLE)
    return f


# ------------------------------------------------------------ quadratic
@fig("fxgb_quadratic")
def _():
    f, ax = plt.subplots(figsize=(7.4, 3.9))
    G, H = -3.5, 2.0
    w = np.linspace(-0.5, 2.6, 300)
    for lam, c in [(0, SKY), (1, CORAL), (4, PURPLE)]:
        obj = G * w + 0.5 * (H + lam) * w ** 2
        ax.plot(w, obj, color=c, label=f"λ = {lam}:  w* = {-G / (H + lam):.2f}")
        ws = -G / (H + lam); ax.scatter([ws], [G * ws + 0.5 * (H + lam) * ws ** 2], color=c, s=55, zorder=5, edgecolor="white")
        ax.plot([ws, ws], [-3.4, G * ws + 0.5 * (H + lam) * ws ** 2], color=c, ls=":", lw=1.2)
    ax.axhline(0, color=GREY, lw=0.8)
    ax.set_ylim(-3.4, 3.0)
    axes_clean(ax, "leaf output w", "G·w + ½(H + λ)·w²", "One leaf's objective (G = −3.5, H = 2)")
    ax.legend(loc="upper left")
    return f


# ------------------------------------------------------------ gain
@fig("fxgb_gain")
def _():
    f, ax = canvas(10, 4.4, (0, 20), (0, 8.8))
    tnode(ax, 10, 7.3, "parent:  residuals  −3, −2, +2, +3\nG = 0   →   S = 0²/(4+λ) = 0", PURPLE, w=8.6, h=1.4, fs=10.5)
    tnode(ax, 5.0, 3.9, "left:  −3, −2\nS = 25/(2+λ)", CORAL, w=5.6, h=1.4, fs=10.5)
    tnode(ax, 15.0, 3.9, "right:  +2, +3\nS = 25/(2+λ)", GREEN, w=5.6, h=1.4, fs=10.5)
    tedge(ax, (10, 7.3), (5.0, 3.9), "x < t", h1=0.7, h2=0.7); tedge(ax, (10, 7.3), (15.0, 3.9), "x ≥ t", h1=0.7, h2=0.7)
    box(ax, 2.0, 0.4, 16.0, 1.6, "gain = S_L + S_R − S_parent = 25/3 + 25/3 − 0 = 16.7   (λ = 1)\nkeep the split if gain > γ", NAVY, fs=11, weight="bold")
    hand(ax, 3.2, 6.6, "these rows want\nto go down", fs=11.5, color=CORAL)
    hand(ax, 16.8, 6.6, "these rows want\nto go up", fs=11.5, color=GREEN)
    return f


# ------------------------------------------------------------ log loss g, h
@fig("fxgb_logloss_gh")
def _():
    f, axs = plt.subplots(1, 2, figsize=(9.4, 3.4))
    p = np.linspace(0.001, 0.999, 300)
    ax = axs[0]
    ax.plot(p, p - 1, color=GREEN, label="y = 1:  g = p − 1")
    ax.plot(p, p, color=CORAL, label="y = 0:  g = p")
    ax.axhline(0, color=GREY, lw=0.8)
    axes_clean(ax, "predicted probability p", "gradient g", "Gradient g = p − y")
    ax.legend(loc="upper left")
    ax = axs[1]
    ax.plot(p, p * (1 - p), color=PURPLE)
    ax.scatter([0.5], [0.25], color=PURPLE, s=50, zorder=5)
    ax.annotate("max 0.25 at p = 0.5\n(most unsure)", (0.5, 0.25), (0.5, 0.1), fontsize=9.5, color=PURPLE, ha="center",
                arrowprops=dict(arrowstyle="-|>", color=PURPLE, lw=1.1))
    ax.text(0.01, 0.272, "confident: h ≈ 0", fontsize=9, color=GREY)
    ax.text(0.99, 0.272, "confident: h ≈ 0", fontsize=9, color=GREY, ha="right")
    ax.set_ylim(0, 0.3)
    axes_clean(ax, "predicted probability p", "Hessian h", "Hessian h = p(1 − p)")
    f.tight_layout(); return f


# ------------------------------------------------------------ example splits
@fig("fxgb_example_splits")
def _():
    f, axs = plt.subplots(1, 2, figsize=(10, 3.7), gridspec_kw=dict(width_ratios=[1.35, 1]))
    cg = np.array([5.0, 6.5, 7.8, 9.1]); r = np.array([-3.25, -0.25, 0.75, 2.75])
    ax = axs[0]
    cols = [CORAL if v < 0 else GREEN for v in r]
    ax.bar(cg, r, width=0.55, color=cols, edgecolor=NAVY, lw=0.8)
    for x, v, n in zip(cg, r, "ABCD"):
        ax.text(x, v + (0.18 if v > 0 else -0.18), f"{n}: {v:+.2f}", ha="center", va="bottom" if v > 0 else "top", fontsize=9.5)
    for t, c in [(5.75, GREY), (7.15, PURPLE), (8.45, GREY)]:
        ax.axvline(t, color=c, ls="--", lw=2 if c == PURPLE else 1.2)
        ax.text(t, 3.65, f"{t}", ha="center", fontsize=9.5, color=c, weight="bold" if c == PURPLE else "normal")
    ax.axhline(0, color=NAVY, lw=0.8)
    ax.set_ylim(-4.3, 4.1); ax.set_xlim(4.3, 9.8)
    axes_clean(ax, "CGPA", "residual  y − 13.25", "Residuals and candidate thresholds")
    ax = axs[1]
    names = ["< 5.75", "< 7.15", "< 8.45"]; gains = [7.922, 8.167, 5.672]
    bars = ax.barh(names, gains, color=[SKY, PURPLE, SKY], edgecolor=NAVY, lw=0.8)
    for b, g in zip(bars, gains):
        ax.text(g + 0.15, b.get_y() + b.get_height() / 2, f"{g:.2f}", va="center", fontsize=10)
    ax.set_xlim(0, 10); ax.invert_yaxis()
    axes_clean(ax, "gain  S_L + S_R − S_root  (λ = 1)", None, "Gain of each split")
    ax.grid(axis="y", visible=False)
    f.tight_layout(); return f


# ------------------------------------------------------------ example tree
@fig("fxgb_example_tree")
def _():
    f, ax = canvas(10.4, 4.6, (0, 21), (0, 9.2))
    for x0, ttl, pruned in [(0.2, "γ = 0", False), (10.8, "γ = 2", True)]:
        box(ax, x0, 0.2, 10.0, 8.8, "", PURPLE if not pruned else CORAL, fc="#FBFCFE", ls="--", lw=1.1, z=0)
        label(ax, x0 + 5.0, 8.55, ttl, fs=12.5, weight="bold", color=NAVY)
        tnode(ax, x0 + 5.0, 7.1, "CGPA < 7.15 ?\ngain 8.17", PURPLE, w=4.0, h=1.4)
        if not pruned:
            tnode(ax, x0 + 2.6, 4.6, "CGPA < 5.75 ?\ngain 1.23", PURPLE, w=4.0, h=1.4)
            tnode(ax, x0 + 1.45, 1.9, "{A}\nw = −1.625", CORAL, w=2.7, h=1.4)
            tnode(ax, x0 + 4.35, 1.9, "{B}\nw = −0.125", CORAL, w=2.7, h=1.4)
            tedge(ax, (x0 + 2.6, 4.6), (x0 + 1.45, 1.9), "yes", h1=0.7, h2=0.7)
            tedge(ax, (x0 + 2.6, 4.6), (x0 + 4.35, 1.9), "no", h1=0.7, h2=0.7)
        else:
            tnode(ax, x0 + 2.6, 4.6, "{A, B}\nw = −1.167", CORAL, w=3.4, h=1.4)
            hand(ax, x0 + 2.6, 2.4, "1.23 < γ = 2:\nsplit pruned", fs=12, color=CORAL)
        tnode(ax, x0 + 7.4, 4.6, "{C, D}\nw = 1.167", GREEN, w=3.2, h=1.4)
        tedge(ax, (x0 + 5.0, 7.1), (x0 + 2.6, 4.6), "yes", h1=0.7, h2=0.7)
        tedge(ax, (x0 + 5.0, 7.1), (x0 + 7.4, 4.6), "no", h1=0.7, h2=0.7)
        if not pruned:
            hand(ax, x0 + 7.7, 2.3, "8.45 split:\ngain −0.02,\nstays a leaf", fs=11.5, color=GREEN)
        else:
            hand(ax, x0 + 7.4, 2.6, "8.17 ≥ 2:\nroot split kept", fs=12, color=PURPLE)
    return f


# ------------------------------------------------------------ scan
@fig("fxgb_scan")
def _():
    f, ax = canvas(10.4, 4.0, (0, 21), (0, 8.0))
    xs = [2.1, 3.4, 4.0, 5.2, 6.8, 7.5]; gs = [-1.2, -0.8, -0.9, 0.3, 1.1, 1.5]
    label(ax, 1.0, 6.9, "x", fs=11, weight="bold"); label(ax, 1.0, 5.9, "g", fs=11, weight="bold")
    for i, (x, g) in enumerate(zip(xs, gs)):
        c = CORAL if i < 3 else SKY
        box(ax, 2.0 + i * 2.2, 6.45, 2.0, 0.85, f"{x}", c, fs=10.5)
        box(ax, 2.0 + i * 2.2, 5.45, 2.0, 0.85, f"{g:+.1f}", c, fs=10.5)
    ax.plot([2.0 + 3 * 2.2 - 0.1] * 2, [5.1, 7.7], color=PURPLE, lw=3)
    hand(ax, 2.0 + 3 * 2.2 - 0.1, 7.8 + 0.05, "threshold sweeps →", fs=12, color=PURPLE, va="bottom")
    box(ax, 0.3, 2.3, 7.0, 2.5, "left (running sums)\nG_L = −1.2 − 0.8 − 0.9 = −2.9\nH_L = 3", CORAL, fs=10.5)
    box(ax, 7.6, 2.3, 7.0, 2.5, "right (by subtraction)\nG_R = G − G_L = 2.9\nH_R = H − H_L = 3", SKY, fs=10.5)
    box(ax, 14.9, 2.3, 5.9, 2.5, "gain(t) in O(1)\nfor every t", PURPLE, fs=11, weight="bold")
    box(ax, 0.3, 0.1, 20.5, 1.7, "per feature: sort once → one pass → best threshold\nrepeat for every feature, keep the best", NAVY, fs=10.5)
    return f


# ------------------------------------------------------------ missing
@fig("fxgb_missing")
def _():
    f, ax = canvas(10, 4.0, (0, 20), (0, 8.0))
    for x0, side, gain, best in [(0.2, "left", "gain 6.1", True), (10.2, "right", "gain 4.3", False)]:
        col = GREEN if best else GREY
        box(ax, x0, 0.2, 9.6, 7.6, "", col, fc="#FBFCFE", ls="--", lw=1.2, z=0)
        label(ax, x0 + 4.8, 7.3, f"try: missing → {side}", fs=11.5, weight="bold", color=NAVY)
        tnode(ax, x0 + 4.8, 5.7, "income < 5 L ?", PURPLE, w=3.2)
        tnode(ax, x0 + 2.4, 3.2, "known < 5 L" + ("\n+ missing" if side == "left" else ""), CORAL, w=4.2, h=1.5, fs=10.5)
        tnode(ax, x0 + 7.2, 3.2, "known ≥ 5 L" + ("\n+ missing" if side == "right" else ""), SKY, w=4.2, h=1.5, fs=10.5)
        tedge(ax, (x0 + 4.8, 5.7), (x0 + 2.4, 3.2), h2=0.75); tedge(ax, (x0 + 4.8, 5.7), (x0 + 7.2, 3.2), h2=0.75)
        box(ax, x0 + 1.0, 0.6, 7.6, 1.1, gain + ("  ✓ default direction" if best else ""), col, fs=10.5, weight="bold" if best else "normal")
    return f


# ------------------------------------------------------------ knobs
@fig("fxgb_knobs")
def _():
    f, ax = canvas(10.4, 4.6, (0, 21), (0, 9.2))
    box(ax, 0.4, 6.0, 9.6, 2.4, "leaf output\nw* = −G / (H + λ)", CORAL, fs=14, weight="bold")
    box(ax, 11.0, 6.0, 9.6, 2.4, "split gain\nS_L + S_R − S_P  >  γ ?", PURPLE, fs=14, weight="bold")
    knobs_l = [("reg_lambda (λ)", "shrinks w* (adds to H)"), ("reg_alpha (α)", "shrinks G towards 0 first"),
               ("max_delta_step", "caps |w*|"), ("learning_rate (η)", "adds only η · w*")]
    knobs_r = [("gamma (γ)", "minimum gain per split"), ("min_child_weight", "every child needs H ≥ this"),
               ("max_depth", "how deep splits may go"), ("subsample", "random rows (colsample: features)")]
    for i, (k, d) in enumerate(knobs_l):
        y = 4.7 - i * 1.15
        box(ax, 0.4, y, 3.9, 0.95, k, CORAL, fs=10, weight="bold")
        label(ax, 4.55, y + 0.47, d, fs=10, ha="left")
    for i, (k, d) in enumerate(knobs_r):
        y = 4.7 - i * 1.15
        box(ax, 11.0, y, 4.3, 0.95, k, PURPLE, fs=10, weight="bold")
        label(ax, 15.55, y + 0.47, d, fs=10, ha="left")
    return f
