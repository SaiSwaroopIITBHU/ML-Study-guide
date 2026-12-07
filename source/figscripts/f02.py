from figkit import *
from scipy import stats


@fig("f02_mathmap")
def _():
    return '''digraph G { rankdir=LR; nodesep=0.15;
    la [label="Linear algebra" fillcolor="#DCEEFB"]; ca [label="Calculus" fillcolor="#FFE3E3"];
    pr [label="Probability" fillcolor="#D7F5F2"]; st [label="Statistics" fillcolor="#E8E3FF"]; it [label="Information\\ntheory" fillcolor="#FFF1CC"];
    a [label="data as matrices, PCA,\\nembeddings, attention" shape=note fillcolor="white"];
    b [label="gradient descent,\\nbackpropagation" shape=note fillcolor="white"];
    c [label="Naive Bayes, logistic regression,\\nGMMs, sampling from LLMs" shape=note fillcolor="white"];
    d [label="EDA, hypothesis tests,\\nevaluation, A/B tests" shape=note fillcolor="white"];
    e [label="cross-entropy loss,\\ndecision trees, KL divergence" shape=note fillcolor="white"];
    la->a; ca->b; pr->c; st->d; it->e; }'''


@fig("f02_vectors")
def _():
    f, axs = plt.subplots(1, 2, figsize=(7.6, 3.5))
    ax = axs[0]
    a, b = np.array([3, 1]), np.array([1, 2])
    for v, c, n, o in [(a, SKY, "a", (0, 0)), (b, CORAL, "b", (0, 0)), (b, CORAL, "", a), (a + b, PURPLE, "a + b", (0, 0))]:
        ax.annotate("", xy=np.array(o) + v, xytext=o, arrowprops=dict(arrowstyle="-|>", color=c, lw=2.4, ls="--" if n == "" else "-"))
        if n:
            ax.text(*(np.array(o) + v * 0.55 + np.array([0.1, 0.15]) if n != "b" else v * 0.5 + np.array([-0.4, 0.1])), n, color=c, fontsize=13, weight="bold")
    ax.set_xlim(-0.5, 4.8); ax.set_ylim(-0.5, 3.8); ax.set_aspect("equal"); axes_clean(ax, title="Addition: tip-to-tail")
    ax = axs[1]
    a, b = np.array([3.5, 0.8]), np.array([1.6, 2.6])
    proj = a * (a @ b) / (a @ a)
    ax.annotate("", xy=a, xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=SKY, lw=2.4))
    ax.annotate("", xy=b, xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=CORAL, lw=2.4))
    ax.plot([b[0], proj[0]], [b[1], proj[1]], ls=":", color=NAVY)
    ax.plot([0, proj[0]], [0, proj[1]], color=PURPLE, lw=5, alpha=0.45, solid_capstyle="butt")
    ax.text(3.6, 0.55, "a", color=SKY, fontsize=13, weight="bold"); ax.text(1.4, 2.7, "b", color=CORAL, fontsize=13, weight="bold")
    ax.text(0.65, -0.25, "projection of b on a", color=PURPLE, fontsize=9.5)
    t = np.linspace(0, np.arctan2(b[1], b[0]) - np.arctan2(a[1], a[0]), 20) + np.arctan2(a[1], a[0])
    ax.plot(0.6 * np.cos(t), 0.6 * np.sin(t), color=NAVY, lw=1.2); ax.text(0.68, 0.45, "θ", fontsize=12)
    ax.set_xlim(-0.5, 4.3); ax.set_ylim(-0.6, 3.2); ax.set_aspect("equal")
    axes_clean(ax, title="Dot product: a·b = |a||b|cos θ")
    f.tight_layout(); return f


@fig("f02_norms")
def _():
    f, ax = plt.subplots(figsize=(4.6, 4.2))
    t = np.linspace(0, 2 * np.pi, 400)
    for p, c, n in [(1, CORAL, "L1 (diamond)"), (2, SKY, "L2 (circle)"), (np.inf, PURPLE, "L∞ (square)")]:
        if p == np.inf:
            ax.plot([1, -1, -1, 1, 1], [1, 1, -1, -1, 1], color=c, label=n)
        else:
            x = np.sign(np.cos(t)) * np.abs(np.cos(t)) ** (2 / p); y = np.sign(np.sin(t)) * np.abs(np.sin(t)) ** (2 / p)
            ax.plot(x, y, color=c, label=n)
    ax.set_aspect("equal"); ax.legend(loc="center left", fontsize=9, bbox_to_anchor=(1.02, 0.5))
    axes_clean(ax, "x₁", "x₂", "All vectors of length 1, by norm")
    return f


@fig("f02_matrix_transform")
def _():
    f, axs = plt.subplots(1, 2, figsize=(7.6, 3.7))
    A = np.array([[1.5, 0.6], [0.3, 1.1]])
    for ax, M, t in [(axs[0], np.eye(2), "Before: the grid"), (axs[1], A, "After multiplying by A")]:
        for k in np.arange(-2, 3):
            for d in [np.array([[k, -2], [k, 2]]), np.array([[-2, k], [2, k]])]:
                p = d @ M.T; ax.plot(p[:, 0], p[:, 1], color="#C9D1DC", lw=1)
        e1, e2 = M @ [1, 0], M @ [0, 1]
        ax.annotate("", xy=e1, xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=CORAL, lw=2.6))
        ax.annotate("", xy=e2, xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=SKY, lw=2.6))
        sq = np.array([[0, 0], [1, 0], [1, 1], [0, 1]]) @ M.T
        ax.add_patch(Polygon(sq, fc=SOFT[SUN], ec=SUN, alpha=0.8, zorder=0))
        ax.set_xlim(-2.6, 3.2); ax.set_ylim(-2.4, 2.8); ax.set_aspect("equal"); axes_clean(ax, title=t, ticks=False); ax.grid(False)
    axs[1].text(1.7, -0.25, "first column\nof A", color=CORAL, fontsize=9.5, va="top"); axs[1].text(-1.9, 1.55, "second column", color=SKY, fontsize=9.5)
    axs[1].annotate("area × det(A)", xy=(1.0, 0.75), xytext=(-0.3, -1.7), fontsize=9, color=NAVY,
                    arrowprops=dict(arrowstyle="->", color=NAVY, lw=1))
    f.tight_layout(); return f


@fig("f02_matmul")
def _():
    f, ax = canvas(7.2, 2.8, (0, 15), (0, 5.6))
    A = np.array([[1, 2, 3], [4, 5, 6]]); B = np.array([[1, 0], [0, 1], [2, 1]]); C = A @ B
    grid(ax, A, 0.3, 1.6, cell=0.8, hi={(1, 0), (1, 1), (1, 2)}, fs=11)
    label(ax, 3.1, 2.4, "×", fs=20); grid(ax, B, 3.7, 1.2, cell=0.8, hi={(0, 1), (1, 1), (2, 1)}, color=TEAL, fs=11)
    label(ax, 6.0, 2.4, "=", fs=20); grid(ax, C, 6.6, 1.6, cell=0.8, hi={(1, 1)}, color=PURPLE, fs=11)
    label(ax, 1.5, 0.9, "A  (2×3)", fs=11, weight="bold"); label(ax, 4.5, 0.6, "B  (3×2)", fs=11, weight="bold"); label(ax, 7.4, 0.9, "C = AB  (2×2)", fs=11, weight="bold")
    hand(ax, 11.8, 3.6, "row 2 of A · column 2 of B\n= 4·0 + 5·1 + 6·1 = 11", fs=14, color=CORAL)
    hand(ax, 11.8, 1.6, "inner sizes must match:\n(2×3)(3×2) → (2×2)", fs=14, color=NAVY)
    return f


@fig("f02_eigen")
def _():
    f, ax = plt.subplots(figsize=(4.8, 4.2))
    A = np.array([[2, 1], [1, 2]])
    vals, vecs = np.linalg.eig(A)
    t = np.linspace(0, 2 * np.pi, 200); circ = np.stack([np.cos(t), np.sin(t)])
    ell = A @ circ
    ax.plot(*circ, color=GREY, ls="--", lw=1.5, label="unit circle")
    ax.plot(*ell, color=PURPLE, lw=2, label="after A")
    for i, c in enumerate([CORAL, SKY]):
        v = vecs[:, i]
        ax.annotate("", xy=v, xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=c, lw=2.5))
        ax.annotate("", xy=np.real(vals[i] * v), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=c, lw=1.2, ls=":"))
        ax.text(*np.real(vals[i] * v * 1.08), f"λ={np.real(vals[i]):.0f}", color=c, fontsize=11, weight="bold")
    w = np.array([1, 0]); ax.annotate("", xy=A @ w, xytext=w, arrowprops=dict(arrowstyle="-|>", color=GREEN, lw=1.5))
    ax.text(1.4, -0.35, "ordinary vectors\nget rotated", fontsize=9, color=GREEN)
    ax.set_aspect("equal"); ax.legend(loc="lower left", fontsize=8.5); ax.set_xlim(-3.3, 3.3); ax.set_ylim(-3.3, 3.3)
    axes_clean(ax, title="Eigenvectors only get stretched")
    return f


@fig("f02_derivative")
def _():
    f, axs = plt.subplots(1, 2, figsize=(7.6, 3.4))
    x = np.linspace(-0.5, 3.2, 200); g = lambda x: 0.5 * x ** 3 - 1.5 * x ** 2 + 0.5 * x + 2
    dg = lambda x: 1.5 * x ** 2 - 3 * x + 0.5
    ax = axs[0]; ax.plot(x, g(x), color=NAVY)
    for x0, c in [(0.3, CORAL), (1.0, SUN), (2.6, TEAL)]:
        xx = np.linspace(x0 - 0.6, x0 + 0.6, 2); ax.plot(xx, g(x0) + dg(x0) * (xx - x0), color=c, lw=2)
        ax.scatter([x0], [g(x0)], color=c, ec=NAVY, zorder=3); ax.text(x0, g(x0) + 0.45, f"slope {dg(x0):+.1f}", color=c, ha="center", fontsize=9.5)
    axes_clean(ax, "x", "f(x)", "Derivative = slope of the tangent")
    ax = axs[1]; h = [1.0, 0.5, 0.2]; x0 = 1.0
    ax.plot(x, x ** 2, color=NAVY)
    for hh, c in zip(h, [CORAL, SUN, TEAL]):
        s = ((x0 + hh) ** 2 - x0 ** 2) / hh; xx = np.array([0, 2.6]); ax.plot(xx, x0 ** 2 + s * (xx - x0), color=c, lw=1.5, label=f"h={hh}: slope {s:.1f}")
        ax.scatter([x0 + hh], [(x0 + hh) ** 2], color=c, s=20, zorder=3)
    ax.scatter([x0], [1], color=NAVY, zorder=3, s=30); ax.legend(fontsize=8.5, loc="upper left"); ax.set_ylim(-1, 7)
    axes_clean(ax, "x", "x²", "Shrinking h: slope → 2x = 2")
    f.tight_layout(); return f


@fig("f02_gradient")
def _():
    f, ax = plt.subplots(figsize=(5.4, 4.4))
    x, y = np.meshgrid(np.linspace(-3, 3, 200), np.linspace(-3, 3, 200))
    z = 0.6 * x ** 2 + 1.4 * y ** 2
    cs = ax.contourf(x, y, z, levels=14, cmap="GnBu", alpha=0.85); ax.contour(x, y, z, levels=14, colors="white", linewidths=0.6)
    xs, ys = np.meshgrid(np.linspace(-2.5, 2.5, 7), np.linspace(-2.5, 2.5, 7))
    ax.quiver(xs, ys, 1.2 * xs, 2.8 * ys, color=CORAL, width=0.006, scale=60)
    p = np.array([-2.5, 2.0]); path = [p.copy()]
    for _ in range(14):
        p = p - 0.18 * np.array([1.2 * p[0], 2.8 * p[1]]); path.append(p.copy())
    path = np.array(path); ax.plot(*path.T, "-o", color=NAVY, ms=4, lw=1.8)
    ax.text(-2.4, 2.35, "start", fontsize=10, color=NAVY, weight="bold"); ax.scatter([0], [0], marker="*", s=200, color=SUN, ec=NAVY, zorder=4)
    ax.set_aspect("equal"); ax.grid(False)
    axes_clean(ax, "θ₁", "θ₂", "Red: gradient (uphill). Navy: walking downhill")
    return f


@fig("f02_chain")
def _():
    f, ax = canvas(7.2, 2.4, (0, 15), (0, 5))
    box(ax, 0.3, 1.7, 2.2, 1.5, "x", SKY, fs=15, weight="bold"); box(ax, 4.6, 1.7, 3.2, 1.5, "u = g(x)", PURPLE, fs=13)
    box(ax, 10.0, 1.7, 3.6, 1.5, "y = f(u)", CORAL, fs=13)
    arrow(ax, (2.5, 2.45), (4.6, 2.45), text="du/dx", fs=11, toff=(0, 0.55)); arrow(ax, (7.8, 2.45), (10.0, 2.45), text="dy/du", fs=11, toff=(0, 0.55))
    hand(ax, 7.4, 0.55, "dy/dx = dy/du × du/dx  — multiply the local slopes along the path", fs=14, color=NAVY)
    return f


@fig("f02_convex")
def _():
    f, axs = plt.subplots(1, 2, figsize=(7.6, 3.1))
    x = np.linspace(-2.5, 2.5, 300)
    axs[0].plot(x, x ** 2, color=TEAL); axs[0].plot([-2, 1.5], [4, 2.25], color=CORAL, ls="--")
    axs[0].text(-0.3, 3.6, "chord stays above", color=CORAL, fontsize=9.5); axs[0].scatter([0], [0], marker="*", s=180, color=SUN, ec=NAVY, zorder=3)
    axes_clean(axs[0], title="Convex: one global minimum", ticks=False)
    y = 0.15 * x ** 4 - 0.8 * x ** 2 + 0.25 * x + 1.5
    axs[1].plot(x, y, color=PURPLE); i1 = np.argmin(y[:150]); i2 = 150 + np.argmin(y[150:])
    axs[1].scatter(x[[i1, i2]], y[[i1, i2]], s=[180, 80], marker="*", color=[SUN, GREY], ec=NAVY, zorder=3)
    axs[1].text(x[i1], y[i1] - 0.45, "global", ha="center", fontsize=9.5); axs[1].text(x[i2], y[i2] - 0.45, "local", ha="center", fontsize=9.5)
    axes_clean(axs[1], title="Non-convex: traps for gradient descent", ticks=False)
    f.tight_layout(); return f


@fig("f02_distributions")
def _():
    f, axs = plt.subplots(2, 3, figsize=(8.2, 4.8))
    k = np.arange(0, 11)
    axs[0, 0].bar([0, 1], [0.3, 0.7], color=[SKY, CORAL], ec=NAVY); axs[0, 0].set_xticks([0, 1]); axes_clean(axs[0, 0], title="Bernoulli(p=0.7)")
    axs[0, 1].bar(k, stats.binom.pmf(k, 10, 0.4), color=TEAL, ec=NAVY); axes_clean(axs[0, 1], title="Binomial(n=10, p=0.4)")
    axs[0, 2].bar(k, stats.poisson.pmf(k, 3), color=PURPLE, ec=NAVY); axes_clean(axs[0, 2], title="Poisson(λ=3)")
    x = np.linspace(-0.5, 1.5, 300); axs[1, 0].fill_between(x, stats.uniform.pdf(x), color=SOFT[SUN], ec=SUN, lw=2); axes_clean(axs[1, 0], title="Uniform(0, 1)")
    x = np.linspace(-4, 4, 300)
    for s, c in [(0.6, CORAL), (1, NAVY), (1.6, SKY)]:
        axs[1, 1].plot(x, stats.norm.pdf(x, 0, s), color=c, label=f"σ={s}")
    axs[1, 1].legend(fontsize=8); axes_clean(axs[1, 1], title="Normal(μ=0, σ)")
    x = np.linspace(0, 5, 300)
    for l, c in [(0.5, SKY), (1, TEAL), (2, CORAL)]:
        axs[1, 2].plot(x, stats.expon.pdf(x, scale=1 / l), color=c, label=f"λ={l}")
    axs[1, 2].legend(fontsize=8); axes_clean(axs[1, 2], title="Exponential(λ)")
    f.tight_layout(h_pad=4.2)
    f.subplots_adjust(top=0.86)
    for row, t in [(0, "discrete (PMF: bars)"), (1, "continuous (PDF: curves; area = probability)")]:
        y = axs[row, 1].get_position().y1 + 0.085
        f.text(0.5, y, t, ha="center", fontsize=11, color=NAVY, weight="bold")
    return f


@fig("f02_normal_rule")
def _():
    f, ax = plt.subplots(figsize=(6.6, 3.2))
    x = np.linspace(-4, 4, 400); y = stats.norm.pdf(x)
    for k, c, a in [(3, SOFT[SKY], 1), (2, "#B9DCF5", 1), (1, SKY, 0.65)]:
        m = np.abs(x) <= k; ax.fill_between(x[m], y[m], color=c, alpha=a)
    ax.plot(x, y, color=NAVY)
    for k, t, yy in [(1, "68%", 0.2), (2, "95%", 0.07), (3, "99.7%", 0.015)]:
        ax.annotate("", xy=(k, yy), xytext=(-k, yy), arrowprops=dict(arrowstyle="<->", color=NAVY))
        ax.text(0, yy + 0.008, t, ha="center", fontsize=10.5, weight="bold", color=NAVY, bbox=dict(fc="white", ec="none", pad=0.5))
    ax.set_xticks(range(-3, 4)); ax.set_xticklabels(["μ−3σ", "μ−2σ", "μ−σ", "μ", "μ+σ", "μ+2σ", "μ+3σ"])
    axes_clean(ax, title="The 68–95–99.7 rule"); ax.set_yticks([])
    return f


@fig("f02_bayes")
def _():
    return '''digraph G { rankdir=LR; nodesep=0.25;
    all [label="10,000 people" fillcolor="#1D3557" fontcolor="white"];
    d [label="100 have the disease\\n(1%)" fillcolor="#FFE3E3"]; h [label="9,900 healthy\\n(99%)" fillcolor="#DDF2EA"];
    tp [label="99 test positive\\n(sensitivity 99%)" fillcolor="#FF6B6B" fontcolor="white"]; fn [label="1 tests negative" fillcolor="#FFF5F5"];
    fp [label="495 test positive\\n(5% false alarms)" fillcolor="#FFB703"]; tn [label="9,405 test negative" fillcolor="#F2FBF7"];
    all->d; all->h; d->tp; d->fn; h->fp; h->tn;
    r [label="P(disease | positive)\\n= 99 / (99 + 495) ≈ 17%" shape=note fillcolor="#E8E3FF" fontsize=16];
    tp->r [style=dashed]; fp->r [style=dashed]; }'''


@fig("f02_clt")
def _():
    rng = np.random.default_rng(0)
    pop = rng.exponential(2, 200000)
    f, axs = plt.subplots(1, 4, figsize=(9, 2.6))
    axs[0].hist(pop[:20000], bins=50, color=GREY, ec="white"); axes_clean(axs[0], title="Population\n(very skewed)", ticks=False)
    for ax, n, c in zip(axs[1:], [2, 10, 50], [SKY, PURPLE, CORAL]):
        means = rng.choice(pop, (5000, n)).mean(1); ax.hist(means, bins=45, color=c, ec="white", density=True)
        xx = np.linspace(means.min(), means.max(), 200); ax.plot(xx, stats.norm.pdf(xx, 2, 2 / np.sqrt(n)), color=NAVY, lw=1.6)
        axes_clean(ax, title=f"Means of n={n}", ticks=False)
    f.tight_layout(); return f


@fig("f02_correlation")
def _():
    rng = np.random.default_rng(2)
    f, axs = plt.subplots(1, 5, figsize=(9.5, 2.2))
    x = rng.normal(size=150)
    for ax, r in zip(axs[:4], [-0.9, -0.3, 0.3, 0.9]):
        y = r * x + np.sqrt(1 - r ** 2) * rng.normal(size=150)
        ax.scatter(x, y, s=8, color=CORAL if r < 0 else SKY); axes_clean(ax, title=f"r = {r}", ticks=False)
    y = x ** 2 + 0.3 * rng.normal(size=150); axs[4].scatter(x, y, s=8, color=PURPLE)
    axes_clean(axs[4], title=f"r ≈ {np.corrcoef(x, y)[0,1]:.2f} (!)", ticks=False)
    f.tight_layout(); return f


@fig("f02_entropy")
def _():
    f, axs = plt.subplots(1, 2, figsize=(7.6, 3.1))
    p = np.linspace(0.001, 0.999, 300); H = -(p * np.log2(p) + (1 - p) * np.log2(1 - p))
    axs[0].plot(p, H, color=PURPLE); axs[0].scatter([0.5], [1], color=SUN, ec=NAVY, s=60, zorder=3)
    axs[0].text(0.5, 0.85, "fair coin:\nmost surprising", ha="center", fontsize=9.5); axs[0].text(0.08, 0.1, "always\nheads", fontsize=9)
    axes_clean(axs[0], "P(heads)", "entropy (bits)", "Entropy of a coin flip")
    q = np.linspace(0.01, 0.99, 300)
    axs[1].plot(q, -np.log(q), color=CORAL, label="true class y=1: −log q")
    axs[1].plot(q, -np.log(1 - q), color=SKY, label="true class y=0: −log(1−q)")
    axs[1].legend(fontsize=8.5); axs[1].set_ylim(0, 4.6)
    axes_clean(axs[1], "predicted probability q of class 1", "loss", "Cross-entropy punishes confident mistakes")
    f.tight_layout(); return f
