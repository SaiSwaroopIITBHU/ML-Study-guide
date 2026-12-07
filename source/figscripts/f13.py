from figkit import *
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor


def moons():
    from sklearn.datasets import make_moons
    return make_moons(220, noise=0.3, random_state=3)


@fig("f13_vote")
def _():
    rng = np.random.default_rng(8)
    A = rng.normal([1, 1], 0.7, (14, 2)); B = rng.normal([3, 2.6], 0.8, (14, 2)); q = np.array([2.05, 1.85])
    X = np.r_[A, B]; y = np.r_[np.zeros(14), np.ones(14)]
    d = np.linalg.norm(X - q, axis=1); o = np.argsort(d)
    f, ax = plt.subplots(figsize=(5.6, 4.0))
    ax.scatter(*A.T, s=40, color=SKY, ec=NAVY, label="class A"); ax.scatter(*B.T, s=40, color=CORAL, ec=NAVY, marker="s", label="class B")
    for k, c in [(3, PURPLE), (7, GREEN)]:
        ax.add_patch(Circle(q, d[o[k - 1]] + 0.04, fill=False, ec=c, lw=2, ls="--"))
        votes = y[o[:k]]; ax.text(0.03, 0.97 - (0.08 if k == 7 else 0), f"k={k} circle: {int((votes==0).sum())} A vs {int(votes.sum())} B", color=c, fontsize=10, weight="bold", transform=ax.transAxes, va="top")
    ax.scatter(*q, marker="*", s=320, color=SUN, ec=NAVY, zorder=4)
    ax.set_aspect("equal"); ax.legend(loc="lower right", fontsize=9); axes_clean(ax, "x₁", "x₂", "k-NN: the neighbours vote", ticks=False)
    return f


@fig("f13_metrics")
def _():
    f, axs = plt.subplots(1, 2, figsize=(7.6, 3.4))
    ax = axs[0]
    for i in range(6):
        ax.axhline(i, color="#E3E8EF"); ax.axvline(i, color="#E3E8EF")
    ax.plot([0, 4], [0, 3], color=CORAL, lw=2.5, label="Euclidean = 5")
    ax.plot([0, 4, 4], [0, 0, 3], color=SKY, lw=2.5, label="Manhattan = 7")
    ax.plot([0, 3, 4], [0, 3, 3], color=TEAL, lw=1.5, ls="--")
    ax.scatter([0, 4], [0, 3], s=60, color=NAVY, zorder=3); ax.set_aspect("equal"); ax.legend(loc="upper left", fontsize=9); axes_clean(ax, title="Distance from A to B", ticks=False)
    ax = axs[1]
    a, b = np.array([3, 1]), np.array([1.2, 2.6])
    for v, c, n, pos, ha in [(a * 2.2, PURPLE, "doc A × 2.2", (6.5, 2.55), "right"), (a, SKY, "doc A", (2.2, 0.25), "left"), (b, CORAL, "doc B", (1.3, 2.7), "left")]:
        ax.annotate("", v, (0, 0), arrowprops=dict(arrowstyle="-|>", color=c, lw=2)); ax.text(*pos, n, color=c, fontsize=9.5, ha=ha)
    ax.set_xlim(-0.3, 7.5); ax.set_ylim(-0.3, 3.4); ax.set_aspect("equal")
    axes_clean(ax, title="Cosine: angle only (A and 2.2A\nhave similarity 1)", ticks=False)
    f.tight_layout(); return f


@fig("f13_boundaries")
def _():
    X, y = moons()
    xx, yy = np.meshgrid(np.linspace(-2, 3, 250), np.linspace(-1.6, 2, 250)); G = np.c_[xx.ravel(), yy.ravel()]
    f, axs = plt.subplots(1, 3, figsize=(9, 2.9))
    for ax, k, t in zip(axs, [1, 15, 100], ["k = 1: jagged (overfit)", "k = 15: smooth", "k = 100: too smooth (underfit)"]):
        m = KNeighborsClassifier(k).fit(X, y); Z = m.predict_proba(G)[:, 1].reshape(xx.shape)
        ax.contourf(xx, yy, Z, levels=np.linspace(0, 1, 11), cmap="RdBu_r", alpha=0.35); ax.contour(xx, yy, Z, levels=[0.5], colors=[NAVY], linewidths=1.6)
        ax.scatter(*X[y == 0].T, s=7, color=SKY, ec=NAVY, lw=0.2); ax.scatter(*X[y == 1].T, s=7, color=CORAL, ec=NAVY, lw=0.2)
        axes_clean(ax, title=t, ticks=False)
    f.tight_layout(); return f


@fig("f13_k_curve")
def _():
    from sklearn.model_selection import cross_val_score
    X, y = moons()
    ks = list(range(1, 80, 2)); tr, cv = [], []
    for k in ks:
        m = KNeighborsClassifier(k); cv.append(1 - cross_val_score(m, X, y, cv=5).mean()); tr.append(1 - m.fit(X, y).score(X, y))
    f, ax = plt.subplots(figsize=(6.0, 3.0))
    ax.plot(ks, tr, color=SKY, label="training error"); ax.plot(ks, cv, color=CORAL, label="5-fold CV error")
    i = int(np.argmin(cv)); ax.scatter([ks[i]], [cv[i]], marker="*", s=220, color=SUN, ec=NAVY, zorder=3)
    ax.invert_xaxis(); ax.legend(); axes_clean(ax, "k  (← more complex)", "error", "Choosing k by cross-validation")
    return f


@fig("f13_voronoi")
def _():
    from scipy.spatial import Voronoi, voronoi_plot_2d
    rng = np.random.default_rng(5)
    P = rng.uniform(0, 10, (22, 2)); lab = (P[:, 0] + rng.normal(0, 1.5, 22) > 5).astype(int)
    xx, yy = np.meshgrid(np.linspace(0, 10, 300), np.linspace(0, 10, 300)); G = np.c_[xx.ravel(), yy.ravel()]
    Z = KNeighborsClassifier(1).fit(P, lab).predict(G).reshape(xx.shape)
    f, ax = plt.subplots(figsize=(4.8, 4.4))
    ax.contourf(xx, yy, Z, alpha=0.22, cmap=matplotlib.colors.ListedColormap([SKY, CORAL]))
    voronoi_plot_2d(Voronoi(P), ax=ax, show_vertices=False, line_colors=GREY, line_width=1, point_size=0)
    ax.scatter(*P.T, s=40, c=[CORAL if v else SKY for v in lab], ec=NAVY, zorder=3)
    ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.set_aspect("equal"); axes_clean(ax, title="1-NN = Voronoi cells", ticks=False)
    return f


@fig("f13_regression")
def _():
    rng = np.random.default_rng(0)
    x = np.sort(rng.uniform(0, 10, 50)); y = np.sin(x) + 0.1 * x + rng.normal(0, 0.25, 50)
    t = np.linspace(0, 10, 500)[:, None]
    f, ax = plt.subplots(figsize=(6.4, 3.1))
    ax.scatter(x, y, s=16, color=GREY, ec=NAVY, lw=0.3, zorder=3)
    for k, c in [(1, CORAL), (5, PURPLE), (20, SKY)]:
        ax.plot(t, KNeighborsRegressor(k).fit(x[:, None], y).predict(t), color=c, label=f"k = {k}", lw=1.8)
    ax.plot(t, KNeighborsRegressor(5, weights="distance").fit(x[:, None], y).predict(t), color=GREEN, ls="--", lw=1.4, label="k = 5, distance-weighted")
    ax.legend(fontsize=8.5, ncol=2); axes_clean(ax, "x", "y", "k-NN regression: average the neighbours' targets")
    return f


@fig("f13_scaling")
def _():
    rng = np.random.default_rng(2)
    age = rng.uniform(20, 60, 40); income = rng.uniform(20000, 120000, 40); lab = (age > 40).astype(int)
    q = np.array([42, 60000])
    f, axs = plt.subplots(1, 2, figsize=(8, 3.1))
    for ax, sc, t in [(axs[0], np.array([1, 1]), "Raw: income dominates distance"), (axs[1], np.array([1 / 12, 1 / 29000]), "Standardised: both count")]:
        P = np.c_[age, income] * sc; qq = q * sc; d = np.linalg.norm(P - qq, axis=1); nn_ = np.argsort(d)[:5]
        ax.scatter(*P.T, s=20, c=[CORAL if v else SKY for v in lab], ec=NAVY, lw=0.3)
        for i in nn_: ax.plot([qq[0], P[i, 0]], [qq[1], P[i, 1]], color=PURPLE, lw=1)
        ax.scatter(*qq, marker="*", s=200, color=SUN, ec=NAVY, zorder=3)
        if ax is axs[0]: ax.set_aspect(1 / 1000)
        else: ax.set_aspect("equal")
        axes_clean(ax, "age", "income", t, ticks=False)
    f.tight_layout(); return f


@fig("f13_curse")
def _():
    rng = np.random.default_rng(0)
    f, ax = plt.subplots(figsize=(6.4, 3.0))
    for d, c in [(2, SKY), (10, PURPLE), (100, CORAL), (1000, NAVY)]:
        X = rng.uniform(size=(400, d)); q = rng.uniform(size=d); dist = np.linalg.norm(X - q, axis=1)
        ax.hist(dist / dist.max(), bins=40, alpha=0.6, color=c, density=True, label=f"{d} dimensions")
    ax.legend(); axes_clean(ax, "distance to query ÷ largest distance", "density", "In high dimensions, every point is about equally far")
    return f


@fig("f13_kdtree")
def _():
    rng = np.random.default_rng(1)
    P = rng.uniform(0, 10, (30, 2))
    f, ax = plt.subplots(figsize=(4.8, 4.4))
    def split(pts, x0, x1, y0, y1, depth):
        if len(pts) <= 3 or depth > 4:
            return
        ax_ = depth % 2; pts = pts[np.argsort(pts[:, ax_])]; m = len(pts) // 2; v = pts[m, ax_]
        c = [CORAL, SKY, PURPLE, TEAL, SUN][depth]
        if ax_ == 0:
            ax.plot([v, v], [y0, y1], color=c, lw=2.2 - 0.35 * depth); split(pts[:m], x0, v, y0, y1, depth + 1); split(pts[m:], v, x1, y0, y1, depth + 1)
        else:
            ax.plot([x0, x1], [v, v], color=c, lw=2.2 - 0.35 * depth); split(pts[:m], x0, x1, y0, v, depth + 1); split(pts[m:], x0, x1, v, y1, depth + 1)
    split(P, 0, 10, 0, 10, 0)
    ax.scatter(*P.T, s=22, color=NAVY, zorder=3); ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.set_aspect("equal")
    axes_clean(ax, title="KD-tree: recursive splits\n(search skips whole boxes)", ticks=False); ax.grid(False)
    return f
