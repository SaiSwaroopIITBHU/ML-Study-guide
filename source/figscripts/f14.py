from figkit import *
from sklearn.svm import SVC, SVR, LinearSVC


def two_blobs(seed=2, sep=2.8, n=25, std=0.55):
    X, y = scatter_blobs(n, ((0, 0), (sep, sep * 0.8)), std, seed=seed)
    return X, y


def plot_svc(ax, clf, X, y, xr=(-1.8, 4.2), yr=(-1.8, 3.8), sv=True, margins=True):
    xx, yy = np.meshgrid(np.linspace(*xr, 300), np.linspace(*yr, 300)); G = np.c_[xx.ravel(), yy.ravel()]
    Z = clf.decision_function(G).reshape(xx.shape)
    ax.contourf(xx, yy, Z, levels=[-100, 0, 100], colors=[SOFT[SKY], SOFT[CORAL]], alpha=0.6)
    ax.contour(xx, yy, Z, levels=[-1, 0, 1] if margins else [0], colors=[NAVY], linestyles=["--", "-", "--"] if margins else ["-"], linewidths=[1.2, 2.2, 1.2] if margins else [2])
    ax.scatter(*X[y == 0].T, s=22, color=SKY, ec=NAVY, lw=0.5); ax.scatter(*X[y == 1].T, s=22, color=CORAL, ec=NAVY, lw=0.5, marker="s")
    if sv and hasattr(clf, "support_vectors_"):
        ax.scatter(*clf.support_vectors_.T, s=150, facecolors="none", edgecolors=PURPLE, lw=1.8)
    ax.set_xlim(*xr); ax.set_ylim(*yr)


@fig("f14_many_lines")
def _():
    X, y = two_blobs()
    f, axs = plt.subplots(1, 2, figsize=(8, 3.3))
    t = np.linspace(-2, 4.5, 2)
    axs[0].scatter(*X[y == 0].T, s=22, color=SKY, ec=NAVY, lw=0.5); axs[0].scatter(*X[y == 1].T, s=22, color=CORAL, ec=NAVY, lw=0.5, marker="s")
    for a, b, c in [(-0.4, 1.4, GREY), (-2.0, 3.2, GREEN), (-0.9, 2.0, PURPLE)]:
        axs[0].plot(t, a * t + b, color=c, lw=1.8)
    axs[0].set_xlim(-1.8, 4.2); axs[0].set_ylim(-1.8, 3.8); axes_clean(axs[0], title="Many lines separate the data…", ticks=False)
    plot_svc(axs[1], SVC(kernel="linear", C=1e6).fit(X, y), X, y)
    axes_clean(axs[1], title="…SVM picks the widest street", ticks=False)
    f.tight_layout(); return f


@fig("f14_street")
def _():
    X, y = two_blobs(seed=4)
    clf = SVC(kernel="linear", C=1e6).fit(X, y)
    f, ax = plt.subplots(figsize=(5.8, 4.2))
    plot_svc(ax, clf, X, y)
    w = clf.coef_[0]; b = clf.intercept_[0]; sv = clf.support_vectors_[0]
    p = sv - (w @ sv + b) / (w @ w) * w
    ax.annotate("", sv, p, arrowprops=dict(arrowstyle="<->", color=PURPLE, lw=1.6)); ax.text(*(sv + p) / 2 + np.array([0.12, 0]), "1/‖w‖", color=PURPLE, fontsize=11)
    ax.text(0.02, 0.98, "solid: wᵀx + b = 0\ndashed: wᵀx + b = ±1\ncircled: support vectors", fontsize=9.5, color=NAVY, transform=ax.transAxes, va="top",
            bbox=dict(fc="white", ec="#E3E8EF", alpha=0.92, boxstyle="round,pad=0.35"))
    axes_clean(ax, "x₁", "x₂", "Large-margin classification", ticks=False)
    return f


@fig("f14_soft_margin")
def _():
    X, y = two_blobs(seed=5, sep=2.2, n=40, std=0.8)
    f, axs = plt.subplots(1, 2, figsize=(8.2, 3.4))
    for ax, C in zip(axs, [0.05, 100]):
        clf = SVC(kernel="linear", C=C).fit(X, y); plot_svc(ax, clf, X, y, xr=(-2.5, 4.5), yr=(-2.5, 4.2))
        axes_clean(ax, title=f"C = {C}: {'wide street, more violations' if C < 1 else 'narrow street, few violations'}\n{len(clf.support_)} support vectors", ticks=False)
    f.tight_layout(); return f


@fig("f14_losses")
def _():
    z = np.linspace(-3, 3, 400)
    f, ax = plt.subplots(figsize=(6.2, 3.1))
    ax.plot(z, (z < 0).astype(float), color=GREY, lw=2, label="0–1 loss (what we really want)")
    ax.plot(z, np.maximum(0, 1 - z), color=PURPLE, lw=2.6, label="hinge: max(0, 1 − t·s)  (SVM)")
    ax.plot(z, np.log2(1 + np.exp(-z)), color=CORAL, lw=2, label="log loss  (logistic regression)")
    ax.axvline(1, color=PURPLE, ls=":"); ax.text(0.92, 3.3, "margin\nreached:\nzero loss", fontsize=9, color=PURPLE, ha="right", va="top")
    ax.set_ylim(0, 3.5); ax.legend(fontsize=8.5, loc="upper right"); axes_clean(ax, "t · s  (label × score; >0 means correct)", "loss", "Hinge loss vs log loss")
    return f


@fig("f14_scaling")
def _():
    rng = np.random.default_rng(1)
    X = np.c_[rng.uniform(0, 5, 20), rng.uniform(0, 80, 20)]; y = (X[:, 0] / 5 + X[:, 1] / 80 > 1).astype(int)
    from sklearn.preprocessing import StandardScaler
    f, axs = plt.subplots(1, 2, figsize=(8, 3.1))
    c1 = SVC(kernel="linear", C=100).fit(X, y); plot_svc(axs[0], c1, X, y, xr=(-0.5, 5.5), yr=(-5, 85))
    axes_clean(axs[0], "x₀", "x₁", "Unscaled: street is squeezed", ticks=False)
    Xs = StandardScaler().fit_transform(X); c2 = SVC(kernel="linear", C=100).fit(Xs, y); plot_svc(axs[1], c2, Xs, y, xr=(-2.2, 2.2), yr=(-2.2, 2.2))
    axes_clean(axs[1], "x₀ (scaled)", "x₁ (scaled)", "Scaled: much better street", ticks=False)
    f.tight_layout(); return f


@fig("f14_lift3d")
def _():
    from sklearn.datasets import make_circles
    X, y = make_circles(200, factor=0.35, noise=0.08, random_state=1)
    f = plt.figure(figsize=(8.2, 3.5))
    ax = f.add_subplot(1, 2, 1); ax.scatter(*X[y == 0].T, s=12, color=SKY, ec=NAVY, lw=0.3); ax.scatter(*X[y == 1].T, s=12, color=CORAL, ec=NAVY, lw=0.3, marker="s")
    ax.set_aspect("equal"); axes_clean(ax, "x₁", "x₂", "No straight line works in 2-D", ticks=False)
    ax2 = f.add_subplot(1, 2, 2, projection="3d"); z = X[:, 0] ** 2 + X[:, 1] ** 2
    ax2.scatter(X[y == 0, 0], X[y == 0, 1], z[y == 0], s=8, color=SKY); ax2.scatter(X[y == 1, 0], X[y == 1, 1], z[y == 1], s=8, color=CORAL)
    g1, g2 = np.meshgrid(np.linspace(-1.2, 1.2, 5), np.linspace(-1.2, 1.2, 5)); ax2.plot_surface(g1, g2, 0 * g1 + 0.42, color=PURPLE, alpha=0.25)
    ax2.set_title("Add x₁² + x₂²: a flat plane separates them", fontsize=11); ax2.set_xticks([]); ax2.set_yticks([]); ax2.set_zticks([]); ax2.view_init(18, 35)
    f.tight_layout(); return f


@fig("f14_kernel_trick")
def _():
    return '''digraph G { rankdir=LR; nodesep=0.3;
    a [label="x, z in original space\\n(2 features)" fillcolor="#DCEEFB"];
    b [label="φ(x), φ(z) in a huge\\n(even infinite) feature space" fillcolor="#FFE3E3"];
    c [label="dot product φ(x)ᵀφ(z)" fillcolor="#E8E3FF"];
    k [label="kernel K(x, z)\\ncomputed directly,\\ncheaply, in original space" fillcolor="#D7F5F2" style="rounded,filled,bold"];
    a->b [label=" expensive\\n mapping"]; b->c; a->k [label=" kernel trick:\\n skip the mapping!" color="#43AA8B" fontcolor="#43AA8B" penwidth=2]; k->c [label=" same number" style=dashed]; }'''


@fig("f14_rbf_grid")
def _():
    from sklearn.datasets import make_moons
    X, y = make_moons(120, noise=0.2, random_state=4)
    from sklearn.preprocessing import StandardScaler
    f, axs = plt.subplots(2, 2, figsize=(7.4, 5.4))
    for i, g in enumerate([0.1, 5]):
        for j, C in enumerate([0.1, 1000]):
            clf = SVC(kernel="rbf", gamma=g, C=C).fit(X, y); plot_svc(axs[i, j], clf, X, y, xr=(-1.6, 2.6), yr=(-1.2, 1.6), sv=False, margins=False)
            axes_clean(axs[i, j], title=f"γ = {g}, C = {C}", ticks=False)
    f.suptitle("RBF kernel: γ sets the reach of each point, C the tolerance for errors", fontsize=11.5, color=NAVY, weight="bold")
    f.tight_layout(); return f


@fig("f14_rbf_feature")
def _():
    f, axs = plt.subplots(1, 2, figsize=(8.2, 3.1))
    x = np.array([-4, -3, -2, -1, 0, 1, 2, 3, 4]); y = np.array([0, 0, 1, 1, 1, 1, 1, 0, 0])
    axs[0].scatter(x, np.zeros_like(x), c=[CORAL if v else SKY for v in y], s=60, ec=NAVY, zorder=3)
    t = np.linspace(-4.5, 4.5, 200)
    for l, c in [(-2, PURPLE), (1, GREEN)]:
        axs[0].plot(t, np.exp(-0.3 * (t - l) ** 2), color=c, lw=1.6); axs[0].scatter([l], [1.05], marker="v", s=60, color=c)
    axes_clean(axs[0], "x", "similarity", "Landmarks at −2 and 1 (γ = 0.3)")
    f1 = np.exp(-0.3 * (x + 2) ** 2); f2 = np.exp(-0.3 * (x - 1) ** 2)
    axs[1].scatter(f1, f2, c=[CORAL if v else SKY for v in y], s=60, ec=NAVY, zorder=3); axs[1].plot([0, 0.9], [0.9, 0], color=NAVY, ls="--")
    axes_clean(axs[1], "similarity to landmark −2", "similarity to landmark 1", "New features: linearly separable")
    f.tight_layout(); return f


@fig("f14_svr")
def _():
    rng = np.random.default_rng(2)
    x = np.sort(rng.uniform(0, 2, 50)); y = 4 + 3 * x + rng.normal(0, 0.6, 50)
    f, axs = plt.subplots(1, 2, figsize=(8.2, 3.1), sharey=True)
    for ax, eps in zip(axs, [0.3, 1.2]):
        m = SVR(kernel="linear", epsilon=eps, C=10).fit(x[:, None], y); t = np.linspace(0, 2, 50)[:, None]; p = m.predict(t)
        ax.fill_between(t[:, 0], p - eps, p + eps, color=SOFT[TEAL]); ax.plot(t, p, color=TEAL, lw=2.2); ax.plot(t, p - eps, color=TEAL, ls="--", lw=1); ax.plot(t, p + eps, color=TEAL, ls="--", lw=1)
        ax.scatter(x, y, s=16, color=GREY, ec=NAVY, lw=0.3); ax.scatter(x[m.support_], y[m.support_], s=90, facecolors="none", edgecolors=PURPLE, lw=1.6)
        axes_clean(ax, "x", "y", f"ε = {eps}")
    f.suptitle("SVR: points inside the ε-tube cost nothing", fontsize=12, color=NAVY, weight="bold")
    f.tight_layout(rect=(0, 0, 1, 0.92)); return f


@fig("f14_dual_alphas")
def _():
    X, y = two_blobs(seed=7, sep=2.4, n=20, std=0.7)
    clf = SVC(kernel="linear", C=1).fit(X, y)
    f, ax = plt.subplots(figsize=(5.6, 4.0))
    plot_svc(ax, clf, X, y, sv=False)
    a = np.abs(clf.dual_coef_[0])
    for (px, py), al in zip(clf.support_vectors_, a):
        ax.scatter([px], [py], s=60 + 250 * al / a.max(), facecolors="none", edgecolors=PURPLE, lw=2); ax.text(px + 0.12, py + 0.12, f"α={al:.2f}", fontsize=8.5, color=PURPLE)
    axes_clean(ax, title="Dual view: only points with α > 0 (support\nvectors) define the boundary", ticks=False)
    return f
