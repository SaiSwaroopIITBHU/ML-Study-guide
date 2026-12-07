from figkit import *
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LinearRegression, Ridge, Lasso


def quad_data(m=60, seed=42):
    rng = np.random.default_rng(seed)
    X = 6 * rng.random((m, 1)) - 3; y = 0.5 * X[:, 0] ** 2 + X[:, 0] + 2 + rng.normal(0, 1, m)
    return X, y


@fig("f09_poly_fits")
def _():
    X, y = quad_data(30, 1)
    xx = np.linspace(-3, 3, 300)[:, None]
    f, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.scatter(X, y, s=24, color=GREY, ec=NAVY, lw=0.5, zorder=3)
    for d, c, l in [(1, SKY, "degree 1 (underfits)"), (2, GREEN, "degree 2 (good)"), (20, CORAL, "degree 20 (overfits)")]:
        m = make_pipeline(PolynomialFeatures(d, include_bias=False), StandardScaler(), LinearRegression()).fit(X, y)
        ax.plot(xx, m.predict(xx), color=c, label=l, lw=2.2)
    ax.set_ylim(-2, 10); ax.legend(loc="upper left"); axes_clean(ax, "x", "y", "Polynomial regression with different degrees")
    return f


@fig("f09_learning_curves")
def _():
    from sklearn.model_selection import learning_curve
    X, y = quad_data(200, 0)
    f, axs = plt.subplots(1, 2, figsize=(8.2, 3.2), sharey=True)
    for ax, d, t in [(axs[0], 1, "Linear model: underfitting"), (axs[1], 10, "Degree-10 model: overfitting")]:
        m = make_pipeline(PolynomialFeatures(d, include_bias=False), StandardScaler(), LinearRegression())
        sz, tr, va = learning_curve(m, X, y, train_sizes=np.linspace(0.02, 1, 30), cv=5, scoring="neg_root_mean_squared_error")
        ax.plot(sz, -tr.mean(1), color=SKY, label="train"); ax.plot(sz, -va.mean(1), color=CORAL, label="validation")
        ax.set_ylim(0, 3); ax.legend(loc="lower right"); axes_clean(ax, "training set size", "RMSE" if ax is axs[0] else None, t)
    axs[0].text(22, 2.3, "both high, close together\n→ more data won't help", fontsize=9.5)
    axs[1].text(62, 2.3, "gap between curves\n→ more data helps", fontsize=9.5)
    f.tight_layout(); return f


@fig("f09_darts")
def _():
    rng = np.random.default_rng(0)
    f, axs = plt.subplots(1, 4, figsize=(9, 2.6))
    for ax, (b, v, t) in zip(axs, [(0, 0.15, "low bias\nlow variance"), (0, 0.55, "low bias\nhigh variance"), (0.9, 0.15, "high bias\nlow variance"), (0.9, 0.55, "high bias\nhigh variance")]):
        for r, c in [(1.5, "#EEF2F7"), (1.0, SOFT[SKY]), (0.5, SOFT[CORAL])]:
            ax.add_patch(Circle((0, 0), r, fc=c, ec=GREY))
        ax.scatter([0], [0], marker="+", s=80, color=NAVY)
        p = rng.normal([b * 0.7, b * 0.7], v, (12, 2)); ax.scatter(*p.T, s=18, color=PURPLE, ec="white", zorder=3)
        ax.set_xlim(-1.6, 1.6); ax.set_ylim(-1.6, 1.6); ax.set_aspect("equal"); ax.axis("off"); ax.set_title(t, fontsize=10.5)
    f.suptitle("Each dot = a model trained on a different sample. Centre = truth.", fontsize=11, color=NAVY)
    f.tight_layout(rect=(0, 0, 1, 0.88)); return f


@fig("f09_tradeoff")
def _():
    c = np.linspace(0.3, 10, 200); bias2 = 4 / c ** 1.3; var = 0.04 * c ** 1.6; noise = 0.5 + 0 * c
    f, ax = plt.subplots(figsize=(6.2, 3.3))
    ax.plot(c, bias2, color=SKY, label="bias²"); ax.plot(c, var, color=CORAL, label="variance"); ax.plot(c, noise, color=GREY, ls=":", label="irreducible noise")
    tot = bias2 + var + noise; ax.plot(c, tot, color=NAVY, lw=3, label="total expected error"); i = np.argmin(tot)
    ax.scatter([c[i]], [tot[i]], marker="*", s=220, color=SUN, ec=NAVY, zorder=3); ax.text(c[i], tot[i] + 0.4, "sweet spot", ha="center", fontsize=10, weight="bold")
    ax.text(1.0, 4.3, "underfitting", color=SKY, fontsize=10); ax.text(7.6, 4.3, "overfitting", color=CORAL, fontsize=10)
    ax.set_ylim(0, 5); ax.legend(loc="upper center", fontsize=9); axes_clean(ax, "model complexity →", "error", "The bias–variance trade-off", ticks=False)
    return f


@fig("f09_bv_sim")
def _():
    rng = np.random.default_rng(1)
    truth = lambda x: np.sin(1.5 * x)
    xx = np.linspace(-3, 3, 200)[:, None]
    f, axs = plt.subplots(1, 2, figsize=(8.2, 3.0), sharey=True)
    for ax, d, t in [(axs[0], 1, "degree 1: all fits agree, all wrong"), (axs[1], 12, "degree 12: right on average, wild")]:
        preds = []
        for _ in range(25):
            X = rng.uniform(-3, 3, (25, 1)); y = truth(X[:, 0]) + rng.normal(0, 0.3, 25)
            m = make_pipeline(PolynomialFeatures(d, include_bias=False), StandardScaler(), LinearRegression()).fit(X, y)
            p = np.clip(m.predict(xx), -3, 3); preds.append(p); ax.plot(xx, p, color=PURPLE, alpha=0.18, lw=1)
        ax.plot(xx, np.mean(preds, 0), color=CORAL, lw=2.5, label="average fit"); ax.plot(xx, truth(xx), color=NAVY, ls="--", lw=2, label="truth")
        ax.set_ylim(-2.2, 2.2); axes_clean(ax, "x", title=t)
    axs[0].legend(loc="lower right", fontsize=9)
    f.tight_layout(); return f


@fig("f09_ridge_fits")
def _():
    X, y = quad_data(25, 3)
    xx = np.linspace(-3, 3, 300)[:, None]
    f, ax = plt.subplots(figsize=(6.2, 3.4))
    ax.scatter(X, y, s=24, color=GREY, ec=NAVY, lw=0.5, zorder=3)
    for a, c in [(1e-8, CORAL), (0.1, SUN), (10, GREEN), (1000, SKY)]:
        m = make_pipeline(PolynomialFeatures(12, include_bias=False), StandardScaler(), Ridge(alpha=a)).fit(X, y)
        ax.plot(xx, m.predict(xx), color=c, label=f"α = {a:g}")
    ax.set_ylim(-2, 10); ax.legend(loc="upper left", fontsize=9); axes_clean(ax, "x", "y", "Ridge on degree-12 features: α smooths the curve")
    return f


@fig("f09_l1_l2_geometry")
def _():
    f, axs = plt.subplots(1, 2, figsize=(8, 3.8))
    x, y = np.meshgrid(np.linspace(-1.5, 3.5, 300), np.linspace(-1.5, 3.5, 300))
    c = np.array([2.2, 1.3]); A = np.array([[1.0, 0.5], [0.5, 0.7]])
    d = np.stack([x - c[0], y - c[1]], -1); J = np.einsum("...i,ij,...j", d, A, d)
    for ax, kind in zip(axs, ["L2 (ridge)", "L1 (lasso)"]):
        ax.contour(x, y, J, levels=[0.15, 0.5, 1.0, 1.8, 2.9], colors=[PURPLE], linewidths=1.2)
        ax.scatter(*c, color=PURPLE, s=40); ax.text(c[0] + 0.1, c[1] + 0.1, "unregularised\noptimum", fontsize=9, color=PURPLE)
        if kind.startswith("L2"):
            ax.add_patch(Circle((0, 0), 1, fc=SOFT[SKY], ec=SKY, lw=2)); p = np.array([0.84, 0.54])
        else:
            ax.add_patch(Polygon([[1, 0], [0, 1], [-1, 0], [0, -1]], fc=SOFT[CORAL], ec=CORAL, lw=2)); p = np.array([1.0, 0.0])
        ax.scatter(*p, marker="*", s=240, color=SUN, ec=NAVY, zorder=4)
        ax.axhline(0, color=GREY, lw=0.8); ax.axvline(0, color=GREY, lw=0.8); ax.set_aspect("equal")
        ax.set_xlim(-1.5, 3.5); ax.set_ylim(-1.5, 3.2); axes_clean(ax, "θ₁", "θ₂", kind); ax.grid(False)
    axs[1].text(1.1, -0.45, "touches at a corner\n→ θ₂ = 0 exactly", fontsize=9.5, color=CORAL)
    axs[0].text(0.95, -0.7, "touches smoothly\n→ both non-zero", fontsize=9.5, color=SKY)
    f.tight_layout(); return f


@fig("f09_ridge_path")
def _():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(100, 6)); X[:, 1] = X[:, 0] + 0.1 * rng.normal(size=100); y = X @ np.array([3, 1, -2, 0.5, 0, 1.5]) + rng.normal(0, 1, 100)
    alphas = np.logspace(-2, 4, 80); coefs = np.array([Ridge(alpha=a).fit(X, y).coef_ for a in alphas])
    f, ax = plt.subplots(figsize=(6.0, 3.0))
    for i in range(6):
        ax.plot(alphas, coefs[:, i], color=CYCLE[i], lw=2)
    ax.set_xscale("log"); ax.axhline(0, color=GREY, lw=0.8)
    axes_clean(ax, "α (log scale)", "coefficient", "Ridge path: weights shrink smoothly, never exactly 0")
    return f


@fig("f09_early_stopping")
def _():
    rng = np.random.default_rng(1); e = np.arange(500)
    tr = 0.3 + 2.5 * np.exp(-e / 60) + rng.normal(0, 0.015, 500)
    va = 0.6 + 2.5 * np.exp(-e / 60) + 0.0000045 * np.maximum(e - 120, 0) ** 2.2 + rng.normal(0, 0.02, 500)
    f, ax = plt.subplots(figsize=(6.4, 3.0))
    ax.plot(e, tr, color=SKY, label="training"); ax.plot(e, va, color=CORAL, label="validation")
    i = np.argmin(va); ax.axvline(e[i], color=NAVY, ls="--"); ax.scatter([e[i]], [va[i]], marker="*", s=220, color=SUN, ec=NAVY, zorder=3)
    ax.text(e[i] + 8, va[i] + 0.55, "best model:\nstop here", fontsize=10, weight="bold")
    ax.legend(); axes_clean(ax, "epoch", "RMSE", "Early stopping")
    return f


@fig("f09_priors")
def _():
    t = np.linspace(-4, 4, 400)
    f, ax = plt.subplots(figsize=(6.0, 2.9))
    ax.plot(t, np.exp(-t ** 2 / 2) / np.sqrt(2 * np.pi), color=SKY, label="Gaussian prior → ridge (L2)")
    ax.plot(t, 0.5 * np.exp(-np.abs(t)) * 1.25, color=CORAL, label="Laplace prior → lasso (L1)")
    ax.legend(); axes_clean(ax, "weight value θⱼ", "prior density", "Regularisation = a prior belief that weights are small")
    ax.annotate("sharp peak at 0:\nloves exact zeros", (0, 0.62), (1.4, 0.5), fontsize=9.5, arrowprops=dict(arrowstyle="->"))
    return f


@fig("f09_validation_curve")
def _():
    from sklearn.model_selection import validation_curve
    X, y = quad_data(80, 5)
    m = make_pipeline(PolynomialFeatures(12, include_bias=False), StandardScaler(), Ridge())
    alphas = np.logspace(-6, 4, 30)
    tr, va = validation_curve(m, X, y, param_name="ridge__alpha", param_range=alphas, cv=5, scoring="neg_root_mean_squared_error")
    f, ax = plt.subplots(figsize=(6.0, 3.0))
    ax.plot(alphas, -tr.mean(1), color=SKY, label="train"); ax.plot(alphas, -va.mean(1), color=CORAL, label="validation")
    i = np.argmin(-va.mean(1)); ax.scatter([alphas[i]], [-va.mean(1)[i]], marker="*", s=200, color=SUN, ec=NAVY, zorder=3)
    ax.set_xscale("log"); ax.legend(); ax.set_ylim(0.5, 3)
    ax.text(1e-5, 2.5, "overfit", color=CORAL, fontsize=10); ax.text(300, 2.5, "underfit", color=SKY, fontsize=10)
    axes_clean(ax, "α", "RMSE", "Choosing α by cross-validation")
    return f
