from figkit import *
from scipy import stats
from mpl_toolkits.mplot3d import Axes3D  # noqa


def lin_data(n=30, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.uniform(1, 9, n); y = 3 + 1.4 * x + rng.normal(0, 1.6, n)
    return x, y


@fig("f07_residuals")
def _():
    x, y = lin_data(16, 2)
    b1, b0 = np.polyfit(x, y, 1)
    f, axs = plt.subplots(1, 2, figsize=(8, 3.3))
    for ax in axs:
        ax.scatter(x, y, s=30, color=SKY, ec=NAVY, zorder=3); t = np.linspace(0, 10, 2); ax.plot(t, b0 + b1 * t, color=CORAL)
        ax.set_xlim(0, 10); ax.set_ylim(0, 20)
    for xi, yi in zip(x, y):
        axs[0].plot([xi, xi], [yi, b0 + b1 * xi], color=PURPLE, lw=1.3)
    axes_clean(axs[0], "x (study hours)", "y (score)", "Residuals: vertical gaps")
    for xi, yi in zip(x, y):
        r = yi - (b0 + b1 * xi)
        axs[1].add_patch(Rectangle((xi, b0 + b1 * xi), abs(r) * 0.42 * np.sign(1), r, fc=SOFT[SUN], ec=SUN, alpha=0.8))
    axes_clean(axs[1], "x", "y", "Least squares: minimise total square area")
    f.tight_layout(); return f


@fig("f07_cost_bowl")
def _():
    x, y = lin_data(30, 0)
    t0, t1 = np.meshgrid(np.linspace(-4, 10, 120), np.linspace(0, 2.8, 120))
    J = ((t0[..., None] + t1[..., None] * x - y) ** 2).mean(-1)
    f = plt.figure(figsize=(8.4, 3.6))
    ax = f.add_subplot(1, 2, 1, projection="3d")
    ax.plot_surface(t0, t1, J, cmap="viridis", alpha=0.85, lw=0, rstride=4, cstride=4)
    ax.set_xlabel("θ₀", fontsize=10); ax.set_ylabel("θ₁", fontsize=10); ax.set_zlabel("J", fontsize=10); ax.set_title("MSE cost surface: a bowl"); ax.view_init(28, -50)
    ax.tick_params(labelsize=7)
    ax2 = f.add_subplot(1, 2, 2)
    ax2.contour(t0, t1, J, levels=np.geomspace(J.min() + 0.2, J.max(), 18), cmap="viridis")
    b1, b0 = np.polyfit(x, y, 1); ax2.scatter([b0], [b1], marker="*", s=220, color=CORAL, ec=NAVY, zorder=3)
    ax2.text(b0 + 0.4, b1 + 0.1, "minimum =\nOLS solution", fontsize=9.5, bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.5)); axes_clean(ax2, "θ₀ (intercept)", "θ₁ (slope)", "Seen from above: contours")
    f.tight_layout(); return f


@fig("f07_projection")
def _():
    f = plt.figure(figsize=(5.4, 4.0)); ax = f.add_subplot(projection="3d")
    xx, yy = np.meshgrid(np.linspace(-1, 3, 5), np.linspace(-1, 3, 5)); ax.plot_surface(xx, yy, 0 * xx, color=SKY, alpha=0.25)
    y = np.array([2, 1.5, 2.2]); yh = np.array([2, 1.5, 0])
    ax.quiver(0, 0, 0, *y, color=NAVY, lw=2, arrow_length_ratio=0.08); ax.quiver(0, 0, 0, *yh, color=CORAL, lw=2, arrow_length_ratio=0.08)
    ax.plot([2, 2], [1.5, 1.5], [0, 2.2], color=PURPLE, ls="--", lw=2)
    ax.text(*y, "  y (targets)", fontsize=10, color=NAVY); ax.text(*yh, "  ŷ = Xθ", fontsize=10, color=CORAL)
    ax.text(2.1, 1.6, 1.1, "residual ⊥ plane", fontsize=9.5, color=PURPLE); ax.text(-1, 2.8, 0, "column space of X", fontsize=9.5, color=SKY)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([]); ax.view_init(22, -60)
    ax.set_title("Least squares = orthogonal projection")
    return f


@fig("f07_plane")
def _():
    rng = np.random.default_rng(1)
    x1, x2 = rng.uniform(0, 10, 60), rng.uniform(0, 10, 60); y = 2 + 1.2 * x1 + 0.6 * x2 + rng.normal(0, 1.5, 60)
    f = plt.figure(figsize=(5.4, 4.0)); ax = f.add_subplot(projection="3d")
    g1, g2 = np.meshgrid(np.linspace(0, 10, 10), np.linspace(0, 10, 10)); ax.plot_surface(g1, g2, 2 + 1.2 * g1 + 0.6 * g2, color=CORAL, alpha=0.25)
    ax.scatter(x1, x2, y, color=SKY, edgecolor=NAVY, s=18, depthshade=False)
    ax.set_xlabel("x₁ (area)", fontsize=9.5); ax.set_ylabel("x₂ (rooms)", fontsize=9.5); ax.set_zlabel("y (price)", fontsize=9.5); ax.tick_params(labelsize=7)
    ax.set_title("Two features: fitting a plane"); ax.view_init(20, -55)
    return f


@fig("f07_gauss_noise")
def _():
    x, y = lin_data(40, 4)
    f, ax = plt.subplots(figsize=(6.2, 3.4))
    ax.scatter(x, y, s=16, color=GREY, zorder=2); t = np.linspace(0, 10, 2); ax.plot(t, 3 + 1.4 * t, color=NAVY)
    for x0 in [2.5, 5.5, 8.5]:
        yy = np.linspace(-5, 5, 100); d = stats.norm.pdf(yy, 0, 1.6)
        ax.plot(x0 + 1.6 * d, 3 + 1.4 * x0 + yy, color=CORAL); ax.plot([x0, x0], [3 + 1.4 * x0 - 5, 3 + 1.4 * x0 + 5], color=CORAL, lw=0.8, ls=":")
    ax.text(0.3, 18, "y = θᵀx + ε,   ε ~ N(0, σ²)", fontsize=11, color=CORAL)
    axes_clean(ax, "x", "y", "Probabilistic view: a bell curve around the line")
    return f


@fig("f07_diagnostics")
def _():
    rng = np.random.default_rng(3)
    n = 200; fit = rng.uniform(0, 10, n)
    cases = [("Good: random cloud", rng.normal(0, 1, n), TEAL), ("Curve: non-linearity", 0.25 * (fit - 5) ** 2 - 2 + rng.normal(0, 0.7, n), PURPLE),
             ("Funnel: heteroscedasticity", rng.normal(0, 0.15 + 0.25 * fit, n), CORAL)]
    f, axs = plt.subplots(1, 3, figsize=(8.8, 2.7), sharey=True)
    for ax, (t, r, c) in zip(axs, cases):
        ax.scatter(fit, r, s=8, color=c); ax.axhline(0, color=NAVY, lw=1.2); axes_clean(ax, "fitted value", "residual" if ax is axs[0] else None, t)
    f.tight_layout(); return f


@fig("f07_r2")
def _():
    x, y = lin_data(14, 8)
    b1, b0 = np.polyfit(x, y, 1); ym = y.mean()
    f, axs = plt.subplots(1, 2, figsize=(8, 3.2), sharey=True)
    for ax, base, t, c in [(axs[0], lambda v: ym + 0 * v, f"SS_tot: errors of the mean line", CORAL), (axs[1], lambda v: b0 + b1 * v, "SS_res: errors of the regression line", TEAL)]:
        ax.scatter(x, y, s=26, color=SKY, ec=NAVY, zorder=3); tt = np.linspace(0, 10, 2); ax.plot(tt, base(tt), color=c)
        for xi, yi in zip(x, y):
            ax.plot([xi, xi], [yi, base(xi)], color=c, lw=1.2)
        axes_clean(ax, "x", "y", t)
    sst = ((y - ym) ** 2).sum(); sse = ((y - b0 - b1 * x) ** 2).sum()
    f.suptitle(f"R² = 1 − SS_res/SS_tot = 1 − {sse:.0f}/{sst:.0f} = {1 - sse/sst:.2f}", fontsize=12, color=NAVY, weight="bold")
    f.tight_layout(); return f


@fig("f07_adj_r2")
def _():
    rng = np.random.default_rng(0)
    n = 60; X = rng.normal(size=(n, 25)); y = 2 * X[:, 0] - X[:, 1] + rng.normal(0, 1.5, n)
    r2, ar2 = [], []
    for k in range(1, 26):
        A = np.c_[np.ones(n), X[:, :k]]; th = np.linalg.lstsq(A, y, rcond=None)[0]
        r = 1 - ((y - A @ th) ** 2).sum() / ((y - y.mean()) ** 2).sum(); r2.append(r); ar2.append(1 - (1 - r) * (n - 1) / (n - k - 1))
    f, ax = plt.subplots(figsize=(6, 3)); k = np.arange(1, 26)
    ax.plot(k, r2, "-o", ms=3, color=CORAL, label="R² (never decreases)"); ax.plot(k, ar2, "-o", ms=3, color=TEAL, label="adjusted R²")
    ax.axvline(2, color=GREY, ls=":"); ax.text(2.5, 0.69, "only 2 useful\nfeatures", fontsize=9.5)
    ax.legend(); axes_clean(ax, "number of features (the rest are pure noise)", "score", "Adding noise features inflates R²")
    return f


@fig("f07_lwr")
def _():
    rng = np.random.default_rng(2)
    x = np.sort(rng.uniform(0, 10, 60)); y = np.sin(x) + 0.3 * x + rng.normal(0, 0.25, 60)
    x0 = 6.2; tau = 0.8; w = np.exp(-(x - x0) ** 2 / (2 * tau ** 2))
    A = np.c_[np.ones_like(x), x]; th = np.linalg.solve(A.T @ (w[:, None] * A), A.T @ (w * y))
    f, ax = plt.subplots(figsize=(6.4, 3.4))
    ax.scatter(x, y, s=10 + 80 * w, color=PURPLE, alpha=0.35 + 0.6 * w, ec=NAVY, lw=0.3)
    t = np.linspace(x0 - 1.8, x0 + 1.8, 2); ax.plot(t, th[0] + th[1] * t, color=CORAL, lw=2.6, label="local line at x₀")
    preds = []
    for q in np.linspace(0, 10, 150):
        ww = np.exp(-(x - q) ** 2 / (2 * tau ** 2)); tt = np.linalg.solve(A.T @ (ww[:, None] * A) + 1e-9 * np.eye(2), A.T @ (ww * y)); preds.append(tt[0] + tt[1] * q)
    ax.plot(np.linspace(0, 10, 150), preds, color=NAVY, lw=1.6, ls="--", label="LWR curve (all x₀)")
    ax2 = ax.twinx(); ax2.fill_between(x, w, color=SOFT[SUN], alpha=0.6); ax2.set_ylim(0, 4); ax2.set_yticks([]); ax2.grid(False)
    ax.axvline(x0, color=GREY, ls=":"); ax.legend(loc="upper left", fontsize=9); axes_clean(ax, "x", "y", "Locally weighted regression (dot size = weight)")
    return f


@fig("f07_multicollinear")
def _():
    rng = np.random.default_rng(5)
    f, ax = plt.subplots(figsize=(6.0, 3.0))
    for r, c in [(0.0, TEAL), (0.9, SUN), (0.99, CORAL)]:
        coefs = []
        for _ in range(200):
            x1 = rng.normal(size=50); x2 = r * x1 + np.sqrt(1 - r ** 2) * rng.normal(size=50); y = x1 + x2 + rng.normal(0, 1, 50)
            coefs.append(np.linalg.lstsq(np.c_[x1, x2], y, rcond=None)[0][0])
        ax.hist(coefs, bins=40, alpha=0.6, color=c, label=f"corr(x₁,x₂) = {r}", density=True)
    ax.axvline(1, color=NAVY, ls="--"); ax.legend(fontsize=9); axes_clean(ax, "estimated coefficient of x₁ (true value = 1)", title="Multicollinearity makes coefficients wobble")
    return f
