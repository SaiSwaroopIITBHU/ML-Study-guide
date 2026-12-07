from figkit import *


@fig("f08_steps_1d")
def _():
    J = lambda t: (t - 3) ** 2 + 1; dJ = lambda t: 2 * (t - 3)
    f, axs = plt.subplots(1, 3, figsize=(9, 2.9), sharey=True)
    t = np.linspace(-1.5, 7.5, 200)
    for ax, lr, title, c in zip(axs, [0.08, 0.45, 1.04], ["η too small: crawls", "η just right", "η too large: diverges"], [SKY, GREEN, CORAL]):
        ax.plot(t, J(t), color=NAVY, lw=1.8)
        p = -1.0; xs = [p]
        for _ in range(8):
            p = p - lr * dJ(p); xs.append(p)
        xs = np.array(xs); ax.plot(xs, J(xs), "-o", color=c, ms=5, lw=1.4)
        ax.set_ylim(0, 25); ax.set_xlim(-1.8, 7.8); axes_clean(ax, "θ", "J(θ)" if ax is axs[0] else None, title)
    f.tight_layout(); return f


@fig("f08_loss_curves")
def _():
    f, ax = plt.subplots(figsize=(6.0, 3.2))
    it = np.arange(60)
    ax.plot(it, 10 * np.exp(-it / 40) + 1, color=SKY, label="too small")
    ax.plot(it, 10 * np.exp(-it / 6) + 1, color=GREEN, label="good")
    ax.plot(it, 1 + 10 * np.exp(-it / 6) + 1.5 * np.abs(np.sin(it)) * np.exp(-it / 25), color=SUN, label="a bit high (bouncy)")
    ax.plot(it[:25], 1 + 10 * 1.15 ** it[:25] / 1.15 ** 0, color=CORAL, label="too high")
    ax.set_ylim(0, 14); ax.legend(); axes_clean(ax, "iteration", "training loss", "Loss curves tell you about η")
    return f


@fig("f08_paths")
def _():
    rng = np.random.default_rng(1)
    X = 2 * rng.random((100, 1)); y = 4 + 3 * X[:, 0] + rng.normal(0, 1, 100); Xb = np.c_[np.ones(100), X]
    def grad(th, idx): Xi, yi = Xb[idx], y[idx]; return 2 / len(idx) * Xi.T @ (Xi @ th - yi)
    paths = {}
    for name, bs, eta, n in [("batch", 100, 0.1, 60), ("mini-batch (20)", 20, 0.1, 60), ("stochastic (1)", 1, 0.05, 300)]:
        th = np.array([0.5, 0.5]); p = [th.copy()]
        for k in range(n):
            idx = rng.choice(100, bs, replace=False); th = th - eta * grad(th, idx); p.append(th.copy())
        paths[name] = np.array(p)
    f, ax = plt.subplots(figsize=(5.8, 4.0))
    t0, t1 = np.meshgrid(np.linspace(0, 5, 100), np.linspace(0, 5, 100))
    Jg = ((t0[..., None] + t1[..., None] * X[:, 0] - y) ** 2).mean(-1)
    ax.contour(t0, t1, Jg, levels=np.geomspace(1, 40, 14), colors="#C9D1DC", linewidths=0.8)
    for (n, p), c, lw in zip(paths.items(), [SKY, GREEN, CORAL], [2.6, 1.8, 1.0]):
        ax.plot(*p.T, "-", color=c, lw=lw, label=n, alpha=0.9)
    ax.scatter([4.2], [2.8], marker="*", s=220, color=SUN, ec=NAVY, zorder=4)
    ax.legend(loc="lower right"); axes_clean(ax, "θ₀", "θ₁", "Paths in parameter space")
    return f


@fig("f08_sgd_noise")
def _():
    rng = np.random.default_rng(3); it = np.arange(400)
    base = 0.3 + 3 * np.exp(-it / 60)
    f, ax = plt.subplots(figsize=(6.4, 2.8))
    ax.plot(it, base + rng.normal(0, 0.35, 400) * (0.4 + base / 3), color=CORAL, lw=0.8, alpha=0.8, label="SGD (per step)")
    ax.plot(it, base + rng.normal(0, 0.08, 400), color=GREEN, lw=1.2, label="mini-batch")
    ax.plot(it, base, color=NAVY, lw=2, label="batch")
    ax.legend(); axes_clean(ax, "step", "loss", "Smaller batches → noisier descent")
    return f


@fig("f08_schedule")
def _():
    f, ax = plt.subplots(figsize=(6.4, 2.8)); t = np.arange(0, 100)
    ax.plot(t, 0.1 * np.ones_like(t), color=GREY, ls=":", label="constant")
    ax.plot(t, 0.1 / (1 + t / 20), color=SKY, label="power: η₀/(1 + t/s)")
    ax.plot(t, 0.1 * 0.5 ** (t // 25), color=CORAL, label="step / piecewise")
    ax.plot(t, 0.1 * 0.97 ** t, color=PURPLE, label="exponential")
    ax.plot(t, 0.05 * (1 + np.cos(np.pi * t / 100)), color=GREEN, label="cosine")
    ax.legend(fontsize=8.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.2)); axes_clean(ax, "epoch", "learning rate", "Learning-rate schedules")
    return f


@fig("f08_epochs")
def _():
    f, ax = canvas(7.6, 2.4, (0, 15.2), (0, 4.8))
    hand(ax, 7.6, 4.3, "dataset of 1,000 rows, batch size 100 → 10 steps per epoch", fs=13, color=NAVY)
    for e in range(2):
        for b in range(10):
            box(ax, 0.3 + e * 7.5 + b * 0.7, 1.9, 0.62, 1.4, "", [SKY, CORAL][e], r=0.06)
        hand(ax, 3.8 + e * 7.5, 1.2, f"epoch {e+1} (shuffled)", fs=12, color=[SKY, CORAL][e])
    hand(ax, 0.6, 0.4, "↑ one gradient step per mini-batch", fs=11, color=GREY, ha="left")
    return f


@fig("f08_saddle")
def _():
    f = plt.figure(figsize=(8.6, 3.4))
    ax = f.add_subplot(1, 2, 1, projection="3d")
    x, y = np.meshgrid(np.linspace(-2, 2, 60), np.linspace(-2, 2, 60)); z = x ** 2 - y ** 2
    ax.plot_surface(x, y, z, cmap="coolwarm", alpha=0.85, lw=0); ax.scatter([0], [0], [0], color=NAVY, s=40)
    ax.set_title("Saddle point: gradient = 0,\nbut not a minimum", fontsize=11); ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
    ax2 = f.add_subplot(1, 2, 2)
    t = np.linspace(-3, 6, 400); J = 0.08 * t ** 4 - 0.5 * t ** 3 + 0.4 * t ** 2 + 2.6 * t + 6
    J = np.where((t > 1.2) & (t < 2.6), J[np.argmin(np.abs(t - 1.2))] - 0.05 * (t - 1.2), J)
    ax2.plot(t, J, color=PURPLE)
    ax2.annotate("plateau: tiny gradients", (1.9, J[np.argmin(np.abs(t - 1.9))]), (-2.5, 22), fontsize=9.5, arrowprops=dict(arrowstyle="->"))
    i = np.argmin(J); ax2.scatter([t[i]], [J[i]], marker="*", s=180, color=SUN, ec=NAVY, zorder=3)
    axes_clean(ax2, "θ", "J(θ)", "Plateaus slow gradient descent down", ticks=False)
    f.tight_layout(); return f


@fig("f08_newton")
def _():
    f, ax = plt.subplots(figsize=(6.2, 3.3))
    g = lambda t: np.exp(t) - 2 * t; dg = lambda t: np.exp(t) - 2; ddg = lambda t: np.exp(t)
    t = np.linspace(-1, 2.2, 200); ax.plot(t, g(t), color=NAVY)
    p = 2.0
    for k in range(3):
        q = lambda s: g(p) + dg(p) * (s - p) + 0.5 * ddg(p) * (s - p) ** 2
        s = np.linspace(p - 1.6, p + 0.4, 50); ax.plot(s, q(s), color=[CORAL, SUN, GREEN][k], ls="--", lw=1.4)
        pn = p - dg(p) / ddg(p); ax.annotate("", (pn, g(pn)), (p, g(p)), arrowprops=dict(arrowstyle="-|>", color=[CORAL, SUN, GREEN][k], lw=1.8)); p = pn
    ax.scatter([np.log(2)], [g(np.log(2))], marker="*", s=200, color=SUN, ec=NAVY, zorder=4)
    ax.set_ylim(0.3, 6); axes_clean(ax, "θ", "J(θ)", "Newton's method: jump to the bottom of a local parabola")
    return f


@fig("f08_gd_from_scratch")
def _():
    rng = np.random.default_rng(42)
    X = 2 * rng.random(100); y = 4 + 3 * X + rng.normal(0, 1, 100)
    f, axs = plt.subplots(1, 2, figsize=(8, 3.1))
    axs[0].scatter(X, y, s=10, color=GREY)
    th = np.array([0., 0.]); Xb = np.c_[np.ones(100), X]; hist = []
    for k in range(60):
        th -= 0.1 * 2 / 100 * Xb.T @ (Xb @ th - y); hist.append(((Xb @ th - y) ** 2).mean())
        if k in (0, 2, 5, 15, 59):
            t = np.linspace(0, 2, 2); axs[0].plot(t, th[0] + th[1] * t, color=plt.cm.viridis(k / 60), lw=1.5, label=f"step {k+1}")
    axs[0].legend(fontsize=8); axes_clean(axs[0], "x", "y", "The line improves each step")
    axs[1].plot(hist, color=CORAL); axs[1].set_yscale("log"); axes_clean(axs[1], "step", "MSE (log)", "Loss falls, then flattens")
    f.tight_layout(); return f
