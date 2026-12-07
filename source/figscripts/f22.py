from figkit import *


def deep_stats(act, init, layers=10, width=200, seed=0):
    rng = np.random.default_rng(seed); x = rng.normal(0, 1, (500, width)); acts = []; Ws = []
    for l in range(layers):
        std = {"small": 0.01, "normal1": 1.0, "xavier": np.sqrt(1 / width), "he": np.sqrt(2 / width)}[init]
        W = rng.normal(0, std, (width, width)); Ws.append(W); z = x @ W
        x = {"tanh": np.tanh, "relu": lambda v: np.maximum(0, v), "sigmoid": lambda v: 1 / (1 + np.exp(-v))}[act](z); acts.append(x)
    return acts


@fig("f22_vanish")
def _():
    rng = np.random.default_rng(1); L = 20
    f, ax = plt.subplots(figsize=(6.2, 3.0))
    for act, c, d in [("sigmoid", CORAL, lambda z: (1 / (1 + np.exp(-z))) * (1 - 1 / (1 + np.exp(-z)))), ("tanh (Xavier init)", SUN, lambda z: 1 - np.tanh(z) ** 2), ("ReLU (He init)", TEAL, lambda z: (z > 0) * 1.0)]:
        g = 1.0; norms = []
        for l in range(L):
            z = rng.normal(0, 1, 200); W = rng.normal(0, np.sqrt((2 if "ReLU" in act else 1) / 200), (200, 200))
            g = g * np.sqrt((d(z) ** 2).mean() * 200 * W.var()); norms.append(g)
        ax.plot(range(L, 0, -1), norms, "-o", ms=3, color=c, label=act)
    ax.set_yscale("log"); ax.legend(fontsize=9); axes_clean(ax, "layer (output → input)", "gradient size (relative)", "Gradients flowing back through 20 layers")
    return f


@fig("f22_act_hist")
def _():
    f, axs = plt.subplots(2, 5, figsize=(9.4, 3.9), sharey="row")
    for r, (act, init, t) in enumerate([("tanh", "normal1", "tanh\nN(0, 1) init"), ("relu", "he", "ReLU\nHe init")]):
        acts = deep_stats(act, init)
        for j, l in enumerate([0, 2, 4, 7, 9]):
            axs[r, j].hist(acts[l].ravel(), bins=40, color=CORAL if r == 0 else TEAL, range=(-1, 1) if act == "tanh" else (0, 3)); axs[r, j].set_yticks([]); axs[r, j].tick_params(labelsize=7.5); axs[r, j].set_xticks([-1, 0, 1] if act == "tanh" else [0, 1, 2, 3])
            if r == 0: axs[r, j].set_title(f"layer {l+1}", fontsize=10)
        axs[r, 0].set_ylabel(t, fontsize=10, color=CORAL if r == 0 else TEAL, weight="bold")
    f.suptitle("Activations per layer: tanh with N(0, 1) weights saturates at ±1; ReLU with He init stays healthy", fontsize=11, color=NAVY)
    f.tight_layout(rect=(0, 0, 1, 0.92)); return f


@fig("f22_batchnorm")
def _():
    return '''digraph G { rankdir=LR; nodesep=0.2;
    a [label="mini-batch of\\npre-activations z" fillcolor="#FFF8E7"];
    b [label="μ_B, σ²_B\\n(batch mean, variance)" fillcolor="#DCEEFB"];
    c [label="normalise\\nẑ = (z − μ_B) / √(σ²_B + ε)" fillcolor="#E8E3FF"];
    d [label="scale & shift\\ny = γ ⊙ ẑ + β\\n(learned)" fillcolor="#D7F5F2"];
    e [label="activation" fillcolor="#FFE3E3"];
    a->b->c->d->e; r [label="inference: use running averages\\nof μ and σ² from training" shape=note fillcolor="white"]; b->r [style=dashed]; }'''


@fig("f22_bn_curves")
def _():
    e = np.arange(1, 31); rng = np.random.default_rng(2)
    f, ax = plt.subplots(figsize=(6.0, 2.9))
    ax.plot(e, 0.45 + 1.8 * np.exp(-e / 9) + rng.normal(0, 0.02, 30), color=GREY, label="no batch norm")
    ax.plot(e, 0.32 + 1.8 * np.exp(-e / 3) + rng.normal(0, 0.015, 30), color=PURPLE, label="with batch norm")
    ax.legend(); axes_clean(ax, "epoch", "validation loss", "Batch norm: faster, more stable training")
    return f


def ravine_paths():
    a, b = 0.1, 2.0; grad = lambda p: np.array([2 * a * p[0], 2 * b * p[1]])
    res = {}
    for name in ["SGD", "Momentum", "RMSProp", "Adam"]:
        p = np.array([-4.5, 1.2]); v = np.zeros(2); s = np.zeros(2); path = [p.copy()]
        for t in range(1, 60):
            g = grad(p)
            if name == "SGD": p = p - 0.42 * g
            elif name == "Momentum": v = 0.85 * v - 0.08 * g; p = p + v
            elif name == "RMSProp": s = 0.9 * s + 0.1 * g ** 2; p = p - 0.12 * g / (np.sqrt(s) + 1e-8)
            else:
                v = 0.9 * v + 0.1 * g; s = 0.999 * s + 0.001 * g ** 2; vh = v / (1 - 0.9 ** t); sh = s / (1 - 0.999 ** t); p = p - 0.25 * vh / (np.sqrt(sh) + 1e-8)
            path.append(p.copy())
        res[name] = np.array(path)
    return res, a, b


@fig("f22_optimizers")
def _():
    res, a, b = ravine_paths()
    xx, yy = np.meshgrid(np.linspace(-5, 1.5, 200), np.linspace(-1.6, 1.6, 200))
    f, axs = plt.subplots(2, 2, figsize=(8.2, 4.6), sharex=True, sharey=True)
    for ax, (n, p), c in zip(axs.ravel(), res.items(), [GREY, SKY, PURPLE, CORAL]):
        ax.contour(xx, yy, a * xx ** 2 + b * yy ** 2, levels=14, colors="#C9D1DC", linewidths=0.7)
        ax.plot(*p.T, "-o", ms=2.2, lw=1.2, color=c); ax.scatter([0], [0], marker="*", s=140, color=SUN, ec=NAVY, zorder=3)
        axes_clean(ax, title=n, ticks=False)
    f.suptitle("60 steps on a long, narrow valley", fontsize=11.5, color=NAVY, weight="bold")
    f.tight_layout(); return f


@fig("f22_momentum_ball")
def _():
    x = np.linspace(-3, 3, 300); y = 0.3 * x ** 2 + 0.25 * np.sin(5 * x) + 0.2
    f, ax = plt.subplots(figsize=(6.2, 2.8))
    ax.plot(x, y, color=NAVY); ax.add_patch(Circle((-2.2, 0.3 * 4.84 + 0.25 * np.sin(-11) + 0.45), 0.2, fc=CORAL, ec=NAVY, zorder=3))
    ax.annotate("", (-1.0, 0.55), (-2.0, 1.4), arrowprops=dict(arrowstyle="-|>", color=CORAL, lw=2.5)); ax.text(-1.6, 1.55, "velocity carries it\nthrough small bumps", fontsize=9.5, color=CORAL)
    ax.set_aspect("auto"); axes_clean(ax, "θ", "loss", "Momentum: a ball rolling downhill", ticks=False)
    return f


@fig("f22_lr_finder")
def _():
    lr = np.logspace(-6, 1, 200); rng = np.random.default_rng(0)
    loss = 2.3 - 1.6 / (1 + np.exp(-(np.log10(lr) + 3.5) * 2.5)) + np.exp((np.log10(lr) + 0.6) * 3) + rng.normal(0, 0.02, 200)
    f, ax = plt.subplots(figsize=(6.0, 2.8))
    ax.plot(lr, loss, color=PURPLE); ax.set_xscale("log"); ax.set_ylim(0.4, 3)
    ax.axvline(lr[np.argmin(loss)] / 10, color=CORAL, ls="--"); ax.text(lr[np.argmin(loss)] / 9, 2.6, "pick ≈ 10× below\nthe minimum", fontsize=9.5, color=CORAL)
    axes_clean(ax, "learning rate (increased every batch)", "loss", "Learning-rate range test")
    return f


@fig("f22_warmup_cosine")
def _():
    t = np.arange(0, 1000); w = 60
    lr = np.where(t < w, t / w, 0.5 * (1 + np.cos(np.pi * (t - w) / (1000 - w))))
    one = np.where(t < 450, 0.1 + 0.9 * t / 450, np.where(t < 900, 1 - 0.9 * (t - 450) / 450, 0.1 - 0.09 * (t - 900) / 100))
    f, ax = plt.subplots(figsize=(6.2, 2.8))
    ax.plot(t, lr, color=PURPLE, label="linear warm-up + cosine decay (transformers)"); ax.plot(t, one, color=SUN, label="1cycle")
    ax.legend(fontsize=8.5, loc="upper right"); axes_clean(ax, "training step", "learning rate (× max)", "Modern schedules")
    return f


@fig("f22_dropout")
def _():
    f, axs = plt.subplots(1, 2, figsize=(8.2, 3.1))
    for ax, drop, t in [(axs[0], [], "full network (inference)"), (axs[1], [(1, 1), (1, 3), (2, 0), (2, 4)], "one training step with dropout p = 0.4")]:
        ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(-0.6, 5.2)
        layers = [4, 5, 5, 2]; xs = np.linspace(1, 9, 4)
        pos = [[(xs[i], 4.4 - j * (4.4 / max(1, k - 1)) if k > 1 else 2.2) for j in range(k)] for i, k in enumerate(layers)]
        pos[3] = [(xs[3], 3.0), (xs[3], 1.4)]; pos[0] = [(xs[0], 3.9 - j * 1.1) for j in range(4)]
        for i in range(3):
            for a_, pa in enumerate(pos[i]):
                for b_, pb in enumerate(pos[i + 1]):
                    if (i, a_) in drop or (i + 1, b_) in drop: continue
                    ax.plot([pa[0], pb[0]], [pa[1], pb[1]], color="#B7C0CE", lw=0.8)
        for i, layer in enumerate(pos):
            for j, (x, y) in enumerate(layer):
                dead = (i, j) in drop
                ax.add_patch(Circle((x, y), 0.3, fc="white" if dead else SOFT[PURPLE if 0 < i < 3 else SKY if i == 0 else CORAL], ec=GREY if dead else NAVY, lw=1.3, ls="--" if dead else "-"))
                if dead: ax.text(x, y, "✕", ha="center", va="center", color=CORAL, fontsize=12)
        ax.set_title(t, fontsize=11)
    f.tight_layout(); return f


@fig("f22_reg_curves")
def _():
    e = np.arange(1, 61); rng = np.random.default_rng(3)
    f, axs = plt.subplots(1, 2, figsize=(8.2, 2.9), sharey=True)
    for ax, gap, t in [(axs[0], True, "No regularisation"), (axs[1], False, "Dropout + weight decay")]:
        tr = 0.15 + 1.5 * np.exp(-e / (6 if gap else 9)) - (0.13 * (e / 60) if gap else 0)
        va = 0.42 + 1.4 * np.exp(-e / 8) + (0.006 * np.maximum(e - 12, 0) if gap else 0) - (0 if gap else 0.12)
        ax.plot(e, tr + rng.normal(0, 0.01, 60), color=SKY, label="train"); ax.plot(e, va + rng.normal(0, 0.015, 60), color=CORAL, label="validation")
        ax.legend(); axes_clean(ax, "epoch", "loss" if ax is axs[0] else None, t)
    f.tight_layout(); return f


@fig("f22_augment")
def _():
    from sklearn.datasets import load_sample_image
    from scipy import ndimage
    img = load_sample_image("china.jpg")[60:380, 100:520]
    rng = np.random.default_rng(0)
    variants = [("original", img), ("flip", img[:, ::-1]), ("crop + zoom", img[60:260, 120:380]), ("rotate 15°", np.clip(ndimage.rotate(img, 15, reshape=False, mode="reflect"), 0, 255).astype(np.uint8)),
                ("brightness", np.clip(img * 1.4, 0, 255).astype(np.uint8)), ("colour jitter", np.clip(img * np.array([1.2, 0.9, 0.8]), 0, 255).astype(np.uint8))]
    f, axs = plt.subplots(1, 6, figsize=(9.6, 1.9))
    for ax, (t, im) in zip(axs, variants): ax.imshow(im); ax.set_title(t, fontsize=9.5); ax.axis("off")
    f.tight_layout(); return f


@fig("f22_label_smooth")
def _():
    f, axs = plt.subplots(1, 2, figsize=(7.6, 2.6), sharey=True)
    k = 5; hard = np.eye(k)[2]; soft = hard * (1 - 0.1) + 0.1 / k
    for ax, v, t, c in [(axs[0], hard, "hard one-hot target", SKY), (axs[1], soft, "label smoothing ε = 0.1", PURPLE)]:
        ax.bar(range(k), v, color=c, ec=NAVY)
        for i, x in enumerate(v): ax.text(i, x + 0.02, f"{x:.2f}", ha="center", fontsize=9)
        ax.set_xticks(range(k)); ax.set_xticklabels(["cat", "dog", "fox", "owl", "pig"]); axes_clean(ax, title=t)
    f.tight_layout(); return f


@fig("f22_clipping")
def _():
    f, ax = plt.subplots(figsize=(5.4, 3.4))
    g = np.array([3.2, 1.8]); n = np.linalg.norm(g); gc = g / n * 1.0
    ax.add_patch(Circle((0, 0), 1.0, fill=False, ec=GREY, ls="--")); ax.text(-1.15, 1.1, "‖g‖ ≤ 1", color=GREY, fontsize=10)
    ax.annotate("", g, (0, 0), arrowprops=dict(arrowstyle="-|>", color=CORAL, lw=2.4)); ax.text(*(g + [0.05, 0.05]), "exploding gradient", color=CORAL, fontsize=10)
    ax.annotate("", gc, (0, 0), arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=2.4)); ax.text(1.05, -0.1, "clipped by norm:\nsame direction", color=TEAL, fontsize=10, va="top")
    ax.annotate("", (1, 1), (0, 0), arrowprops=dict(arrowstyle="-|>", color=PURPLE, lw=1.6, ls="--")); ax.text(0.4, 1.15, "clipped by value:\ndirection changes!", color=PURPLE, fontsize=9.5)
    ax.set_xlim(-1.2, 4.2); ax.set_ylim(-1.2, 2.6); ax.set_aspect("equal"); axes_clean(ax, "g₁", "g₂", "Gradient clipping")
    return f
