from figkit import *


@fig("f20_neuron")
def _():
    f, ax = canvas(8, 3.4, (0, 16), (0, 6.8))
    for i, (y, t) in enumerate([(5.6, "x₁"), (4.1, "x₂"), (2.6, "x₃"), (1.1, "1")]):
        ax.add_patch(Circle((1.0, y), 0.45, fc=SOFT[SKY] if i < 3 else SOFT[GREY], ec=SKY if i < 3 else GREY, lw=1.8))
        label(ax, 1.0, y, t, fs=10.5); arrow(ax, (1.45, y), (6.3, 3.5), color=GREY, lw=1.3, text=["w₁", "w₂", "w₃", "b"][i], fs=10, toff=(-1.2, 0.35 * (2 - i)))
    label(ax, 1.0, 0.35, "bias input", fs=9.5, color=GREY)
    ax.add_patch(Ellipse((7.4, 3.5), 2.9, 2.5, fc=SOFT[PURPLE], ec=PURPLE, lw=2.2)); label(ax, 7.4, 3.5, "Σ\nz = wᵀx + b", fs=11)
    arrow(ax, (8.85, 3.5), (10.2, 3.5)); box(ax, 10.2, 2.6, 2.6, 1.8, "activation\nφ(z)", CORAL, fs=11)
    arrow(ax, (12.8, 3.5), (14.6, 3.5)); label(ax, 15.2, 3.5, "a", fs=14, weight="bold")
    hand(ax, 7.4, 0.6, "weighted sum, then a non-linear squash", fs=13, color=NAVY)
    return f


@fig("f20_bio")
def _():
    f, ax = canvas(7.6, 2.6, (0, 15.2), (0, 5.2))
    ax.add_patch(Ellipse((4.5, 2.6), 2.6, 2.0, fc=SOFT[SUN], ec=SUN, lw=2)); label(ax, 4.5, 2.6, "cell body", fs=10)
    for ang in np.linspace(2.0, 4.3, 5):
        x0, y0 = 4.5 + 1.2 * np.cos(ang), 2.6 + 1.0 * np.sin(ang); ax.plot([x0, x0 + 2.0 * np.cos(ang)], [y0, y0 + 1.5 * np.sin(ang)], color=SUN, lw=2.5)
    hand(ax, 1.2, 4.7, "dendrites\n(inputs)", fs=12, color=NAVY)
    ax.plot([5.8, 11.5], [2.6, 2.6], color=SUN, lw=4); hand(ax, 8.6, 3.2, "axon", fs=12, color=NAVY)
    for d in [-0.6, 0, 0.6]: ax.plot([11.5, 12.5], [2.6, 2.6 + d], color=SUN, lw=2.5); ax.add_patch(Circle((12.6, 2.6 + d), 0.15, fc=CORAL, ec=NAVY))
    hand(ax, 13.6, 2.6, "synapses\n(outputs)", fs=12, color=NAVY)
    hand(ax, 7.6, 0.4, "fires a spike when enough input signal arrives", fs=12, color=CORAL)
    return f


@fig("f20_xor")
def _():
    f, axs = plt.subplots(1, 3, figsize=(9, 2.9))
    pts = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
    for ax, lab, t in [(axs[0], [0, 0, 0, 1], "AND: one line works"), (axs[1], [0, 1, 1, 1], "OR: one line works"), (axs[2], [0, 1, 1, 0], "XOR: no single line!")]:
        ax.scatter(*pts.T, s=180, c=[CORAL if l else SKY for l in lab], ec=NAVY, zorder=3)
        t_ = np.linspace(-0.5, 1.5, 2)
        if "AND" in t: ax.plot(t_, 1.5 - t_, color=PURPLE)
        if "OR" in t: ax.plot(t_, 0.5 - t_, color=PURPLE)
        if "XOR" in t: ax.text(0.5, 0.5, "?", fontsize=28, ha="center", va="center", color=PURPLE)
        ax.set_xlim(-0.5, 1.5); ax.set_ylim(-0.5, 1.5); ax.set_aspect("equal"); axes_clean(ax, "x₁", "x₂", t)
    f.tight_layout(); return f


@fig("f20_xor_mlp")
def _():
    f, axs = plt.subplots(1, 2, figsize=(8.2, 3.3), gridspec_kw=dict(width_ratios=[1.2, 1]))
    ax = axs[0]; ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 6)
    P = {"x1": (1, 4.5), "x2": (1, 1.5), "h1": (5, 4.5), "h2": (5, 1.5), "o": (9, 3)}
    for a, b, w in [("x1", "h1", "+1"), ("x2", "h1", "+1"), ("x1", "h2", "+1"), ("x2", "h2", "+1"), ("h1", "o", "+1"), ("h2", "o", "−2")]:
        ax.annotate("", P[b], P[a], arrowprops=dict(arrowstyle="-|>", color=GREY, shrinkA=24, shrinkB=24, lw=1.4))
        mx, my = (P[a][0] * 0.6 + P[b][0] * 0.4), (P[a][1] * 0.6 + P[b][1] * 0.4); ax.text(mx, my + 0.15, w, fontsize=10, color=CORAL)
    for k, (x, y) in P.items():
        ax.add_patch(Ellipse((x, y), 1.9, 1.5, fc=SOFT[SKY if k[0] == "x" else PURPLE if k[0] == "h" else CORAL], ec=NAVY, lw=1.5))
        ax.text(x, y, {"x1": "x₁", "x2": "x₂", "h1": "OR\nb = −0.5", "h2": "AND\nb = −1.5", "o": "out\nb = −0.5"}[k], ha="center", va="center", fontsize=9.5)
    ax.set_title("2-layer network with step activations", fontsize=11.5)
    xx, yy = np.meshgrid(np.linspace(-0.5, 1.5, 200), np.linspace(-0.5, 1.5, 200))
    h1 = (xx + yy - 0.5 > 0); h2 = (xx + yy - 1.5 > 0); o = (h1.astype(int) - 2 * h2.astype(int) - 0.5 > 0)
    axs[1].contourf(xx, yy, o, alpha=0.25, cmap=matplotlib.colors.ListedColormap([SKY, CORAL]))
    pts = np.array([[0, 0], [0, 1], [1, 0], [1, 1]]); axs[1].scatter(*pts.T, s=160, c=[SKY, CORAL, CORAL, SKY], ec=NAVY, zorder=3)
    axs[1].set_aspect("equal"); axes_clean(axs[1], "x₁", "x₂", "XOR solved: a band between two lines")
    f.tight_layout(); return f


@fig("f20_activations")
def _():
    z = np.linspace(-4, 4, 400)
    from scipy.special import erf
    acts = {"sigmoid": (1 / (1 + np.exp(-z)),), "tanh": (np.tanh(z),), "ReLU": (np.maximum(0, z),), "Leaky ReLU (α=0.1)": (np.where(z > 0, z, 0.1 * z),),
            "ELU": (np.where(z > 0, z, np.exp(z) - 1),), "GELU": (0.5 * z * (1 + erf(z / np.sqrt(2))),), "SiLU / Swish": (z / (1 + np.exp(-z)),), "step (perceptron)": ((z > 0).astype(float),)}
    f, axs = plt.subplots(2, 4, figsize=(9.4, 4.4))
    for ax, (n, (y,)), c in zip(axs.ravel(), acts.items(), CYCLE):
        d = np.gradient(y, z)
        ax.plot(z, y, color=c, lw=2.4, label="φ(z)"); ax.plot(z, d, color=GREY, lw=1.2, ls="--", label="φ′(z)")
        ax.axhline(0, color="#C9D1DC", lw=0.8); ax.axvline(0, color="#C9D1DC", lw=0.8); ax.set_ylim(-1.3, 2.2); axes_clean(ax, title=n); ax.tick_params(labelsize=8)
    axs[0, 0].legend(fontsize=8, loc="upper left")
    f.tight_layout(); return f


@fig("f20_mnist_net")
def _():
    f, ax = canvas(8.4, 4.8, (0, 10), (0, 6.2))
    nn(ax, [8, 6, 6, 5], x0=1.2, x1=8.8, y0=0.9, y1=5.2, r=0.2, colors=[SKY, PURPLE, PURPLE, CORAL],
       layer_names=["784 pixels\n(input)", "16 neurons\n(hidden 1)", "16 neurons\n(hidden 2)", "10 digits\n(output)"])
    hand(ax, 5.0, 5.9, "13,002 weights and biases to learn", fs=13, color=CORAL)
    return f


@fig("f20_hierarchy")
def _():
    return '''digraph G { rankdir=LR; nodesep=0.2;
    a [label="pixels" fillcolor="#FFF8E7"]; b [label="edges &\\nlittle strokes" fillcolor="#DCEEFB"]; c [label="loops, lines,\\ncurves" fillcolor="#E8E3FF"]; d [label="digit\\n'9' = loop\\n+ line" fillcolor="#FFE3E3"];
    a->b [label="layer 1"]; b->c [label="layer 2"]; c->d [label="output"]; }'''


@fig("f20_forward_matrix")
def _():
    f, ax = canvas(8.6, 2.9, (0, 17.2), (0, 5.8))
    rng = np.random.default_rng(0)
    W = np.round(rng.normal(0, 1, (3, 4)), 1); x = np.array([[0.5], [1.0], [0.0], [0.8]]); b = np.array([[0.1], [-0.2], [0.3]])
    grid(ax, W, 0.3, 1.6, cell=0.75, fs=9, color=PURPLE); label(ax, 1.8, 0.95, "W⁽¹⁾  (3×4)", fs=10.5, weight="bold")
    grid(ax, x, 3.8, 1.2, cell=0.75, fs=9, color=SKY); label(ax, 4.2, 0.6, "a⁽⁰⁾ = x", fs=10.5, weight="bold")
    label(ax, 5.1, 2.7, "+", fs=18); grid(ax, b, 5.6, 1.6, cell=0.75, fs=9, color=SUN); label(ax, 6.0, 0.95, "b⁽¹⁾", fs=10.5, weight="bold")
    label(ax, 7.0, 2.7, "→", fs=18); box(ax, 7.6, 2.2, 1.6, 1.0, "ReLU", CORAL, fs=11)
    z = W @ x + b; a = np.maximum(0, z)
    label(ax, 9.7, 2.7, "→", fs=18); grid(ax, np.round(a, 2), 10.3, 1.6, cell=0.75, fs=9, color=TEAL); label(ax, 10.7, 0.95, "a⁽¹⁾", fs=10.5, weight="bold")
    hand(ax, 11.8, 3.6, "a⁽ˡ⁾ = φ(W⁽ˡ⁾ a⁽ˡ⁻¹⁾ + b⁽ˡ⁾)", fs=14, color=NAVY, ha="left")
    hand(ax, 11.8, 2.0, "repeat layer by layer", fs=13, color=CORAL, ha="left")
    return f


@fig("f20_universal")
def _():
    x = np.linspace(0, 1, 400); target = np.sin(2 * np.pi * x) * x + 0.3 * x
    knots = np.linspace(0, 1, 9)[:-1]
    y = np.zeros_like(x); f_ = np.interp(np.linspace(0, 1, 9), x, target)
    slopes = np.diff(f_) / np.diff(np.linspace(0, 1, 9)); ws = np.r_[slopes[0], np.diff(slopes)]
    f, axs = plt.subplots(1, 2, figsize=(8.4, 3.0))
    for k, w in zip(knots, ws):
        r = w * np.maximum(0, x - k); axs[0].plot(x, r, lw=1.2); y += r
    axes_clean(axs[0], "x", title="8 ReLU units: w·max(0, x − k)", ticks=False)
    axs[1].plot(x, target, color=GREY, lw=4, alpha=0.5, label="target function"); axs[1].plot(x, y + f_[0], color=CORAL, lw=2, label="sum of the 8 ReLUs")
    axs[1].legend(fontsize=9); axes_clean(axs[1], "x", title="Enough units can approximate any curve", ticks=False)
    f.tight_layout(); return f


@fig("f20_width")
def _():
    from sklearn.datasets import make_moons
    from sklearn.neural_network import MLPClassifier
    X, y = make_moons(300, noise=0.25, random_state=0)
    xx, yy = np.meshgrid(np.linspace(-1.7, 2.7, 220), np.linspace(-1.3, 1.8, 220)); G = np.c_[xx.ravel(), yy.ravel()]
    f, axs = plt.subplots(1, 4, figsize=(9.4, 2.5))
    for ax, h, ttl in zip(axs, [(1,), (3,), (20,), (100, 100)], ["1 neuron", "3 neurons", "20 neurons", "2 layers × 100"]):
        m = MLPClassifier(h, activation="relu", max_iter=3000, random_state=1).fit(X, y)
        ax.contourf(xx, yy, m.predict_proba(G)[:, 1].reshape(xx.shape), levels=np.linspace(0, 1, 11), cmap="RdBu_r", alpha=0.4)
        ax.scatter(*X[y == 0].T, s=5, color=SKY, ec=NAVY, lw=0.2); ax.scatter(*X[y == 1].T, s=5, color=CORAL, ec=NAVY, lw=0.2)
        axes_clean(ax, title=ttl, ticks=False)
    f.suptitle("Wider and deeper hidden layers bend the boundary more", fontsize=11.5, color=NAVY, weight="bold")
    f.tight_layout(rect=(0, 0, 1, 0.9)); return f


@fig("f20_losses")
def _():
    e = np.linspace(-3, 3, 300)
    f, ax = plt.subplots(figsize=(6.0, 3.0))
    ax.plot(e, e ** 2, color=CORAL, label="MSE: e²"); ax.plot(e, np.abs(e), color=SKY, label="MAE: |e|")
    ax.plot(e, np.where(np.abs(e) < 1, 0.5 * e ** 2, np.abs(e) - 0.5), color=GREEN, lw=2.6, label="Huber (δ = 1)")
    ax.set_ylim(0, 5); ax.legend(); axes_clean(ax, "error e = ŷ − y", "loss", "Regression losses")
    return f


@fig("f20_output_design")
def _():
    f, ax = canvas(8, 3.4, (0, 16), (0, 6.8))
    rows = [("Regression", "1 unit per target, no activation\n(ReLU / softplus if y ≥ 0)", "MSE, MAE, Huber", SKY),
            ("Binary classification", "1 unit, sigmoid", "binary cross-entropy", CORAL),
            ("Multi-label", "1 unit per label, sigmoid each", "binary cross-entropy", PURPLE),
            ("Multiclass", "K units, softmax", "(categorical) cross-entropy", TEAL)]
    box(ax, 0.2, 5.9, 3.6, 0.7, "task", NAVY, fs=10.5, weight="bold"); box(ax, 4.0, 5.9, 6.6, 0.7, "output layer", NAVY, fs=10.5, weight="bold"); box(ax, 10.8, 5.9, 5.0, 0.7, "loss", NAVY, fs=10.5, weight="bold")
    for i, (a, b, c, col) in enumerate(rows):
        y = 4.5 - i * 1.4
        box(ax, 0.2, y, 3.6, 1.2, a, col, fs=10); box(ax, 4.0, y, 6.6, 1.2, b, col, fc="white", fs=9.5); box(ax, 10.8, y, 5.0, 1.2, c, col, fc="white", fs=10)
    return f
