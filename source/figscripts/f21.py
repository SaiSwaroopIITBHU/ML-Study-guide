from figkit import *


def node(ax, x, y, t, c=SKY, r=0.55, fs=11):
    ax.add_patch(Circle((x, y), r, fc=SOFT[c], ec=c, lw=2, zorder=3)); ax.text(x, y, t, ha="center", va="center", fontsize=fs, zorder=4)


@fig("f21_graph")
def _():
    f, ax = canvas(8.2, 3.6, (0, 16), (0, 7))
    P = {"x": (1, 5.6), "y": (1, 3.4), "z": (1, 1.2), "+": (6, 4.5), "*": (11, 2.8)}
    for k, (x, y) in P.items(): node(ax, x, y, k, PURPLE if k in "+*" else SKY)
    for a, b, fv, bv in [("x", "+", "−2", "−4"), ("y", "+", "5", "−4"), ("+", "*", "q = 3", "−4"), ("z", "*", "−4", "3")]:
        (x1, y1), (x2, y2) = P[a], P[b]
        ax.annotate("", (x2 - 0.55 * np.sign(x2 - x1), y2), (x1 + 0.55, y1), arrowprops=dict(arrowstyle="-|>", color=GREEN, lw=1.6))
        tt = 0.36 if b == "+" else 0.5
        mx, my = x1 + (x2 - x1) * tt, y1 + (y2 - y1) * tt
        ax.text(mx, my + 0.35, fv, color=GREEN, fontsize=10.5, ha="center", weight="bold"); ax.text(mx, my - 0.42, bv, color=CORAL, fontsize=10.5, ha="center", weight="bold")
    ax.annotate("", (14.8, 2.8), (11.55, 2.8), arrowprops=dict(arrowstyle="-|>", color=GREEN, lw=1.6)); ax.text(13.2, 3.15, "f = −12", color=GREEN, fontsize=10.5, weight="bold"); ax.text(13.2, 2.25, "∂f/∂f = 1", color=CORAL, fontsize=10.5, weight="bold")
    hand(ax, 8.2, 6.7, "green = forward values, red = gradients flowing backward", fs=12.5, color=NAVY)
    hand(ax, 8.2, 0.4, "f = (x + y)·z :  ∂f/∂x = z = −4,  ∂f/∂y = −4,  ∂f/∂z = x + y = 3", fs=12, color=PURPLE)
    return f


@fig("f21_gates")
def _():
    f, ax = canvas(8.4, 2.8, (0, 16.8), (0, 5.6))
    for i, (g, rule, c) in enumerate([("+", "add gate: copies the\nincoming gradient to\nall inputs", SKY), ("×", "multiply gate: each input\ngets the gradient times\nthe OTHER input", CORAL), ("max", "max gate: routes the\ngradient only to the\nlargest input", TEAL)]):
        x = 2.8 + i * 5.6; node(ax, x, 4.0, g, c, r=0.75, fs=13)
        box(ax, x - 2.6, 0.4, 5.2, 2.3, rule, c, fc="white", fs=10)
    return f


@fig("f21_paths")
def _():
    f, ax = canvas(8, 2.8, (0, 16), (0, 5.6))
    node(ax, 1.2, 2.8, "w", SKY); node(ax, 6, 4.3, "a", PURPLE); node(ax, 6, 1.3, "b", PURPLE); node(ax, 11, 2.8, "L", CORAL)
    for a, b in [((1.75, 3.0), (5.45, 4.2)), ((1.75, 2.6), (5.45, 1.4)), ((6.55, 4.2), (10.45, 3.0)), ((6.55, 1.4), (10.45, 2.6))]:
        ax.annotate("", b, a, arrowprops=dict(arrowstyle="-|>", color=GREY, lw=1.5))
    hand(ax, 13.8, 2.8, "∂L/∂w =\n∂L/∂a·∂a/∂w\n+ ∂L/∂b·∂b/∂w", fs=13, color=NAVY)
    hand(ax, 6, 0.2, "when a variable feeds several paths, add their contributions", fs=12, color=CORAL)
    return f


@fig("f21_worked")
def _():
    f, ax = canvas(8.6, 4.1, (0, 17.2), (-0.6, 7.6))
    node(ax, 1.2, 5.2, "x₁\n0.5", SKY, r=0.7, fs=9.5); node(ax, 1.2, 2.2, "x₂\n1.0", SKY, r=0.7, fs=9.5)
    node(ax, 7.0, 3.7, "h\nz=0.6\na=0.6", PURPLE, r=0.95, fs=9)
    node(ax, 13.0, 3.7, "ŷ\n= 1.2", CORAL, r=0.85, fs=10)
    for (a, b, t) in [((1.9, 5.1), (6.1, 4.0), "w₁ = 0.4"), ((1.9, 2.3), (6.1, 3.4), "w₂ = 0.4"), ((7.95, 3.7), (12.15, 3.7), "v = 2.0")]:
        ax.annotate("", b, a, arrowprops=dict(arrowstyle="-|>", color=GREEN, lw=1.6)); ax.text((a[0] + b[0]) / 2, (a[1] + b[1]) / 2 + 0.4, t, fontsize=10, color=GREEN, ha="center")
    ax.text(7.0, 2.2, "b₁ = 0  (ReLU)", fontsize=9, ha="center", color=GREY)
    hand(ax, 15.6, 3.7, "y = 1.0\nL = ½(ŷ−y)²\n= 0.02", fs=12, color=NAVY)
    hand(ax, 8.6, 0.35, "backward:  ∂L/∂ŷ = 0.2  →  ∂L/∂v = 0.2·0.6 = 0.12\n→  ∂L/∂a = 0.2·2 = 0.4  →  ∂L/∂w₁ = 0.4·1·0.5 = 0.2", fs=12, color=CORAL)
    return f


@fig("f21_delta_flow")
def _():
    f, ax = canvas(8.6, 3.0, (0, 17.2), (0, 6))
    for i, (t, c) in enumerate([("input\na⁽⁰⁾", SKY), ("layer 1\nz⁽¹⁾, a⁽¹⁾", PURPLE), ("layer 2\nz⁽²⁾, a⁽²⁾", PURPLE), ("output\na⁽³⁾ = ŷ", CORAL), ("loss\nL", NAVY)]):
        box(ax, 0.3 + i * 3.5, 2.4, 2.6, 1.6, t, c, fs=10.5)
        if i < 4:
            arrow(ax, (2.9 + i * 3.5, 3.6), (3.8 + i * 3.5, 3.6), color=GREEN, lw=2)
            arrow(ax, (3.8 + i * 3.5, 2.8), (2.9 + i * 3.5, 2.8), color=CORAL, lw=2)
    hand(ax, 8.6, 5.3, "forward: compute and CACHE every z and a", fs=13, color=GREEN)
    hand(ax, 8.6, 1.1, "backward: δ⁽ˡ⁾ = (W⁽ˡ⁺¹⁾ᵀ δ⁽ˡ⁺¹⁾) ⊙ φ′(z⁽ˡ⁾),   ∂L/∂W⁽ˡ⁾ = δ⁽ˡ⁾ a⁽ˡ⁻¹⁾ᵀ", fs=12.5, color=CORAL)
    return f


@fig("f21_nudges")
def _():
    f, ax = canvas(8, 3.9, (0, 16), (-0.9, 7.2))
    for i, (y, act) in enumerate([(6.2, 0.9), (4.8, 0.1), (3.4, 0.7), (2.0, 0.2), (0.6, 0.5)]):
        ax.add_patch(Circle((2.0, y), 0.45, fc=plt.cm.Greys(act * 0.8 + 0.1), ec=NAVY, lw=1.2)); ax.text(0.7, y, f"{act}", fontsize=9.5, ha="center", va="center")
        w = [1.6, -0.8, 1.1, -0.4, 0.6][i]; ax.plot([2.45, 9.4], [y, 3.4], color=CORAL if w > 0 else SKY, lw=abs(w) * 2.4, alpha=0.75)
    ax.add_patch(Circle((10.0, 3.4), 0.6, fc=plt.cm.Greys(0.35), ec=NAVY, lw=1.5)); ax.text(10.0, 2.55, "neuron '2'\nis 0.2, wants 1.0", ha="center", va="top", fontsize=10)
    hand(ax, 13.4, 5.6, "1. raise its bias", fs=12, color=NAVY)
    hand(ax, 13.4, 4.2, "2. raise weights from\nBRIGHT neurons", fs=12, color=CORAL)
    hand(ax, 13.4, 2.2, "3. change previous\nactivations in proportion\nto the weights", fs=12, color=SKY)
    hand(ax, 5.6, -0.55, "red = positive weight, blue = negative", fs=11, color=GREY)
    return f


@fig("f21_cost")
def _():
    n = np.logspace(2, 9, 50)
    f, ax = plt.subplots(figsize=(6.0, 2.9))
    ax.loglog(n, n * n, color=CORAL, label="numerical gradients: ~P forward passes, each ~P")
    ax.loglog(n, 3 * n, color=GREEN, label="backprop: ~1 forward + 1 backward pass")
    ax.axvline(1.75e8, color=GREY, ls=":"); ax.text(2e8, 1e10, "a 175M-param\nmodel", fontsize=9)
    ax.legend(fontsize=8.5); axes_clean(ax, "number of parameters P", "operations (relative)", "Why backprop made deep learning possible")
    return f


@fig("f21_modes")
def _():
    f, ax = canvas(8, 2.8, (0, 16), (0, 5.6))
    box(ax, 0.2, 2.4, 7.4, 2.6, "Forward-mode autodiff\none pass per INPUT\ngreat for few inputs, many outputs", SKY, fs=10.5)
    box(ax, 8.4, 2.4, 7.4, 2.6, "Reverse-mode autodiff (backprop)\none pass per OUTPUT\ngreat for many inputs, 1 output", CORAL, fs=10.5)
    hand(ax, 8, 1.2, "neural nets: millions of parameters → 1 scalar loss → reverse mode wins", fs=13, color=NAVY)
    return f


@fig("f21_scratch_train")
def _():
    from sklearn.datasets import make_moons
    X, y = make_moons(400, noise=0.2, random_state=0); Y = y[:, None]
    rng = np.random.default_rng(0); W1 = rng.normal(0, 1, (2, 16)); b1 = np.zeros(16); W2 = rng.normal(0, 0.3, (16, 1)); b2 = np.zeros(1)
    sig = lambda z: 1 / (1 + np.exp(-z)); losses = []
    for it in range(3000):
        z1 = X @ W1 + b1; a1 = np.tanh(z1); p = sig(a1 @ W2 + b2)
        losses.append(-np.mean(Y * np.log(p + 1e-9) + (1 - Y) * np.log(1 - p + 1e-9)))
        dz2 = (p - Y) / len(X); dW2 = a1.T @ dz2; db2 = dz2.sum(0); da1 = dz2 @ W2.T; dz1 = da1 * (1 - a1 ** 2); dW1 = X.T @ dz1; db1 = dz1.sum(0)
        for P_, G in [(W1, dW1), (b1, db1), (W2, dW2), (b2, db2)]: P_ -= 1.0 * G
    xx, yy = np.meshgrid(np.linspace(-1.7, 2.7, 200), np.linspace(-1.3, 1.8, 200)); G = np.c_[xx.ravel(), yy.ravel()]
    Pg = sig(np.tanh(G @ W1 + b1) @ W2 + b2).reshape(xx.shape)
    f, axs = plt.subplots(1, 2, figsize=(8.2, 3.0))
    axs[0].plot(losses, color=PURPLE); axs[0].set_yscale("log"); axes_clean(axs[0], "iteration", "log loss", "Training the NumPy network")
    axs[1].contourf(xx, yy, Pg, levels=np.linspace(0, 1, 11), cmap="RdBu_r", alpha=0.4); axs[1].scatter(*X[y == 0].T, s=5, color=SKY); axs[1].scatter(*X[y == 1].T, s=5, color=CORAL)
    axes_clean(axs[1], title="Learned boundary (2-16-1, tanh)", ticks=False)
    f.tight_layout(); return f
