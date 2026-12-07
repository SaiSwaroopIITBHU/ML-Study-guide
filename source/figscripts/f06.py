from figkit import *


@fig("f06_overview")
def _():
    return '''digraph G { rankdir=LR; nodesep=0.18; ranksep=0.4;
    fe [label="Feature\\nengineering" fillcolor="#1D3557" fontcolor="white" style="rounded,filled,bold"];
    a [label="Construction\\n(create new features)" fillcolor="#DCEEFB"]; b [label="Transformation\\n(scale, encode, log)" fillcolor="#FFE3E3"];
    c [label="Extraction\\n(compress many → few)" fillcolor="#D7F5F2"]; d [label="Selection\\n(keep the useful ones)" fillcolor="#E8E3FF"];
    fe->{a b c d};
    a1 [label="ratios, interactions,\\npolynomials, date parts,\\naggregates, distances" shape=note fillcolor="white"];
    b1 [label="Chapter 5" shape=note fillcolor="white"]; c1 [label="PCA, clustering features,\\nembeddings" shape=note fillcolor="white"];
    d1 [label="filter, wrapper,\\nembedded methods" shape=note fillcolor="white"];
    a->a1; b->b1; c->c1; d->d1; }'''


@fig("f06_ratio")
def _():
    rng = np.random.default_rng(0)
    rooms = rng.uniform(500, 8000, 300); households = rooms / rng.uniform(3, 8, 300)
    value = 50 + 40 * (rooms / households) + rng.normal(0, 25, 300)
    f, axs = plt.subplots(1, 2, figsize=(7.8, 3.0), sharey=True)
    axs[0].scatter(rooms, value, s=9, color=GREY); axes_clean(axs[0], "total rooms in district", "house value", f"r = {np.corrcoef(rooms, value)[0,1]:.2f}")
    axs[1].scatter(rooms / households, value, s=9, color=PURPLE); axes_clean(axs[1], "rooms per household", title=f"r = {np.corrcoef(rooms/households, value)[0,1]:.2f}")
    f.tight_layout(); return f


@fig("f06_interaction")
def _():
    f, ax = plt.subplots(figsize=(5.8, 3.2))
    x = np.array([0, 1])
    ax.plot(x, [20, 45], "-o", color=CORAL, label="discount = yes"); ax.plot(x, [18, 22], "-o", color=SKY, label="discount = no")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["weekday", "weekend"]); ax.legend()
    axes_clean(ax, ylabel="sales", title="Interaction: discount matters mainly on weekends")
    ax.text(0.5, 35, "non-parallel lines\n= interaction", ha="center", fontsize=10, color=NAVY)
    return f


@fig("f06_poly_lift")
def _():
    rng = np.random.default_rng(1)
    x = rng.uniform(-3, 3, 60); y = (np.abs(x) > 1.6).astype(int)
    f, axs = plt.subplots(1, 2, figsize=(7.8, 3.0))
    axs[0].scatter(x, np.zeros_like(x), c=[CORAL if v else SKY for v in y], s=40, ec=NAVY, lw=0.5)
    axs[0].set_yticks([]); axes_clean(axs[0], "x", title="1 feature: no single threshold works")
    axs[1].scatter(x, x ** 2, c=[CORAL if v else SKY for v in y], s=40, ec=NAVY, lw=0.5); axs[1].axhline(1.6 ** 2, color=NAVY, ls="--")
    axes_clean(axs[1], "x", "x²", "Add x²: a straight line separates them")
    f.tight_layout(); return f


@fig("f06_cyclical")
def _():
    f, axs = plt.subplots(1, 2, figsize=(7.8, 3.4))
    h = np.arange(24)
    axs[0].scatter(h, np.zeros(24), c=h, cmap="twilight", s=60, ec=NAVY); axs[0].set_yticks([])
    axs[0].annotate("", (23, 0.3), (0, 0.3), arrowprops=dict(arrowstyle="<->", color=CORAL)); axs[0].text(11.5, 0.42, "23:00 and 00:00 look\nfar apart!", ha="center", color=CORAL, fontsize=10)
    axs[0].set_ylim(-0.5, 1); axes_clean(axs[0], "hour", title="Raw hour")
    s, c = np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24)
    axs[1].scatter(s, c, c=h, cmap="twilight", s=60, ec=NAVY, zorder=3)
    for i in [0, 6, 12, 18, 23]:
        axs[1].text(s[i] * 1.36, c[i] * 1.36, f"{i}h", ha="center", va="center", fontsize=9.5)
    axs[1].set_aspect("equal"); axs[1].set_xlim(-1.6, 1.6); axs[1].set_ylim(-1.6, 1.6)
    axes_clean(axs[1], "sin(2π·hour/24)", "cos(2π·hour/24)", "Cyclical encoding: a clock face")
    f.tight_layout(); return f


@fig("f06_aggregate")
def _():
    f, ax = canvas(7.6, 3.0, (0, 15.2), (0, 6))
    tx = [("C1", "120"), ("C1", "80"), ("C2", "15"), ("C1", "300"), ("C2", "25")]
    box(ax, 0.3, 4.6, 1.9, 0.75, "customer", NAVY, fs=9.5); box(ax, 2.3, 4.6, 1.9, 0.75, "amount", NAVY, fs=9.5)
    for i, (c, a) in enumerate(tx):
        box(ax, 0.3, 3.75 - i * 0.7, 1.9, 0.64, c, GREY, fc="white", fs=10); box(ax, 2.3, 3.75 - i * 0.7, 1.9, 0.64, a, GREY, fc="white", fs=10)
    hand(ax, 2.3, 5.75, "raw transactions", fs=12, color=NAVY)
    arrow(ax, (4.5, 2.7), (6.0, 2.7), lw=2, text="groupby", fs=10)
    heads = ["customer", "n_tx", "total", "mean", "max"]; rows = [["C1", "3", "500", "166.7", "300"], ["C2", "2", "40", "20.0", "25"]]
    for j, hd in enumerate(heads):
        box(ax, 6.3 + j * 1.75, 4.0, 1.7, 0.75, hd, TEAL, fs=9.5)
        for i, r in enumerate(rows):
            box(ax, 6.3 + j * 1.75, 3.1 - i * 0.8, 1.7, 0.72, r[j], TEAL, fc="white", fs=10)
    hand(ax, 10.7, 5.2, "one row per customer, new features", fs=12, color=TEAL)
    return f


@fig("f06_rbf")
def _():
    f, ax = plt.subplots(figsize=(6.2, 3.0))
    age = np.linspace(0, 80, 300)
    for g, c in [(0.1, CORAL), (0.03, PURPLE)]:
        ax.plot(age, np.exp(-g * (age - 35) ** 2 / 10), color=c, label=f"γ = {g}")
    ax.axvline(35, color=GREY, ls=":"); ax.text(36, 0.05, "landmark: 35", fontsize=9.5)
    ax.legend(); axes_clean(ax, "age", "similarity", "RBF similarity feature: exp(−γ·(age − 35)²)")
    return f


@fig("f06_selection_types")
def _():
    f, ax = canvas(8, 3.4, (0, 16), (0, 6.8))
    cols = [("Filter", SKY, ["score each feature alone", "(correlation, χ², ANOVA F,", "mutual information, variance)", "fast; ignores interactions"]),
            ("Wrapper", CORAL, ["train models on feature", "subsets (forward, backward,", "RFE, exhaustive)", "accurate; slow"]),
            ("Embedded", TEAL, ["selection happens during", "training (Lasso, tree", "importances, early stopping)", "good balance"])]
    for i, (t, c, lines) in enumerate(cols):
        x = 0.3 + i * 5.3
        box(ax, x, 5.2, 4.9, 1.1, t, c, fs=13, weight="bold")
        box(ax, x, 0.4, 4.9, 4.5, "\n".join(lines), c, fc="white", fs=9.5)
    return f


@fig("f06_mutual_info")
def _():
    rng = np.random.default_rng(3)
    from sklearn.feature_selection import mutual_info_regression
    x = rng.uniform(-3, 3, 500)
    ys = [("linear", 2 * x + rng.normal(0, 1, 500)), ("U-shape", x ** 2 + rng.normal(0, 0.6, 500)), ("noise", rng.normal(0, 2, 500))]
    f, axs = plt.subplots(1, 3, figsize=(8.6, 2.7))
    for ax, (n, y), c in zip(axs, ys, [SKY, PURPLE, GREY]):
        ax.scatter(x, y, s=5, color=c)
        r = np.corrcoef(x, y)[0, 1]; mi = mutual_info_regression(x[:, None], y, random_state=0)[0]
        axes_clean(ax, title=f"{n}\ncorr = {r:.2f},  MI = {mi:.2f}", ticks=False)
    f.tight_layout(); return f


@fig("f06_forward")
def _():
    f, ax = plt.subplots(figsize=(6.0, 3.0))
    k = np.arange(1, 16); score = 0.62 + 0.25 * (1 - np.exp(-k / 2.5)) - 0.004 * np.maximum(k - 6, 0) ** 1.3
    ax.plot(k, score, "-o", color=CORAL, ms=5); b = np.argmax(score)
    ax.scatter([k[b]], [score[b]], s=200, marker="*", color=SUN, ec=NAVY, zorder=3); ax.text(k[b] + 0.5, score[b] - 0.012, "best subset size", fontsize=10, va="top")
    axes_clean(ax, "number of features selected", "CV score", "Forward selection: add the best feature each round")
    return f


@fig("f06_lasso_path")
def _():
    from sklearn.linear_model import lasso_path
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 8)); w = np.array([3, -2, 1.5, 0, 0, 0.8, 0, 0])
    y = X @ w + rng.normal(0, 1, 200)
    alphas, coefs, _ = lasso_path(X, y, n_alphas=100)
    f, ax = plt.subplots(figsize=(6.2, 3.2))
    for i in range(8):
        ax.plot(np.log10(alphas), coefs[i], color=CYCLE[i % 8], lw=2)
    ax.invert_xaxis(); ax.axhline(0, color=GREY, lw=0.8)
    axes_clean(ax, "log₁₀(α)  ← stronger regularisation | weaker →", "coefficient", "Lasso path: weights hit exactly zero one by one")
    return f


@fig("f06_perm_importance")
def _():
    f, axs = plt.subplots(1, 2, figsize=(8, 3.0))
    names = ["income", "location", "rooms/house", "age", "population", "random noise"]
    imp = [0.42, 0.27, 0.12, 0.05, 0.02, 0.0]; err = [0.03, 0.02, 0.015, 0.01, 0.008, 0.004]
    axs[0].barh(names, imp, xerr=err, color=[PURPLE] * 5 + [GREY], ec=NAVY, capsize=3); axs[0].invert_yaxis()
    axes_clean(axs[0], "drop in R² when shuffled", title="Permutation importance")
    x = np.linspace(0, 10, 100); pd_ = 80 + 35 * np.log1p(x) - 3 * x
    axs[1].plot(x, pd_, color=TEAL); axs[1].fill_between(x, pd_ - 6, pd_ + 6, color=SOFT[TEAL])
    axes_clean(axs[1], "median income", "average prediction", "Partial dependence")
    f.tight_layout(); return f


@fig("f06_bow")
def _():
    f, ax = canvas(7.6, 2.8, (0, 15.2), (0, 5.6))
    docs = ["the cat sat", "the cat ate the fish", "dogs chase cats"]
    vocab = ["the", "cat", "sat", "ate", "fish", "dogs", "chase", "cats"]
    for i, d in enumerate(docs):
        box(ax, 0.2, 3.8 - i * 1.1, 4.0, 0.9, f'"{d}"', GREY, fc="white", fs=10)
    for j, w in enumerate(vocab):
        box(ax, 4.8 + j * 1.25, 4.8, 1.2, 0.65, w, NAVY, fs=9)
        for i, d in enumerate(docs):
            c = d.split().count(w)
            box(ax, 4.8 + j * 1.25, 3.8 - i * 1.1, 1.2, 0.9, str(c), SKY if c else GREY, fc=SOFT[SKY] if c else "white", fs=11, weight="bold" if c else "normal")
    hand(ax, 9.8, 0.45, "word order is lost; 'cat' and 'cats' are different columns", fs=12, color=CORAL)
    return f
