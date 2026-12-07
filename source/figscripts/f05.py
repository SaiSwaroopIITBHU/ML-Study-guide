from figkit import *
from scipy import stats


@fig("f05_missing_types")
def _():
    f, ax = canvas(7.6, 3.2, (0, 15), (0, 6.6))
    items = [("MCAR", "Missing Completely\nAt Random", "a lab tube was dropped;\nmissingness unrelated\nto anything", TEAL),
             ("MAR", "Missing At Random\n(given other columns)", "older people skip the\n'income' question; depends\non an observed column", SUN),
             ("MNAR", "Missing Not\nAt Random", "rich people hide their\nincome; depends on the\nmissing value itself", CORAL)]
    for i, (a, b, c, col) in enumerate(items):
        x = 0.3 + i * 5
        box(ax, x, 3.4, 4.4, 2.2, f"{a}\n{b}", col, fs=10.5, weight="bold")
        box(ax, x, 0.3, 4.4, 2.7, c, col, fc="white", fs=9.5, ls="--")
    hand(ax, 7.5, 6.15, "easy  →  tricky  →  dangerous", fs=13, color=NAVY)
    return f


@fig("f05_mean_impute")
def _():
    rng = np.random.default_rng(0)
    x = rng.gamma(4, 8, 900); m = rng.uniform(size=900) < 0.25
    filled = x.copy(); filled[m] = np.median(x[~m])
    rs = x.copy(); rs[m] = rng.choice(x[~m], m.sum())
    f, axs = plt.subplots(1, 3, figsize=(8.8, 2.7), sharey=True)
    for ax, d, t, c in [(axs[0], x, "original (complete)", SKY), (axs[1], filled, "median imputation", CORAL), (axs[2], rs, "random-sample imputation", TEAL)]:
        ax.hist(d, bins=40, color=c, ec="white"); axes_clean(ax, "age", title=t)
    axs[1].annotate("artificial spike\n(variance shrinks)", (np.median(x), 150), (60, 120), fontsize=9, arrowprops=dict(arrowstyle="->"))
    f.tight_layout(); return f


@fig("f05_knn_impute")
def _():
    rng = np.random.default_rng(3)
    X = rng.normal([50, 50], [15, 15], (40, 2)); X[:, 1] = 0.8 * X[:, 0] + rng.normal(0, 6, 40) + 10
    q = np.array([70, np.nan])
    f, ax = plt.subplots(figsize=(5.8, 3.6))
    ax.scatter(*X.T, s=26, color=GREY, ec=NAVY, lw=0.5)
    d = np.abs(X[:, 0] - q[0]); nn_ = np.argsort(d)[:3]
    ax.scatter(*X[nn_].T, s=70, color=SKY, ec=NAVY, zorder=3, label="3 nearest neighbours (by known columns)")
    est = X[nn_, 1].mean()
    ax.axvline(70, color=PURPLE, ls=":"); ax.scatter([70], [est], marker="*", s=260, color=SUN, ec=NAVY, zorder=4, label=f"imputed value = mean = {est:.0f}")
    ax.legend(fontsize=8.5, loc="upper left"); axes_clean(ax, "x₁ (known)", "x₂ (missing for the star)", "KNN imputation")
    return f


@fig("f05_outlier_methods")
def _():
    rng = np.random.default_rng(5)
    d = np.concatenate([rng.normal(50, 8, 300), [5, 92, 98, 104]])
    f, axs = plt.subplots(1, 2, figsize=(8.4, 2.9))
    z = (d - d.mean()) / d.std()
    axs[0].scatter(range(len(d)), d, s=10, c=[CORAL if abs(v) > 3 else SKY for v in z])
    for k in [-3, 3]:
        axs[0].axhline(d.mean() + k * d.std(), color=NAVY, ls="--", lw=1.3)
    axs[0].text(5, d.mean() + 3 * d.std() + 2, "mean ± 3σ", fontsize=9.5); axes_clean(axs[0], "row", "value", "z-score rule (normal-ish data)")
    q1, q3 = np.percentile(d, [25, 75]); i = q3 - q1
    axs[1].hist(d, bins=40, color=SKY, ec="white")
    for v in [q1 - 1.5 * i, q3 + 1.5 * i]:
        axs[1].axvline(v, color=CORAL, ls="--", lw=1.6)
    axs[1].text(q3 + 1.5 * i + 1, 25, "Q3+1.5·IQR", fontsize=9, color=CORAL); axs[1].text(q1 - 1.5 * i - 1, 25, "Q1−1.5·IQR", fontsize=9, color=CORAL, ha="right")
    axes_clean(axs[1], "value", title="IQR rule (any shape)")
    f.tight_layout(); return f


@fig("f05_capping")
def _():
    rng = np.random.default_rng(2)
    x = rng.uniform(0, 10, 60); y = 2 * x + rng.normal(0, 1.5, 60); y[[5, 17]] = [45, 52]; x[[5, 17]] = [9, 9.6]
    f, axs = plt.subplots(1, 2, figsize=(8, 3), sharey=True)
    for ax, yy, t in [(axs[0], y, "Two outliers drag the line"), (axs[1], np.clip(y, None, np.percentile(y, 95)), "After capping at the 95th percentile")]:
        ax.scatter(x, yy, s=20, color=SKY, ec=NAVY, lw=0.4)
        p = np.polyfit(x, yy, 1); t_ = np.linspace(0, 10, 2); ax.plot(t_, np.polyval(p, t_), color=CORAL)
        ax.plot(t_, 2 * t_, color=GREEN, ls=":", lw=1.6); axes_clean(ax, "x", "y", t)
    axs[0].text(0.3, 44, "dotted = true relationship", fontsize=9, color=GREEN)
    f.tight_layout(); return f


@fig("f05_scalers")
def _():
    rng = np.random.default_rng(0)
    x1 = rng.gamma(2, 2, 300); x1[:4] += 40; x2 = rng.normal(500, 100, 300)
    X = np.stack([x1, x2], 1)
    from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
    f, axs = plt.subplots(1, 4, figsize=(9.4, 2.7))
    for ax, (name, T) in zip(axs, [("raw", None), ("StandardScaler", StandardScaler()), ("MinMaxScaler", MinMaxScaler()), ("RobustScaler", RobustScaler())]):
        Z = X if T is None else T.fit_transform(X)
        ax.scatter(*Z.T, s=7, color=PURPLE, alpha=0.6); ax.scatter(*Z[:4].T, s=24, color=CORAL, ec=NAVY, zorder=3)
        axes_clean(ax, title=name); ax.tick_params(labelsize=8)
    f.tight_layout(); return f


@fig("f05_scaling_gd")
def _():
    f, axs = plt.subplots(1, 2, figsize=(7.6, 3.2))
    x, y = np.meshgrid(np.linspace(-3, 3, 200), np.linspace(-3, 3, 200))
    for ax, a, b, t in [(axs[0], 0.15, 3.0, "Unscaled features:\nlong narrow valley"), (axs[1], 1, 1, "Scaled features:\nround bowl")]:
        z = a * x ** 2 + b * y ** 2; ax.contour(x, y, z, levels=12, cmap="GnBu")
        p = np.array([-2.7, 2.4]); path = [p.copy()]
        lr = 0.31 if a != 1 else 0.3
        for _ in range(25):
            p = p - lr * np.array([2 * a * p[0], 2 * b * p[1]]); path.append(p.copy())
        path = np.array(path); ax.plot(*path.T, "-o", ms=2.6, color=CORAL, lw=1.3)
        ax.scatter([0], [0], marker="*", s=160, color=SUN, ec=NAVY, zorder=4); ax.set_aspect("equal"); axes_clean(ax, "θ₁", "θ₂", t); ax.grid(False)
    f.tight_layout(); return f


@fig("f05_onehot")
def _():
    f, ax = canvas(7.6, 2.8, (0, 15.2), (0, 5.6))
    cities = ["Delhi", "Mumbai", "Pune", "Mumbai"]
    box(ax, 0.3, 4.2, 2.6, 0.8, "city", NAVY, fs=10)
    for i, c in enumerate(cities):
        box(ax, 0.3, 3.3 - i * 0.85, 2.6, 0.78, c, GREY, fc="white", fs=10)
    arrow(ax, (3.2, 2.6), (4.6, 2.6), lw=2)
    heads = ["Delhi", "Mumbai", "Pune"]
    for j, h in enumerate(heads):
        box(ax, 4.9 + j * 2.1, 4.2, 2.0, 0.8, f"is_{h}", [SKY, CORAL, TEAL][j], fs=9.5)
        for i, c in enumerate(cities):
            v = int(c == h)
            box(ax, 4.9 + j * 2.1, 3.3 - i * 0.85, 2.0, 0.78, str(v), [SKY, CORAL, TEAL][j], fc=SOFT[[SKY, CORAL, TEAL][j]] if v else "white", fs=11, weight="bold" if v else "normal")
    hand(ax, 13.0, 4.3, "one column\nper category", fs=13, color=NAVY)
    hand(ax, 13.0, 2.2, "exactly one 1\nper row", fs=13, color=CORAL)
    hand(ax, 13.0, 0.5, "drop one column →\nno 'dummy trap'", fs=12, color=PURPLE)
    return f


@fig("f05_encoders")
def _():
    f, ax = canvas(7.6, 3.6, (0, 15.2), (0, 7.2))
    rows = [("Ordinal", "low→0, medium→1, high→2", "ordered categories", SKY),
            ("One-hot", "one 0/1 column per category", "nominal, few categories", CORAL),
            ("Frequency", "category → how often it occurs", "high cardinality, trees", TEAL),
            ("Target (mean)", "category → mean target in that category", "high cardinality; beware leakage", PURPLE),
            ("Hashing", "hash(category) mod k → k columns", "huge / unbounded vocabularies", SUN),
            ("Embedding", "learned dense vector per category", "deep learning, many categories", GREEN)]
    for i, (a, b, c, col) in enumerate(rows):
        y = 6.2 - i * 1.15
        box(ax, 0.2, y, 3.2, 0.95, a, col, fs=10.5, weight="bold"); box(ax, 3.6, y, 6.4, 0.95, b, col, fc="white", fs=9.5)
        box(ax, 10.2, y, 4.8, 0.95, c, GREY, fc="white", fs=9.2, ls="--")
    return f


@fig("f05_target_enc")
def _():
    f, ax = canvas(7.4, 2.9, (0, 15), (0, 5.8))
    data = [("A", 1), ("A", 0), ("A", 1), ("B", 0), ("B", 0), ("C", 1)]
    box(ax, 0.3, 4.6, 1.8, 0.75, "city", NAVY, fs=10); box(ax, 2.2, 4.6, 1.8, 0.75, "bought?", NAVY, fs=10)
    for i, (c, yv) in enumerate(data):
        box(ax, 0.3, 3.75 - i * 0.68, 1.8, 0.62, c, GREY, fc="white", fs=10); box(ax, 2.2, 3.75 - i * 0.68, 1.8, 0.62, str(yv), GREY, fc="white", fs=10)
    arrow(ax, (4.3, 2.6), (5.6, 2.6), lw=2)
    for i, (c, m, n) in enumerate([("A", "2/3 = 0.67", 3), ("B", "0/2 = 0.00", 2), ("C", "1/1 = 1.00", 1)]):
        box(ax, 5.9, 3.7 - i * 1.0, 1.6, 0.8, c, PURPLE, fs=11); box(ax, 7.7, 3.7 - i * 1.0, 2.6, 0.8, m, PURPLE, fc="white", fs=10.5)
    hand(ax, 12.7, 4.3, "C has only 1 row:\n1.00 is pure noise!", fs=12.5, color=CORAL)
    hand(ax, 12.7, 1.9, "smoothing: blend with\nglobal mean (0.5)\nweighted by count", fs=12.5, color=NAVY)
    return f


@fig("f05_log_qq")
def _():
    rng = np.random.default_rng(1)
    x = rng.lognormal(3, 0.8, 800)
    f, axs = plt.subplots(2, 2, figsize=(7.2, 4.8))
    for j, (d, t, c) in enumerate([(x, "raw (right-skewed)", CORAL), (np.log(x), "after log", TEAL)]):
        axs[0, j].hist(d, bins=40, color=c, ec="white"); axes_clean(axs[0, j], title=t)
        (osm, osr), (s, i_, r) = stats.probplot(d, dist="norm")
        axs[1, j].scatter(osm, osr, s=6, color=c); axs[1, j].plot(osm, s * osm + i_, color=NAVY, lw=1.5)
        axes_clean(axs[1, j], "theoretical normal quantiles", "data quantiles", "Q–Q plot")
    f.tight_layout(); return f


@fig("f05_power")
def _():
    rng = np.random.default_rng(2)
    x = rng.gamma(1.5, 3, 1000) + 0.01
    from sklearn.preprocessing import PowerTransformer, QuantileTransformer
    bc = PowerTransformer("box-cox").fit_transform(x[:, None]).ravel(); yj = PowerTransformer("yeo-johnson").fit_transform((x - 3)[:, None]).ravel()
    qt = QuantileTransformer(output_distribution="normal", n_quantiles=200).fit_transform(x[:, None]).ravel()
    f, axs = plt.subplots(1, 4, figsize=(9.2, 2.5))
    for ax, d, t, c in zip(axs, [x, bc, yj, qt], ["raw", "Box–Cox (x>0)", "Yeo–Johnson (any x)", "Quantile → normal"], [GREY, SKY, PURPLE, GREEN]):
        ax.hist(d, bins=40, color=c, ec="white"); axes_clean(ax, title=t, ticks=False)
    f.tight_layout(); return f


@fig("f05_binning")
def _():
    rng = np.random.default_rng(4)
    x = np.concatenate([rng.normal(25, 4, 400), rng.normal(55, 10, 200)])
    f, axs = plt.subplots(1, 3, figsize=(9, 2.7), sharey=True)
    from sklearn.preprocessing import KBinsDiscretizer
    for ax, s, t in zip(axs, ["uniform", "quantile", "kmeans"], ["Equal width", "Equal frequency (quantile)", "K-means bins"]):
        kb = KBinsDiscretizer(5, encode="ordinal", strategy=s, subsample=None).fit(x[:, None])
        ax.hist(x, bins=50, color="#C9D1DC", ec="white")
        for e in kb.bin_edges_[0]:
            ax.axvline(e, color=CORAL, lw=1.6)
        axes_clean(ax, "age", title=t)
    f.tight_layout(); return f


@fig("f05_smote")
def _():
    rng = np.random.default_rng(6)
    maj = rng.normal([0, 0], 1.2, (120, 2)); mino = rng.normal([2.6, 2.4], 0.5, (8, 2))
    f, axs = plt.subplots(1, 2, figsize=(7.8, 3.3), sharey=True)
    for ax in axs:
        ax.scatter(*maj.T, s=14, color="#C9D1DC", ec=GREY, lw=0.4); ax.scatter(*mino.T, s=46, color=CORAL, ec=NAVY, zorder=3)
    axes_clean(axs[0], title="120 vs 8: imbalanced", ticks=False)
    new = []
    for _ in range(40):
        i = rng.integers(8); d = np.linalg.norm(mino - mino[i], axis=1); j = np.argsort(d)[rng.integers(1, 4)]
        lam = rng.uniform(); new.append(mino[i] + lam * (mino[j] - mino[i]))
        if _ < 6: axs[1].plot(*np.stack([mino[i], mino[j]]).T, color=CORAL, lw=0.8, ls=":")
    new = np.array(new); axs[1].scatter(*new.T, s=24, marker="D", color=SUN, ec=NAVY, lw=0.5, zorder=2, label="synthetic (SMOTE)")
    axs[1].legend(fontsize=9, loc="lower right"); axes_clean(axs[1], title="SMOTE: new points on lines\nbetween minority neighbours", ticks=False)
    f.tight_layout(); return f


@fig("f05_leakage")
def _():
    return '''digraph G { rankdir=LR; nodesep=0.3;
    subgraph cluster_bad { label="WRONG" fontcolor="#FF6B6B" fontname="Fredoka" fontsize=16 style="rounded,dashed" color="#FF6B6B";
      a1 [label="all data" fillcolor="#FFE3E3"]; a2 [label="fit scaler /\\nimputer / SMOTE" fillcolor="#FFE3E3"]; a3 [label="split" fillcolor="#FFE3E3"]; a4 [label="optimistic\\ntest score" fillcolor="#FFE3E3"]; a1->a2->a3->a4; }
    subgraph cluster_good { label="RIGHT" fontcolor="#43AA8B" fontname="Fredoka" fontsize=16 style="rounded,dashed" color="#43AA8B";
      b1 [label="all data" fillcolor="#DDF2EA"]; b2 [label="split" fillcolor="#DDF2EA"]; b3 [label="fit transformers\\non TRAIN only" fillcolor="#DDF2EA"]; b4 [label="apply to\\ntest" fillcolor="#DDF2EA"]; b1->b2->b3->b4; }
    }'''
