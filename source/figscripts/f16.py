from figkit import *
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import BaggingClassifier, RandomForestClassifier, AdaBoostClassifier, GradientBoostingRegressor
from sklearn.datasets import make_moons


def moons(n=300, seed=42):
    return make_moons(n, noise=0.3, random_state=seed)


def boundary(ax, m, X, y, title):
    xx, yy = np.meshgrid(np.linspace(-1.6, 2.6, 260), np.linspace(-1.2, 1.7, 260))
    Z = m.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    ax.contourf(xx, yy, Z, alpha=0.22, cmap=matplotlib.colors.ListedColormap([SKY, CORAL]))
    ax.scatter(*X[y == 0].T, s=7, color=SKY, ec=NAVY, lw=0.2); ax.scatter(*X[y == 1].T, s=7, color=CORAL, ec=NAVY, lw=0.2, marker="s")
    axes_clean(ax, title=title, ticks=False)


@fig("f16_coins")
def _():
    rng = np.random.default_rng(42)
    tosses = (rng.random((10000, 10)) < 0.51)
    ratio = np.cumsum(tosses, 0) / np.arange(1, 10001)[:, None]
    f, ax = plt.subplots(figsize=(6.4, 3.0))
    ax.plot(ratio, lw=1); ax.axhline(0.51, color=CORAL, ls="--", lw=2, label="51%"); ax.axhline(0.5, color=NAVY, lw=1.5, label="50%")
    ax.set_xscale("log"); ax.set_ylim(0.42, 0.58); ax.legend(loc="lower right")
    axes_clean(ax, "number of coin tosses", "heads ratio", "10 series of tosses of a coin biased to 51% heads")
    return f


@fig("f16_voting")
def _():
    return '''digraph G { rankdir=LR; nodesep=0.15; ranksep=0.5;
    x [label="new instance" fillcolor="#FFF8E7"];
    a [label="Logistic\\nregression" fillcolor="#DCEEFB"]; b [label="SVM" fillcolor="#FFE3E3"]; c [label="Random\\nforest" fillcolor="#D7F5F2"]; d [label="k-NN" fillcolor="#E8E3FF"];
    pa [label="1  (0.7)" shape=ellipse fillcolor="white"]; pb [label="1  (0.6)" shape=ellipse fillcolor="white"]; pc [label="2  (0.55)" shape=ellipse fillcolor="white"]; pd [label="1  (0.8)" shape=ellipse fillcolor="white"];
    v [label="hard vote: 1 (3 votes vs 1)\\nsoft vote: average probabilities" fillcolor="#FFF1CC" style="rounded,filled,bold"];
    x->{a b c d}; a->pa; b->pb; c->pc; d->pd; {pa pb pc pd}->v; }'''


@fig("f16_bagging")
def _():
    f, ax = canvas(8, 3.6, (0, 16), (0, 7.2))
    box(ax, 0.2, 2.9, 2.6, 1.6, "training\nset", NAVY, fs=11)
    for i, c in enumerate([SKY, CORAL, TEAL, PURPLE]):
        y = 5.6 - i * 1.6
        box(ax, 3.8, y, 3.9, 1.15, f"bootstrap sample {i+1}", c, fs=9.5); box(ax, 8.6, y, 2.4, 1.15, f"tree {i+1}", c, fs=10)
        arrow(ax, (2.8, 3.7), (3.8, y + 0.55), lw=1.2); arrow(ax, (7.7, y + 0.55), (8.6, y + 0.55), lw=1.2); arrow(ax, (11.0, y + 0.55), (12.4, 3.7), lw=1.2)
    box(ax, 12.4, 2.9, 3.4, 1.6, "aggregate:\nvote / average", SUN, fs=11, weight="bold")
    hand(ax, 5.5, 0.3, "sampled WITH replacement:\nsome rows twice, ~37% left out", fs=11.5, color=CORAL)
    return f


@fig("f16_tree_vs_bag")
def _():
    X, y = moons(500)
    f, axs = plt.subplots(1, 2, figsize=(8.2, 3.2), sharey=True)
    boundary(axs[0], DecisionTreeClassifier(random_state=42).fit(X, y), X, y, "Single decision tree")
    boundary(axs[1], BaggingClassifier(DecisionTreeClassifier(), n_estimators=500, max_samples=100, random_state=42).fit(X, y), X, y, "Bagging 500 trees")
    f.tight_layout(); return f


@fig("f16_oob")
def _():
    m = np.arange(1, 200)
    f, ax = plt.subplots(figsize=(6.0, 2.8))
    ax.plot(m, 1 - (1 - 1 / m) ** m, color=PURPLE, lw=2.4); ax.axhline(1 - np.exp(-1), color=CORAL, ls="--")
    ax.text(120, 0.645, "1 − 1/e ≈ 63.2%", color=CORAL, fontsize=10)
    axes_clean(ax, "training set size m", "fraction of rows in a bootstrap", "Each bootstrap sample misses ≈ 37% of rows (the OOB set)")
    return f


@fig("f16_rf_importance")
def _():
    from sklearn.datasets import load_digits
    d = load_digits(); rf = RandomForestClassifier(n_estimators=200, random_state=42).fit(d.data, d.target)
    f, axs = plt.subplots(1, 2, figsize=(7.6, 3.3))
    axs[0].imshow(d.images[3], cmap="Greys"); axs[0].set_title("an 8×8 digit"); axs[0].axis("off")
    im = axs[1].imshow(rf.feature_importances_.reshape(8, 8), cmap="hot"); axs[1].set_title("pixel importance (random forest)"); axs[1].axis("off")
    plt.colorbar(im, ax=axs[1], shrink=0.8)
    f.tight_layout(); return f


@fig("f16_rf_diagram")
def _():
    return '''digraph G { rankdir=TB; nodesep=0.25; ranksep=0.35;
    d [label="training data" fillcolor="#FFF8E7"];
    b1 [label="bootstrap 1" fillcolor="#DCEEFB"]; b2 [label="bootstrap 2" fillcolor="#DCEEFB"]; b3 [label="… bootstrap N" fillcolor="#DCEEFB"];
    t1 [label="tree 1: each split looks at\\na random subset of √n features" fillcolor="#D7F5F2"]; t2 [label="tree 2" fillcolor="#D7F5F2"]; t3 [label="tree N" fillcolor="#D7F5F2"];
    v [label="majority vote (classification)\\nor mean (regression)" fillcolor="#FFF1CC" style="rounded,filled,bold"];
    d->{b1 b2 b3}; b1->t1; b2->t2; b3->t3; {t1 t2 t3}->v; }'''


@fig("f16_adaboost_steps")
def _():
    X, y = moons(300, 7)
    m = len(X); w = np.ones(m) / m
    f, axs = plt.subplots(1, 4, figsize=(9.6, 2.6))
    xx, yy = np.meshgrid(np.linspace(-1.6, 2.6, 200), np.linspace(-1.2, 1.7, 200)); G = np.c_[xx.ravel(), yy.ravel()]
    from sklearn.svm import SVC
    for k, ax in enumerate(axs):
        clf = SVC(kernel="rbf", C=0.2, gamma=0.6).fit(X, y, sample_weight=w * m)
        pred = clf.predict(X); err = w[pred != y].sum() / w.sum(); alpha = 0.5 * np.log((1 - err) / err)
        ax.contourf(xx, yy, clf.predict(G).reshape(xx.shape), alpha=0.18, cmap=matplotlib.colors.ListedColormap([SKY, CORAL]))
        s = 3 + 2500 * w
        ax.scatter(*X[y == 0].T, s=s[y == 0], color=SKY, ec=NAVY, lw=0.2); ax.scatter(*X[y == 1].T, s=s[y == 1], color=CORAL, ec=NAVY, lw=0.2, marker="s")
        axes_clean(ax, title=f"predictor {k+1}\nerror {err:.2f}, α = {alpha:.2f}", ticks=False)
        w = w * np.exp(2 * alpha * (pred != y)); w /= w.sum()
    f.suptitle("AdaBoost: misclassified points grow (bigger dots) so the next predictor focuses on them", fontsize=11, color=NAVY)
    f.tight_layout(); return f


@fig("f16_gb_residuals")
def _():
    rng = np.random.default_rng(42)
    X = rng.random((100, 1)) - 0.5; y = 3 * X[:, 0] ** 2 + 0.05 * rng.normal(size=100)
    t = np.linspace(-0.5, 0.5, 300)[:, None]
    trees = []; r = y.copy()
    for k in range(3):
        tr = DecisionTreeRegressor(max_depth=2, random_state=42).fit(X, r); trees.append(tr); r = r - tr.predict(X)
    f, axs = plt.subplots(3, 2, figsize=(7.6, 6.6), sharex=True)
    res = y.copy()
    for k in range(3):
        axs[k, 0].scatter(X, res, s=6, color=GREY); axs[k, 0].plot(t, trees[k].predict(t), color=SKY, lw=2)
        axs[k, 0].set_ylabel("residuals" if k else "y", fontsize=11); axs[k, 0].set_title(f"tree {k+1} fits {'y' if k == 0 else 'residuals'}", fontsize=12)
        res = res - trees[k].predict(X)
        axs[k, 1].scatter(X, y, s=6, color=GREY); axs[k, 1].plot(t, sum(tr.predict(t) for tr in trees[:k + 1]), color=CORAL, lw=2)
        axs[k, 1].set_title(f"ensemble = tree 1{''.join(f' + tree {j+1}' for j in range(1, k+1))}", fontsize=12)
        for a in axs[k]: a.set_ylim(-0.25, 0.85); a.tick_params(labelsize=9.5)
    f.tight_layout(); return f


@fig("f16_gb_lr")
def _():
    rng = np.random.default_rng(42)
    X = rng.random((100, 1)) - 0.5; y = 3 * X[:, 0] ** 2 + 0.05 * rng.normal(size=100); t = np.linspace(-0.5, 0.5, 300)[:, None]
    f, axs = plt.subplots(1, 2, figsize=(8.2, 3.0), sharey=True)
    for ax, kw, ttl in [(axs[0], dict(learning_rate=1.0, n_estimators=3), "lr = 1.0, 3 trees: underfits"), (axs[1], dict(learning_rate=0.05, n_estimators=92), "lr = 0.05, 92 trees: good fit")]:
        m = GradientBoostingRegressor(max_depth=2, random_state=42, **kw).fit(X, y)
        ax.scatter(X, y, s=7, color=GREY); ax.plot(t, m.predict(t), color=CORAL, lw=2); axes_clean(ax, "x", "y", ttl)
    f.tight_layout(); return f


@fig("f16_gb_early")
def _():
    rng = np.random.default_rng(1)
    X = rng.random((300, 1)) - 0.5; y = 3 * X[:, 0] ** 2 + 0.08 * rng.normal(size=300)
    Xt, yt, Xv, yv = X[:200], y[:200], X[200:], y[200:]
    m = GradientBoostingRegressor(max_depth=3, n_estimators=400, learning_rate=0.1, random_state=0).fit(Xt, yt)
    errs = [np.mean((yv - p) ** 2) for p in m.staged_predict(Xv)]; tr = [np.mean((yt - p) ** 2) for p in m.staged_predict(Xt)]
    f, ax = plt.subplots(figsize=(6.0, 2.9))
    ax.plot(tr, color=SKY, label="train"); ax.plot(errs, color=CORAL, label="validation"); i = int(np.argmin(errs))
    ax.scatter([i], [errs[i]], marker="*", s=200, color=SUN, ec=NAVY, zorder=3); ax.set_yscale("log"); ax.legend()
    axes_clean(ax, "number of trees", "MSE (log)", f"Early stopping: best at {i+1} trees")
    return f


@fig("f16_growth")
def _():
    f, ax = canvas(8, 3.4, (0, 16), (-0.9, 6))
    def node(x, y, c=SKY): ax.add_patch(Circle((x, y), 0.28, fc=SOFT[c], ec=c, lw=1.8, zorder=3))
    def edge(a, b): ax.plot([a[0], b[0]], [a[1], b[1]], color=GREY, lw=1.3, zorder=1)
    pts = {(3.8, 5.0): [(2.0, 3.6), (5.6, 3.6)], (2.0, 3.6): [(1.1, 2.2), (2.9, 2.2)], (5.6, 3.6): [(4.7, 2.2), (6.5, 2.2)]}
    for p, ch in pts.items():
        for c in ch: edge(p, c)
    for p in [(3.8, 5.0), (2.0, 3.6), (5.6, 3.6), (1.1, 2.2), (2.9, 2.2), (4.7, 2.2), (6.5, 2.2)]: node(*p)
    hand(ax, 3.8, -0.15, "level-wise (XGBoost default):\nbalanced, grows layer by layer", fs=12, color=SKY)
    lp = {(11.8, 5.0): [(10.3, 3.6), (13.3, 3.6)], (13.3, 3.6): [(12.4, 2.2), (14.2, 2.2)], (14.2, 2.2): [(13.5, 0.9 + 0.5), (14.9, 0.9 + 0.5)]}
    for p, ch in lp.items():
        for c in ch: edge(p, c)
    for p in [(11.8, 5.0), (10.3, 3.6), (13.3, 3.6), (12.4, 2.2), (14.2, 2.2), (13.5, 1.4), (14.9, 1.4)]: node(*p, CORAL)
    hand(ax, 12.2, -0.15, "leaf-wise (LightGBM): split the leaf\nwith the biggest gain, wherever it is", fs=12, color=CORAL)
    return f


@fig("f16_stacking")
def _():
    return '''digraph G { rankdir=BT; nodesep=0.2; ranksep=0.45;
    x [label="new instance" fillcolor="#FFF8E7"];
    a [label="model 1\\n(e.g. RF)" fillcolor="#DCEEFB"]; b [label="model 2\\n(e.g. SVM)" fillcolor="#FFE3E3"]; c [label="model 3\\n(e.g. k-NN)" fillcolor="#D7F5F2"];
    m [label="blender / meta-learner\\n(trained on out-of-fold predictions)" fillcolor="#FFF1CC" style="rounded,filled,bold"];
    p [label="final prediction" fillcolor="#E8E3FF"];
    x->{a b c}; a->m [label="3.1"]; b->m [label="2.7"]; c->m [label="2.9"]; m->p; }'''


@fig("f16_bias_variance")
def _():
    f, ax = canvas(8, 3.4, (0, 16), (0, 6.8))
    box(ax, 0.3, 3.2, 7.2, 3.3, "BAGGING / RANDOM FOREST\nparallel, independent models\naverage → cuts VARIANCE\nbase: deep, low-bias trees", SKY, fs=10.5)
    box(ax, 8.5, 3.2, 7.2, 3.3, "BOOSTING\nsequential, each fixes the last\nadd up → cuts BIAS (and variance)\nbase: shallow, weak learners", CORAL, fs=10.5)
    hand(ax, 3.9, 2.3, "robust, hard to overfit,\nfew hyperparameters", fs=12, color=SKY)
    hand(ax, 12.1, 2.3, "usually more accurate,\nneeds careful tuning", fs=12, color=CORAL)
    hand(ax, 8.0, 0.6, "Stacking: train a model to combine different models", fs=13, color=PURPLE)
    return f


@fig("f16_rf_variance")
def _():
    f, axs = plt.subplots(1, 2, figsize=(10, 3.9), gridspec_kw=dict(width_ratios=[1.35, 1]))
    ax = axs[0]
    N = np.arange(1, 301)
    for rho, c in [(0.6, CORAL), (0.3, SKY), (0.1, GREEN)]:
        ax.plot(N, rho + (1 - rho) / N, color=c, label=f"ρ = {rho}")
        ax.axhline(rho, color=c, ls="--", lw=1.2, alpha=0.8)
        ax.text(165, rho + 0.03, f"ρ = {rho}:  floor ρσ² = {rho}", color=c, fontsize=10, ha="center", va="bottom", weight="bold")
    ax.axvspan(1, 30, color=SOFT[SUN], alpha=0.7, zorder=0, lw=0)
    hand(ax, 16, 0.86, "great\ngains\nhere", fs=12, color="#B7791F")
    hand(ax, 165, 0.86, "not much improvement here", fs=12, color=GREY)
    ax.set_ylim(0, 1.02); ax.set_xlim(1, 300)
    axes_clean(ax, "number of trees N", "Var(forest) with σ² = 1", "ρσ² + (1 − ρ)σ²/N")
    ax = axs[1]
    rng = np.random.default_rng(0); rho = 0.3; R = 20000
    Ns = [1, 2, 5, 10, 20, 50, 100, 200]
    emp = []
    for n in Ns:
        Z = rng.standard_normal(R); E = rng.standard_normal((R, n))
        T = np.sqrt(rho) * Z[:, None] + np.sqrt(1 - rho) * E
        emp.append(T.mean(1).var())
    xs = np.arange(1, 201)
    ax.plot(xs, rho + (1 - rho) / xs, color=SKY, label="formula")
    ax.scatter(Ns, emp, s=46, color=CORAL, zorder=4, label="simulated forest", edgecolor="white", lw=0.8)
    ax.set_xscale("log"); ax.set_ylim(0, 1.05)
    axes_clean(ax, "number of trees N (log scale)", None, "Check by simulation (ρ = 0.3)")
    ax.legend(loc="upper right")
    f.tight_layout(); return f
