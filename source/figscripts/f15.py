from figkit import *
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor


def iris2():
    from sklearn.datasets import load_iris
    d = load_iris(); return d.data[:, 2:], d.target


@fig("f15_twenty_q")
def _():
    return '''digraph G { rankdir=TB; nodesep=0.25; ranksep=0.35;
    a [label="Does it have feathers?" fillcolor="#FFF1CC"]; b [label="Can it fly?" fillcolor="#FFF1CC"]; c [label="Does it bark?" fillcolor="#FFF1CC"];
    d [label="Sparrow" fillcolor="#D7F5F2" shape=ellipse]; e [label="Penguin" fillcolor="#D7F5F2" shape=ellipse];
    f [label="Dog" fillcolor="#D7F5F2" shape=ellipse]; g [label="Has stripes?" fillcolor="#FFF1CC"];
    h [label="Tiger" fillcolor="#D7F5F2" shape=ellipse]; i [label="Cat" fillcolor="#D7F5F2" shape=ellipse];
    a->b [label="yes"]; a->c [label="no"]; b->d [label="yes"]; b->e [label="no"]; c->f [label="yes"]; c->g [label="no"]; g->h [label="yes"]; g->i [label="no"]; }'''


@fig("f15_iris_tree")
def _():
    return '''digraph G { rankdir=TB; nodesep=0.3; ranksep=0.35;
    r [label="petal length ≤ 2.45 ?\\ngini = 0.667\\nsamples = 150\\nvalue = [50, 50, 50]" fillcolor="#FFF1CC"];
    l [label="gini = 0.0\\nsamples = 50\\nvalue = [50, 0, 0]\\nclass = setosa" fillcolor="#DCEEFB"];
    m [label="petal width ≤ 1.75 ?\\ngini = 0.5\\nsamples = 100\\nvalue = [0, 50, 50]" fillcolor="#FFF1CC"];
    a [label="gini = 0.168\\nsamples = 54\\nvalue = [0, 49, 5]\\nclass = versicolor" fillcolor="#FFE3E3"];
    b [label="gini = 0.043\\nsamples = 46\\nvalue = [0, 1, 45]\\nclass = virginica" fillcolor="#D7F5F2"];
    r->l [label="True"]; r->m [label="False"]; m->a [label="True"]; m->b [label="False"]; }'''


@fig("f15_iris_regions")
def _():
    X, y = iris2()
    f, ax = plt.subplots(figsize=(6.2, 3.8))
    for k, c, m in [(0, SKY, "o"), (1, CORAL, "s"), (2, TEAL, "^")]:
        ax.scatter(*X[y == k].T, s=22, color=c, ec=NAVY, lw=0.4, marker=m, label=["setosa", "versicolor", "virginica"][k])
    ax.axvline(2.45, color=NAVY, lw=2.6); ax.plot([2.45, 7.5], [1.75, 1.75], color=NAVY, lw=2, ls="--")
    ax.plot([4.95, 4.95], [0, 1.75], color=GREY, lw=1.5, ls=":"); ax.plot([4.85, 4.85], [1.75, 3], color=GREY, lw=1.5, ls=":")
    ax.text(1.2, 2.6, "depth 0", fontsize=10, weight="bold"); ax.text(5.6, 1.85, "depth 1", fontsize=10, weight="bold"); ax.text(4.6, 0.4, "depth 2\n(if allowed)", fontsize=9, color=GREY)
    ax.set_xlim(0.8, 7.2); ax.set_ylim(0, 2.8); ax.legend(loc="upper left", fontsize=8.5, bbox_to_anchor=(0, 0.85))
    axes_clean(ax, "petal length (cm)", "petal width (cm)", "Trees cut space into axis-aligned boxes")
    return f


@fig("f15_impurity")
def _():
    p = np.linspace(0.001, 0.999, 300)
    f, ax = plt.subplots(figsize=(6, 3.0))
    ax.plot(p, 1 - p ** 2 - (1 - p) ** 2, color=PURPLE, label="Gini = 1 − Σ pₖ²")
    ax.plot(p, (-(p * np.log2(p) + (1 - p) * np.log2(1 - p))) / 2, color=CORAL, label="entropy / 2")
    ax.plot(p, 1 - np.maximum(p, 1 - p), color=SKY, ls="--", label="misclassification rate")
    ax.legend(); axes_clean(ax, "proportion of class 1 in a node", "impurity", "Impurity is zero for pure nodes, max at 50/50")
    return f


@fig("f15_split_example")
def _():
    f, ax = canvas(8, 3.4, (0, 16), (0, 6.8))
    box(ax, 5.5, 5.0, 5.0, 1.4, "parent: 10 ✓ / 10 ✗\nGini = 0.50", NAVY, fs=11)
    box(ax, 0.2, 2.4, 3.6, 1.4, "8 ✓ / 2 ✗\nGini = 0.32", TEAL, fs=10.5); box(ax, 4.0, 2.4, 3.6, 1.4, "2 ✓ / 8 ✗\nGini = 0.32", TEAL, fs=10.5)
    box(ax, 8.4, 2.4, 3.6, 1.4, "10 ✓ / 9 ✗\nGini = 0.499", CORAL, fs=10.5); box(ax, 12.2, 2.4, 3.6, 1.4, "0 ✓ / 1 ✗\nGini = 0", CORAL, fs=10.5)
    arrow(ax, (7.0, 5.0), (2.0, 3.8)); arrow(ax, (7.5, 5.0), (5.8, 3.8)); arrow(ax, (8.5, 5.0), (10.2, 3.8)); arrow(ax, (9.0, 5.0), (14.0, 3.8))
    hand(ax, 3.9, 1.3, "split A: weighted Gini\n= 0.5·0.32 + 0.5·0.32 = 0.32", fs=12, color=TEAL)
    hand(ax, 12.1, 1.3, "split B: weighted Gini\n= 0.95·0.499 + 0.05·0 = 0.474", fs=12, color=CORAL)
    hand(ax, 8, 0.25, "split A reduces impurity far more → chosen", fs=13, color=NAVY)
    return f


@fig("f15_regression_tree")
def _():
    rng = np.random.default_rng(42)
    x = np.sort(rng.random(200)); y = 4 * (x - 0.5) ** 2 + rng.normal(0, 0.1, 200)
    t = np.linspace(0, 1, 500)[:, None]
    f, axs = plt.subplots(1, 3, figsize=(9, 2.8), sharey=True)
    for ax, kw, ttl in [(axs[0], dict(max_depth=2), "max_depth = 2"), (axs[1], dict(max_depth=3), "max_depth = 3"), (axs[2], dict(), "no limits (overfits)")]:
        m = DecisionTreeRegressor(random_state=0, **kw).fit(x[:, None], y)
        ax.scatter(x, y, s=5, color=GREY); ax.plot(t, m.predict(t), color=CORAL, lw=2); ax.set_xticks([0, 0.5, 1]); axes_clean(ax, "x", "y" if ax is axs[0] else None, ttl)
    f.tight_layout(); return f


@fig("f15_regularize")
def _():
    from sklearn.datasets import make_moons
    X, y = make_moons(150, noise=0.25, random_state=53)
    xx, yy = np.meshgrid(np.linspace(-1.6, 2.6, 300), np.linspace(-1.2, 1.7, 300)); G = np.c_[xx.ravel(), yy.ravel()]
    f, axs = plt.subplots(1, 2, figsize=(8.2, 3.2))
    for ax, kw, t in [(axs[0], dict(), "No restrictions"), (axs[1], dict(min_samples_leaf=5), "min_samples_leaf = 5")]:
        m = DecisionTreeClassifier(random_state=42, **kw).fit(X, y); Z = m.predict(G).reshape(xx.shape)
        ax.contourf(xx, yy, Z, alpha=0.22, cmap=matplotlib.colors.ListedColormap([SKY, CORAL]))
        ax.scatter(*X[y == 0].T, s=10, color=SKY, ec=NAVY, lw=0.3); ax.scatter(*X[y == 1].T, s=10, color=CORAL, ec=NAVY, lw=0.3, marker="s")
        axes_clean(ax, title=f"{t}\n{m.get_n_leaves()} leaves", ticks=False)
    f.tight_layout(); return f


@fig("f15_rotation")
def _():
    rng = np.random.default_rng(6)
    X = rng.uniform(-1, 1, (100, 2)); y = (X[:, 0] > 0).astype(int)
    R = np.array([[np.cos(np.pi / 4), -np.sin(np.pi / 4)], [np.sin(np.pi / 4), np.cos(np.pi / 4)]]); Xr = X @ R.T
    xx, yy = np.meshgrid(np.linspace(-1.5, 1.5, 300), np.linspace(-1.5, 1.5, 300)); G = np.c_[xx.ravel(), yy.ravel()]
    f, axs = plt.subplots(1, 2, figsize=(7.8, 3.4))
    for ax, D, t in [(axs[0], X, "Boundary aligned with an axis: 1 split"), (axs[1], Xr, "Rotated 45°: a staircase")]:
        m = DecisionTreeClassifier(random_state=0).fit(D, y)
        ax.contourf(xx, yy, m.predict(G).reshape(xx.shape), alpha=0.22, cmap=matplotlib.colors.ListedColormap([SKY, CORAL]))
        ax.scatter(*D[y == 0].T, s=10, color=SKY, ec=NAVY, lw=0.3); ax.scatter(*D[y == 1].T, s=10, color=CORAL, ec=NAVY, lw=0.3, marker="s")
        ax.set_aspect("equal"); axes_clean(ax, title=f"{t}\n({m.get_n_leaves()} leaves)", ticks=False)
    f.tight_layout(); return f


@fig("f15_instability")
def _():
    X, y = iris2()
    xx, yy = np.meshgrid(np.linspace(0.8, 7.2, 300), np.linspace(0, 2.8, 300)); G = np.c_[xx.ravel(), yy.ravel()]
    f, axs = plt.subplots(1, 2, figsize=(8, 3.2))
    for ax, seed in zip(axs, [1, 40]):
        idx = np.random.default_rng(seed).choice(150, 120, replace=False)
        m = DecisionTreeClassifier(max_depth=3, random_state=seed).fit(X[idx], y[idx])
        ax.contourf(xx, yy, m.predict(G).reshape(xx.shape), alpha=0.22, levels=[-0.5, 0.5, 1.5, 2.5], colors=[SKY, CORAL, TEAL])
        for k, c in [(0, SKY), (1, CORAL), (2, TEAL)]:
            ax.scatter(*X[idx][y[idx] == k].T, s=8, color=c, ec=NAVY, lw=0.3)
        axes_clean(ax, "petal length", "petal width", f"Trained on random 80% (seed {seed})")
    f.tight_layout(); return f


@fig("f15_ccp")
def _():
    from sklearn.datasets import load_breast_cancer
    from sklearn.model_selection import train_test_split
    X, y = load_breast_cancer(return_X_y=True); Xtr, Xte, ytr, yte = train_test_split(X, y, random_state=0)
    path = DecisionTreeClassifier(random_state=0).cost_complexity_pruning_path(Xtr, ytr)
    al = path.ccp_alphas[:-1]; tr, te, nl = [], [], []
    for a in al:
        m = DecisionTreeClassifier(random_state=0, ccp_alpha=a).fit(Xtr, ytr); tr.append(m.score(Xtr, ytr)); te.append(m.score(Xte, yte)); nl.append(m.get_n_leaves())
    f, ax = plt.subplots(figsize=(6.2, 3.0))
    ax.plot(al, tr, "-o", ms=3, color=SKY, label="train accuracy"); ax.plot(al, te, "-o", ms=3, color=CORAL, label="test accuracy")
    i = int(np.argmax(te)); ax.scatter([al[i]], [te[i]], marker="*", s=200, color=SUN, ec=NAVY, zorder=3); ax.text(al[i], te[i] - 0.03, f"{nl[i]} leaves", fontsize=9.5, ha="center")
    ax.legend(); axes_clean(ax, "ccp_alpha (pruning strength)", "accuracy", "Cost-complexity pruning")
    return f
