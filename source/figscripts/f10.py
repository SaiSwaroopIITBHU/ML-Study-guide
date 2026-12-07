from figkit import *
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import make_pipeline

sig = lambda z: 1 / (1 + np.exp(-z))


@fig("f10_linreg_fails")
def _():
    rng = np.random.default_rng(0)
    x = np.r_[rng.uniform(0, 4, 12), rng.uniform(5, 9, 12)]; y = (x > 4.5).astype(float)
    x2 = np.r_[x, [25]]; y2 = np.r_[y, [1]]
    f, ax = plt.subplots(figsize=(6.6, 3.2))
    ax.scatter(x2, y2, s=30, c=[CORAL if v else SKY for v in y2], ec=NAVY, zorder=3)
    t = np.linspace(0, 26, 2)
    for xx, yy, c, l in [(x, y, PURPLE, "linear fit (no outlier)"), (x2, y2, SUN, "linear fit (with far point)")]:
        b1, b0 = np.polyfit(xx, yy, 1); ax.plot(t, b0 + b1 * t, color=c, label=l); ax.axvline((0.5 - b0) / b1, color=c, ls=":", lw=1.5)
    tt = np.linspace(0, 26, 300); ax.plot(tt, sig(3 * (tt - 4.5)), color=GREEN, label="logistic fit")
    ax.set_ylim(-0.3, 1.5); ax.legend(fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3); axes_clean(ax, "tumour size", "malignant? (0/1)", "Why not linear regression for classification")
    ax.text(14, 0.25, "threshold (ŷ=0.5) shifts\nbecause of one easy point!", fontsize=9.5, color=SUN)
    return f


@fig("f10_sigmoid")
def _():
    z = np.linspace(-8, 8, 300)
    f, ax = plt.subplots(figsize=(6.2, 3.0))
    ax.plot(z, sig(z), color=PURPLE, lw=3); ax.axhline(0.5, color=GREY, ls=":"); ax.axvline(0, color=GREY, ls=":")
    ax.plot(z, sig(z) * (1 - sig(z)), color=CORAL, lw=1.6, ls="--", label="derivative σ(1−σ)")
    ax.text(-7.5, 0.85, "σ(z) = 1 / (1 + e⁻ᶻ)", fontsize=12, color=PURPLE)
    ax.text(2, 0.3, "z > 0 → p > 0.5\n→ predict class 1", fontsize=10); ax.text(-7.5, 0.3, "z < 0 → p < 0.5\n→ predict class 0", fontsize=10)
    ax.legend(loc="lower right"); axes_clean(ax, "z = θᵀx", "σ(z)", "The sigmoid (logistic) function")
    return f


@fig("f10_boundary")
def _():
    X, y = scatter_blobs(60, ((1, 1), (3.2, 3)), 0.8, seed=4)
    clf = LogisticRegression().fit(X, y)
    xx, yy = np.meshgrid(np.linspace(-1.5, 5.5, 300), np.linspace(-1.5, 5.5, 300))
    P = clf.predict_proba(np.c_[xx.ravel(), yy.ravel()])[:, 1].reshape(xx.shape)
    f, ax = plt.subplots(figsize=(5.8, 4.2))
    cs = ax.contourf(xx, yy, P, levels=np.linspace(0, 1, 11), cmap="RdBu_r", alpha=0.35)
    c2 = ax.contour(xx, yy, P, levels=[0.1, 0.5, 0.9], colors=[NAVY], linewidths=[1, 2.4, 1], linestyles=[":", "-", ":"])
    ax.clabel(c2, fmt="p=%.1f", fontsize=9)
    for k, c, m in [(0, SKY, "o"), (1, CORAL, "s")]:
        ax.scatter(*X[y == k].T, s=24, color=c, ec=NAVY, lw=0.5, marker=m)
    axes_clean(ax, "x₁", "x₂", "Linear decision boundary + probability contours")
    return f


@fig("f10_cost")
def _():
    p = np.linspace(0.005, 0.995, 300)
    f, ax = plt.subplots(figsize=(6.0, 3.0))
    ax.plot(p, -np.log(p), color=CORAL, label="y = 1: cost = −log p")
    ax.plot(p, -np.log(1 - p), color=SKY, label="y = 0: cost = −log(1 − p)")
    ax.set_ylim(0, 5); ax.legend(loc="upper center")
    ax.annotate("confidently wrong\n= huge cost", (0.03, 3.4), (0.22, 2.6), fontsize=9.5, arrowprops=dict(arrowstyle="->"))
    axes_clean(ax, "predicted probability p of class 1", "cost for one example", "Log loss (binary cross-entropy)")
    return f


@fig("f10_nonlinear")
def _():
    from sklearn.datasets import make_circles, make_moons
    X, y = make_moons(200, noise=0.2, random_state=1)
    f, axs = plt.subplots(1, 2, figsize=(8.2, 3.3))
    xx, yy = np.meshgrid(np.linspace(-1.6, 2.6, 250), np.linspace(-1.2, 1.7, 250))
    for ax, d, t in [(axs[0], 1, "plain logistic regression"), (axs[1], 3, "with degree-3 polynomial features")]:
        m = make_pipeline(PolynomialFeatures(d), StandardScaler(), LogisticRegression(C=10, max_iter=2000)).fit(X, y)
        Z = m.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
        ax.contourf(xx, yy, Z, alpha=0.2, cmap=matplotlib.colors.ListedColormap([SKY, CORAL]))
        ax.scatter(*X[y == 0].T, s=14, color=SKY, ec=NAVY, lw=0.4); ax.scatter(*X[y == 1].T, s=14, color=CORAL, ec=NAVY, lw=0.4, marker="s")
        axes_clean(ax, title=f"{t}\naccuracy {m.score(X, y):.2f}", ticks=False)
    f.tight_layout(); return f


@fig("f10_softmax_bars")
def _():
    z = np.array([2.0, 1.0, 0.1]); e = np.exp(z); p = e / e.sum()
    f, axs = plt.subplots(1, 3, figsize=(8.4, 2.6))
    names = ["cat", "dog", "bird"]; cols = [CORAL, SKY, TEAL]
    for ax, v, t in [(axs[0], z, "logits z (any real)"), (axs[1], e, "exp(z) (positive)"), (axs[2], p, "softmax (sums to 1)")]:
        ax.bar(names, v, color=cols, ec=NAVY)
        for i, val in enumerate(v):
            ax.text(i, val + max(v) * 0.03, f"{val:.2f}", ha="center", fontsize=9.5)
        ax.set_ylim(0, max(v) * 1.25); axes_clean(ax, title=t)
    f.tight_layout(); return f


@fig("f10_softmax_regions")
def _():
    X, y = scatter_blobs(50, ((0, 0), (3.5, 0.5), (1.6, 3.2)), 0.75, seed=2)
    clf = LogisticRegression().fit(X, y)
    xx, yy = np.meshgrid(np.linspace(-2.5, 6, 300), np.linspace(-2.5, 5.5, 300))
    P = clf.predict_proba(np.c_[xx.ravel(), yy.ravel()])
    f, ax = plt.subplots(figsize=(5.8, 4.2))
    ax.contourf(xx, yy, P.argmax(1).reshape(xx.shape), alpha=0.18, levels=[-0.5, 0.5, 1.5, 2.5], colors=[SKY, CORAL, TEAL])
    c = ax.contour(xx, yy, P[:, 1].reshape(xx.shape), levels=[0.3, 0.5, 0.7, 0.9], cmap="Reds", linewidths=1)
    ax.clabel(c, fontsize=8, fmt="%.1f")
    for k, col, m in [(0, SKY, "o"), (1, CORAL, "s"), (2, TEAL, "^")]:
        ax.scatter(*X[y == k].T, s=22, color=col, ec=NAVY, lw=0.4, marker=m)
    axes_clean(ax, "x₁", "x₂", "Softmax regression: 3 classes\n(contours: P(red class))")
    return f


@fig("f10_regC")
def _():
    X, y = scatter_blobs(40, ((1, 1), (2.6, 2.6)), 0.9, seed=7)
    xx, yy = np.meshgrid(np.linspace(-1.5, 5, 250), np.linspace(-1.5, 5, 250))
    f, axs = plt.subplots(1, 3, figsize=(8.8, 2.9))
    for ax, C in zip(axs, [0.01, 1, 1000]):
        m = make_pipeline(PolynomialFeatures(5), StandardScaler(), LogisticRegression(C=C, max_iter=5000)).fit(X, y)
        P = m.predict_proba(np.c_[xx.ravel(), yy.ravel()])[:, 1].reshape(xx.shape)
        ax.contourf(xx, yy, P, levels=np.linspace(0, 1, 11), cmap="RdBu_r", alpha=0.35); ax.contour(xx, yy, P, levels=[0.5], colors=[NAVY], linewidths=2)
        ax.scatter(*X[y == 0].T, s=12, color=SKY, ec=NAVY, lw=0.3); ax.scatter(*X[y == 1].T, s=12, color=CORAL, ec=NAVY, lw=0.3)
        axes_clean(ax, title=f"C = {C}" + ("  (strong reg.)" if C < 0.1 else "  (weak reg.)" if C > 100 else ""), ticks=False)
    f.tight_layout(); return f


@fig("f10_glm")
def _():
    return '''digraph G { rankdir=TB; nodesep=0.35; ranksep=0.35;
    { rank=same; x; eta; link; dist; }
    x [label="features x" fillcolor="#FFF8E7"]; eta [label="η = θᵀx\\n(linear predictor)" fillcolor="#DCEEFB"];
    link [label="response function g(η)\\n= E[y | x]" fillcolor="#E8E3FF"]; dist [label="y ~ exponential family\\nwith mean g(η)" fillcolor="#D7F5F2"];
    x->eta->link->dist;
    t [shape=plaintext style="" label=<<TABLE BORDER="1" CELLBORDER="1" CELLSPACING="0" CELLPADDING="6" COLOR="#1D3557">
    <TR><TD BGCOLOR="#1D3557"><FONT COLOR="white">y is…</FONT></TD><TD BGCOLOR="#1D3557"><FONT COLOR="white">distribution</FONT></TD><TD BGCOLOR="#1D3557"><FONT COLOR="white">g(η)</FONT></TD><TD BGCOLOR="#1D3557"><FONT COLOR="white">model</FONT></TD></TR>
    <TR><TD>real number</TD><TD>Gaussian</TD><TD>η</TD><TD>linear regression</TD></TR>
    <TR><TD>0 / 1</TD><TD>Bernoulli</TD><TD>1/(1+e⁻η)</TD><TD>logistic regression</TD></TR>
    <TR><TD>one of K</TD><TD>categorical</TD><TD>softmax</TD><TD>softmax regression</TD></TR>
    <TR><TD>count</TD><TD>Poisson</TD><TD>e^η</TD><TD>Poisson regression</TD></TR>
    <TR><TD>positive, skewed</TD><TD>Gamma</TD><TD>e^η (log link)</TD><TD>Gamma regression</TD></TR></TABLE>>];
    x->t [style=invis]; dist->t [style=invis]; }'''


@fig("f10_poisson")
def _():
    rng = np.random.default_rng(3)
    x = rng.uniform(0, 4, 150); y = rng.poisson(np.exp(0.2 + 0.6 * x))
    from sklearn.linear_model import PoissonRegressor, LinearRegression
    pr = PoissonRegressor(alpha=0).fit(x[:, None], y); lr = LinearRegression().fit(x[:, None], y)
    t = np.linspace(-0.5, 4.5, 200)[:, None]
    f, ax = plt.subplots(figsize=(6.2, 3.1))
    ax.scatter(x, y, s=12, color=GREY, ec=NAVY, lw=0.3)
    ax.plot(t, lr.predict(t), color=CORAL, label="linear regression (goes negative!)"); ax.plot(t, pr.predict(t), color=TEAL, label="Poisson regression: exp(θᵀx)")
    ax.axhline(0, color=NAVY, lw=0.8); ax.legend(fontsize=9); axes_clean(ax, "hours of traffic", "number of accidents", "Count data wants a GLM")
    return f


@fig("f10_perceptron")
def _():
    X, y = scatter_blobs(25, ((1, 1), (3.5, 3.4)), 0.6, seed=9)
    ys = 2 * y - 1; Xb = np.c_[np.ones(len(X)), X]; w = np.array([0., 1., -1.]); hist = [w.copy()]
    for epoch in range(4):
        for i in np.random.default_rng(epoch).permutation(len(X)):
            if ys[i] * (Xb[i] @ w) <= 0:
                w = w + ys[i] * Xb[i]; hist.append(w.copy())
    f, ax = plt.subplots(figsize=(5.6, 3.8))
    ax.scatter(*X[y == 0].T, s=24, color=SKY, ec=NAVY); ax.scatter(*X[y == 1].T, s=24, color=CORAL, ec=NAVY, marker="s")
    t = np.linspace(-1, 5.5, 2)
    for k, ww in enumerate(hist):
        if abs(ww[2]) > 1e-9:
            ax.plot(t, -(ww[0] + ww[1] * t) / ww[2], color=plt.cm.viridis(k / max(1, len(hist) - 1)), lw=1 + 1.5 * (k == len(hist) - 1), alpha=0.7)
    ax.set_xlim(-1, 5.5); ax.set_ylim(-1, 5.5); axes_clean(ax, "x₁", "x₂", f"Perceptron: boundary after each mistake\n({len(hist)-1} updates; yellow = final)")
    return f
