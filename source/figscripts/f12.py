from figkit import *
from scipy import stats


@fig("f12_disc_gen")
def _():
    X, y = scatter_blobs(40, ((1, 1), (3.5, 3)), 0.75, seed=3)
    f, axs = plt.subplots(1, 2, figsize=(8.2, 3.5))
    for ax in axs:
        ax.scatter(*X[y == 0].T, s=18, color=SKY, ec=NAVY, lw=0.4); ax.scatter(*X[y == 1].T, s=18, color=CORAL, ec=NAVY, lw=0.4, marker="s")
        ax.set_xlim(-1.5, 6); ax.set_ylim(-1.5, 5.5)
    t = np.linspace(-1.5, 6, 2); axs[0].plot(t, 4.3 - t, color=NAVY, lw=2.4)
    axes_clean(axs[0], title="Discriminative: learn p(y | x)\n'just draw the boundary'", ticks=False)
    xx, yy = np.meshgrid(np.linspace(-1.5, 6, 200), np.linspace(-1.5, 5.5, 200)); P = np.dstack([xx, yy])
    for mu, c in [((1, 1), SKY), ((3.5, 3), CORAL)]:
        axs[1].contour(xx, yy, stats.multivariate_normal(mu, 0.6).pdf(P), levels=4, colors=[c], linewidths=1.5)
    axes_clean(axs[1], title="Generative: learn p(x | y) and p(y)\n'model what each class looks like'", ticks=False)
    f.tight_layout(); return f


@fig("f12_mvn")
def _():
    xx, yy = np.meshgrid(np.linspace(-3, 3, 200), np.linspace(-3, 3, 200)); P = np.dstack([xx, yy])
    f, axs = plt.subplots(1, 3, figsize=(8.8, 2.9))
    for ax, S, t in zip(axs, [np.eye(2), np.array([[2, 0], [0, 0.4]]), np.array([[1, 0.8], [0.8, 1]])], ["Σ = I", "Σ = diag(2, 0.4)", "Σ with correlation 0.8"]):
        ax.contourf(xx, yy, stats.multivariate_normal([0, 0], S).pdf(P), levels=10, cmap="Purples")
        ax.set_aspect("equal"); axes_clean(ax, title=t, ticks=False); ax.grid(False)
    f.tight_layout(); return f


@fig("f12_gda_fit")
def _():
    rng = np.random.default_rng(1)
    S = np.array([[1.0, 0.5], [0.5, 0.8]])
    X0 = rng.multivariate_normal([0, 0], S, 70); X1 = rng.multivariate_normal([2.6, 2.0], S, 50)
    X = np.r_[X0, X1]; y = np.r_[np.zeros(70), np.ones(50)]
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
    lda = LinearDiscriminantAnalysis().fit(X, y)
    from sklearn.linear_model import LogisticRegression
    lr = LogisticRegression().fit(X, y)
    xx, yy = np.meshgrid(np.linspace(-3, 5.5, 250), np.linspace(-3, 5, 250)); G = np.c_[xx.ravel(), yy.ravel()]
    f, ax = plt.subplots(figsize=(5.8, 4.2))
    for mu, c in [(X0.mean(0), SKY), (X1.mean(0), CORAL)]:
        ax.contour(xx, yy, stats.multivariate_normal(mu, S).pdf(np.dstack([xx, yy])), levels=4, colors=[c], linewidths=1.2)
    ax.scatter(*X0.T, s=14, color=SKY, ec=NAVY, lw=0.3); ax.scatter(*X1.T, s=14, color=CORAL, ec=NAVY, lw=0.3, marker="s")
    ax.contour(xx, yy, lda.predict_proba(G)[:, 1].reshape(xx.shape), levels=[0.5], colors=[NAVY], linewidths=2.4)
    ax.contour(xx, yy, lr.predict_proba(G)[:, 1].reshape(xx.shape), levels=[0.5], colors=[GREEN], linewidths=1.8, linestyles="--")
    ax.plot([], [], color=NAVY, lw=2.4, label="GDA boundary"); ax.plot([], [], color=GREEN, ls="--", label="logistic regression")
    ax.legend(loc="upper left", fontsize=9); axes_clean(ax, "x₁", "x₂", "GDA: two Gaussians, shared Σ → linear boundary")
    return f


@fig("f12_lda_qda")
def _():
    rng = np.random.default_rng(4)
    X0 = rng.multivariate_normal([0, 0], [[0.4, 0], [0, 0.4]], 80); X1 = rng.multivariate_normal([1.2, 1.2], [[2.5, 1.2], [1.2, 1.8]], 80)
    X = np.r_[X0, X1]; y = np.r_[np.zeros(80), np.ones(80)]
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
    xx, yy = np.meshgrid(np.linspace(-3, 5, 250), np.linspace(-3, 5, 250)); G = np.c_[xx.ravel(), yy.ravel()]
    f, axs = plt.subplots(1, 2, figsize=(8, 3.4))
    for ax, m, t in [(axs[0], LinearDiscriminantAnalysis(), "LDA (shared covariance)"), (axs[1], QuadraticDiscriminantAnalysis(), "QDA (one covariance per class)")]:
        m.fit(X, y); Z = m.predict(G).reshape(xx.shape)
        ax.contourf(xx, yy, Z, alpha=0.18, cmap=matplotlib.colors.ListedColormap([SKY, CORAL]))
        ax.scatter(*X0.T, s=10, color=SKY, ec=NAVY, lw=0.3); ax.scatter(*X1.T, s=10, color=CORAL, ec=NAVY, lw=0.3, marker="s")
        axes_clean(ax, title=f"{t}: acc {m.score(X, y):.2f}", ticks=False)
    f.tight_layout(); return f


@fig("f12_posterior_sigmoid")
def _():
    x = np.linspace(-4, 6, 400)
    p0 = stats.norm.pdf(x, 0, 1.2) * 0.6; p1 = stats.norm.pdf(x, 2.5, 1.2) * 0.4
    f, axs = plt.subplots(1, 2, figsize=(8, 2.9))
    axs[0].fill_between(x, p0, color=SOFT[SKY], ec=SKY, lw=2, label="p(x|y=0)p(y=0)"); axs[0].fill_between(x, p1, color=SOFT[CORAL], ec=CORAL, lw=2, alpha=0.8, label="p(x|y=1)p(y=1)")
    axs[0].legend(fontsize=8.5); axes_clean(axs[0], "x", title="Class-conditional Gaussians")
    axs[1].plot(x, p1 / (p0 + p1), color=PURPLE, lw=3); axs[1].axhline(0.5, color=GREY, ls=":")
    axes_clean(axs[1], "x", "p(y=1 | x)", "Bayes rule gives… a sigmoid!")
    f.tight_layout(); return f


@fig("f12_nb_words")
def _():
    words = ["free", "winner", "meeting", "invoice", "click", "lunch"]
    ps = np.array([0.32, 0.18, 0.02, 0.04, 0.28, 0.01]); ph = np.array([0.03, 0.004, 0.22, 0.09, 0.05, 0.12])
    f, ax = plt.subplots(figsize=(6.6, 3.0)); x = np.arange(6)
    ax.bar(x - 0.2, ps, 0.4, color=CORAL, ec=NAVY, label="P(word appears | spam)"); ax.bar(x + 0.2, ph, 0.4, color=TEAL, ec=NAVY, label="P(word appears | ham)")
    ax.set_xticks(x); ax.set_xticklabels(words); ax.set_ylim(0, 0.44); ax.legend(ncol=2, loc="upper center")
    axes_clean(ax, title="Naive Bayes learns one probability per word per class")
    return f


@fig("f12_nb_calc")
def _():
    f, ax = canvas(7.8, 3.0, (0, 15.6), (0, 6))
    box(ax, 0.2, 4.4, 15.2, 1.1, 'New email: "click here winner"  →  which class has the larger  P(class) × Π P(word | class) ?', NAVY, fs=11)
    box(ax, 0.2, 1.4, 7.4, 2.5, "spam:  0.4 × 0.28 × 0.18\n= 0.0202", CORAL, fs=12)
    box(ax, 8.0, 1.4, 7.4, 2.5, "ham:  0.6 × 0.05 × 0.004\n= 0.00012", TEAL, fs=12)
    hand(ax, 7.8, 0.6, "normalise: P(spam | email) = 0.0202 / (0.0202 + 0.00012) ≈ 99.4%", fs=13, color=PURPLE)
    return f


@fig("f12_laplace")
def _():
    f, axs = plt.subplots(1, 2, figsize=(8, 2.8), sharey=True)
    words = ["free", "money", "now", "NeurIPS"]; counts = np.array([30, 22, 15, 0])
    for ax, a, t in [(axs[0], 0, "MLE: unseen word → P = 0"), (axs[1], 1, "Laplace (add-one) smoothing")]:
        p = (counts + a) / (counts.sum() + a * len(counts))
        ax.bar(words, p, color=[CORAL] * 3 + [PURPLE], ec=NAVY)
        for i, v in enumerate(p): ax.text(i, v + 0.01, f"{v:.3f}", ha="center", fontsize=9)
        axes_clean(ax, title=t)
    axs[0].text(2.1, 0.3, "one zero wipes out\nthe whole product!", fontsize=9.5, color=CORAL)
    f.tight_layout(); return f


@fig("f12_event_models")
def _():
    f, ax = canvas(7.8, 2.8, (0, 15.6), (0, 5.6))
    box(ax, 0.2, 3.8, 5.0, 1.2, '"free money free\nfree offer"', GREY, fc="white", fs=11)
    hand(ax, 2.7, 3.2, "the email", fs=12, color=GREY)
    box(ax, 6.0, 3.3, 9.3, 1.7, "Bernoulli model: vector over the vocabulary of 0/1\n'does the word appear?'  free=1, money=1, offer=1, lunch=0, …", SKY, fs=10.5)
    box(ax, 6.0, 0.8, 9.3, 1.9, "Multinomial model: sequence of word draws (counts matter)\nfree=3, money=1, offer=1  → P = Π P(wordⱼ | class)", PURPLE, fs=10.5)
    arrow(ax, (5.2, 4.4), (6.0, 4.15)); arrow(ax, (5.2, 4.0), (6.0, 1.8))
    return f


@fig("f12_gaussian_nb")
def _():
    rng = np.random.default_rng(2)
    f, axs = plt.subplots(1, 2, figsize=(8, 3.0))
    f.suptitle("Gaussian Naive Bayes: one Gaussian per feature per class", fontsize=11.5, color=NAVY, weight="bold")
    for ax, (m0, s0, m1, s1, n) in zip(axs, [(1.4, 0.2, 4.9, 0.5, "petal length"), (0.25, 0.1, 1.7, 0.3, "petal width")]):
        x = np.linspace(min(m0, m1) - 3 * max(s0, s1), max(m0, m1) + 3 * max(s0, s1), 300)
        ax.hist(rng.normal(m0, s0, 60), bins=12, density=True, color=SOFT[SKY]); ax.hist(rng.normal(m1, s1, 60), bins=12, density=True, color=SOFT[CORAL])
        ax.plot(x, stats.norm.pdf(x, m0, s0), color=SKY); ax.plot(x, stats.norm.pdf(x, m1, s1), color=CORAL)
        axes_clean(ax, n, title=f"P({n} | class)")
    f.tight_layout(rect=(0, 0, 1, 0.92)); return f


@fig("f12_naive_assumption")
def _():
    xx, yy = np.meshgrid(np.linspace(-3, 3, 200), np.linspace(-3, 3, 200)); P = np.dstack([xx, yy])
    f, axs = plt.subplots(1, 2, figsize=(7.4, 3.2))
    axs[0].contour(xx, yy, stats.multivariate_normal([0, 0], [[1, 0.85], [0.85, 1]]).pdf(P), levels=6, cmap="Purples")
    axs[1].contour(xx, yy, stats.multivariate_normal([0, 0], [[1, 0], [0, 1]]).pdf(P), levels=6, cmap="Oranges")
    for ax, t in zip(axs, ["Reality: features correlated", "Naive Bayes assumes: independent"]):
        ax.set_aspect("equal"); axes_clean(ax, "x₁", "x₂", t, ticks=False)
    f.tight_layout(); return f
