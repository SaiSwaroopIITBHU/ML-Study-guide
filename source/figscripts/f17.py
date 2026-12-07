from figkit import *
from sklearn.datasets import make_swiss_roll, load_digits
from sklearn.decomposition import PCA, KernelPCA, FastICA
from sklearn.manifold import LocallyLinearEmbedding, TSNE, Isomap


@fig("f17_border")
def _():
    d = np.arange(1, 101)
    f, axs = plt.subplots(1, 2, figsize=(8, 2.9))
    axs[0].plot(d, 1 - 0.998 ** d, color=CORAL); axs[0].plot(d, 1 - 0.98 ** d, color=PURPLE)
    axs[0].text(55, 0.12, "within 0.001 of a border", color=CORAL, fontsize=9.5); axs[0].text(30, 0.75, "within 0.01", color=PURPLE, fontsize=9.5)
    axes_clean(axs[0], "dimensions", "fraction of a random point's\nchance to be near a border", "Everything lives near the edge")
    rng = np.random.default_rng(0); ds = [1, 2, 5, 10, 20, 50, 100, 200, 500]
    md = [np.linalg.norm(rng.random((300, k)) - rng.random((300, k)), axis=1).mean() for k in ds]
    axs[1].plot(ds, md, "-o", color=SKY, ms=4); axs[1].plot(ds, np.sqrt(np.array(ds) / 6), ls="--", color=GREY, label="√(d/6)")
    axs[1].legend(); axes_clean(axs[1], "dimensions", "mean distance between\nrandom points in unit cube", "Points drift apart")
    f.tight_layout(); return f


@fig("f17_projection")
def _():
    rng = np.random.default_rng(4)
    m = 60; ang = rng.random(m) * 3 * np.pi / 2 - 0.5
    X = np.c_[np.cos(ang) + rng.normal(0, 0.1, m) / 2, np.sin(ang) * 0.7 + rng.normal(0, 0.1, m) / 2, np.zeros(m)]
    X[:, 2] = X[:, 0] * 0.1 + X[:, 1] * 0.3 + rng.normal(0, 0.1, m)
    f = plt.figure(figsize=(8.4, 3.5))
    ax = f.add_subplot(1, 2, 1, projection="3d")
    g1, g2 = np.meshgrid(np.linspace(-1.4, 1.4, 5), np.linspace(-1, 1, 5)); ax.plot_surface(g1, g2, 0.1 * g1 + 0.3 * g2, color=PURPLE, alpha=0.2)
    ax.scatter(*X.T, color=SKY, edgecolor=NAVY, s=14, depthshade=False); ax.set_title("3-D data lying close to a plane", fontsize=11)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([]); ax.view_init(25, -60)
    Z = PCA(2).fit_transform(X); ax2 = f.add_subplot(1, 2, 2); ax2.scatter(*Z.T, color=SKY, ec=NAVY, s=16)
    axes_clean(ax2, "z₁", "z₂", "Projected onto that plane: 2-D"); f.tight_layout(); return f


@fig("f17_swiss")
def _():
    X, t = make_swiss_roll(1000, noise=0.2, random_state=42)
    f = plt.figure(figsize=(9.4, 3.0))
    ax = f.add_subplot(1, 3, 1, projection="3d"); ax.scatter(X[:, 0], X[:, 1], X[:, 2], c=t, cmap="plasma", s=4); ax.view_init(10, -70)
    ax.set_title("Swiss roll (3-D)", fontsize=11); ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
    ax2 = f.add_subplot(1, 3, 2); ax2.scatter(X[:, 0], X[:, 1], c=t, cmap="plasma", s=4); axes_clean(ax2, title="Squashed by projection:\nlayers overlap", ticks=False)
    ax3 = f.add_subplot(1, 3, 3); ax3.scatter(t, X[:, 1], c=t, cmap="plasma", s=4); axes_clean(ax3, title="Unrolled (manifold learning):\nstructure preserved", ticks=False)
    f.tight_layout(); return f


@fig("f17_pca_axes")
def _():
    rng = np.random.default_rng(3)
    X = rng.multivariate_normal([0, 0], [[3, 1.6], [1.6, 1.2]], 80)
    pca = PCA(2).fit(X); c1, c2 = pca.components_
    f, axs = plt.subplots(1, 2, figsize=(8.4, 3.4), gridspec_kw=dict(width_ratios=[1.3, 1]))
    axs[0].scatter(*X.T, s=12, color=GREY, ec=NAVY, lw=0.3)
    for v, c, n in [(c1, CORAL, "c₁ (max variance)"), (c2, SKY, "c₂"), (np.array([1, 0]), PURPLE, "an arbitrary axis")]:
        axs[0].plot([-4 * v[0], 4 * v[0]], [-4 * v[1], 4 * v[1]], color=c, lw=2 if n != "an arbitrary axis" else 1.2, ls="-" if n != "an arbitrary axis" else ":", label=n)
    axs[0].set_aspect("equal"); axs[0].legend(fontsize=8.5, loc="upper left"); axes_clean(axs[0], "x₁", "x₂", "Candidate axes")
    for k, (v, c, n) in enumerate([(c1, CORAL, "c₁"), (np.array([1, 0]), PURPLE, "arbitrary"), (c2, SKY, "c₂")]):
        p = X @ v; axs[1].scatter(p, np.full_like(p, -k), s=8, color=c); axs[1].text(-5.6, -k + 0.2, f"{n}: var = {p.var():.2f}", fontsize=9.5, color=c)
    axs[1].set_yticks([]); axs[1].set_ylim(-2.6, 0.7); axes_clean(axs[1], "projected value", title="Variance kept by each projection")
    f.tight_layout(); return f


@fig("f17_explained")
def _():
    X = load_digits().data; pca = PCA().fit(X); cs = np.cumsum(pca.explained_variance_ratio_)
    f, axs = plt.subplots(1, 2, figsize=(8.2, 3.0))
    axs[0].bar(range(1, 21), pca.explained_variance_ratio_[:20], color=SKY, ec=NAVY); axes_clean(axs[0], "component", "explained variance ratio", "Scree plot")
    axs[1].plot(range(1, 65), cs, color=PURPLE); d = int(np.argmax(cs >= 0.95)) + 1
    axs[1].axhline(0.95, color=CORAL, ls="--"); axs[1].axvline(d, color=CORAL, ls="--"); axs[1].text(d + 1, 0.6, f"{d} components\nkeep 95%", fontsize=10, color=CORAL)
    axes_clean(axs[1], "number of components", "cumulative explained variance", "How many dimensions to keep?")
    f.tight_layout(); return f


@fig("f17_reconstruct")
def _():
    X = load_digits().data
    f, axs = plt.subplots(4, 8, figsize=(7.6, 4.0))
    for r, k in enumerate([64, 29, 10, 3]):
        p = PCA(k).fit(X); R = p.inverse_transform(p.transform(X[:8]))
        for j in range(8):
            axs[r, j].imshow(R[j].reshape(8, 8), cmap="Greys"); axs[r, j].axis("off")
        axs[r, 0].text(-12, 4, f"{k} dims", fontsize=10, va="center")
    f.suptitle("PCA compression: digits rebuilt from 64, 29, 10 and 3 components", fontsize=11.5, color=NAVY, weight="bold")
    f.tight_layout(); return f


@fig("f17_kpca")
def _():
    X, t = make_swiss_roll(800, noise=0.2, random_state=42)
    f, axs = plt.subplots(1, 3, figsize=(9, 2.8))
    for ax, kp, ttl in zip(axs, [KernelPCA(2, kernel="linear"), KernelPCA(2, kernel="rbf", gamma=0.002), KernelPCA(2, kernel="sigmoid", gamma=0.001, coef0=1)], ["linear kernel (= PCA)", "RBF kernel, γ = 0.002", "sigmoid kernel"]):
        Z = kp.fit_transform(X); ax.scatter(*Z.T, c=t, cmap="plasma", s=4); axes_clean(ax, title=ttl, ticks=False)
    f.tight_layout(); return f


@fig("f17_lle_isomap")
def _():
    X, t = make_swiss_roll(1000, noise=0.2, random_state=42)
    f, axs = plt.subplots(1, 2, figsize=(7.8, 2.9))
    Z = LocallyLinearEmbedding(n_components=2, n_neighbors=10, random_state=42).fit_transform(X); axs[0].scatter(*Z.T, c=t, cmap="plasma", s=4); axes_clean(axs[0], title="LLE unrolls the swiss roll", ticks=False)
    Z = Isomap(n_components=2, n_neighbors=10).fit_transform(X); axs[1].scatter(*Z.T, c=t, cmap="plasma", s=4); axes_clean(axs[1], title="Isomap (geodesic distances)", ticks=False)
    f.tight_layout(); return f


@fig("f17_pca_tsne")
def _():
    d = load_digits(); X, y = d.data, d.target
    f, axs = plt.subplots(1, 2, figsize=(8.6, 3.8))
    Z1 = PCA(2).fit_transform(X); Z2 = TSNE(2, init="pca", learning_rate="auto", random_state=42, perplexity=30).fit_transform(X)
    for ax, Z, t in [(axs[0], Z1, "PCA (linear)"), (axs[1], Z2, "t-SNE (non-linear)")]:
        ax.scatter(*Z.T, c=y, cmap="tab10", s=4)
        for k in range(10):
            c = np.median(Z[y == k], 0); ax.text(*c, str(k), fontsize=13, weight="bold", ha="center", va="center", bbox=dict(fc="white", ec="none", alpha=0.7, pad=0.5))
        axes_clean(ax, title=t, ticks=False)
    f.suptitle("1,797 handwritten digits (64-D) squeezed into 2-D", fontsize=11.5, color=NAVY, weight="bold")
    f.tight_layout(); return f


@fig("f17_tsne_idea")
def _():
    f, ax = canvas(8, 3.0, (0, 16), (0, 6))
    box(ax, 0.3, 2.0, 4.6, 3.0, "high-dimensional space:\np_ij = similarity of i and j\n(Gaussian, width set by\nperplexity)", SKY, fs=10)
    box(ax, 11.1, 2.0, 4.6, 3.0, "2-D map:\nq_ij = similarity\n(heavy-tailed Student-t)", CORAL, fs=10)
    box(ax, 5.6, 2.6, 4.8, 1.8, "move map points to\nminimise KL(P ‖ Q)", PURPLE, fs=10.5, weight="bold")
    arrow(ax, (4.9, 3.5), (5.6, 3.5)); arrow(ax, (10.4, 3.5), (11.1, 3.5))
    hand(ax, 8, 0.8, "neighbours stay neighbours; far clusters can drift anywhere", fs=13, color=NAVY)
    return f


@fig("f17_ica")
def _():
    t = np.linspace(0, 8, 2000)
    s1 = np.sin(2 * t); s2 = np.sign(np.sin(3 * t)); S = np.c_[s1, s2]
    A = np.array([[1, 0.6], [0.5, 1.0]]); Xm = S @ A.T
    Sh = FastICA(2, random_state=0, whiten="unit-variance").fit_transform(Xm)
    f, axs = plt.subplots(3, 2, figsize=(8, 3.8), sharex=True)
    for j in range(2):
        axs[0, j].plot(t, S[:, j], color=[CORAL, SKY][j]); axs[1, j].plot(t, Xm[:, j], color=GREY); axs[2, j].plot(t, Sh[:, j], color=[PURPLE, TEAL][j])
    for r, n in enumerate(["true sources (voices)", "microphone mixtures", "ICA recovered"]):
        axs[r, 0].set_ylabel(n, fontsize=8.5, rotation=0, ha="right", va="center")
    for a in axs.ravel(): a.set_yticks([]); a.grid(False)
    f.suptitle("ICA and the cocktail-party problem", fontsize=11.5, color=NAVY, weight="bold")
    f.tight_layout(); return f


@fig("f17_lda_vs_pca")
def _():
    rng = np.random.default_rng(2)
    S = [[2.5, 0], [0, 0.15]]
    X0 = rng.multivariate_normal([0, 0], S, 100); X1 = rng.multivariate_normal([0, 1.2], S, 100); X = np.r_[X0, X1]; y = np.r_[np.zeros(100), np.ones(100)]
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
    f, axs = plt.subplots(1, 3, figsize=(9, 2.8), gridspec_kw=dict(width_ratios=[1.3, 1, 1]))
    axs[0].scatter(*X0.T, s=6, color=SKY); axs[0].scatter(*X1.T, s=6, color=CORAL)
    axs[0].annotate("", (3.5, 0.6), (-3.5, 0.6), arrowprops=dict(arrowstyle="<->", color=PURPLE, lw=2)); axs[0].text(2.3, 0.85, "PCA", color=PURPLE, fontsize=10)
    axs[0].annotate("", (0, 2.2), (0, -1.0), arrowprops=dict(arrowstyle="<->", color=GREEN, lw=2)); axs[0].text(0.15, 2.0, "LDA", color=GREEN, fontsize=10)
    axes_clean(axs[0], title="Two classes", ticks=False)
    zp = PCA(1).fit_transform(X)[:, 0]; zl = LDA(n_components=1).fit_transform(X, y)[:, 0]
    for ax, z, t, c in [(axs[1], zp, "PCA projection: overlap", PURPLE), (axs[2], zl, "LDA projection: separated", GREEN)]:
        ax.hist(z[y == 0], bins=25, color=SKY, alpha=0.7); ax.hist(z[y == 1], bins=25, color=CORAL, alpha=0.7); axes_clean(ax, title=t, ticks=False)
    f.tight_layout(); return f
