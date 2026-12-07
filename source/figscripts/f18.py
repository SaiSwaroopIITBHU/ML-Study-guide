from figkit import *
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.datasets import make_blobs, make_moons, make_circles
from sklearn.metrics import silhouette_score, silhouette_samples

CENT = np.array([[0.2, 2.3], [-1.5, 2.3], [-2.8, 1.8], [-2.8, 2.8], [-2.8, 1.3]])


def blobs():
    return make_blobs(2000, centers=CENT, cluster_std=[0.4, 0.3, 0.1, 0.1, 0.1], random_state=7)


@fig("f18_kmeans_steps")
def _():
    X, _ = make_blobs(300, centers=[[0, 0], [4, 1], [1.5, 4]], cluster_std=0.8, random_state=2)
    C = np.array([[3.0, 3.5], [0.5, 1.8], [1.5, -1.0]])
    f, axs = plt.subplots(1, 4, figsize=(9.6, 2.7))
    for k, ax in enumerate(axs):
        lab = np.argmin(((X[:, None] - C[None]) ** 2).sum(-1), 1)
        cols = np.array([SKY, CORAL, TEAL]); ax.scatter(*X.T, s=5, c=cols[lab])
        ax.scatter(*C.T, marker="X", s=160, color=SUN, ec=NAVY, lw=1.5, zorder=3)
        newC = np.array([X[lab == j].mean(0) for j in range(3)])
        if k < 3:
            for a, b in zip(C, newC): ax.annotate("", b, a, arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=1.4))
        axes_clean(ax, title=["1. random centroids,\nassign points", "2. move centroids,\nre-assign", "3. again…", "4. converged"][k], ticks=False)
        C = newC
    f.tight_layout(); return f


@fig("f18_local_opt")
def _():
    X, _ = blobs()
    f, axs = plt.subplots(1, 2, figsize=(8, 2.9), sharey=True)
    for ax, seed in zip(axs, [2, 5]):
        km = KMeans(5, init="random", n_init=1, random_state=seed).fit(X)
        ax.scatter(*X.T, s=2, c=km.labels_, cmap="tab10"); ax.scatter(*km.cluster_centers_.T, marker="X", s=120, color=SUN, ec=NAVY)
        axes_clean(ax, title=f"random init seed {seed}: inertia {km.inertia_:.0f}", ticks=False)
    f.tight_layout(); return f


@fig("f18_elbow_sil")
def _():
    X, _ = blobs(); ks = range(2, 10)
    inert, sil = [], []
    for k in ks:
        km = KMeans(k, n_init=10, random_state=42).fit(X); inert.append(km.inertia_); sil.append(silhouette_score(X, km.labels_))
    f, axs = plt.subplots(1, 2, figsize=(8.2, 3.0))
    axs[0].plot(ks, inert, "-o", color=PURPLE); axs[0].annotate("elbow", (4, inert[2]), (5.5, inert[0] * 0.7), arrowprops=dict(arrowstyle="->"), fontsize=10)
    axes_clean(axs[0], "k", "inertia", "Elbow method")
    axs[1].plot(ks, sil, "-o", color=TEAL); axes_clean(axs[1], "k", "silhouette score", "Silhouette score (higher = better)")
    f.tight_layout(); return f


@fig("f18_silhouette_diag")
def _():
    X, _ = blobs()
    f, axs = plt.subplots(1, 4, figsize=(9.4, 2.9), sharey=True)
    for ax, k in zip(axs, [3, 4, 5, 6]):
        km = KMeans(k, n_init=10, random_state=42).fit(X); s = silhouette_samples(X, km.labels_); pos = 0
        for j in range(k):
            v = np.sort(s[km.labels_ == j]); ax.fill_betweenx(np.arange(pos, pos + len(v)), 0, v, color=CYCLE[j % 8], alpha=0.8); pos += len(v) + 30
        ax.axvline(s.mean(), color=CORAL, ls="--"); ax.set_yticks([]); axes_clean(ax, "silhouette coefficient", title=f"k = {k}")
    f.tight_layout(); return f


@fig("f18_kmeans_limits")
def _():
    X1, _ = make_blobs(250, centers=((4, -4), (0, 0)), random_state=42); X1 = X1 @ np.array([[0.374, 0.95], [0.732, 0.598]])
    X2, _ = make_blobs(250, centers=1, random_state=42); X2 = X2 + [6, -8]; X = np.r_[X1, X2]
    f, axs = plt.subplots(1, 2, figsize=(8, 2.9), sharey=True)
    km = KMeans(3, n_init=10, random_state=42).fit(X); gm = GaussianMixture(3, n_init=10, random_state=42).fit(X)
    axs[0].scatter(*X.T, s=5, c=km.labels_, cmap="tab10"); axes_clean(axs[0], title="K-means: cuts the ellipses badly", ticks=False)
    axs[1].scatter(*X.T, s=5, c=gm.predict(X), cmap="tab10"); axes_clean(axs[1], title="Gaussian mixture: fits them", ticks=False)
    f.tight_layout(); return f


@fig("f18_quantize")
def _():
    from sklearn.datasets import load_sample_image
    img = load_sample_image("flower.jpg")[::3, ::3] / 255.0; X = img.reshape(-1, 3)
    f, axs = plt.subplots(1, 4, figsize=(9.4, 2.3))
    axs[0].imshow(img); axs[0].set_title("original"); axs[0].axis("off")
    for ax, k in zip(axs[1:], [16, 6, 3]):
        km = KMeans(k, n_init=3, random_state=42).fit(X[::7]); seg = km.cluster_centers_[km.predict(X)].reshape(img.shape)
        ax.imshow(seg); ax.set_title(f"{k} colours"); ax.axis("off")
    f.tight_layout(); return f


@fig("f18_semi")
def _():
    from sklearn.datasets import load_digits
    from sklearn.linear_model import LogisticRegression
    d = load_digits(); X, y = d.data, d.target; Xtr, ytr, Xte, yte = X[:1400], y[:1400], X[1400:], y[1400:]
    km = KMeans(50, n_init=10, random_state=42).fit(Xtr); D = km.transform(Xtr); rep = D.argmin(0)
    rng = np.random.default_rng(0); rand_idx = rng.choice(1400, 50, replace=False)
    a1 = LogisticRegression(max_iter=5000).fit(Xtr[rand_idx], ytr[rand_idx]).score(Xte, yte)
    a2 = LogisticRegression(max_iter=5000).fit(Xtr[rep], ytr[rep]).score(Xte, yte)
    yprop = ytr[rep][km.labels_]; a3 = LogisticRegression(max_iter=5000).fit(Xtr, yprop).score(Xte, yte)
    f, axs = plt.subplots(1, 2, figsize=(9.2, 3.2), gridspec_kw=dict(width_ratios=[1.1, 1.1]))
    for j in range(10):
        ax_ = axs[0].inset_axes([j * 0.1, 0.35, 0.09, 0.5]); ax_.imshow(Xtr[rep[j]].reshape(8, 8), cmap="Greys"); ax_.axis("off")
    axs[0].axis("off"); axs[0].set_title("10 of the 50 'representative' digits\n(closest to each cluster centre): label only these")
    axs[1].bar(["random\n(50 labels)", "representative\n(50 labels)", "propagated\nto clusters"], [a1, a2, a3], color=[GREY, SKY, TEAL], ec=NAVY)
    for i, v in enumerate([a1, a2, a3]): axs[1].text(i, v + 0.01, f"{v:.0%}", ha="center", fontsize=10)
    axs[1].set_ylim(0.6, 1.0); axes_clean(axs[1], ylabel="test accuracy", title="Clustering stretches 50 labels")
    f.tight_layout(); return f


@fig("f18_dendrogram")
def _():
    from scipy.cluster.hierarchy import linkage, dendrogram
    X, _ = make_blobs(18, centers=[[0, 0], [5, 5], [0, 6]], cluster_std=0.9, random_state=3)
    Z = linkage(X, "ward")
    f, axs = plt.subplots(1, 2, figsize=(8.4, 3.2), gridspec_kw=dict(width_ratios=[1, 1.5]))
    axs[0].scatter(*X.T, s=30, color=PURPLE, ec=NAVY)
    for i, p in enumerate(X): axs[0].text(p[0] + 0.15, p[1] + 0.15, str(i), fontsize=7.5)
    axes_clean(axs[0], title="18 points", ticks=False)
    dendrogram(Z, ax=axs[1], color_threshold=8, above_threshold_color=GREY, leaf_rotation=0, leaf_font_size=8)
    axs[1].axhline(8, color=CORAL, ls="--"); axs[1].text(1, 8.4, "cut here → 3 clusters", color=CORAL, fontsize=10)
    axes_clean(axs[1], "points", "merge distance", "Dendrogram (Ward linkage)")
    f.tight_layout(); return f


@fig("f18_linkage")
def _():
    X, _ = make_moons(300, noise=0.06, random_state=0)
    f, axs = plt.subplots(1, 4, figsize=(9.4, 2.4))
    for ax, l in zip(axs, ["single", "complete", "average", "ward"]):
        lab = AgglomerativeClustering(2, linkage=l).fit_predict(X); ax.scatter(*X.T, s=5, c=[[SKY, CORAL][v] for v in lab]); axes_clean(ax, title=f"{l} linkage", ticks=False)
    f.tight_layout(); return f


@fig("f18_dbscan_points")
def _():
    X, _ = make_moons(200, noise=0.08, random_state=1); X = np.r_[X, [[2.2, 1.3], [-1.2, -0.6], [0.5, 1.6]]]
    db = DBSCAN(eps=0.2, min_samples=5).fit(X)
    core = np.zeros(len(X), bool); core[db.core_sample_indices_] = True; noise = db.labels_ == -1; border = ~core & ~noise
    f, ax = plt.subplots(figsize=(6.0, 3.3))
    ax.scatter(*X[core].T, s=22, c=[[SKY, CORAL][l] for l in db.labels_[core]], ec=NAVY, lw=0.3, label="core")
    ax.scatter(*X[border].T, s=40, facecolors="white", edgecolors=[[SKY, CORAL][l] for l in db.labels_[border]], lw=1.5, label="border")
    ax.scatter(*X[noise].T, s=60, marker="x", color=NAVY, label="noise (anomalies)")
    p = X[core][0]; ax.add_patch(Circle(p, 0.2, fill=False, ec=PURPLE, ls="--")); ax.text(p[0] + 0.22, p[1], "ε", color=PURPLE, fontsize=12)
    ax.legend(fontsize=8.5, loc="upper left"); ax.set_aspect("equal"); axes_clean(ax, title="DBSCAN: core, border and noise points", ticks=False)
    return f


@fig("f18_compare")
def _():
    sets = [make_moons(300, noise=0.06, random_state=0)[0], make_circles(300, factor=0.45, noise=0.05, random_state=0)[0], blobs()[0][::5]]
    algos = [("K-means", lambda X, k: KMeans(k, n_init=10, random_state=0).fit_predict(X)),
             ("Agglomerative\n(single link)", lambda X, k: AgglomerativeClustering(k, linkage="single").fit_predict(X)),
             ("DBSCAN", lambda X, k: DBSCAN(eps=0.2 if k == 2 else 0.25, min_samples=5).fit_predict(X)),
             ("Gaussian mixture", lambda X, k: GaussianMixture(k, random_state=0).fit_predict(X))]
    f, axs = plt.subplots(3, 4, figsize=(8.8, 6.0))
    for i, X in enumerate(sets):
        k = 2 if i < 2 else 5
        for j, (n, a) in enumerate(algos):
            lab = a(X, k); axs[i, j].scatter(*X.T, s=3, c=lab, cmap="tab10", vmin=-1, vmax=9); axs[i, j].set_xticks([]); axs[i, j].set_yticks([])
            if i == 0: axs[i, j].set_title(n, fontsize=10.5)
    f.tight_layout(); return f


@fig("f18_gmm")
def _():
    X, _ = blobs()
    gm = GaussianMixture(3, n_init=10, random_state=42).fit(X[(X[:, 0] > -3.5)])
    X = X[(X[:, 0] > -3.5)]
    xx, yy = np.meshgrid(np.linspace(-3.6, 1.6, 300), np.linspace(0.8, 3.5, 300))
    Z = -gm.score_samples(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    f, ax = plt.subplots(figsize=(6.4, 3.4))
    ax.contourf(xx, yy, Z, levels=np.logspace(0, 2, 12), cmap="viridis_r", alpha=0.5, norm=matplotlib.colors.LogNorm())
    ax.contour(xx, yy, Z, levels=np.logspace(0, 2, 12), colors="white", linewidths=0.4, norm=matplotlib.colors.LogNorm())
    ax.scatter(*X.T, s=2, color=NAVY, alpha=0.5); ax.scatter(*gm.means_.T, marker="X", s=140, color=SUN, ec=NAVY, zorder=3)
    axes_clean(ax, title="Gaussian mixture: density contours and cluster means", ticks=False)
    return f


@fig("f18_em")
def _():
    rng = np.random.default_rng(0)
    x = np.r_[rng.normal(-2, 0.8, 150), rng.normal(2, 1.1, 150)]
    mu, sd, pi = np.array([-0.5, 0.4]), np.array([2.0, 2.0]), np.array([0.5, 0.5])
    from scipy.stats import norm
    f, axs = plt.subplots(1, 4, figsize=(9.6, 2.5), sharey=True)
    t = np.linspace(-5, 6, 300)
    for k, ax in enumerate(axs):
        r = pi * norm.pdf(x[:, None], mu, sd); r = r / r.sum(1, keepdims=True)
        ax.scatter(x, np.zeros_like(x) - 0.02, c=r[:, 1], cmap="coolwarm", s=8)
        for j, c in enumerate([SKY, CORAL]): ax.plot(t, pi[j] * norm.pdf(t, mu[j], sd[j]), color=c, lw=2)
        axes_clean(ax, title=["start", "after 1 EM step", "after 3", "after 20"][k], ticks=False)
        steps = [1, 2, 17][k] if k < 3 else 0
        for _ in range(steps):
            r = pi * norm.pdf(x[:, None], mu, sd); r = r / r.sum(1, keepdims=True); N = r.sum(0)
            mu = (r * x[:, None]).sum(0) / N; sd = np.sqrt((r * (x[:, None] - mu) ** 2).sum(0) / N); pi = N / len(x)
    f.suptitle("EM: colour = responsibility (E-step); curves = re-fitted Gaussians (M-step)", fontsize=11, color=NAVY)
    f.tight_layout(); return f


@fig("f18_bic")
def _():
    X, _ = blobs(); ks = range(1, 10)
    bic, aic = [], []
    for k in ks:
        g = GaussianMixture(k, n_init=3, random_state=42).fit(X); bic.append(g.bic(X)); aic.append(g.aic(X))
    f, ax = plt.subplots(figsize=(6.0, 2.9))
    ax.plot(ks, bic, "-o", color=PURPLE, label="BIC"); ax.plot(ks, aic, "-o", color=SUN, label="AIC")
    i = int(np.argmin(bic)); ax.scatter([list(ks)[i]], [bic[i]], marker="*", s=200, color=CORAL, ec=NAVY, zorder=3)
    ax.legend(); axes_clean(ax, "number of components k", "information criterion", "Choosing k for a Gaussian mixture")
    return f


@fig("f18_isoforest")
def _():
    rng = np.random.default_rng(3)
    X = rng.normal(0, 1, (120, 2)); out = np.array([3.2, 2.8]); inn = X[5]
    f, axs = plt.subplots(1, 2, figsize=(8, 3.2), sharey=True)
    for ax, p, t, c in [(axs[0], out, "anomaly: isolated in 3 cuts", CORAL), (axs[1], inn, "normal point: needs many cuts", SKY)]:
        ax.scatter(*X.T, s=8, color=GREY); ax.scatter(*p, s=120, marker="*", color=c, ec=NAVY, zorder=3)
        box_ = [-3.5, 3.8, -3.5, 3.8]; r = np.random.default_rng(1)
        for k in range(3 if p is out else 9):
            d = k % 2; lo, hi = (box_[0], box_[1]) if d == 0 else (box_[2], box_[3])
            v = r.uniform(lo, hi)
            if d == 0:
                ax.plot([v, v], [box_[2], box_[3]], color=PURPLE, lw=1.2)
                if p[0] < v: box_[1] = v
                else: box_[0] = v
            else:
                ax.plot([box_[0], box_[1]], [v, v], color=PURPLE, lw=1.2)
                if p[1] < v: box_[3] = v
                else: box_[2] = v
        ax.set_xlim(-3.5, 3.8); ax.set_ylim(-3.5, 3.8); axes_clean(ax, title=t, ticks=False)
    f.tight_layout(); return f
