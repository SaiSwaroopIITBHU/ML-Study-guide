---
title: Clustering, Gaussian Mixtures and Anomaly Detection
short: Clustering
subtitle: Finding groups nobody told you about
quip: "No labels? No problem. I'll sort these points into groups myself. I've decided there are five. Why five? Vibes. (Then we'll check with the silhouette score.)"
learn: Explain what clustering is used for, from segmentation to semi-supervised learning | Run K-means, understand inertia, k-means++ and mini-batch K-means, and choose k with the elbow and silhouette methods | Build hierarchical clusterings and read dendrograms | Use DBSCAN for arbitrary shapes and noise | Fit Gaussian mixtures with Expectation–Maximisation and choose k with BIC/AIC | Detect anomalies with density, Isolation Forest, LOF and One-Class SVM
mood: smirk
---

## What clustering is for

Most of the world's data has no labels. **Clustering** is the task of identifying similar instances and assigning them to groups (**clusters**) without any labels. Unlike classification, there's no single right answer, and different algorithms find different kinds of clusters: some look for instances around a centre, some for dense continuous regions of any shape, some for hierarchies of clusters within clusters.

Applications are everywhere:

- **Customer segmentation:** group customers by behaviour to tailor products and campaigns; recommend what others in the same cluster liked.
- **Data analysis:** cluster first, then study each cluster separately.
- **Dimensionality reduction / feature engineering:** replace an instance by its affinities to each cluster (Chapter 6 used cluster-similarity features for housing).
- **Anomaly detection:** instances with low affinity to every cluster are suspicious.
- **Semi-supervised learning:** propagate a few labels to whole clusters.
- **Search and deduplication:** find images or documents similar to a query; group near-duplicates.
- **Image segmentation:** group pixels by colour.
- **Topic discovery:** cluster document embeddings into topics (Chapter 29).

## K-means

**K-means** (Stuart Lloyd at Bell Labs, 1957; published 1982) finds $k$ blob-shaped clusters, each represented by a **centroid**. Its algorithm is short:

1. Pick $k$ initial centroids (e.g. $k$ random instances).
2. **Assign** each instance to its nearest centroid.
3. **Update** each centroid to the mean of the instances assigned to it.
4. Repeat steps 2–3 until the assignments stop changing.

@fig f18_kmeans_steps | K-means in four frames. Assignments and centroids alternate until nothing moves.

!!! math "Why K-means converges (the CS229 view)"
    Define the **distortion** (scikit-learn calls it **inertia**): the sum of squared distances from each instance to its centroid,
    $$J(c,\boldsymbol\mu) = \sum_{i=1}^{m}\left\|\mathbf{x}^{(i)}-\boldsymbol\mu_{c^{(i)}}\right\|^2 .$$
    The assignment step minimises $J$ over the assignments $c$ with centroids fixed; the update step minimises $J$ over the centroids $\boldsymbol\mu$ with assignments fixed (the mean minimises squared distances). This is **coordinate descent**: $J$ never increases, and there are finitely many possible assignments, so the algorithm must converge, usually quickly. But $J$ is non-convex, so it converges to a **local** minimum that depends on the initialisation.

@fig f18_local_opt | Two random initialisations converge to different solutions. The lower inertia is better.

### Better initialisation

Two cures for bad local minima:

- Run the algorithm several times with different random initialisations and keep the solution with the lowest inertia (`n_init`).
- Use **k-means++** initialisation (Arthur and Vassilvitskii, 2007), the scikit-learn default: choose the first centroid at random, then choose each next centroid with probability proportional to its squared distance from the nearest centroid already chosen. This spreads centroids out and makes bad solutions much rarer.

```python
from sklearn.cluster import KMeans, MiniBatchKMeans
kmeans = KMeans(n_clusters=5, n_init=10, random_state=42)
y_pred = kmeans.fit_predict(X)
kmeans.cluster_centers_
kmeans.inertia_
kmeans.transform(X_new)          # distance to each centroid (a soft, useful representation)
```

### Speeding it up

Each iteration of standard K-means costs $O(m\,k\,n)$. Elkan's variant avoids many distance calculations using the triangle inequality. **Mini-batch K-means** updates centroids using small random batches; it's several times faster, handles data that doesn't fit in memory, and gets slightly worse inertia.

### Choosing k

Inertia always decreases as $k$ grows (more centroids = closer centroids), so you can't simply minimise it.

- **The elbow method:** plot inertia against $k$ and look for the point where the decrease slows sharply.
- **The silhouette score:** for each instance compute
$$s = \frac{b-a}{\max(a,b)},$$
where $a$ is the mean distance to other instances in its own cluster and $b$ the mean distance to instances of the nearest other cluster. $s$ ranges from −1 (probably in the wrong cluster) through 0 (on a border) to +1 (well inside its cluster). The mean silhouette over all instances is the **silhouette score**: higher is better.

@fig f18_elbow_sil | Inertia shows an elbow at k = 4, but the silhouette score suggests 4 and 5 are both good.

A **silhouette diagram** shows every instance's coefficient, sorted and grouped by cluster. Good clusterings have most instances beyond the average line (dashed) and clusters of similar thickness.

@fig f18_silhouette_diag | Silhouette diagrams for k = 3 to 6. With k = 5 all clusters are fat and extend past the average.

### Limits of K-means

K-means assumes clusters are roughly spherical, similarly sized and similarly dense, because it simply assigns each point to the nearest centroid. It struggles with elongated, differently sized or non-convex clusters and is sensitive to outliers. **Scale your features first**, otherwise stretched axes distort the clusters.

@fig f18_kmeans_limits | Three elliptical clusters of different densities. K-means splits them wrongly; a Gaussian mixture handles them.

### Clustering in action

**Image segmentation by colour (colour quantisation).** Treat each pixel's RGB value as a 3-D point and cluster: every pixel is replaced by its cluster's mean colour. It's a simple compression and the basis of many segmentation pipelines.

@fig f18_quantize | A photo reduced to 16, 6 and 3 colours with K-means.

```python
X = image.reshape(-1, 3)
kmeans = KMeans(n_clusters=8, n_init=3, random_state=42).fit(X)
segmented = kmeans.cluster_centers_[kmeans.labels_].reshape(image.shape)
```

**Semi-supervised learning.** Suppose you have 1,400 digit images but can afford to label only 50. Labelling 50 random images gives a weak classifier. Instead, cluster the data into 50 clusters, label the **representative image** of each cluster (the one closest to its centroid), and train on those: far more informative labels for the same effort. Going further, **propagate** each representative's label to every instance in its cluster (or to the closest fraction of them) and train on everything. This is the spirit of **active learning** too: ask humans to label the instances the model is most uncertain about.

@fig f18_semi | With the same 50 labels, choosing representative instances beats random ones, and propagating labels to whole clusters does even better.

## Hierarchical clustering

**Agglomerative clustering** builds a hierarchy bottom-up: start with each instance as its own cluster, then repeatedly **merge the two closest clusters** until only one remains. The full history is a binary tree called a **dendrogram**. Cutting it at a chosen height gives any number of clusters, and you don't have to choose $k$ in advance. (*Divisive* clustering goes top-down instead.)

@fig f18_dendrogram | A dendrogram. The height of each merge shows how far apart the merged clusters were; a long vertical gap suggests a natural number of clusters.

How do you measure the distance between two *clusters*? The **linkage** criterion:

- **Single:** distance between the closest pair of points. Finds long, chain-like clusters; prone to "chaining" noise.
- **Complete:** distance between the farthest pair. Compact clusters.
- **Average:** mean distance between all pairs.
- **Ward:** the merge that increases total within-cluster variance the least. Similar to K-means' objective; the scikit-learn default.

@fig f18_linkage | On two interleaved moons, only single linkage follows the curved shapes.

Agglomerative clustering captures clusters of many shapes and gives a useful hierarchy, but the naive algorithm needs $O(m^2)$ memory; a connectivity matrix (e.g. k-nearest-neighbour graph) makes it scale further.

```python
from sklearn.cluster import AgglomerativeClustering
from scipy.cluster.hierarchy import linkage, dendrogram
labels = AgglomerativeClustering(n_clusters=3, linkage="ward").fit_predict(X)
dendrogram(linkage(X, method="ward"))
```

## DBSCAN

**DBSCAN** (Density-Based Spatial Clustering of Applications with Noise) defines clusters as **continuous regions of high density**:

- For each instance, count the instances within distance **ε** (its ε-neighbourhood).
- An instance with at least **min_samples** neighbours (itself included) is a **core instance**: it lies in a dense region.
- All instances in a core instance's neighbourhood belong to its cluster; chains of neighbouring core instances form one cluster.
- **Border** instances are in a core's neighbourhood but aren't cores themselves.
- Any instance that is neither is **noise**, labelled −1: an anomaly.

@fig f18_dbscan_points | DBSCAN on two moons: core points, border points and noise.

DBSCAN finds any number of clusters of **any shape**, is robust to outliers, and has just two hyperparameters. But it struggles when clusters have very different densities, ε is hard to choose in high dimensions, and the scikit-learn class has no `predict()` for new instances (train a k-NN classifier on the core instances to classify new points). **HDBSCAN** extends it to varying densities by building a hierarchy over many ε values; it needs only a minimum cluster size and is the default clusterer in BERTopic.

```python
from sklearn.cluster import DBSCAN, HDBSCAN
dbscan = DBSCAN(eps=0.2, min_samples=5).fit(X)
dbscan.labels_                    # -1 = noise
HDBSCAN(min_cluster_size=15).fit_predict(X)
```

### Other clustering algorithms

- **Mean-shift:** moves a circle towards the local density peak for every instance; clusters = instances that end at the same peak. Finds $k$ automatically; slow.
- **Affinity propagation:** instances "vote" for exemplars by exchanging messages; finds $k$ automatically; $O(m^2)$.
- **Spectral clustering:** embeds a similarity graph using its eigenvectors, then runs K-means in that space; great for complex shapes, not for huge $m$.
- **BIRCH:** builds a compact tree summary for very large datasets with few features.

@fig f18_compare | Four algorithms on three datasets. No single method wins everywhere: centroid-based methods like blobs; density- and connectivity-based methods like arbitrary shapes.

## Gaussian Mixture Models

A **Gaussian mixture model (GMM)** is a probabilistic model that assumes instances were generated from a mixture of $k$ Gaussian distributions with unknown parameters. Each cluster is an ellipsoid with its own centre, shape, size and orientation. The generative story is:

1. For each instance, pick a cluster $z^{(i)}$ at random with probabilities (weights) $\phi_1,\ldots,\phi_k$.
2. Draw the instance from that cluster's Gaussian: $\mathbf{x}^{(i)}\sim\mathcal{N}(\boldsymbol\mu_{z^{(i)}},\boldsymbol\Sigma_{z^{(i)}})$.

The cluster assignments $z^{(i)}$ are **latent** (hidden) variables. Compare GDA (Chapter 12): same model, but there the labels were observed.

### Expectation–Maximisation

If we knew the $z$'s, fitting would be easy (GDA's closed forms). If we knew the parameters, we could compute the $z$'s. The **Expectation–Maximisation (EM)** algorithm alternates between the two, much like K-means but with **soft** assignments:

- **E-step:** for every instance, compute the probability that it belongs to each cluster given current parameters, its **responsibilities**:
$$w_j^{(i)} = p(z^{(i)}=j\mid\mathbf{x}^{(i)}) = \frac{\phi_j\,\mathcal{N}(\mathbf{x}^{(i)};\boldsymbol\mu_j,\boldsymbol\Sigma_j)}{\sum_l\phi_l\,\mathcal{N}(\mathbf{x}^{(i)};\boldsymbol\mu_l,\boldsymbol\Sigma_l)}.$$
- **M-step:** update every cluster using all instances weighted by responsibility:
$$\phi_j = \frac1m\sum_iw_j^{(i)},\qquad \boldsymbol\mu_j = \frac{\sum_iw_j^{(i)}\mathbf{x}^{(i)}}{\sum_iw_j^{(i)}},\qquad \boldsymbol\Sigma_j = \frac{\sum_iw_j^{(i)}(\mathbf{x}^{(i)}-\boldsymbol\mu_j)(\mathbf{x}^{(i)}-\boldsymbol\mu_j)^\top}{\sum_iw_j^{(i)}}.$$

@fig f18_em | EM on 1-D data. Each step softly reassigns points and refits the two Gaussians.

!!! math "Why EM works (CS229's Jensen argument)"
    We want to maximise the log-likelihood $\sum_i\log\sum_zp(\mathbf{x}^{(i)},z;\theta)$, which has a log of a sum, hard to optimise. For any distribution $Q_i(z)$ over the latent variable, **Jensen's inequality** (log is concave) gives a lower bound:
    $$\log\sum_zQ_i(z)\frac{p(\mathbf{x}^{(i)},z;\theta)}{Q_i(z)} \;\ge\; \sum_zQ_i(z)\log\frac{p(\mathbf{x}^{(i)},z;\theta)}{Q_i(z)},$$
    called the **ELBO** (evidence lower bound). The E-step chooses $Q_i(z) = p(z\mid\mathbf{x}^{(i)};\theta)$, which makes the bound *tight* (equal to the log-likelihood at the current θ). The M-step maximises the bound over θ. So each iteration can only increase the likelihood. The same bound reappears in variational autoencoders (Chapter 32).

```python
from sklearn.mixture import GaussianMixture
gm = GaussianMixture(n_components=3, covariance_type="full", n_init=10, random_state=42).fit(X)
gm.weights_, gm.means_, gm.covariances_
gm.predict(X)            # hard clustering
gm.predict_proba(X)      # soft clustering (responsibilities)
X_new, y_new = gm.sample(6)   # it's generative: sample new instances
gm.score_samples(X)      # log of the probability density at each point
```

@fig f18_gmm | A Gaussian mixture's density estimate. Each cluster is an ellipse; the model knows how dense every region is.

**Covariance types** constrain the shapes to reduce parameters: `"spherical"` (round, own size), `"diag"` (axis-aligned ellipses), `"tied"` (all clusters share one shape), `"full"` (anything; the default). EM, like K-means, can converge to poor local optima, so use `n_init > 1`.

### Choosing the number of components

Inertia and silhouette don't suit non-spherical clusters. Instead, minimise an **information criterion** that rewards likelihood and penalises the number of parameters $p$:

$$\text{BIC} = \log(m)\,p - 2\log\hat{L}, \qquad \text{AIC} = 2p - 2\log\hat{L}.$$

BIC penalises complexity more and tends to choose simpler models.

@fig f18_bic | BIC and AIC for different numbers of components; both are lowest around the true number.

A **Bayesian Gaussian mixture** (`BayesianGaussianMixture`) puts priors on the weights and can automatically drive unnecessary components' weights to (near) zero: set `n_components` generously and let it prune.

## Anomaly and novelty detection

**Anomaly detection** (outlier detection) finds instances that deviate strongly from the norm: fraud, defective products, failing machines, intrusions, data-entry errors. It's also a cleaning step before training another model. **Novelty detection** is the variant where the training data is assumed clean, and you flag *new* instances unlike anything seen.

- **Density thresholding with a GMM:** flag instances in low-density regions, e.g. below the 2nd or 4th percentile of `score_samples`. Tune the threshold to balance false positives and false negatives.
- **Isolation Forest:** builds random trees that split on random features at random thresholds. Anomalies are few and different, so they get isolated in **far fewer splits** (short average path length) than normal points. Fast and effective in high dimensions.
- **Local Outlier Factor (LOF):** compares an instance's local density with its neighbours'. An anomaly is much less dense than its neighbourhood.
- **One-Class SVM:** learns a boundary (in a kernel space) that encloses the training data; anything outside is novel. Good for novelty detection on small datasets.
- **Robust covariance (`EllipticEnvelope`):** fits a Gaussian while ignoring outliers, then uses Mahalanobis distance.
- **PCA / autoencoder reconstruction error:** anomalies reconstruct poorly.

@fig f18_isoforest | Isolation Forest's intuition: random cuts isolate an outlier quickly, while a typical point takes many cuts.

```python
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM
iso = IsolationForest(contamination=0.01, random_state=42).fit(X)
iso.predict(X)                     # -1 = anomaly, 1 = normal
densities = gm.score_samples(X)
anomalies = X[densities < np.percentile(densities, 2)]
```

## Evaluating clusterings

Without labels, use internal measures: **silhouette** (higher is better), **Davies–Bouldin** index (lower is better), **Calinski–Harabasz** (higher is better). If you have ground-truth labels for a benchmark, use **Adjusted Rand Index** or **Normalised Mutual Information**. Above all, check whether the clusters are *useful*: do they make sense to domain experts, and do they improve the downstream task?

!!! fun "K-means, the party planner"
    "I've seated everyone at five tables by how close they were standing." Then everyone moves to the middle of their table, and K-means re-seats them. And again. After four rounds nobody moves, and K-means declares victory, unaware that two tables are actually a single family that just happened to stand in a long line.

!!! summary
    - **Clustering** groups unlabelled instances: segmentation, analysis, features, anomaly detection, semi-supervised learning, image segmentation.
    - **K-means** alternates assignment and centroid updates (coordinate descent on inertia); use **k-means++** and several inits; choose k with **elbow** and **silhouette**; scale features; assumes spherical, similar clusters.
    - **Agglomerative clustering** merges clusters bottom-up; **dendrograms**; single/complete/average/**Ward** linkage.
    - **DBSCAN** finds dense regions of any shape and labels noise (ε, min_samples); **HDBSCAN** handles varying density.
    - **GMMs** model clusters as Gaussians with latent assignments, fitted by **EM** (E-step responsibilities, M-step weighted MLE; ELBO via Jensen); choose k with **BIC/AIC**; they're generative and give densities.
    - **Anomaly detection:** GMM density, **Isolation Forest**, **LOF**, **One-Class SVM**, reconstruction error.

!!! check
    1. Why does K-means always converge? <span class="ans">Answer: each step can only decrease the distortion, which is bounded below, and there are finitely many assignments.</span>
    2. What does a silhouette coefficient near −1 mean? <span class="ans">Answer: the instance is closer to another cluster than to its own; it's probably misassigned.</span>
    3. Which algorithm would you use for clusters shaped like crescents with some noise points? <span class="ans">Answer: DBSCAN/HDBSCAN (or single-linkage agglomerative).</span>
    4. How is a GMM's E-step different from K-means' assignment step? <span class="ans">Answer: it computes soft probabilities of belonging to each cluster instead of a hard nearest-centroid assignment.</span>
    5. Why does Isolation Forest work? <span class="ans">Answer: anomalies are few and different, so random splits isolate them with short paths.</span>

!!! interview
    - *"How do you choose k in K-means?"* Elbow, silhouette, domain needs, downstream performance; BIC for GMMs.
    - *"K-means vs GMM?"* Hard vs soft assignments; spherical vs ellipsoidal clusters; distortion vs likelihood; GMM is generative.
    - *"How would you detect fraudulent transactions without labels?"* Feature engineering + Isolation Forest/LOF/GMM density, threshold tuned with whatever feedback exists.

!!! source
    Based on Géron Chapter 9 (K-means, its limits, image segmentation, preprocessing and semi-supervised learning with clustering, DBSCAN, other clustering algorithms, Gaussian mixtures, anomaly detection, selecting the number of clusters, Bayesian GMMs); Stanford CS229 Lectures 14–15 (K-means and its convergence, mixtures of Gaussians, the EM algorithm via Jensen's inequality); and CampusX *100 Days of ML* (K-means, hierarchical clustering, DBSCAN, GMM videos).
