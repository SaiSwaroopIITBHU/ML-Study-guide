---
title: Dimensionality Reduction
short: Dimensionality Reduction
subtitle: Squashing many features into a few, without losing the plot
quip: "Imagine describing your best friend using 784 numbers. Now do it with 3. That's dimensionality reduction, and somehow it mostly works."
learn: Explain the curse of dimensionality and why we reduce dimensions | Distinguish projection from manifold learning | Derive PCA as variance maximisation and compute it with the SVD | Choose the number of components, compress and reconstruct data, and use randomised and incremental PCA | Apply kernel PCA, LLE, Isomap, t-SNE and UMAP, and know when each is appropriate | Use LDA for supervised projection and ICA to separate mixed signals
mood: wow
---

## Why reduce dimensions?

Many real problems have thousands or millions of features: pixels in an image, words in a vocabulary, genes in a sample, sensors on a machine. That causes three problems:

1. **Training becomes slow** and memory-hungry.
2. Models **overfit** more easily because high-dimensional space is mostly empty.
3. You **can't look at** the data: humans see two or three dimensions at most.

Dimensionality reduction compresses data to fewer features while keeping as much useful information as possible. It speeds up training, sometimes improves accuracy (by filtering noise), and is the main way to **visualise** high-dimensional data. The cost: some information is always lost, and the new features are harder to interpret. Try training on the original data first; reduce if it's too slow or overfits.

### The curse of dimensionality

High-dimensional spaces behave strangely. Pick a random point in a unit square: there's a 0.4% chance it lies within 0.001 of a border. In a 10,000-dimensional unit hypercube, that probability exceeds 99.999999%: almost every point is near some border. The average distance between two random points in a unit square is about 0.52; in a 1,000,000-dimensional hypercube it's about 408. High-dimensional datasets are therefore extremely **sparse**: training instances are far from each other, and a new instance will likely be far from all of them, so predictions rely on long extrapolations. In theory you could counter this with more data, but the amount needed grows exponentially with the number of dimensions.

@fig f17_border | Two symptoms of the curse: nearly every point lies near the boundary of the hypercube, and typical distances grow like the square root of the dimension.

## Two approaches: projection and manifold learning

### Projection

In most real data, instances are not spread uniformly across all dimensions. Many features are nearly constant, and many are strongly correlated. So the data often lies in, or near, a much lower-dimensional **subspace**. Projecting onto that subspace loses little.

@fig f17_projection | Points in 3-D that lie close to a plane can be projected onto it with little information loss.

### Manifold learning

But the subspace may twist and turn. The classic toy example is the **swiss roll**: a 2-D sheet rolled up in 3-D. Projecting it onto a plane squashes different layers on top of each other; what we really want is to **unroll** it.

@fig f17_swiss | A swiss roll. Projection destroys its structure; unrolling preserves it.

A **manifold** is a shape that looks locally like a lower-dimensional flat space (a sheet of paper, curved or not, is locally 2-D). The **manifold hypothesis** says that most real high-dimensional datasets lie close to a much lower-dimensional manifold. All 28×28 images of handwritten digits occupy a tiny, structured region of the 784-dimensional pixel space: random pixel noise almost never looks like a digit. Manifold learning algorithms try to model that structure. (A further, softer assumption is that the task becomes simpler in the manifold's coordinates; that's often but not always true.)

## Principal Component Analysis (PCA)

**PCA** is by far the most popular dimensionality-reduction algorithm. It identifies the hyperplane closest to the data and projects the data onto it.

### Preserving the variance

Which hyperplane? The one that **preserves the most variance**, since that loses the least information. Equivalently (and this is a nice theorem), it's the one that minimises the mean squared distance between the original points and their projections.

@fig f17_pca_axes | Projecting onto c₁ keeps most of the spread; projecting onto c₂ keeps the least. PCA chooses c₁ first.

PCA finds the axis that accounts for the most variance, the **first principal component (PC1)**. Then it finds the axis orthogonal to the first that accounts for the most remaining variance (**PC2**), and so on: as many axes as there are dimensions. Each PC is a unit vector; its sign is arbitrary (flipping it changes nothing).

!!! math "PCA as an eigenvector problem (the CS229 derivation)"
    Centre the data so each feature has mean zero. The variance of the data projected onto a unit vector $\mathbf{u}$ is
    $$\frac1m\sum_i(\mathbf{x}^{(i)\top}\mathbf{u})^2 = \mathbf{u}^\top\left(\frac1m\sum_i\mathbf{x}^{(i)}\mathbf{x}^{(i)\top}\right)\mathbf{u} = \mathbf{u}^\top\boldsymbol\Sigma\mathbf{u},$$
    where $\boldsymbol\Sigma$ is the covariance matrix. Maximise $\mathbf{u}^\top\boldsymbol\Sigma\mathbf{u}$ subject to $\mathbf{u}^\top\mathbf{u} = 1$. With a Lagrange multiplier $\lambda$, setting the gradient of $\mathbf{u}^\top\boldsymbol\Sigma\mathbf{u} - \lambda(\mathbf{u}^\top\mathbf{u}-1)$ to zero gives
    $$\boldsymbol\Sigma\mathbf{u} = \lambda\mathbf{u}.$$
    So $\mathbf{u}$ must be an **eigenvector** of the covariance matrix, and the variance it captures is $\mathbf{u}^\top\boldsymbol\Sigma\mathbf{u} = \lambda$, its **eigenvalue**. The best direction is the eigenvector with the largest eigenvalue; the top $d$ eigenvectors span the best $d$-dimensional subspace.

### Computing it with the SVD

In practice, PCA uses the **singular value decomposition** of the centred data matrix, $\mathbf{X} = \mathbf{U}\boldsymbol\Sigma\mathbf{V}^\top$ (here $\boldsymbol\Sigma$ is the diagonal matrix of singular values, not the covariance). The columns of $\mathbf{V}$ are the principal components, and the squared singular values divided by $m$ are the variances along them. To project onto the first $d$ components, multiply by the matrix $\mathbf{W}_d$ of the first $d$ columns of $\mathbf{V}$:

$$\mathbf{X}_{d\text{-proj}} = \mathbf{X}\mathbf{W}_d .$$

```python
X_centered = X - X.mean(axis=0)
U, s, Vt = np.linalg.svd(X_centered)
c1, c2 = Vt[0], Vt[1]                   # first two principal components
X2D = X_centered @ Vt[:2].T             # project onto them

from sklearn.decomposition import PCA
pca = PCA(n_components=2)
X2D = pca.fit_transform(X)              # centres automatically
pca.components_                         # rows = principal components
pca.explained_variance_ratio_           # e.g. [0.76, 0.15]
```

!!! pitfall "Centre (and usually scale) first"
    PCA assumes centred data (scikit-learn handles it). If features have different units, standardise them too, otherwise the feature with the largest numeric range dominates the first component purely because of its units.

### How many dimensions?

The **explained variance ratio** of each component is the fraction of total variance along it. Plot the cumulative sum and keep enough components to reach, say, 95% of the variance, or look for an **elbow** where adding components stops helping. For visualisation, use 2 or 3. If PCA is a preprocessing step, treat the number of components as a hyperparameter and tune it with the downstream model.

@fig f17_explained | Left: variance per component. Right: cumulative variance; about 28 of the 64 dimensions keep 95% of the digits' variance.

```python
pca = PCA(n_components=0.95)            # keep 95% of the variance
X_reduced = pca.fit_transform(X_train)
pca.n_components_                       # number chosen
```

### PCA for compression

After reduction, you can map back with the **inverse transform**, $\mathbf{X}_{\text{recovered}} = \mathbf{X}_{d\text{-proj}}\mathbf{W}_d^\top$ (plus the mean). The result isn't identical, since information was lost, but often close. The mean squared difference is the **reconstruction error**. On MNIST, keeping 95% of the variance shrinks 784 features to about 150 (under 20% of the size) with barely visible degradation, which can dramatically speed up a downstream classifier.

@fig f17_reconstruct | Digits reconstructed from fewer and fewer principal components. Even 10 of 64 keep them recognisable.

### Randomised and incremental PCA

- **Randomised PCA** (`svd_solver="randomized"`) uses a stochastic algorithm to approximate the first $d$ components in about $O(m\,d^2)+O(d^3)$ instead of $O(m\,n^2)+O(n^3)$: much faster when $d \ll n$. scikit-learn picks it automatically for large data.
- **Incremental PCA** processes the data in mini-batches (`partial_fit`), so it works for datasets that don't fit in memory, and online.

```python
from sklearn.decomposition import IncrementalPCA
inc_pca = IncrementalPCA(n_components=154)
for X_batch in np.array_split(X_train, 100):
    inc_pca.partial_fit(X_batch)
```

## Kernel PCA

The kernel trick from Chapter 14 also works for PCA. **Kernel PCA (kPCA)** performs PCA in an implicit high-dimensional feature space, which corresponds to a **non-linear** projection in the original space. It's good at preserving clusters after projection and sometimes at unrolling manifolds.

@fig f17_kpca | The swiss roll reduced to 2-D by kernel PCA with three kernels.

kPCA is unsupervised, so there's no obvious score to tune the kernel and its hyperparameters. Two options: tune them as part of a supervised pipeline (grid search over the full pipeline, judging by the final classifier's accuracy), or choose the kernel that minimises the **pre-image** reconstruction error.

```python
from sklearn.decomposition import KernelPCA
rbf_pca = KernelPCA(n_components=2, kernel="rbf", gamma=0.04, fit_inverse_transform=True)
```

## Manifold learning algorithms

### LLE

**Locally Linear Embedding** (Roweis and Saul, 2000) doesn't rely on projections. For each instance it finds its $k$ nearest neighbours and computes the weights $w_{ij}$ that best reconstruct the instance as a linear combination of them. Then it searches for low-dimensional points that **preserve those local relationships** as well as possible. LLE is great at unrolling twisted manifolds when noise is low, but scales poorly to very large datasets (roughly $O(m^2)$ in its last step).

### Isomap and MDS

**Multidimensional scaling (MDS)** keeps pairwise distances between instances. **Isomap** builds a nearest-neighbour graph and preserves **geodesic** distances (the shortest path *along the graph*, i.e. along the manifold) instead of straight-line ones.

@fig f17_lle_isomap | LLE and Isomap both unroll the swiss roll.

### t-SNE

**t-distributed Stochastic Neighbour Embedding** (van der Maaten and Hinton, 2008) is the go-to method for **visualising clusters** in high-dimensional data. The idea:

1. In the original space, turn distances into probabilities $p_{ij}$ that points $i$ and $j$ are neighbours, using Gaussians whose widths adapt to local density. The **perplexity** hyperparameter (typically 5–50) roughly sets how many neighbours each point considers.
2. In the 2-D map, define similar probabilities $q_{ij}$, but with a heavy-tailed Student-t distribution, which lets dissimilar points sit far apart and avoids crowding everything into the centre.
3. Move the map points by gradient descent to minimise the KL divergence $D_{\mathrm{KL}}(P\,\|\,Q)$, which heavily penalises putting real neighbours far apart.

@fig f17_tsne_idea | The t-SNE recipe.

@fig f17_pca_tsne | The digits dataset in 2-D. PCA (linear) shows overlapping blobs; t-SNE separates the ten digits into distinct islands.

!!! pitfall "How not to read a t-SNE plot"
    t-SNE preserves **local neighbourhoods**, not global geometry. Cluster sizes, distances between clusters and empty space between them are largely meaningless; results change with perplexity and random seed; and t-SNE has no `transform` for new points. Use it to explore and to show that groups exist, not to measure anything.

### UMAP

**UMAP** (Uniform Manifold Approximation and Projection, McInnes et al. 2018) builds a fuzzy nearest-neighbour graph in high dimensions and optimises a low-dimensional layout with a similar graph. Compared with t-SNE it is much faster, scales to millions of points, tends to preserve more global structure, and *can* transform new data, so it's also used as a preprocessing step (for instance, before clustering document embeddings in BERTopic, Chapter 29).

```python
from sklearn.manifold import TSNE
X_2d = TSNE(n_components=2, perplexity=30, init="pca", random_state=42).fit_transform(X)
import umap
X_5d = umap.UMAP(n_components=5, n_neighbors=15, min_dist=0.0, metric="cosine").fit_transform(embeddings)
```

## Other techniques worth knowing

### Linear Discriminant Analysis (supervised)

LDA (Chapter 12) is a classifier, but during training it learns the projection axes that **best separate the classes**: maximise between-class variance relative to within-class variance. Projecting onto them (at most $K-1$ axes) is a supervised alternative to PCA, useful before another classifier or for visualisation. PCA ignores labels, so it may keep the directions of greatest spread even when they're useless for classification.

@fig f17_lda_vs_pca | PCA picks the long horizontal axis, where the classes overlap completely. LDA picks the vertical axis, where they separate.

### Independent Component Analysis

CS229 introduces the **cocktail-party problem**: $n$ microphones each record a different mixture of $n$ people speaking at once. Can you recover each voice? **ICA** assumes the observed signals are linear mixtures $\mathbf{x} = \mathbf{A}\mathbf{s}$ of **independent, non-Gaussian** sources, and finds an unmixing matrix $\mathbf{W} = \mathbf{A}^{-1}$ that makes the recovered components as statistically independent as possible. (Gaussian sources can't be unmixed: any rotation of them looks the same.) Whereas PCA finds uncorrelated directions of maximal variance, ICA finds independent sources. Uses include separating EEG signals, removing artefacts, and finance.

@fig f17_ica | Two source signals, mixed into two "microphone" recordings, then recovered by ICA (up to sign and scale).

### Random projections

The **Johnson–Lindenstrauss lemma** says that projecting high-dimensional data onto a *random* lower-dimensional subspace preserves pairwise distances quite well, and gives the number of dimensions needed for a chosen tolerance (it depends on the number of instances, not on the original dimension). Random projection is extremely fast and needs no training: `GaussianRandomProjection` or `SparseRandomProjection`.

### Factor analysis and others

**Factor analysis** (also in CS229) models data as generated from a few latent Gaussian factors plus feature-specific noise, fitted with EM; useful when you have few examples and many dimensions. **Non-negative matrix factorisation (NMF)** finds parts-based, non-negative components (topics in text, parts of faces). **Autoencoders** (Chapter 32) learn non-linear reductions with neural networks.

| Method | Linear? | Supervised? | Transforms new data? | Best for |
|---|---|---|---|---|
| PCA | yes | no | yes | general compression, preprocessing, denoising |
| Kernel PCA | no | no | yes | non-linear structure, moderate data size |
| LDA | yes | yes | yes | class separation before classification |
| ICA | yes | no | yes | separating mixed independent signals |
| Random projection | yes | no | yes | very high dimensions, speed |
| LLE / Isomap | no | no | approx. | unrolling smooth manifolds |
| t-SNE | no | no | no | visualising clusters |
| UMAP | no | no | yes | visualisation and preprocessing at scale |
| Autoencoder | no | no | yes | complex data (images, text) |

!!! fun "The PCA dinner party"
    PCA arrives at a party of 784 guests and asks: "Who here has the most to say?" It seats that person first. Then: "Who has the most to say that the first person *didn't* already say?" By guest number 150 everything important has been said, and the remaining 634 are politely shown to the garden.

!!! summary
    - High dimensions are sparse and slow (**curse of dimensionality**); reduce to speed up, denoise or visualise.
    - **Projection** works when data lies near a subspace; **manifold learning** when it lies on a curved lower-dimensional surface.
    - **PCA** finds orthogonal directions of maximum variance: eigenvectors of the covariance matrix, computed via **SVD**. Choose $d$ by explained variance (e.g. 95%). Inverse transform gives compression and reconstruction. **Randomised** and **incremental** PCA scale it up.
    - **Kernel PCA** is non-linear PCA via the kernel trick.
    - **LLE, Isomap** unroll manifolds; **t-SNE** and **UMAP** are for visualisation (read t-SNE plots carefully).
    - **LDA** is a supervised projection; **ICA** separates independent sources; **random projections** are fast and come with distance guarantees.

!!! check
    1. Does PCA need feature scaling? <span class="ans">Answer: centring always; standardisation when features have different units.</span>
    2. What is the variance captured by a principal component in terms of the covariance matrix? <span class="ans">Answer: its eigenvalue.</span>
    3. You need to visualise 50,000 document embeddings. t-SNE or UMAP? <span class="ans">Answer: UMAP; it's faster and keeps more global structure (t-SNE is fine too but slower).</span>
    4. Can you use t-SNE to reduce features before training a classifier on new data? <span class="ans">Answer: not easily; t-SNE has no transform for unseen points. Use PCA, UMAP or an autoencoder.</span>
    5. When would ICA succeed where PCA fails? <span class="ans">Answer: separating independent, non-Gaussian source signals that have been linearly mixed.</span>

!!! interview
    - *"Explain PCA to a non-technical person, then mathematically."* Find the views with most spread; eigenvectors of the covariance matrix / SVD.
    - *"How do you choose the number of principal components?"* Cumulative explained variance (e.g. 95%), elbow, or downstream CV.
    - *"PCA vs t-SNE?"* Linear, global, deterministic, invertible vs non-linear, local, stochastic, visualisation only.

!!! source
    Based on Géron Chapter 8 (the curse of dimensionality, projection, manifold learning, PCA, explained variance, compression, randomised and incremental PCA, kernel PCA, LLE, other techniques); Stanford CS229 Lectures 15–16 (factor analysis, PCA derivation, ICA and the cocktail-party problem); CampusX *100 Days of ML* (curse of dimensionality, PCA geometric intuition, mathematical formulation and code); and Alammar & Grootendorst Chapter 5 (UMAP for reducing embeddings).
