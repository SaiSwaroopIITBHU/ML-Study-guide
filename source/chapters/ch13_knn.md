---
title: k-Nearest Neighbours
short: k-NN
subtitle: Tell me who your neighbours are and I'll tell you who you are
quip: "k-NN is the laziest algorithm in this book: it doesn't learn anything until you ask it a question. I relate to this deeply."
learn: Explain and implement k-NN classification and regression | Choose a distance metric (Euclidean, Manhattan, Minkowski, cosine, Hamming) | Pick k with cross-validation and relate it to bias and variance | Explain why scaling is essential and how the curse of dimensionality hurts distance-based methods | Speed up neighbour search with KD-trees, ball trees and approximate nearest-neighbour indexes
mood: happy
---

## The algorithm

**k-nearest neighbours (k-NN)** is the purest example of instance-based learning (Chapter 1). There is no training phase beyond storing the data. To predict for a new point:

1. Compute its distance to every training example.
2. Take the $k$ closest ones, its **neighbours**.
3. **Classification:** return the majority class among them (optionally with probabilities = vote fractions). **Regression:** return the average of their target values.

@fig f13_vote | The star's prediction depends on k: its three nearest neighbours vote one way, its seven nearest another.

Because all the work happens at prediction time, k-NN is called a **lazy learner**. Despite its simplicity it is a strong baseline, works naturally with any number of classes, makes no assumptions about the shape of the boundary, and is the conceptual core of modern vector search (Chapter 30), where "find the most similar documents" is literally a nearest-neighbour query over embeddings.

```python
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

knn = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5))
knn.fit(X_train, y_train)
knn.predict(X_test); knn.predict_proba(X_test)
```

Writing it from scratch takes a handful of lines, which is a good exercise:

```python
def knn_predict(X_train, y_train, x, k=5):
    d = np.linalg.norm(X_train - x, axis=1)          # distances to all points
    idx = np.argsort(d)[:k]                          # k nearest
    values, counts = np.unique(y_train[idx], return_counts=True)
    return values[np.argmax(counts)]                 # majority vote
```

## Measuring distance

Everything hinges on what "near" means.

| Metric | Formula | Use when |
|---|---|---|
| **Euclidean** (L2) | $\sqrt{\sum_j(x_j-z_j)^2}$ | default for continuous, scaled features |
| **Manhattan** (L1) | $\sum_j\lvert x_j-z_j\rvert$ | grid-like spaces, more robust to single large differences |
| **Minkowski** | $\left(\sum_j\lvert x_j-z_j\rvert^p\right)^{1/p}$ | generalises both ($p=2$, $p=1$) |
| **Cosine distance** | $1-\frac{\mathbf{x}\cdot\mathbf{z}}{\lVert\mathbf{x}\rVert\lVert\mathbf{z}\rVert}$ | text, embeddings: direction matters, length doesn't |
| **Hamming** | number of positions that differ | binary or categorical vectors |
| **Mahalanobis** | $\sqrt{(\mathbf{x}-\mathbf{z})^\top\boldsymbol\Sigma^{-1}(\mathbf{x}-\mathbf{z})}$ | correlated features with different spreads |

@fig f13_metrics | Left: Euclidean distance is the straight line; Manhattan follows the grid. Right: cosine similarity ignores vector length, so a long document and a short one on the same topic count as similar.

## Choosing k

$k$ is the bias–variance knob of k-NN (Chapter 9):

- **Small k** (k = 1): the boundary wraps around every training point, including noise. Low bias, high variance; training error is zero (each point is its own nearest neighbour).
- **Large k**: predictions average over large neighbourhoods; the boundary becomes smooth and eventually just predicts the majority class everywhere. High bias, low variance.

@fig f13_boundaries | Decision boundaries of k-NN on noisy half-moons for small, medium and very large k.

Choose $k$ by cross-validation. A common starting point is $k\approx\sqrt{m}$, and an odd $k$ avoids ties in binary problems.

@fig f13_k_curve | Training and validation error as k varies. Training error is zero at k = 1 and is useless for choosing k.

With $k=1$ the classifier partitions space into **Voronoi cells**: each training point owns the region closer to it than to any other point.

@fig f13_voronoi | A 1-NN classifier colours each Voronoi cell with the label of its point.

### Weighted voting

With plain voting, the 5th-nearest neighbour counts as much as the 1st. **Distance weighting** gives each neighbour a vote proportional to $1/d$, so closer points matter more and ties become rare (`weights="distance"`).

## k-NN regression

For regression, predict the (optionally distance-weighted) average of the neighbours' targets. The result is a step-like function that becomes smoother as $k$ grows. It cannot extrapolate: beyond the range of the training data it simply repeats the nearest values.

@fig f13_regression | k-NN regression with different k. k = 1 copies the noise; k = 20 smooths it out but flattens the peaks.

## Scaling is not optional

Distances add up differences across features, so a feature with a large numeric range dominates. With age (20–60) and income (20,000–120,000), income differences are a thousand times bigger, and age is effectively ignored. **Always standardise** (or min-max scale) before k-NN, and put the scaler in a pipeline so it is fitted only on training data.

@fig f13_scaling | Left: without scaling, the five neighbours of the star are chosen almost purely by income. Right: after standardisation, age counts too.

Irrelevant features also add noise to every distance. Feature selection (Chapter 6) or learning a better metric helps.

## The curse of dimensionality

k-NN works beautifully in two or three dimensions and degrades in hundreds. In high-dimensional spaces:

- **Data becomes sparse.** To cover 10% of a unit cube's volume in 10 dimensions, a sub-cube needs sides of length $0.1^{1/10}\approx0.79$. "Local" neighbourhoods are no longer local.
- **Distances concentrate.** The nearest and farthest points end up at almost the same distance, so "nearest" carries little information.

@fig f13_curse | Distances from a query to random points, relative to the farthest one. In 2-D they vary widely; in 1,000-D they're nearly all the same.

That's why k-NN on raw pixels or raw word counts performs poorly, and why we first map data to a lower-dimensional, meaningful space (PCA, Chapter 17; learned embeddings, Chapter 26). In a good embedding space, nearest neighbours really are semantically similar.

## Making it fast

A brute-force query computes distances to all $m$ training points in $n$ dimensions: $O(mn)$ per prediction, painful with millions of points.

- **KD-trees** recursively split space along one coordinate at a time. A query descends to the leaf containing it and only explores neighbouring boxes that could contain something closer. Excellent in low dimensions (up to ~20).
- **Ball trees** nest data in hyperspheres; they cope better with higher dimensions and non-Euclidean metrics.
- **Approximate nearest neighbour (ANN)** methods (HNSW graphs, inverted-file indexes with product quantisation in FAISS, ScaNN, Annoy) trade a little accuracy for enormous speedups. Every vector database used for retrieval-augmented generation relies on them.

@fig f13_kdtree | A KD-tree splits space into boxes so that a query can skip most of the data.

```python
KNeighborsClassifier(n_neighbors=7, weights="distance", algorithm="kd_tree", metric="minkowski", p=2)
from sklearn.neighbors import NearestNeighbors
nn = NearestNeighbors(n_neighbors=10, metric="cosine").fit(embeddings)
distances, indices = nn.kneighbors(query_embedding)
```

## Pros and cons

| Pros | Cons |
|---|---|
| Simple, intuitive, no training time | Slow predictions on large datasets; stores all data |
| Naturally multiclass; flexible boundaries | Needs scaling; sensitive to irrelevant features |
| Adapts instantly to new data (just add points) | Suffers from the curse of dimensionality |
| Few hyperparameters (k, metric, weights) | No model to interpret; can't extrapolate |

!!! fun "k-NN at a wedding"
    You're at a wedding and don't know which side you're on. You look at the five people nearest you: three are the bride's cousins. Congratulations, you're on the bride's side. (If k = 1 and you're standing next to the caterer, you're now catering.)

!!! summary
    - k-NN stores the data and predicts from the **k closest** examples: majority vote (classification) or average (regression). Lazy, non-parametric.
    - Choose a **distance**: Euclidean by default, Manhattan for robustness, cosine for text/embeddings.
    - **k** controls bias–variance: small k overfits, large k underfits; tune with CV; consider **distance weighting**.
    - **Scale features**; remove irrelevant ones.
    - The **curse of dimensionality** makes distances meaningless in high dimensions; reduce dimensions or use embeddings.
    - Speed up with **KD-trees, ball trees** or **approximate NN** indexes (HNSW, FAISS).

!!! check
    1. What's the training error of 1-NN (with no duplicate points)? <span class="ans">Answer: zero; every point is its own nearest neighbour.</span>
    2. Why must features be scaled for k-NN? <span class="ans">Answer: distances would be dominated by features with large numeric ranges.</span>
    3. Which metric suits comparing sentence embeddings? <span class="ans">Answer: cosine similarity/distance.</span>
    4. What happens to k-NN as k approaches the training-set size? <span class="ans">Answer: it predicts the overall majority class (or mean) everywhere: maximum bias.</span>

!!! interview
    - *"How does k-NN work and what are its weaknesses?"* Lazy, distance-based; slow at scale, needs scaling, curse of dimensionality.
    - *"How would you choose k?"* Cross-validation; odd k for binary; consider distance weighting.
    - *"How do vector databases find similar items quickly?"* Approximate nearest-neighbour indexes such as HNSW or IVF-PQ.

!!! source
    Based on CampusX *100 Days of ML* (KNN intuition, code, choosing k, decision surfaces, KNN regression, curse of dimensionality); Géron Chapters 1–3 and 8 (instance-based learning, KNeighborsClassifier, the curse of dimensionality); Stanford CS229 discussion of non-parametric methods; and Alammar & Grootendorst Chapter 8 (nearest-neighbour search for dense retrieval).
