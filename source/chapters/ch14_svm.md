---
title: Support Vector Machines
short: SVMs
subtitle: The widest street, and the kernel trick that bends it
quip: "Most classifiers are happy with any line that separates the data. SVMs want the line that keeps everyone as far away as possible. Very introverted. Very effective."
learn: Explain large-margin classification and the role of support vectors | Control the hard/soft margin trade-off with C and connect it to the hinge loss | Write the SVM optimisation problem, its Lagrangian dual and the KKT conditions | Use the kernel trick with polynomial and RBF kernels and tune γ and C | Fit SVM regression with an ε-insensitive tube | Know when SVMs are a good choice and how they scale
mood: wow
---

## The widest street

Imagine two classes that a straight line can separate. Infinitely many lines do the job. Some pass so close to the training points that a tiny shift in new data would put points on the wrong side. A **Support Vector Machine (SVM)** chooses the line that stays as far as possible from the nearest points of each class: it fits the **widest possible street** between the classes. This is **large-margin classification**.

@fig f14_many_lines | Left: several lines separate the training data, but some hug the points. Right: the SVM's boundary (solid) sits in the middle of the widest street (dashed edges).

Notice something remarkable: adding more training points *off the street* doesn't change the boundary at all. The boundary is fully determined by the few instances on the edges of the street. These are the **support vectors**, hence the name.

@fig f14_street | The decision boundary and the margins. Support vectors (circled) touch the edges of the street.

!!! pitfall "SVMs are very sensitive to feature scales"
    The street's width is measured in the units of the features. If one feature spans 0–80 and another 0–5, the widest street is squeezed along the large-scale axis. Always standardise before using an SVM.

@fig f14_scaling | The same data before and after scaling. Unscaled, the margin is nearly irrelevant along one axis.

## Hard margin and soft margin

**Hard-margin** classification insists that every instance is off the street and on the right side. It only works if the data is linearly separable, and it is very sensitive to outliers: one stray point can force a narrow, awkward street or make the problem impossible.

**Soft-margin** classification balances two goals: keep the street as wide as possible, and limit **margin violations** (instances inside the street or on the wrong side). The hyperparameter **C** sets the balance:

- **Small C:** wide street, many violations tolerated. Stronger regularisation; less overfitting.
- **Large C:** narrow street, few violations. Fits training data closely; may overfit.

@fig f14_soft_margin | Low C gives a wide margin with violations; high C narrows the margin to avoid them.

If your SVM overfits, reduce C.

```python
from sklearn.svm import LinearSVC, SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

svm_clf = make_pipeline(StandardScaler(), LinearSVC(C=1, random_state=42))
svm_clf.fit(X, y)
svm_clf.decision_function(X_new)    # signed score; > 0 means positive class
```

Unlike logistic regression, SVMs output a score, not a probability. `SVC(probability=True)` fits an extra calibration model with cross-validation (slower) if you need probabilities.

## The maths of the margin

Use labels $t^{(i)}\in\{-1,+1\}$ and a linear decision function $s(\mathbf{x}) = \mathbf{w}^\top\mathbf{x}+b$. Predict $+1$ when $s(\mathbf{x})\ge0$.

### Functional and geometric margins

CS229 defines the **functional margin** of example $i$ as $\hat\gamma^{(i)} = t^{(i)}(\mathbf{w}^\top\mathbf{x}^{(i)}+b)$: positive if classified correctly, larger if more confidently so. But it can be inflated for free by scaling $\mathbf{w}$ and $b$ by 1,000, which changes nothing about the boundary. The **geometric margin** fixes this by normalising: $\gamma^{(i)} = \hat\gamma^{(i)}/\|\mathbf{w}\|$, the actual Euclidean distance from the point to the boundary.

Because rescaling is free, we can choose the scale so that the closest points have functional margin exactly 1. Their distance to the boundary is then $1/\|\mathbf{w}\|$, and the street's full width is $2/\|\mathbf{w}\|$. **Maximising the margin = minimising $\|\mathbf{w}\|$.**

### The optimisation problems

Hard margin:

$$\min_{\mathbf{w},b}\;\tfrac12\mathbf{w}^\top\mathbf{w}\quad\text{subject to}\quad t^{(i)}(\mathbf{w}^\top\mathbf{x}^{(i)}+b)\ge1\;\;\forall i.$$

(We minimise $\frac12\|\mathbf{w}\|^2$ rather than $\|\mathbf{w}\|$ because it has a nice derivative and the same minimiser.) Soft margin adds a **slack variable** $\zeta^{(i)}\ge0$ per instance measuring how much it violates the margin:

$$\min_{\mathbf{w},b,\boldsymbol\zeta}\;\tfrac12\mathbf{w}^\top\mathbf{w} + C\sum_{i=1}^m\zeta^{(i)}\quad\text{s.t.}\quad t^{(i)}(\mathbf{w}^\top\mathbf{x}^{(i)}+b)\ge1-\zeta^{(i)},\;\;\zeta^{(i)}\ge0.$$

Both are **quadratic programs** (convex quadratic objective, linear constraints), for which efficient solvers exist.

### The hinge loss view

The soft-margin problem can be rewritten without constraints:

$$\min_{\mathbf{w},b}\;\tfrac12\|\mathbf{w}\|^2 + C\sum_i\max\!\left(0,\;1-t^{(i)}(\mathbf{w}^\top\mathbf{x}^{(i)}+b)\right).$$

The term $\max(0, 1-t\,s)$ is the **hinge loss**: zero for instances safely beyond the margin, increasing linearly as they intrude. So a linear SVM is "hinge loss + L2 regularisation", while logistic regression is "log loss + L2 regularisation". The hinge loss is exactly zero for well-classified points, which is why only support vectors matter. It isn't differentiable at $t\,s=1$, but subgradients work, so you can train linear SVMs with SGD (`SGDClassifier(loss="hinge")`), useful for huge datasets and online learning.

@fig f14_losses | Hinge loss, log loss, and the 0–1 loss they both approximate. Hinge becomes exactly zero once the margin is reached.

## The dual problem

Constrained optimisation problems have a twin, the **dual**, obtained with Lagrange multipliers. For the SVM, introduce $\alpha^{(i)}\ge0$ for each constraint and form the **Lagrangian**:

$$\mathcal{L}(\mathbf{w},b,\boldsymbol\alpha) = \tfrac12\mathbf{w}^\top\mathbf{w} - \sum_i\alpha^{(i)}\left[t^{(i)}(\mathbf{w}^\top\mathbf{x}^{(i)}+b)-1\right].$$

Setting its derivatives with respect to $\mathbf{w}$ and $b$ to zero gives $\mathbf{w} = \sum_i\alpha^{(i)}t^{(i)}\mathbf{x}^{(i)}$ and $\sum_i\alpha^{(i)}t^{(i)} = 0$. Substituting back yields the **dual problem**:

$$\max_{\boldsymbol\alpha}\;\sum_i\alpha^{(i)} - \tfrac12\sum_i\sum_j\alpha^{(i)}\alpha^{(j)}t^{(i)}t^{(j)}\,\mathbf{x}^{(i)\top}\mathbf{x}^{(j)}\quad\text{s.t.}\quad\alpha^{(i)}\ge0\;(\le C\text{ for soft margin}),\;\;\sum_i\alpha^{(i)}t^{(i)}=0.$$

For SVMs, the conditions for primal and dual to share the same solution (the **KKT conditions**) hold. One of them, *complementary slackness*, says $\alpha^{(i)}\left[t^{(i)}s(\mathbf{x}^{(i)})-1\right] = 0$: either a point sits exactly on the margin, or its $\alpha^{(i)}$ is zero. So **only support vectors have $\alpha^{(i)}>0$**, and predictions need only them:

$$s(\mathbf{x}) = \sum_{i\in\text{SV}}\alpha^{(i)}t^{(i)}\,\mathbf{x}^{(i)\top}\mathbf{x} + b.$$

@fig f14_dual_alphas | In the dual, each support vector carries a weight α; all other training points have α = 0 and could be deleted without changing the model.

Two reasons to care about the dual. It can be faster when there are more features than instances. And, crucially, **the data only appears through dot products $\mathbf{x}^{(i)\top}\mathbf{x}^{(j)}$**, which opens the door to the kernel trick. The **SMO** (sequential minimal optimisation) algorithm, covered in CS229, solves the dual by repeatedly optimising two $\alpha$'s at a time analytically; it is what `libsvm` (behind scikit-learn's `SVC`) is built on.

## Non-linear SVMs and the kernel trick

### Adding features

As with linear and logistic regression, you can make an SVM non-linear by adding features. Circles of one class inside a ring of the other can't be split by a line, but add $x_1^2+x_2^2$ as a third feature and a flat plane separates them.

@fig f14_lift3d | Lifting 2-D data into 3-D with a squared-radius feature makes it linearly separable.

The problem: polynomial features of high degree explode in number. Degree 10 on 100 features is far too many to compute.

### The kernel trick

Suppose we map each input with some $\varphi(\mathbf{x})$ into a high-dimensional space. In the dual, we would need only dot products $\varphi(\mathbf{x}^{(i)})^\top\varphi(\mathbf{x}^{(j)})$. For certain mappings, this dot product can be computed **directly from the original vectors, without ever computing φ**. A function that does this is a **kernel**: $K(\mathbf{a},\mathbf{b}) = \varphi(\mathbf{a})^\top\varphi(\mathbf{b})$.

!!! example "A kernel you can verify by hand"
    For 2-D vectors, let $\varphi(\mathbf{x}) = [x_1^2,\;\sqrt2\,x_1x_2,\;x_2^2]$. Then
    $$\varphi(\mathbf{a})^\top\varphi(\mathbf{b}) = a_1^2b_1^2 + 2a_1b_1a_2b_2 + a_2^2b_2^2 = (a_1b_1+a_2b_2)^2 = (\mathbf{a}^\top\mathbf{b})^2.$$
    So the second-degree polynomial kernel $K(\mathbf{a},\mathbf{b}) = (\mathbf{a}^\top\mathbf{b})^2$ gives the dot product in the 3-D feature space using only a 2-D dot product and a square. For degree $d$ in $n$ dimensions the feature space has $O(n^d)$ dimensions, but the kernel still costs $O(n)$.

@fig f14_kernel_trick | The kernel trick: instead of mapping to a huge space and taking dot products there, compute the same number directly.

Replace every $\mathbf{x}^{(i)\top}\mathbf{x}^{(j)}$ in the dual (and in the prediction formula) with $K(\mathbf{x}^{(i)},\mathbf{x}^{(j)})$ and you have trained a linear SVM in a space you never visited.

| Kernel | $K(\mathbf{a},\mathbf{b})$ | Notes |
|---|---|---|
| Linear | $\mathbf{a}^\top\mathbf{b}$ | try first, especially with many features (text) |
| Polynomial | $(\gamma\,\mathbf{a}^\top\mathbf{b}+r)^d$ | degree d; coef0 r weighs high vs low-degree terms |
| Gaussian RBF | $\exp(-\gamma\,\lVert\mathbf{a}-\mathbf{b}\rVert^2)$ | the usual default for non-linear problems |
| Sigmoid | $\tanh(\gamma\,\mathbf{a}^\top\mathbf{b}+r)$ | rarely used |
| String / graph kernels | similarity of sequences or structures | DNA, text, molecules |

**Mercer's theorem** says that any function that is symmetric and produces positive semi-definite matrices on any set of points is a valid kernel: some φ exists, even if we can't write it down. The Gaussian RBF kernel's φ is **infinite-dimensional**.

### The Gaussian RBF kernel and its hyperparameters

The RBF kernel is a similarity function: 1 for identical points, decaying to 0 with distance. You can picture the RBF SVM as placing a bump at every support vector and adding them up with weights $\alpha^{(i)}t^{(i)}$.

@fig f14_rbf_feature | The idea behind RBF: measure similarity to landmarks. One-dimensional data that wasn't linearly separable becomes separable in the space of similarities.

Two hyperparameters control it:

- **γ (gamma):** how far each point's influence reaches. Large γ means narrow bumps, an irregular boundary that wiggles around individual points (overfitting risk). Small γ means wide bumps and a smooth boundary.
- **C:** as before, the tolerance for margin violations.

@fig f14_rbf_grid | RBF SVMs on half-moons for combinations of γ and C. Small values regularise; large values follow the training points closely.

```python
rbf_svm = make_pipeline(StandardScaler(), SVC(kernel="rbf", gamma=5, C=0.001))
poly_svm = make_pipeline(StandardScaler(), SVC(kernel="poly", degree=3, coef0=1, C=5))
# typical search space
param_dist = {"svc__C": loguniform(1e-2, 1e3), "svc__gamma": loguniform(1e-4, 1e1)}
```

!!! intuition "Which kernel?"
    Always try the linear kernel first (`LinearSVC` is much faster). If the training set isn't too large, try RBF next, tuning γ and C together on a log scale. Use specialised kernels when your data has structure (strings, graphs).

## SVM regression

SVMs can also do regression by reversing the objective: instead of keeping instances *off* the street, **fit as many instances as possible *on* the street** while limiting the ones outside. The street's width is set by **ε**. Errors smaller than ε cost nothing (the *ε-insensitive loss*); only points outside the tube become support vectors.

@fig f14_svr | Linear SVR with two values of ε. A wider tube ignores more small errors and uses fewer support vectors.

```python
from sklearn.svm import LinearSVR, SVR
svr = make_pipeline(StandardScaler(), SVR(kernel="rbf", C=10, epsilon=0.1))
```

## Practical considerations

- **Complexity.** `LinearSVC` (liblinear) scales roughly linearly with instances and features, fine for millions of sparse text features. Kernel `SVC` (libsvm) is between $O(m^2)$ and $O(m^3)$ in the number of instances: excellent for small to medium datasets (up to tens of thousands of rows), impractical for millions.
- **Multiclass:** `SVC` uses one-vs-one internally; `LinearSVC` uses one-vs-rest.
- **Outputs:** decision scores; add calibration for probabilities.
- **Novelty detection:** `OneClassSVM` learns a boundary around "normal" data (Chapter 18).
- **Where SVMs shine:** small-to-medium datasets with many features and clear margins (text classification, bioinformatics), and whenever a strong, well-understood baseline is needed. On large tabular datasets, gradient boosting usually wins; on images, text and audio at scale, neural networks do.

!!! fun "SVMs at a school dance"
    The two groups stand on opposite sides of the hall. The SVM chaperone draws a line exactly halfway between the shyest kid on each side, and doesn't care at all about the kids pressed against the walls. If one bold kid wanders into the middle, a soft-margin chaperone sighs and allows it; a hard-margin chaperone cancels the dance.

!!! summary
    - SVMs find the **maximum-margin** boundary; it depends only on the **support vectors**. Scale your features.
    - **Soft margin** with **C** trades margin width against violations: small C = more regularisation.
    - Linear SVM = **hinge loss** + L2 regularisation; maximising margin = minimising ‖w‖.
    - The **dual** expresses everything via dot products; only support vectors have α > 0 (KKT complementary slackness); SMO solves it.
    - The **kernel trick** replaces dot products with $K(\mathbf{a},\mathbf{b})$: polynomial, **RBF** (tune γ and C), etc. Valid kernels satisfy Mercer's condition.
    - **SVR** fits an ε-tube around the data.
    - Kernel SVMs scale poorly beyond tens of thousands of instances; `LinearSVC`/SGD scale well.

!!! check
    1. What is a support vector? <span class="ans">Answer: a training instance on (or violating) the margin; only these determine the boundary.</span>
    2. Your RBF SVM overfits. Which way should you move γ and C? <span class="ans">Answer: decrease both.</span>
    3. Why does the dual formulation enable the kernel trick? <span class="ans">Answer: the data appears only through dot products, which a kernel can replace.</span>
    4. Can an SVM output probabilities? <span class="ans">Answer: not directly; it outputs scores, which can be calibrated (probability=True / CalibratedClassifierCV).</span>
    5. You have 5 million rows and 100 features. Kernel SVM? <span class="ans">Answer: no, training is roughly quadratic or worse in m; use LinearSVC/SGD, gradient boosting or a neural network.</span>

!!! interview
    - *"Explain the kernel trick."* Implicit high-dimensional mapping; compute inner products directly; the polynomial example.
    - *"What do C and gamma do in an RBF SVM?"* C: penalty for violations; γ: reach of each point; both large → overfit.
    - *"SVM vs logistic regression?"* Hinge vs log loss; margin vs probability; SVM ignores well-classified points; logistic gives calibrated probabilities.

!!! source
    Based on Géron Chapter 5 (linear and non-linear SVM classification, soft margin, polynomial and RBF kernels, similarity features, SVM regression, the training objective, quadratic programming, the dual problem, kernelised SVMs, online SVMs and hinge loss); Stanford CS229 Lectures 6–7 (functional and geometric margins, optimal margin classifier, Lagrange duality and KKT, kernels, Mercer's theorem, soft margin, SMO); and CampusX's SVM videos (hard/soft margin, kernel trick intuition).
