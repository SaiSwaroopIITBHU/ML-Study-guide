---
title: XGBoost, from Scratch
short: XGBoost
subtitle: The maths behind the tabular champion, one derivation at a time
quip: "Gradient boosting asks 'which way is downhill?'. XGBoost also asks 'how curved is the hill?', and then refuses to take any step it can't justify."
learn: Explain how an XGBoost tree differs from an ordinary decision tree: a similarity score instead of Gini or entropy, and a formula for each leaf's output | Write down XGBoost's regularised objective and say what T, w, γ and λ do | Use a second-order Taylor expansion to turn "fit a tree" into a problem with a closed-form answer | Derive the optimal leaf weight −G/(H+λ), the similarity score and the split gain | Specialise the formulas to squared error (regression) and log loss (classification) | Build a tree by hand on a small dataset, then write XGBoost from scratch in NumPy and check it against the real library | Map every important hyperparameter to the term of the formula it changes
mood: wow
---

## Why a whole chapter for one algorithm?

Chapter 16 introduced gradient boosting: add small trees one after another, each correcting what the ensemble so far gets wrong. **XGBoost** ("eXtreme Gradient Boosting", Tianqi Chen and Carlos Guestrin, KDD 2016) is the version that took over tabular machine learning. For years it was the most common ingredient in winning Kaggle solutions on structured data, and it (with LightGBM and CatBoost) is still what most banks, insurers and e-commerce companies reach for when the data is a table.

What makes it special is not a new idea but **doing the maths properly**. Where classic gradient boosting fits each tree to the residuals with an ordinary regression tree, XGBoost writes down one objective (the loss plus a penalty on how complex each tree is) and derives, exactly, how to build the tree that best reduces it. Two practical differences fall out of that derivation:

1. **How a node is split.** An ordinary decision tree (Chapter 15) picks the split that most reduces Gini impurity, entropy or mean squared error. An XGBoost tree picks the split that most increases a **similarity score** built from the gradients of the loss.
2. **What a leaf outputs.** An ordinary regression tree outputs the mean of the targets in the leaf. An XGBoost leaf outputs a regularised value, $-\frac{\sum g_i}{\sum h_i + \lambda}$, which for squared error is "sum of residuals divided by (number of residuals + λ)".

@fig fxgb_two_trees | Same shape, different rules. An ordinary decision tree splits on impurity and averages targets in each leaf; an XGBoost tree splits on a gradient-based similarity score and shrinks each leaf's output with λ.

The rest of this chapter derives both formulas from scratch, the way the original paper does, then uses them by hand and in code.

## Boosting is an additive model

Every boosting method builds its prediction as a **sum of functions**. With $K$ trees $f_1,\dots,f_K$,

$$\hat{y}_i = \sum_{k=1}^{K} f_k(\mathbf{x}_i),$$

where each $f_k$ is a regression tree: it sends $\mathbf{x}_i$ down to one leaf and returns that leaf's number. The first "tree" is usually just a constant starting guess (the mean of the targets for regression).

Take a tiny placement dataset: predict a student's package (in lakh per annum) from CGPA and IQ.

| CGPA | IQ | Package (LPA) |
|---|---|---|
| 6.5 | 71 | 13 |
| 5.0 | 91 | 10 |
| 9.1 | 120 | 16 |

Model 1 is a constant, say 13. Model 2 is a small tree that splits on CGPA and IQ and outputs a correction in each leaf. The prediction for any student is model 1 + model 2 (+ model 3 + …). Training means choosing, at each stage, the tree whose leaf values reduce the remaining error $y_i - \hat{y}_i$ the most.

@fig fxgb_additive | Boosting adds trees. Each new tree outputs a small correction per leaf; the prediction is the running sum.

Plain gradient boosting is flexible: it works with any differentiable loss. XGBoost keeps that flexibility and adds one thing: a **regularisation term** that charges each tree for its complexity.

## The regularised objective

XGBoost minimises

$$\mathcal{L} = \sum_{i=1}^{n} l\big(y_i, \hat{y}_i\big) + \sum_{k=1}^{K}\Omega(f_k),\qquad \Omega(f) = \gamma T + \tfrac12\lambda\lVert\mathbf{w}\rVert^2 = \gamma T + \tfrac12\lambda\sum_{j=1}^{T} w_j^2.$$

- $l$ is any differentiable loss: squared error for regression, log loss for classification, and so on.
- $T$ is the **number of leaves** in a tree. $\gamma T$ charges a fixed price $\gamma$ for every leaf, so a split must earn more than $\gamma$ to be worth making.
- $w_j$ is the **output (weight) of leaf $j$**. $\frac12\lambda\sum_j w_j^2$ is an L2 penalty, exactly like ridge regression (Chapter 9): it pulls leaf outputs towards zero, so no single tree can make a big, overconfident correction.
- $\gamma$ and $\lambda$ are hyperparameters (`gamma` and `reg_lambda` in the library).

### Adding one tree at a time

We can't optimise all $K$ trees at once (the space of trees is enormous and discrete). Boosting does it greedily. After $t-1$ rounds the prediction is $\hat{y}_i^{(t-1)}$, and those trees are frozen. Round $t$ adds one new tree $f_t$:

$$\hat{y}_i^{(t)} = \hat{y}_i^{(t-1)} + f_t(\mathbf{x}_i).$$

So the objective at round $t$ only has one unknown, $f_t$:

$$\boxed{\;\mathcal{L}^{(t)} = \sum_{i=1}^{n} l\Big(y_i,\; \hat{y}_i^{(t-1)} + f_t(\mathbf{x}_i)\Big) + \Omega(f_t)\;}$$

Why only $\Omega(f_t)$, and not $\Omega(f_1)+\dots+\Omega(f_t)$? Because the earlier trees were already chosen (and already paid their penalty) in earlier rounds. Their penalties are constants now, and constants don't change where the minimum is. This boxed equation is equation (2) of the XGBoost paper.

!!! intuition "The whole chapter in one sentence"
    Everything that follows is just: *find the tree $f_t$ that minimises this boxed equation.* The trouble is that $f_t$ is a tree, not a number, so we can't just differentiate and set to zero. The next three sections turn it into something we can.

## The obstacle: you can't differentiate a tree

For linear regression the loss is a smooth bowl in the weights, so gradient descent (Chapter 8) slides to the bottom. A tree is a **step function**: its prediction jumps at every threshold. As a function of "which tree", the loss isn't smooth or even continuous, so there is no gradient with respect to the tree's structure.

@fig fxgb_smooth_vs_steps | A linear model's prediction (and loss) changes smoothly with its parameters. A tree's prediction is piecewise constant: the loss as a function of the tree is not differentiable everywhere.

The way out is to **replace the loss with a simpler function that's close to it and differentiable everywhere**, then optimise that. The simpler function is a Taylor polynomial.

### A quick revisit of Taylor series

Any smooth function can be approximated near a point $a$ by a polynomial built from its derivatives at $a$:

$$f(x) \approx f(a) + f'(a)(x-a) + \frac{f''(a)}{2!}(x-a)^2 + \cdots$$

For $e^x$ around $a=0$: $e^x \approx 1 + x + \frac{x^2}{2}$. Near 0 the quadratic is almost indistinguishable from $e^x$; further away it drifts. The first-order version (a straight line) is cruder; the second-order version also captures the **curvature**.

@fig fxgb_taylor | e^x and its Taylor approximations around 0. The second-order (quadratic) version hugs the curve over a much wider range than the first-order (linear) one.

### Taylor-expanding the boosting objective

Look at one term of the sum, $l\big(y_i, \hat{y}_i^{(t-1)} + f_t(\mathbf{x}_i)\big)$. As a function of its second argument, it is evaluated at the point $x = \hat{y}_i^{(t-1)} + f_t(\mathbf{x}_i)$, which is close to $a = \hat{y}_i^{(t-1)}$ because each new tree makes only a small correction. So $x - a = f_t(\mathbf{x}_i)$, and to second order:

$$l\Big(y_i, \hat{y}_i^{(t-1)} + f_t(\mathbf{x}_i)\Big) \approx l\big(y_i, \hat{y}_i^{(t-1)}\big) + g_i\, f_t(\mathbf{x}_i) + \tfrac12 h_i\, f_t^2(\mathbf{x}_i),$$

with the **gradient** and **Hessian** (second derivative) of the loss with respect to the current prediction:

$$g_i = \frac{\partial\, l\big(y_i,\hat{y}_i^{(t-1)}\big)}{\partial\, \hat{y}_i^{(t-1)}},\qquad h_i = \frac{\partial^2 l\big(y_i,\hat{y}_i^{(t-1)}\big)}{\partial\, \big(\hat{y}_i^{(t-1)}\big)^2}.$$

Each $g_i$ and $h_i$ is just a number per training row, computed once at the start of the round from the current predictions. The first term, $l(y_i, \hat{y}_i^{(t-1)})$, doesn't involve $f_t$ at all: it's a constant, so drop it. What's left is the objective XGBoost actually minimises:

$$\boxed{\;\tilde{\mathcal{L}}^{(t)} = \sum_{i=1}^{n}\Big[g_i\, f_t(\mathbf{x}_i) + \tfrac12 h_i\, f_t^2(\mathbf{x}_i)\Big] + \gamma T + \tfrac12\lambda\sum_{j=1}^{T}w_j^2\;}$$

!!! math "Why second order, not first?"
    Classic gradient boosting uses only $g_i$: it fits a tree to the negative gradients, like taking a gradient-descent step whose size you then have to guess (the learning rate does a lot of work). Using $h_i$ as well is **Newton's method**: you approximate the loss by a parabola and jump straight to the parabola's minimum. The step size then adapts automatically: where the loss is sharply curved ($h_i$ large) you step less, and where it's flat you step more. For squared error the parabola *is* the loss, so the step is exact.

@fig fxgb_newton | Gradient step vs Newton step on a 1-D loss. The gradient only says "go right"; the Hessian also says how far. The Newton step lands at the minimum of the local parabola.

## From rows to leaves

The objective still sums over **rows** $i$ (the $g_i f_t(\mathbf{x}_i)$ terms) and separately over **leaves** $j$ (the $w_j^2$ terms). Two independent sums are awkward to optimise. The fix is to notice that a tree gives the *same* output to every row that lands in the same leaf.

Let $I_j = \{\,i : \mathbf{x}_i \text{ lands in leaf } j\,\}$ be the **instance set** of leaf $j$. For every $i\in I_j$, $f_t(\mathbf{x}_i) = w_j$. So instead of walking through the rows one by one, walk through the leaves and, inside each leaf, through its rows:

$$\sum_{i=1}^{n}(\cdots) = \sum_{j=1}^{T}\;\sum_{i\in I_j}(\cdots).$$

@fig fxgb_regroup | Summing row-wise or leaf-wise gives the same total. A split on CGPA < 7 sends student 3 to leaf 1 and students 1, 2 and 4 to leaf 2, so f(x₃) = w₁ and f(x₁) = f(x₂) = f(x₄) = w₂.

Substituting $f_t(\mathbf{x}_i) = w_j$ and pulling $w_j$ out of each inner sum:

$$\tilde{\mathcal{L}}^{(t)} = \sum_{j=1}^{T}\Big[\Big(\sum_{i\in I_j} g_i\Big)w_j + \tfrac12\Big(\sum_{i\in I_j} h_i + \lambda\Big)w_j^2\Big] + \gamma T.$$

The λ term has been folded into each leaf's bracket. Write $G_j = \sum_{i\in I_j} g_i$ and $H_j = \sum_{i\in I_j} h_i$ for the summed gradient and Hessian of leaf $j$:

$$\boxed{\;\tilde{\mathcal{L}}^{(t)} = \sum_{j=1}^{T}\Big[G_j\,w_j + \tfrac12\big(H_j + \lambda\big)\,w_j^2\Big] + \gamma T\;}$$

This is the key form. For a fixed tree shape, the objective is a **sum of $T$ independent quadratics**, one per leaf, each in a single variable $w_j$.

## The optimal leaf weight

Minimising a sum of independent terms means minimising each one. For leaf $j$, differentiate with respect to $w_j$ and set to zero:

$$\frac{\partial\tilde{\mathcal{L}}^{(t)}}{\partial w_j} = G_j + \big(H_j+\lambda\big)w_j = 0 \quad\Longrightarrow\quad \boxed{\;w_j^{*} = -\frac{G_j}{H_j+\lambda} = -\frac{\sum_{i\in I_j}g_i}{\sum_{i\in I_j}h_i+\lambda}\;}$$

(The second derivative is $H_j+\lambda>0$ for convex losses, so this is a minimum.)

@fig fxgb_quadratic | One leaf's objective, Gw + ½(H + λ)w², is a parabola. Its minimum is at w* = −G/(H + λ). Raising λ makes the parabola steeper and pulls w* towards zero.

### The structure score

Plug $w_j^*$ back in to see how good the best possible version of a given tree shape is:

$$G_j\Big(\!-\frac{G_j}{H_j+\lambda}\Big) + \tfrac12\big(H_j+\lambda\big)\frac{G_j^2}{(H_j+\lambda)^2} = -\frac{G_j^2}{H_j+\lambda} + \tfrac12\frac{G_j^2}{H_j+\lambda} = -\tfrac12\frac{G_j^2}{H_j+\lambda}.$$

Summing over leaves:

$$\tilde{\mathcal{L}}^{(t)}_{\text{best}} = -\frac12\sum_{j=1}^{T}\frac{G_j^2}{H_j+\lambda} + \gamma T.$$

Lower is better. This number plays the same role as impurity in an ordinary decision tree: it scores a tree **structure**, and we can use it to decide which splits to make. The quantity inside the sum is what tutorials call the **similarity score** of a leaf:

$$\boxed{\;\text{Similarity} = \frac{G^2}{H+\lambda} = \frac{\big(\sum_{i} g_i\big)^2}{\sum_i h_i + \lambda}\;}$$

A leaf whose rows all have gradients of the same sign (they all want to move the same way) has a large $|G|$ and a high similarity score. A leaf whose gradients cancel out ($G\approx0$) has a similarity near zero: no single output value helps all of them.

## Choosing a split: the gain

Splitting a leaf (the parent, with rows $I$) into a left child $I_L$ and a right child $I_R$ replaces one term of the structure score with two, and adds one leaf ($T$ goes up by 1). The improvement is

$$\tilde{\mathcal{L}}_{\text{parent}} - \tilde{\mathcal{L}}_{\text{children}} = \frac12\left[\frac{G_L^2}{H_L+\lambda} + \frac{G_R^2}{H_R+\lambda} - \frac{(G_L+G_R)^2}{H_L+H_R+\lambda}\right] - \gamma.$$

This is equation (7) of the paper: the **gain** of the split. In words:

$$\text{Gain} = \tfrac12\big(\text{Similarity}_L + \text{Similarity}_R - \text{Similarity}_{\text{parent}}\big) - \gamma.$$

XGBoost tries every candidate split and keeps the one with the largest gain. If even the best gain is too small, the node stays a leaf. Because $\gamma$ is subtracted, it acts as a **minimum gain**: that's why the library also calls it `min_split_loss`.

!!! pitfall "The ½ that walkthroughs drop"
    Many tutorials (and handwritten notes) compute $\text{Gain} = S_L + S_R - S_P$ without the ½ and compare it with $\gamma$ directly. So does the library's own code: I checked that `xgboost` 3.x prunes exactly when $S_L + S_R - S_P < \gamma$, with no ½. The ½ only rescales $\gamma$, so nothing about *which* split wins changes, but it matters if you reproduce the library's pruning by hand. The rest of this chapter uses the library's convention.

**Pruning happens bottom-up.** XGBoost first grows the tree to `max_depth` (keeping any split with positive gain), then walks back up from the leaves and removes every split whose gain is below $\gamma$, as long as both its children are leaves. So a weak split can survive if a strong split hangs below it: the tree is judged as a whole, not one greedy step at a time.

@fig fxgb_gain | A split is worth making when the two children's similarity scores add up to more than the parent's by at least γ. Splitting a leaf whose gradients disagree separates the "push up" rows from the "push down" rows.

## Squared error: residuals appear

For regression with $l = \frac12\big(y_i - \hat{y}_i\big)^2$:

$$g_i = \frac{\partial l}{\partial\hat{y}_i} = -(y_i - \hat{y}_i) = -r_i,\qquad h_i = \frac{\partial^2 l}{\partial\hat{y}_i^2} = 1,$$

where $r_i = y_i - \hat{y}_i^{(t-1)}$ is the ordinary **residual**. So $G_j = -\sum_{i\in I_j} r_i$ and $H_j = |I_j|$, the number of rows in the leaf. The general formulas become the ones you'll see in every XGBoost walkthrough:

$$w_j^* = \frac{\text{sum of residuals}}{\text{number of residuals} + \lambda},\qquad \text{Similarity} = \frac{(\text{sum of residuals})^2}{\text{number of residuals} + \lambda}.$$

With $\lambda = 0$, $w_j^*$ is just the mean residual: exactly what an ordinary regression tree fitted to the residuals would output. With $\lambda>0$, leaves with **few** rows are shrunk the most (adding 1 to a denominator of 2 matters much more than adding 1 to a denominator of 200), which is exactly where a tree is most likely to be fitting noise.

## Log loss: classification

For binary classification XGBoost works in **log-odds**. The raw prediction $\hat{y}_i$ is a log-odds value, the probability is $p_i = \sigma(\hat{y}_i) = 1/(1+e^{-\hat{y}_i})$, and the loss is

$$l = -\big[y_i\log p_i + (1-y_i)\log(1-p_i)\big].$$

Using $\frac{d p}{d\hat{y}} = p(1-p)$ (Chapter 10):

$$g_i = p_i - y_i,\qquad h_i = p_i(1-p_i).$$

So the "residual" is $y_i - p_i = -g_i$ and

$$w_j^* = \frac{\sum_{i\in I_j}(y_i - p_i)}{\sum_{i\in I_j}p_i(1-p_i) + \lambda},\qquad \text{Similarity} = \frac{\big(\sum_{i\in I_j}(y_i-p_i)\big)^2}{\sum_{i\in I_j}p_i(1-p_i) + \lambda},$$

where $p_i$ is the predicted probability from the previous round. The leaf output is in log-odds: add $\eta\,w_j^*$ to each row's log-odds, then convert back with the sigmoid.

@fig fxgb_logloss_gh | For log loss, the gradient is p − y and the Hessian is p(1 − p). The Hessian is largest (0.25) when the model is unsure (p = 0.5) and tiny when it's confident, so confident rows barely count towards H.

!!! example "One classification leaf by hand"
    Start every row at log-odds 0, so $p_i = 0.5$. A leaf holds three positives ($y=1$). Each has $g_i = 0.5 - 1 = -0.5$ and $h_i = 0.5\times0.5 = 0.25$, so $G = -1.5$ and $H = 0.75$. With $\lambda = 1$:

    - leaf output $w^* = 1.5/(0.75 + 1) = 0.857$ (in log-odds);
    - similarity $= 1.5^2/1.75 = 1.286$;
    - with learning rate $\eta = 0.3$, these rows move from log-odds 0 to $0.257$, i.e. $p = \sigma(0.257) = 0.564$.

    Note how λ matters more here than for regression: the Hessians are at most 0.25 each, so even $\lambda=1$ is like adding four extra "unsure" rows to the leaf.

`min_child_weight` is a lower bound on $H_j$ for every child. For squared error $H_j$ is the row count, so it's a minimum leaf size. For log loss it's $\sum p(1-p)$, which shrinks as the model grows confident, so it stops XGBoost from carving out tiny leaves of rows it already classifies well.

## A tree by hand

Four students, one feature. Predict the package from CGPA, with $\lambda = 1$, $\gamma = 0$, `max_depth` = 2 and learning rate $\eta = 0.3$.

| Student | CGPA | Package $y$ |
|---|---|---|
| A | 5.0 | 10 |
| B | 6.5 | 13 |
| C | 7.8 | 14 |
| D | 9.1 | 16 |

**Step 0: starting prediction.** Use the mean, $\hat{y}^{(0)} = 13.25$. (XGBoost 2.0 and later estimate this `base_score` from the data automatically; older versions defaulted to 0.5.) The residuals are $r = (-3.25,\,-0.25,\,0.75,\,2.75)$. For squared error $h_i = 1$ for every row.

**Step 1: the root's similarity.** $\sum r = 0$, so $S_{\text{root}} = 0^2/(4+1) = 0$. The residuals cancel: a single leaf can't help anyone.

**Step 2: try every threshold** (midpoints between sorted CGPAs):

| Split | Left residuals | $S_L$ | Right residuals | $S_R$ | Gain $S_L + S_R - S_{\text{root}}$ |
|---|---|---|---|---|---|
| CGPA < 5.75 | −3.25 | $3.25^2/2 = 5.281$ | −0.25, 0.75, 2.75 | $3.25^2/4 = 2.641$ | **7.922** |
| CGPA < 7.15 | −3.25, −0.25 | $3.5^2/3 = 4.083$ | 0.75, 2.75 | $3.5^2/3 = 4.083$ | **8.167** |
| CGPA < 8.45 | −3.25, −0.25, 0.75 | $2.75^2/4 = 1.891$ | 2.75 | $2.75^2/2 = 3.781$ | **5.672** |

CGPA < 7.15 wins: it separates the two students the model over-predicts from the two it under-predicts.

@fig fxgb_example_splits | The three candidate root splits for the four students. CGPA < 7.15 has the largest gain because it puts the negative residuals on one side and the positive ones on the other.

**Step 3: go one level deeper.** The left child {A, B} has $S = 4.083$. Splitting it at 5.75 gives $\frac{3.25^2}{2} + \frac{0.25^2}{2} - 4.083 = 5.281 + 0.031 - 4.083 = 1.229 > 0$, so it splits. The right child {C, D} has $S = 4.083$; splitting it at 8.45 gives $\frac{0.75^2}{2} + \frac{2.75^2}{2} - 4.083 = 0.281 + 3.781 - 4.083 = -0.021 < 0$. **Negative gain**: with λ = 1, separating C from D makes the objective *worse*, so it stays a leaf. (With λ = 0 the gain would be $+2.0$ and it would split. λ is already doing its job.)

**Step 4: leaf outputs**, $w^* = \sum r/(n + \lambda)$:

- {A}: $-3.25/2 = -1.625$
- {B}: $-0.25/2 = -0.125$
- {C, D}: $3.5/3 = 1.167$

**Step 5: update the predictions** with $\eta = 0.3$:

| Student | Old $\hat{y}$ | Leaf $w^*$ | New $\hat{y} = 13.25 + 0.3w^*$ | New residual |
|---|---|---|---|---|
| A | 13.25 | −1.625 | 12.76 | −2.76 |
| B | 13.25 | −0.125 | 13.21 | −0.21 |
| C | 13.25 | 1.167 | 13.60 | 0.40 |
| D | 13.25 | 1.167 | 13.60 | 2.40 |

Every residual moved towards zero. Round 2 recomputes $g_i$ and $h_i$ from these new residuals and builds the next tree the same way.

@fig fxgb_example_tree | The finished first tree (γ = 0, left) and the same tree with γ = 2 (right). With γ = 2 the split at 5.75 (gain 1.23) is pruned and {A, B} becomes one leaf with output −1.167; the root split (gain 8.17) survives.

**Step 6: what γ does.** Set $\gamma = 2$. Pruning starts at the bottom: the split of {A, B} has gain 1.229 < 2, so it's removed and {A, B} becomes one leaf with output $-3.5/3 = -1.167$. Then the root split: gain 8.167 ≥ 2, keep it. With $\gamma = 10$, even the root would go, and the tree would be a single leaf with output $0/(4+1) = 0$: this round would change nothing. I ran this exact example through `xgboost` 3.4 (`tree_method="exact"`, `base_score=13.25`): it gives the same trees and the same predictions, 12.7625, 13.2125, 13.6 and 13.6.

## How XGBoost finds splits fast

### Exact greedy search

For one feature, sort the rows by that feature and sweep a threshold from left to right. Keep running totals $G_L, H_L$; the right side is just $G_R = G - G_L$ and $H_R = H - H_L$. Each threshold's gain then costs O(1), so one feature costs one sort plus one pass. Repeat for every feature and keep the best. This is Algorithm 1 of the paper.

@fig fxgb_scan | Exact greedy split finding: sort by the feature, sweep the threshold, and update the running sums G_L and H_L. The right-hand sums come free by subtraction.

### Approximate and histogram search

On millions of rows, even one sort per feature per node is slow. XGBoost's approximate algorithm proposes a few hundred candidate thresholds per feature from **weighted quantiles** (weighted by $h_i$, because rows with more curvature matter more in the objective) and only evaluates those. The modern default, `tree_method="hist"`, goes further: it buckets each feature into at most 256 bins once, then builds gradient histograms per node. A useful trick: a child's histogram equals its parent's minus its sibling's, so only the smaller child needs to be built from scratch.

### Missing values: learned default directions

Real tables have gaps. XGBoost's **sparsity-aware** split finding evaluates each split twice: once sending all rows with a missing value left, once sending them right, and keeps whichever direction gives the higher gain. That **default direction** is stored in the node, so at prediction time a missing value simply follows it. No imputation needed, and on sparse data (one-hot features, mostly zeros) the search only scans the non-missing entries, which the paper reports as about 50 times faster.

@fig fxgb_missing | Each split learns a default direction for missing values by trying both sides and keeping the one with the larger gain.

### Shrinkage and subsampling

Two more tricks borrowed from earlier boosting work:

- **Shrinkage:** every new tree's leaf outputs are multiplied by the learning rate $\eta$ (`learning_rate` / `eta`) before being added, as in Step 5 above. Smaller steps leave room for later trees and generalise better.
- **Row and column subsampling:** each tree (or level, or node) sees a random fraction of rows (`subsample`) and of features (`colsample_bytree`, `colsample_bylevel`, `colsample_bynode`), the random-forest idea from Chapter 16. It reduces overfitting and speeds training.

Beyond the maths, XGBoost was engineered for speed: column blocks stored in sorted, compressed form for parallel split finding, cache-aware access, out-of-core computation for data that doesn't fit in memory, and distributed training.

## Every hyperparameter is a term in a formula

Once you know the derivation, the hyperparameters stop being magic numbers:

| Hyperparameter | Where it acts | Raising it… |
|---|---|---|
| `reg_lambda` ($\lambda$) | denominator $H+\lambda$ of $w^*$ and of every similarity score | shrinks leaf outputs (most for small leaves); fewer, gentler corrections |
| `gamma` / `min_split_loss` ($\gamma$) | subtracted from every split's gain; bottom-up pruning | fewer splits; smaller trees |
| `reg_alpha` ($\alpha$) | L1 penalty $\alpha\sum\lvert w_j\rvert$: replaces $G$ by $G$ shrunk towards 0 by $\alpha$ (soft-thresholding) | sets leaves with small $\lvert G\rvert$ to exactly 0 |
| `min_child_weight` | lower bound on $H_j$ in each child | forbids tiny (or, for log loss, over-confident) leaves |
| `max_depth` | depth of each tree $f_t$ | more interactions between features; more variance |
| `learning_rate` ($\eta$) | multiplies $w^*$ before adding | slower learning; needs more trees; usually better generalisation |
| `n_estimators` ($K$) | number of trees in $\sum_k f_k$ | more capacity; use early stopping |
| `subsample`, `colsample_*` | which rows and features build each tree | below 1: more randomness, less overfitting |
| `scale_pos_weight` | multiplies $g_i, h_i$ of positive rows | counteracts class imbalance |
| `max_delta_step` | caps $\lvert w^*\rvert$ | stabilises log loss when $H$ is tiny (extreme imbalance) |

@fig fxgb_knobs | Where each hyperparameter enters the two formulas that build every XGBoost tree.

!!! intuition "Two regularisers, two jobs"
    $\lambda$ acts on **leaf values**: it lets a split happen but makes its corrections timid. $\gamma$ acts on **tree structure**: it stops a split from happening at all unless it earns its keep. If your trees are deep and noisy, raise $\gamma$ (or lower `max_depth`); if the trees are reasonable but each one overcorrects, raise $\lambda$ or lower $\eta$.

## XGBoost from scratch

The whole algorithm for regression fits in about 40 lines of NumPy. It uses exactly the formulas above: $g_i = \hat{y}_i - y_i$, $h_i = 1$, prefix sums for the threshold sweep, the un-halved gain with bottom-up γ pruning, and shrinkage.

#### Code: XGBoost regression from scratch

```python
import numpy as np

def score(G, H, lam):                     # similarity score  G² / (H + λ)
    return G * G / (H + lam)

def build(X, g, h, depth, P):
    G, H = g.sum(), h.sum()
    leaf = {"w": -G / (H + P["lam"])}     # optimal leaf weight  −G / (H + λ)
    if depth == P["max_depth"] or len(g) < 2:
        return leaf
    best_gain, best = 1e-12, None
    for f in range(X.shape[1]):           # exact greedy: every feature, every threshold
        o = np.argsort(X[:, f]); x, gs, hs = X[o, f], g[o], h[o]
        GL, HL = np.cumsum(gs)[:-1], np.cumsum(hs)[:-1]       # running sums
        gain = (score(GL, HL, P["lam"]) + score(G - GL, H - HL, P["lam"])
                - score(G, H, P["lam"]))
        ok = (x[1:] > x[:-1]) & (HL >= P["mcw"]) & (H - HL >= P["mcw"])
        gain = np.where(ok, gain, -np.inf); k = int(np.argmax(gain))
        if gain[k] > best_gain:
            best_gain, best = gain[k], (f, (x[k] + x[k + 1]) / 2)
    if best is None:
        return leaf
    f, thr = best; m = X[:, f] < thr
    L = build(X[m], g[m], h[m], depth + 1, P)
    R = build(X[~m], g[~m], h[~m], depth + 1, P)
    if "w" in L and "w" in R and best_gain < P["gamma"]:
        return leaf                       # γ-pruning, bottom-up
    return {"f": f, "thr": thr, "L": L, "R": R}

def tree_predict(t, x):
    while "w" not in t:
        t = t["L"] if x[t["f"]] < t["thr"] else t["R"]
    return t["w"]

def fit(X, y, n_trees=50, eta=0.3, max_depth=3, lam=1.0, gamma=0.0, mcw=1.0):
    P = dict(max_depth=max_depth, lam=lam, gamma=gamma, mcw=mcw)
    base, trees = y.mean(), []
    pred = np.full(len(y), base)
    for _ in range(n_trees):
        g, h = pred - y, np.ones_like(y)  # squared error: g = ŷ − y, h = 1
        t = build(X, g, h, 0, P); trees.append(t)
        pred = pred + eta * np.array([tree_predict(t, x) for x in X])
    return base, eta, trees

def predict(model, X):
    base, eta, trees = model
    return base + eta * np.array([sum(tree_predict(t, x) for t in trees) for x in X])
```

#### Code: check it against the real library

```python
import xgboost as xgb
rng = np.random.default_rng(0)
X = rng.uniform(0, 10, (300, 3))
y = np.sin(X[:, 0]) + 0.3 * X[:, 1] + rng.normal(0, 0.2, 300)

mine = fit(X, y, n_trees=50, eta=0.3, max_depth=3, lam=1.0, gamma=2.0)
ref = xgb.XGBRegressor(n_estimators=50, learning_rate=0.3, max_depth=3,
                       reg_lambda=1.0, gamma=2.0, tree_method="exact",
                       base_score=y.mean()).fit(X, y)
print(np.abs(predict(mine, X) - ref.predict(X)).max())   # about 7e-7
```

The two agree to within float32 rounding: the derivation above *is* the algorithm. To handle classification, change two lines: compute $p = \sigma(\text{pred})$, use $g = p - y$ and $h = p(1-p)$, and start from the log-odds of the positive rate.

#### Code: XGBoost in practice

```python
import xgboost as xgb
clf = xgb.XGBClassifier(
    n_estimators=2000, learning_rate=0.05,    # small η, many trees ...
    early_stopping_rounds=50,                 # ... and stop when validation stalls
    max_depth=6, min_child_weight=1,          # tree structure
    reg_lambda=1.0, gamma=0.0, reg_alpha=0.0, # the Ω(f) terms
    subsample=0.8, colsample_bytree=0.8,      # randomness
    tree_method="hist", eval_metric="logloss")
clf.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
print(clf.best_iteration)
```

!!! pitfall "Things that bite in practice"
    - **Don't tune `n_estimators` by hand**: set it high and use early stopping on a validation set (Chapter 16's tuning recipe applies unchanged).
    - **Feature importance has several definitions** (`weight` = number of splits, `gain` = average gain, `cover` = average $H$). They can disagree a lot; SHAP values (Chapter 6) are more reliable.
    - **Trees can't extrapolate**: predictions are sums of leaf values, so a regression target outside the training range will never be predicted.
    - **Categorical features**: one-hot encode, or use `enable_categorical=True` with a pandas `category` dtype (supported with the `hist` method).

!!! fun "The most cautious student in class"
    Plain gradient boosting is the student who sees the answer key, notices they were off by 3 marks, and immediately writes "+3" everywhere. XGBoost looks at the same answer key and says: "This leaf only has two students in it, so I'll only trust it a bit (λ). This split barely helps, so it isn't worth the ink (γ). And I'll only write down 30% of the correction today (η), because I'll see the answer key again tomorrow." It is exhausting to sit next to. It also tops the leaderboard.

!!! summary
    - XGBoost = gradient boosting with a **regularised objective** $\sum_i l(y_i,\hat{y}_i) + \sum_k\big(\gamma T + \tfrac12\lambda\lVert\mathbf{w}\rVert^2\big)$, optimised one tree at a time: $\mathcal{L}^{(t)} = \sum_i l\big(y_i,\hat{y}_i^{(t-1)}+f_t(\mathbf{x}_i)\big)+\Omega(f_t)$.
    - A **second-order Taylor expansion** with $g_i = \partial l/\partial\hat{y}$ and $h_i = \partial^2 l/\partial\hat{y}^2$ turns this into $\sum_i[g_if_t(\mathbf{x}_i)+\frac12h_if_t^2(\mathbf{x}_i)]+\Omega(f_t)$ (a Newton step).
    - Grouping rows by leaf gives $\sum_j[G_jw_j+\frac12(H_j+\lambda)w_j^2]+\gamma T$, so each leaf's **optimal output** is $w_j^* = -G_j/(H_j+\lambda)$ and the structure score is $-\frac12\sum_j G_j^2/(H_j+\lambda)+\gamma T$.
    - **Similarity** $= G^2/(H+\lambda)$; **gain** $= \frac12(S_L+S_R-S_P)-\gamma$ (the library compares $S_L+S_R-S_P$ with $\gamma$); splits are grown to `max_depth` then **pruned bottom-up**.
    - **Squared error:** $g=-r$, $h=1$ → output = Σ residuals / (n + λ). **Log loss:** $g=p-y$, $h=p(1-p)$ → output = Σ(y − p) / (Σ p(1 − p) + λ), in log-odds.
    - Speed: sorted sweeps with running sums, weighted-quantile and **histogram** methods, **sparsity-aware default directions** for missing values, shrinkage and subsampling.
    - Every hyperparameter maps to a term: λ, α and `max_delta_step` act on leaf values; γ, `min_child_weight` and `max_depth` on structure; η, subsampling and early stopping on the boosting process.

!!! check
    1. Why does $\mathcal{L}^{(t)}$ contain $\Omega(f_t)$ but not $\Omega(f_1),\dots,\Omega(f_{t-1})$? <span class="ans">Answer: earlier trees are fixed, so their penalties are constants that don't affect the minimisation over f_t.</span>
    2. A regression leaf holds residuals 2, 3 and 4 with λ = 3. What is its output and its similarity score? <span class="ans">Answer: output 9/(3 + 3) = 1.5; similarity 81/6 = 13.5.</span>
    3. Why can't we just run gradient descent on the tree itself? <span class="ans">Answer: a tree is a piecewise-constant function of discrete choices (features, thresholds), so the loss isn't differentiable with respect to its structure; XGBoost instead optimises a quadratic approximation for each candidate structure.</span>
    4. For log loss, a row has p = 0.9 and y = 1. What are g and h? <span class="ans">Answer: g = 0.9 − 1 = −0.1; h = 0.9 × 0.1 = 0.09.</span>
    5. Parent S = 4, children S_L = 3.5 and S_R = 1.2, γ = 1. Does the library keep this split (if both children are leaves)? <span class="ans">Answer: S_L + S_R − S_P = 0.7 < 1, so it is pruned.</span>
    6. In the four-student example, why didn't {C, D} split when λ = 1? <span class="ans">Answer: the gain was −0.021: the λ in each child's denominator penalises one-row leaves enough that separating C from D made the objective worse.</span>
    7. Which hyperparameter would you raise if a model on very imbalanced data produces huge leaf values? <span class="ans">Answer: max_delta_step (or min_child_weight / reg_lambda), because tiny Hessians p(1 − p) make −G/(H + λ) explode.</span>
    8. How does XGBoost handle a missing value at prediction time? <span class="ans">Answer: it follows the default direction learned for that split during training (whichever side gave the higher gain).</span>

!!! interview
    - *"Derive XGBoost's leaf weight and split gain."* Additive training objective; second-order Taylor expansion with g and h; drop constants; regroup by leaf instance sets; differentiate each leaf's quadratic: $w^* = -G/(H+\lambda)$; substitute back to get $-\frac12 G^2/(H+\lambda)$; gain = ½[left + right − parent] − γ.
    - *"How is XGBoost different from classic gradient boosting?"* Regularised objective (γT + ½λ‖w‖²); second-order (Newton) steps instead of first-order; closed-form leaf values; gain-based splits with pruning; sparsity-aware splits; weighted quantile sketch and histograms; column subsampling; systems engineering for speed.
    - *"What do gamma and lambda do?"* γ is a minimum gain per split (controls structure); λ shrinks leaf outputs via the H + λ denominator (controls values), hitting small leaves hardest.
    - *"Why is h = p(1 − p) for classification, and why does it matter?"* Second derivative of log loss in log-odds; confident rows contribute little curvature, which is why `min_child_weight` and `max_delta_step` exist.
    - *"XGBoost vs LightGBM vs CatBoost?"* Level-wise vs leaf-wise growth; histogram tricks (GOSS, EFB); ordered target statistics for categoricals; all share this second-order objective.
    - *"Your XGBoost model overfits. What do you change?"* Lower `max_depth`; raise `min_child_weight`, γ, λ; subsample rows and columns; lower η with early stopping.

!!! source
    Based on the author's handwritten notes on the mathematics of XGBoost (ordinary versus XGBoost trees, the additive model with the CGPA/IQ/package example, the regularised objective, the Taylor expansion, regrouping by leaf, the optimal output for regression and classification, and the similarity-score and gain derivation); Chen and Guestrin, *XGBoost: A Scalable Tree Boosting System* (KDD 2016; arXiv:1603.02754): the regularised objective (Section 2.1), gradient tree boosting with the second-order approximation and equations (2)–(7) (Section 2.2), shrinkage and column subsampling (Section 2.3), exact greedy, approximate and weighted-quantile split finding (Section 3, Algorithms 1–2), sparsity-aware split finding (Algorithm 3) and the systems design (Section 4); the XGBoost documentation (*Introduction to Boosted Trees*, parameter reference); and CampusX *100 Days of ML* (XGBoost series). The from-scratch implementation and the worked example were checked against `xgboost` 3.4.
