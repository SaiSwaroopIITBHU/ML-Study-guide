---
title: Decision Trees
short: Decision Trees
subtitle: Twenty questions, played by an algorithm
quip: "A decision tree is a flowchart that learned to write itself. It's also the only model I've met that can explain itself to your manager in under a minute."
learn: Read a decision tree and trace a prediction | Compute Gini impurity, entropy and information gain, and evaluate a split by hand | Explain the greedy CART algorithm and its complexity | Regularise trees with depth, leaf-size limits and cost-complexity pruning | Build regression trees and understand piecewise-constant predictions | Recognise trees' instability and axis-alignment, the weaknesses that ensembles fix
mood: happy
---

## Learning by asking questions

You've played *twenty questions*: "Does it have feathers?" "Can it fly?" Each answer narrows the possibilities until you can name the animal. A **decision tree** works exactly like this. Starting at the **root**, each internal **node** asks a yes/no question about one feature ("is petal length ≤ 2.45 cm?"), and you follow the branch matching the answer until you reach a **leaf**, which holds the prediction.

@fig f15_twenty_q | A hand-made decision tree for guessing an animal. Machine learning builds trees like this automatically, choosing the questions from data.

Decision trees are versatile (classification, regression, multioutput), need very little data preparation (**no feature scaling or centring**), handle numerical and categorical features, and are **white-box models**: you can read and explain every decision. They are also the building blocks of random forests and gradient boosting (Chapter 16), among the most powerful models for tabular data.

## A tree on the iris data

```python
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier, export_graphviz, plot_tree

iris = load_iris(as_frame=True)
X = iris.data[["petal length (cm)", "petal width (cm)"]].values
y = iris.target
tree_clf = DecisionTreeClassifier(max_depth=2, random_state=42).fit(X, y)
plot_tree(tree_clf, feature_names=["petal length", "petal width"],
          class_names=iris.target_names, filled=True)
```

@fig f15_iris_tree | The trained tree. Each node shows its question, impurity, number of training samples, and how many of each class reached it.

To classify a flower, start at the root: is petal length ≤ 2.45 cm? If yes, go left: it's a pure leaf of 50 setosas, so predict *setosa*. If not, ask about petal width: ≤ 1.75 cm predicts *versicolor*, otherwise *virginica*. Each node reports:

- **samples:** how many training instances reached it;
- **value:** how many of each class;
- **gini:** its impurity (0 means all instances belong to one class).

Geometrically, each question is a cut perpendicular to one axis, so the tree splits feature space into rectangular boxes, each with its own prediction.

@fig f15_iris_regions | The tree's decision boundaries. The root's split is the thick line; depth-1 splits are dashed; a deeper tree would add the dotted splits.

**Estimating probabilities.** A tree estimates class probabilities as the class fractions in the leaf. A flower with petals 5 cm long and 1.5 cm wide lands in the leaf with value [0, 49, 5], so it predicts versicolor with probability 49/54 ≈ 0.91. Every instance in the same leaf gets the same probabilities.

## Measuring impurity

To choose questions, the algorithm needs a measure of how "mixed" a node is. With $p_{i,k}$ the fraction of class $k$ among the training instances in node $i$:

**Gini impurity:**
$$G_i = 1-\sum_{k=1}^{K}p_{i,k}^2 .$$
It's the probability of mislabelling a random instance from the node if you labelled it randomly according to the node's class distribution. The depth-1 left node above has $G = 1-(0/54)^2-(49/54)^2-(5/54)^2\approx0.168$.

**Entropy** (from Chapter 2):
$$H_i = -\sum_{k:\,p_{i,k}\neq0}p_{i,k}\log_2p_{i,k}.$$

@fig f15_impurity | For two classes, Gini and entropy have similar shapes: zero for a pure node, highest at 50/50.

The reduction in entropy produced by a split is called **information gain**:

$$\text{IG} = H(\text{parent}) - \sum_{\text{children } c}\frac{m_c}{m_{\text{parent}}}H(c).$$

**Gini or entropy?** Most of the time it makes little difference and they produce similar trees. Gini is slightly faster to compute (no logarithm), so it's scikit-learn's default. Gini tends to isolate the most frequent class in its own branch; entropy tends to produce slightly more balanced trees.

## The CART training algorithm

scikit-learn uses the **Classification And Regression Tree (CART)** algorithm, which builds **binary** trees (every split has exactly two children). It works greedily, top-down:

1. For every feature $k$ and every candidate threshold $t_k$ (midpoints between sorted unique values), split the node's instances into left ($x_k\le t_k$) and right.
2. Score each split with the **weighted impurity of the children**:
$$J(k,t_k) = \frac{m_{\text{left}}}{m}G_{\text{left}} + \frac{m_{\text{right}}}{m}G_{\text{right}}.$$
3. Choose the $(k, t_k)$ with the lowest $J$, split, and recurse on each child.
4. Stop when a node is pure, or when a stopping rule (depth, minimum samples…) is hit.

!!! example "Scoring two candidate splits"
    A node has 10 positives and 10 negatives (Gini 0.5). Split A produces children with 8/2 and 2/8 (Gini 0.32 each, weighted average 0.32). Split B peels off a single negative: children 10/9 (Gini 0.499) and 0/1 (Gini 0), weighted 0.95 × 0.499 + 0.05 × 0 = 0.474. Split A lowers impurity much more, so CART picks it.

@fig f15_split_example | Weighted Gini impurity for two candidate splits.

CART is **greedy**: it picks the best split now without considering whether a worse split now would enable much better splits later. Finding the truly optimal tree is NP-complete, so a greedy "reasonably good" solution is the practical choice. Older algorithms such as **ID3** and **C4.5** (by Ross Quinlan) used entropy and allowed nodes with more than two children; C4.5 also handled missing values and pruning.

**Complexity.** Prediction only walks one root-to-leaf path: about $O(\log_2 m)$ nodes for a balanced tree, independent of the number of features, so trees predict very fast. Training compares all features at every node: roughly $O(n\,m\log_2 m)$.

## Regularisation: stopping the tree from memorising

Decision trees make almost no assumptions about the data (they are **non-parametric**: the number of parameters isn't fixed in advance). Left unconstrained, a tree keeps splitting until every leaf is pure, which means memorising the training data, noise and all.

@fig f15_regularize | Left: an unrestricted tree carves out tiny regions around individual noisy points. Right: requiring at least five samples per leaf gives a simpler, more general boundary.

Hyperparameters that restrict the tree's shape (increase `min_*`, decrease `max_*` to regularise more):

| Hyperparameter | Effect |
|---|---|
| `max_depth` | maximum number of levels |
| `min_samples_split` | minimum samples a node needs before it can be split |
| `min_samples_leaf` | minimum samples every leaf must have |
| `min_weight_fraction_leaf` | same, as a fraction of total (weighted) samples |
| `max_leaf_nodes` | maximum number of leaves (best-first growth) |
| `max_features` | number of features considered at each split (adds randomness) |
| `min_impurity_decrease` | only split if impurity drops by at least this much |

### Pruning

An alternative is to grow the full tree and then **prune** it back. Classic statistical pruning removes a node's children if a chi-squared test says the split isn't significant. scikit-learn implements **minimal cost-complexity pruning**: for a tree $T$ with $|T|$ leaves, minimise

$$R_\alpha(T) = R(T) + \alpha\,|T|,$$

where $R(T)$ is the total training impurity of the leaves. Larger $\alpha$ (`ccp_alpha`) penalises leaves more and prunes more. Pick $\alpha$ by cross-validation.

@fig f15_ccp | As pruning strength grows, training accuracy falls, while test accuracy first rises (less overfitting) then falls (underfitting).

```python
path = DecisionTreeClassifier().cost_complexity_pruning_path(X_train, y_train)
# try each path.ccp_alphas[i] with cross-validation, keep the best
pruned = DecisionTreeClassifier(ccp_alpha=0.01, random_state=42).fit(X_train, y_train)
```

## Regression trees

Trees can predict numbers too. A **regression tree** has the same structure, but each leaf predicts the **average target value** of its training instances, and splits minimise the weighted **MSE** of the children instead of their impurity:

$$J(k,t_k) = \frac{m_{\text{left}}}{m}\text{MSE}_{\text{left}} + \frac{m_{\text{right}}}{m}\text{MSE}_{\text{right}}, \qquad \text{MSE}_{\text{node}} = \frac{1}{m_{\text{node}}}\sum_{i\in\text{node}}(\hat{y}_{\text{node}}-y^{(i)})^2.$$

The prediction is a **piecewise-constant** (staircase) function. Deeper trees have more steps.

@fig f15_regression_tree | Regression trees on a noisy parabola. Depth 2 gives four steps; depth 3 gives eight; an unrestricted tree fits every noisy point.

Two practical consequences: regression trees **cannot extrapolate** (beyond the training range they predict the value of the last leaf), and they are just as prone to overfitting as classification trees.

```python
from sklearn.tree import DecisionTreeRegressor
tree_reg = DecisionTreeRegressor(max_depth=3, min_samples_leaf=10, random_state=42)
```

## Weaknesses: orientation and instability

**Axis-aligned splits.** Every split is perpendicular to a feature axis. A boundary that is diagonal in feature space must be approximated by a staircase of many splits, which generalises poorly. Rotating the data (or scaling then applying PCA, Chapter 17) can help when the important directions aren't aligned with the features.

@fig f15_rotation | The same separable data, original and rotated by 45°. The rotated version needs many splits.

**High variance.** Small changes in the training data, or even in the random seed (when `max_features` is used), can produce very different trees, because one different early split changes everything below it. This instability is the tree's biggest weakness, and it's exactly what **random forests** fix by averaging many trees (Chapter 16).

@fig f15_instability | Two depth-3 trees trained on different random 80% subsets of the same data draw noticeably different boundaries.

## Feature importance

A tree can tell you which features it used most. A feature's **importance** is the total (weighted) impurity reduction from all splits on that feature, normalised to sum to 1 (`tree.feature_importances_`). It's a useful quick look but biased towards continuous and high-cardinality features; prefer permutation importance for decisions (Chapter 6).

## Pros and cons

| Pros | Cons |
|---|---|
| Easy to understand, visualise and explain | Overfit easily without regularisation |
| No scaling needed; handles mixed feature types | Unstable: high variance |
| Fast predictions; captures interactions and non-linearity | Axis-aligned, staircase boundaries |
| Gives feature importances | Greedy, so not globally optimal |
| Building block for the best tabular models | Regression trees can't extrapolate |

!!! fun "The tree that knows you too well"
    Unregularised tree, explaining why it approved your loan: "Applicant's income > ₹8L, age between 31.5 and 31.6, lives on a street whose name starts with 'K', and applied on a Tuesday after 3:14 pm." That's not a rule, that's a horoscope.

!!! summary
    - A decision tree asks a sequence of yes/no questions about features; leaves hold predictions (class fractions or mean values).
    - Splits are chosen to reduce **impurity**: **Gini** $1-\sum p_k^2$ or **entropy**; the drop in entropy is **information gain**.
    - **CART** greedily picks the (feature, threshold) minimising weighted child impurity (or MSE for regression); binary splits; prediction is $O(\log m)$.
    - Regularise with **max_depth, min_samples_leaf, max_leaf_nodes**, etc., or **cost-complexity pruning** (`ccp_alpha`).
    - **Regression trees** give piecewise-constant predictions and can't extrapolate.
    - Weaknesses: **axis-aligned** boundaries and **high variance**; ensembles fix the latter.

!!! check
    1. Compute the Gini impurity of a node with 3 cats and 1 dog. <span class="ans">Answer: 1 − (0.75² + 0.25²) = 0.375.</span>
    2. Do decision trees need feature scaling? <span class="ans">Answer: no; thresholds on a feature are unaffected by monotonic rescaling.</span>
    3. Your tree has 100% training accuracy and 70% validation accuracy. Name three fixes. <span class="ans">Answer: limit max_depth, increase min_samples_leaf, prune with ccp_alpha (or use a random forest).</span>
    4. What does a regression tree predict for inputs beyond the training range? <span class="ans">Answer: the constant value of the nearest edge leaf; it cannot extrapolate.</span>
    5. Approximately how deep is a balanced tree trained to purity on 1 million instances? <span class="ans">Answer: about log₂(10⁶) ≈ 20.</span>

!!! interview
    - *"How does a decision tree decide where to split?"* Try all features and thresholds, minimise weighted Gini/entropy (or MSE).
    - *"Gini vs entropy?"* Similar results; Gini is faster; entropy slightly more balanced trees.
    - *"Why do trees overfit and how do you prevent it?"* Non-parametric, grow until pure; restrict depth/leaf size, prune, or ensemble.

!!! source
    Based on Géron Chapter 6 (training and visualising a decision tree, making predictions, estimating class probabilities, CART, computational complexity, Gini vs entropy, regularisation hyperparameters, regression, instability); CampusX *100 Days of ML* (decision tree series: entropy, Gini, information gain, hyperparameters, regression trees, visualisation with dtreeviz); and Stanford CS229 Lecture 10 (decision trees, cross-entropy splitting criteria, regression trees).
