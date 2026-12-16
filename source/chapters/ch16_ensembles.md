---
title: Ensemble Learning, Random Forests and Boosting
short: Ensembles
subtitle: Many mediocre models, one excellent prediction
quip: "One decision tree is a wobbly guess. Five hundred decision trees are a democracy. A thousand boosted trees are a Kaggle leaderboard."
learn: Explain why ensembles work (the wisdom of crowds) and when they help | Build hard- and soft-voting ensembles | Use bagging, pasting, out-of-bag evaluation and random subspaces | Train random forests and extra-trees, derive why adding trees eventually stops helping, and read their feature importances | Explain AdaBoost and gradient boosting step by step, including learning rate and early stopping | Use XGBoost, LightGBM, CatBoost and stacking, and compare bagging with boosting
mood: wow
---

## The wisdom of the crowd

Ask a complex question to thousands of random people and aggregate their answers: the aggregate is often better than an expert's. In the same way, aggregating the predictions of a group of models (an **ensemble**) often beats the best individual model. An ensemble method is how you build and combine them.

Why does it work? Imagine a slightly biased coin with 51% chance of heads. After 10 tosses, getting a majority of heads is barely more likely than not. After 10,000 tosses, the probability of a heads majority is about 97%: the **law of large numbers** makes the ratio converge to 51%.

@fig f16_coins | As the number of tosses grows, every series converges to 51% heads, so the majority is almost always heads.

Now picture 1,000 classifiers each correct only 51% of the time. If their errors were *independent*, a majority vote would be right about 75% of the time. The catch is independence: models trained on the same data make correlated errors. Ensembles work best when the models are **as diverse as possible**: different algorithms, different training subsets, different features, or different random seeds.

## Voting classifiers

The simplest ensemble trains several different models and lets them vote.

- **Hard voting:** each model predicts a class; the majority wins.
- **Soft voting:** each model outputs class probabilities; average them and pick the highest. Soft voting usually performs better because it gives more weight to confident votes. All models must be able to estimate probabilities.

@fig f16_voting | A voting ensemble of four diverse classifiers.

```python
from sklearn.ensemble import VotingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

voting_clf = VotingClassifier(
    estimators=[("lr", LogisticRegression(random_state=42)),
                ("rf", RandomForestClassifier(random_state=42)),
                ("svc", SVC(probability=True, random_state=42))],
    voting="soft")
voting_clf.fit(X_train, y_train)
```

On the half-moons dataset, Géron's example shows each model scoring 0.86–0.90 alone and the soft-voting ensemble 0.92.

## Bagging and pasting

Instead of different algorithms, use **one algorithm trained on different random subsets** of the training data.

- **Bagging** (bootstrap aggregating, Leo Breiman 1996) samples **with replacement**: each subset (a *bootstrap sample*) has the same size as the training set but contains some instances several times and leaves others out.
- **Pasting** samples **without replacement**.

Each model sees a slightly different dataset, so its errors differ. The ensemble aggregates them: the **statistical mode** (most frequent class) for classification, the **average** for regression. Each individual predictor has higher bias than one trained on all the data, but aggregation reduces **both bias and variance**, and in practice the ensemble has similar bias and much lower variance than a single model. Training and prediction parallelise across CPU cores.

@fig f16_bagging | Bagging: train the same algorithm on many bootstrap samples and aggregate.

@fig f16_tree_vs_bag | A single tree overfits; 500 bagged trees produce a smoother boundary that generalises better.

```python
from sklearn.ensemble import BaggingClassifier
from sklearn.tree import DecisionTreeClassifier
bag_clf = BaggingClassifier(DecisionTreeClassifier(), n_estimators=500,
                            max_samples=100, bootstrap=True, n_jobs=-1, random_state=42)
```

Bagging's extra diversity makes it usually better than pasting, which is why it's more popular.

### Out-of-bag evaluation

A bootstrap sample of size $m$ drawn from $m$ instances contains each instance with probability $1-(1-1/m)^m\to1-1/e\approx63.2\%$. So each predictor never sees about **37%** of the training instances, its **out-of-bag (OOB)** instances. Evaluate each predictor on its OOB instances and average: you get a free validation score without setting aside a validation set.

@fig f16_oob | The fraction of distinct instances in a bootstrap sample approaches 63.2% for large datasets.

```python
bag_clf = BaggingClassifier(DecisionTreeClassifier(), n_estimators=500,
                            oob_score=True, n_jobs=-1, random_state=42).fit(X_train, y_train)
bag_clf.oob_score_                  # ~0.896, close to the test accuracy
bag_clf.oob_decision_function_      # OOB class probabilities per training instance
```

### Random patches and random subspaces

You can also sample **features**: each predictor trains on a random subset of the input features (`max_features`, `bootstrap_features`). Sampling both instances and features is the **random patches** method; keeping all instances but sampling features is **random subspaces**. Feature sampling adds diversity, trading a bit more bias for lower variance, and is especially useful with high-dimensional data such as images.

## Random forests

A **random forest** is a bagging ensemble of decision trees with one extra twist: when growing each tree, **at every split the algorithm only considers a random subset of the features** (by default $\sqrt{n}$ for classification). This makes trees more different from one another, decorrelating their errors, which lowers the ensemble's variance further.

@fig f16_rf_diagram | A random forest: bootstrap samples plus random feature subsets at every split.

```python
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
rnd_clf = RandomForestClassifier(n_estimators=500, max_leaf_nodes=16,
                                 n_jobs=-1, random_state=42).fit(X_train, y_train)
```

Key hyperparameters: `n_estimators` (more is better until it plateaus; costs time), `max_features` (smaller = more diversity), and the usual tree controls (`max_depth`, `min_samples_leaf`, `max_leaf_nodes`). Random forests are robust, hard to overfit by adding trees, need little tuning, handle mixed feature types and work out of the box. They're a superb first model for any tabular problem.

### Why more trees stop helping: the variance of a forest

"More trees is better until it plateaus" is a claim you can actually derive. Suppose the forest has $N$ trees $T_1,\dots,T_N$ and predicts their average

$$\bar{T} = \frac{1}{N}\sum_{i=1}^{N}T_i.$$

Make two simple assumptions about the trees' predictions at some input $\mathbf{x}$: each tree has the same variance, $\operatorname{Var}(T_i) = \sigma^2$, and every pair of different trees has the same correlation, $\operatorname{Corr}(T_i,T_j)=\rho$ for $i\neq j$, so $\operatorname{Cov}(T_i,T_j) = \rho\sigma^2$.

**Step 1: pull the $\frac1N$ out.** Variance scales with the square of a constant:
$$\operatorname{Var}(\bar T) = \frac{1}{N^2}\operatorname{Var}\Big(\sum_i T_i\Big).$$

**Step 2: variance of a sum.** It is the sum of the variances plus every pairwise covariance (twice, once for each order):
$$\operatorname{Var}\Big(\sum_i T_i\Big) = \sum_i\operatorname{Var}(T_i) + 2\sum_{i<j}\operatorname{Cov}(T_i,T_j).$$

**Step 3: count.** There are $N$ variance terms, each $\sigma^2$, and $\binom{N}{2} = \frac{N(N-1)}{2}$ pairs, each with covariance $\rho\sigma^2$:
$$\operatorname{Var}\Big(\sum_i T_i\Big) = N\sigma^2 + N(N-1)\rho\sigma^2.$$

**Step 4: divide by $N^2$ and tidy up.** Write $N\sigma^2 + N(N-1)\rho\sigma^2 = N^2\rho\sigma^2 + N(1-\rho)\sigma^2$, so
$$\boxed{\;\operatorname{Var}(\bar T) = \rho\,\sigma^2 + \frac{1-\rho}{N}\,\sigma^2\;}$$

The formula splits the forest's variance into two parts that behave very differently:

- $\frac{1-\rho}{N}\sigma^2$ is the part that **averaging removes**. It shrinks like $1/N$, so the first few dozen trees buy a lot and later trees buy less and less.
- $\rho\sigma^2$ is a **floor** that no number of trees can remove: $\lim_{N\to\infty}\operatorname{Var}(\bar T) = \rho\sigma^2$.

Two sanity checks. Independent trees ($\rho=0$): the variance is $\sigma^2/N\to0$, the textbook result for averaging independent estimates. Perfectly correlated trees ($\rho=1$): the variance is $\sigma^2$ whatever $N$ is, because a thousand identical trees are still one tree.

@fig f16_rf_variance | The forest's variance against the number of trees, for three correlations (σ² = 1). Every curve drops fast and then flattens onto its floor ρσ². Lowering ρ lowers the floor; adding trees only gets you closer to it.

!!! example "Putting numbers in"
    Take $\sigma^2 = 1$ and $\rho = 0.3$:

    | Trees $N$ | $\rho\sigma^2$ | $\frac{1-\rho}{N}\sigma^2$ | $\operatorname{Var}(\bar T)$ |
    |---|---|---|---|
    | 1 | 0.30 | 0.70 | 1.000 |
    | 10 | 0.30 | 0.07 | 0.370 |
    | 100 | 0.30 | 0.007 | 0.307 |
    | 500 | 0.30 | 0.0014 | 0.301 |

    Going from 1 to 10 trees cuts the variance by 63%. Going from 100 to 500 trees costs five times the compute and cuts it by another 2%. Halving the correlation to $\rho = 0.15$ with 100 trees would give $0.15 + 0.0085 = 0.159$: far better than any number of trees at $\rho=0.3$.

**What this means in practice:**

- **Adding trees helps a lot at first, then hardly at all.** Compute grows linearly with $N$; the gain does not. Pick $N$ where the out-of-bag or validation score flattens, not "as many as possible".
- **After that, attack $\rho$, not $N$.** The random forest's whole design is a set of tools for lowering the correlation between trees: **bootstrap sampling** (each tree sees different rows), **random feature selection** at every split (`max_features`; smaller means less correlated trees) and generally **more diverse trees** (extra-trees' random thresholds go further still).
- **There is a trade-off.** Making each tree more random usually raises its own variance $\sigma^2$ (and a little bias). The best `max_features` balances a lower $\rho$ against a higher $\sigma^2$, which is why it should be **tuned**, not guessed.
- **Averaging does nothing for bias.** The average of many biased trees is still biased. Forests reduce variance; boosting (below) is the tool that reduces bias.

!!! intuition "Asking friends who read the same newspaper"
    Averaging opinions helps only if the opinions differ in their mistakes. Ask ten friends who all read the same wrong news article and you get the same wrong answer, just more confidently. That shared article is $\rho$. A random forest hands each tree a different newspaper (its bootstrap rows) and lets it read only some of the pages (a random subset of features) at each decision.

### Extra-trees

**Extremely randomised trees** (`ExtraTreesClassifier`) go further: at each node, instead of searching for the best threshold for each candidate feature, they draw **random thresholds** and pick the best of those. Even more diversity (more bias, less variance), and much faster training because finding the best threshold is the most expensive part of growing a tree. It's hard to know in advance which is better; try both with cross-validation.

### Feature importance

Random forests give a handy measure of feature importance: the average impurity decrease from splits on each feature, weighted by the number of samples at each node and averaged over all trees.

@fig f16_rf_importance | Pixel importances from a random forest trained on handwritten digits: the centre of the image matters, the borders don't.

```python
for name, score in zip(iris.data.columns, rnd_clf.feature_importances_):
    print(name, round(score, 2))   # petal length 0.44, petal width 0.42, sepal ...
```

## Boosting

**Boosting** combines several **weak learners** (models only slightly better than random guessing) into a strong learner by training them **sequentially**, each trying to correct its predecessors. Unlike bagging, boosting can't be parallelised across models, since each depends on the previous one.

### AdaBoost

**AdaBoost** (Adaptive Boosting, Freund and Schapire 1996) makes each new predictor focus on the training instances the previous ones got wrong, by increasing their weights.

1. Start with equal weights $w^{(i)} = 1/m$.
2. Train predictor $j$ on the weighted data and compute its weighted error rate
$$r_j = \frac{\sum_{\hat{y}_j^{(i)}\neq y^{(i)}}w^{(i)}}{\sum_i w^{(i)}}.$$
3. Give the predictor a weight (its "say" in the final vote)
$$\alpha_j = \eta\log\frac{1-r_j}{r_j}.$$
Accurate predictors get large $\alpha$; a random guesser ($r=0.5$) gets 0; a worse-than-random one gets a negative weight.
4. Boost the misclassified instances: $w^{(i)}\leftarrow w^{(i)}\exp(\alpha_j)$ if misclassified, then normalise all weights to sum to 1.
5. Repeat until the desired number of predictors, or a perfect predictor is found.

To predict, each predictor votes with weight $\alpha_j$ and the class with the largest weighted vote wins.

@fig f16_adaboost_steps | AdaBoost in action. Dot size shows instance weight: points the previous predictors got wrong grow, and the next predictor bends towards them.

```python
from sklearn.ensemble import AdaBoostClassifier
ada_clf = AdaBoostClassifier(DecisionTreeClassifier(max_depth=1),   # "decision stumps"
                             n_estimators=30, learning_rate=0.5, random_state=42)
```

A depth-1 tree (one split) is called a **decision stump**, the classic weak learner. scikit-learn implements **SAMME**, the multiclass version of AdaBoost. If AdaBoost overfits, reduce the number of estimators or regularise the base estimator more.

### Gradient boosting

**Gradient boosting** also adds predictors sequentially, but instead of reweighting instances, **each new predictor is trained to predict the residual errors of the ensemble so far**.

!!! example "Gradient boosting by hand, for regression"
    1. Fit tree 1 to the targets: $h_1(\mathbf{x})\approx y$.
    2. Compute residuals $r_2 = y - h_1(\mathbf{x})$. Fit tree 2 to them.
    3. Compute new residuals $r_3 = r_2 - h_2(\mathbf{x})$. Fit tree 3 to them.
    4. Predict with the sum: $\hat{y} = h_1(\mathbf{x}) + h_2(\mathbf{x}) + h_3(\mathbf{x})$.

```python
tree_reg1 = DecisionTreeRegressor(max_depth=2).fit(X, y)
y2 = y - tree_reg1.predict(X)
tree_reg2 = DecisionTreeRegressor(max_depth=2).fit(X, y2)
y3 = y2 - tree_reg2.predict(X)
tree_reg3 = DecisionTreeRegressor(max_depth=2).fit(X, y3)
y_pred = sum(t.predict(X_new) for t in (tree_reg1, tree_reg2, tree_reg3))
```

@fig f16_gb_residuals | Left: each tree is fitted to what's left over. Right: the running sum gets steadily closer to the data.

**Why "gradient"?** For squared error $L = \frac12(y-F(\mathbf{x}))^2$, the negative gradient with respect to the current prediction $F$ is exactly the residual $y-F(\mathbf{x})$. So fitting residuals = taking a gradient-descent step **in function space**. For any differentiable loss (log loss for classification, absolute error, Huber, quantile loss) gradient boosting fits each new tree to the **negative gradient** (the *pseudo-residuals*) and adds it with a small step size:

$$F_{j}(\mathbf{x}) = F_{j-1}(\mathbf{x}) + \eta\,h_j(\mathbf{x}).$$

**Shrinkage.** The learning rate $\eta$ scales each tree's contribution. With a low rate (e.g. 0.05–0.1) you need many more trees, but the ensemble usually generalises better. Learning rate and number of trees go hand in hand; tune them together, and find the number of trees with **early stopping**.

@fig f16_gb_lr | Too few trees with a large learning rate underfit. A small learning rate with many trees fits well.

@fig f16_gb_early | Validation error during boosting. It bottoms out and then rises slightly as the ensemble starts overfitting; stop at the best point.

```python
from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingClassifier
gbrt = GradientBoostingRegressor(max_depth=2, learning_rate=0.05, n_estimators=500,
                                 n_iter_no_change=10, validation_fraction=0.1,
                                 subsample=0.8, random_state=42)     # early stopping, stochastic GB
hgb = HistGradientBoostingClassifier(max_iter=500, learning_rate=0.1,
                                     categorical_features="from_dtype", early_stopping=True)
```

Setting `subsample` below 1 trains each tree on a random fraction of the rows: **stochastic gradient boosting**, which adds diversity and speed. **Histogram-based gradient boosting** bins continuous features into at most 255 buckets, which makes split finding dramatically faster on large datasets; it also handles missing values and categorical features natively.

### XGBoost, LightGBM and CatBoost

Three libraries dominate gradient boosting in practice, and they win a large share of tabular-data competitions.

- **XGBoost** (Chen and Guestrin, 2016) adds an explicit regularisation term on tree complexity, $\Omega(h) = \gamma T + \frac12\lambda\sum_j w_j^2$ ($T$ leaves with leaf values $w_j$), and uses a **second-order** Taylor expansion of the loss (gradients $g_i$ *and* Hessians $h_i$). The optimal leaf value and the gain of a split then have closed forms (Chapter 17 derives every step and works an example by hand):
$$w_j^* = -\frac{G_j}{H_j+\lambda}, \qquad \text{Gain} = \tfrac12\left[\frac{G_L^2}{H_L+\lambda}+\frac{G_R^2}{H_R+\lambda}-\frac{(G_L+G_R)^2}{H_L+H_R+\lambda}\right]-\gamma,$$
where $G$ and $H$ are sums of gradients and Hessians in each child. It also handles sparse/missing values (learning a default direction), parallelises split finding, and supports column subsampling.
- **LightGBM** (Microsoft) uses histogram binning and grows trees **leaf-wise** (always splitting the leaf with the largest gain), which converges faster but can overfit small data without `num_leaves`/`min_data_in_leaf` limits. It adds tricks such as Gradient-based One-Side Sampling (GOSS) and Exclusive Feature Bundling, making it very fast on large data.
- **CatBoost** (Yandex) shines with **categorical features**: it uses *ordered* target statistics (target encoding computed only from preceding rows in a random permutation) to avoid leakage, and *ordered boosting* to reduce prediction shift. It grows symmetric (oblivious) trees, which are fast at inference and robust with default settings.

@fig f16_growth | Level-wise versus leaf-wise tree growth.

```python
import xgboost as xgb, lightgbm as lgb
from catboost import CatBoostClassifier
xgb.XGBClassifier(n_estimators=2000, learning_rate=0.05, max_depth=6, subsample=0.8,
                  colsample_bytree=0.8, reg_lambda=1.0, early_stopping_rounds=50)
lgb.LGBMClassifier(n_estimators=2000, learning_rate=0.05, num_leaves=31, min_child_samples=20)
CatBoostClassifier(iterations=2000, learning_rate=0.05, depth=6, cat_features=cat_cols, verbose=0)
```

!!! intuition "Tuning boosted trees, the 80/20 version"
    1. Set a small learning rate (0.03–0.1) and a large number of trees, with early stopping on a validation set.
    2. Tune tree complexity: `max_depth` 3–8 (or `num_leaves` 15–255), `min_child_samples` / `min_child_weight`.
    3. Add randomness: `subsample` and `colsample_bytree` around 0.7–0.9.
    4. Then regularisation (`reg_lambda`, `reg_alpha`, `gamma`).
    5. Finally, lower the learning rate further and retrain for the last bit of accuracy.

## Stacking

**Stacking** (stacked generalisation, David Wolpert 1992) replaces the trivial aggregation of a voting ensemble with a **model that learns how to combine** the base predictions. The base models make predictions; a **blender** (meta-learner) takes those predictions as its input features and outputs the final prediction.

The blender must be trained on predictions the base models made on data they didn't train on, otherwise it learns to trust overfit models. The standard approach uses **out-of-fold predictions**: run cross-validation on each base model, collect its predictions on each held-out fold, and train the blender on these. Then retrain the base models on all the data. (**Blending** is the simpler variant that uses a single hold-out set.)

@fig f16_stacking | Stacking: a meta-learner combines the base models' out-of-fold predictions.

```python
from sklearn.ensemble import StackingClassifier
stacking_clf = StackingClassifier(
    estimators=[("lr", LogisticRegression()), ("rf", RandomForestClassifier()),
                ("svc", SVC(probability=True))],
    final_estimator=RandomForestClassifier(random_state=43), cv=5)
```

Multi-layer stacks are possible but quickly become slow and hard to maintain; the gains over a well-tuned gradient boosting model are usually small.

## Bagging vs boosting

@fig f16_bias_variance | Bagging averages independent models to reduce variance; boosting builds models sequentially to reduce bias.

| | Bagging / random forest | Boosting (AdaBoost, GBM, XGBoost…) |
|---|---|---|
| Training | parallel, independent | sequential, each corrects the last |
| Base learner | strong, deep trees (low bias, high variance) | weak, shallow trees (high bias) |
| Mainly reduces | variance | bias (and variance via shrinkage) |
| Overfitting | adding trees doesn't overfit | too many trees can overfit; use early stopping |
| Tuning | forgiving | needs care (learning rate, depth, trees) |
| Typical accuracy on tabular data | very good | usually the best |

!!! fun "A tale of two ensembles"
    Random forest is a panel of 500 independent experts who never talk to each other and then vote. Gradient boosting is one expert who keeps writing sticky notes: "Last time you got these 37 wrong, look again." Both work. One of them needs a lot more coffee.

!!! summary
    - Ensembles combine diverse models; independence of errors is the key ingredient.
    - **Voting:** hard (majority) or soft (average probabilities, usually better).
    - **Bagging** (with replacement) / **pasting** (without); **OOB** evaluation gives a free validation score; **random patches/subspaces** sample features.
    - **Random forests** = bagged trees + random feature subsets at each split; **extra-trees** use random thresholds; both give feature importances.
    - A forest of $N$ trees with variance $\sigma^2$ and pairwise correlation $\rho$ has variance $\rho\sigma^2 + \frac{1-\rho}{N}\sigma^2$: more trees only remove the second term, so beyond a point you lower $\rho$ (bootstrap, random features, diversity) instead.
    - **AdaBoost** reweights misclassified instances; predictors get weight $\alpha = \eta\log\frac{1-r}{r}$.
    - **Gradient boosting** fits each new tree to the residuals / negative gradient; use **shrinkage** and **early stopping**; **XGBoost, LightGBM, CatBoost** and histogram GBMs are the industrial versions.
    - **Stacking** trains a meta-model on out-of-fold predictions.

!!! check
    1. If you've trained five models that each reach 95% precision, can you combine them for better results? <span class="ans">Answer: yes, often, especially if they're diverse (different algorithms or data); try a voting or stacking ensemble.</span>
    2. What fraction of training instances does each bagged predictor typically not see? <span class="ans">Answer: about 37%.</span>
    3. Your gradient boosting model overfits. Should you raise or lower the learning rate? <span class="ans">Answer: lower it (and use early stopping / fewer trees, shallower trees, subsampling).</span>
    4. Can you speed up AdaBoost training by distributing it across servers? <span class="ans">Answer: not across predictors, since each depends on the previous one; bagging and random forests can be.</span>
    5. A forest's trees have $\sigma^2 = 4$ and $\rho = 0.25$. What is its variance with 50 trees, and with infinitely many? <span class="ans">Answer: 0.25 × 4 + 0.75 × 4 / 50 = 1.06; the limit is ρσ² = 1.</span>
    6. Why use out-of-fold predictions to train a stacking blender? <span class="ans">Answer: to give it predictions that reflect how base models behave on unseen data, avoiding leakage from overfit base models.</span>

!!! interview
    - *"Random forest vs gradient boosting?"* Parallel vs sequential; variance vs bias reduction; robustness vs accuracy; tuning effort.
    - *"How does XGBoost differ from classic gradient boosting?"* Regularised objective, second-order gradients, sparsity-aware splits, parallel split finding, column subsampling.
    - *"Why doesn't adding more trees keep reducing a random forest's error?"* Derive $\operatorname{Var}(\bar T)=\rho\sigma^2+\frac{1-\rho}{N}\sigma^2$; the $\rho\sigma^2$ floor remains; reduce correlation with bootstrapping and `max_features`; averaging doesn't reduce bias.
    - *"What is OOB error?"* Validation score computed on the instances each tree didn't see in its bootstrap.

!!! source
    Based on Géron Chapter 7 (voting classifiers, bagging and pasting, out-of-bag evaluation, random patches and subspaces, random forests, extra-trees, feature importance, AdaBoost, gradient boosting, stacking); CampusX *100 Days of ML* (ensemble learning introduction, voting, bagging, random forest series, AdaBoost step by step, gradient boosting for regression and classification, XGBoost, stacking and blending); and Stanford CS229 Lecture 10 (bagging, random forests, boosting). The derivation of a forest's variance follows the author's handwritten notes.
