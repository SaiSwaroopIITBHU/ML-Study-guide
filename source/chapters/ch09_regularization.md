---
title: Polynomial Regression, Bias–Variance and Regularisation
short: Regularisation
subtitle: Bending the line without breaking the model
quip: "Give a model enough freedom and it will memorise your training data, your phone number and your mother's birthday. Regularisation is the curfew."
learn: Fit non-linear data with polynomial regression | Diagnose under- and overfitting with learning curves and validation curves | Decompose expected error into bias², variance and irreducible noise | Apply ridge (L2), lasso (L1) and elastic net, and explain why lasso gives sparse weights | Use early stopping as regularisation | See regularisation as a Bayesian prior (MAP estimation)
mood: smirk
---

## Polynomial regression

What if your data is curved? Surprisingly, you can still use a linear model: add powers of each feature as new features, then fit a linear model on this extended set. This is **polynomial regression**. With one feature $x$ and degree 2, the model is

$$\hat{y} = \theta_0 + \theta_1x + \theta_2x^2 .$$

It is still *linear in the parameters*, so all the machinery of Chapter 7 (normal equation, gradient descent) applies unchanged. With several features, `PolynomialFeatures` also adds the cross terms ($x_1x_2$, …), which lets the model capture interactions.

```python
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline
poly_reg = make_pipeline(PolynomialFeatures(degree=2, include_bias=False),
                         StandardScaler(), LinearRegression())
poly_reg.fit(X, y)      # on y = 0.5x² + x + 2 + noise, recovers ~[1.0, 0.5] and 2.0
```

@fig f09_poly_fits | The same 30 points fitted with polynomials of degree 1, 2 and 20. The straight line is too rigid; the degree-20 curve passes near every point but swings wildly between them.

The degree is a hyperparameter, and choosing it is our first concrete encounter with the central tension of machine learning: too simple and you **underfit**, too flexible and you **overfit**. How do you tell which is happening when you can't plot the data (because it has 50 features)?

## Diagnosing with learning curves

Cross-validation tells you *how good* a model is; **learning curves** tell you *why*. Train the model on increasingly large subsets of the training set and plot both the training error and the validation error against the subset size.

@fig f09_learning_curves | Left: an underfitting model's curves plateau close together at a high error. Right: an overfitting model has low training error and a persistent gap to the validation error.

- **Underfitting:** with one or two points the model fits training data perfectly, but as data grows, training error rises to a plateau; validation error falls to roughly the same plateau. Both are high and close. **More data won't help**; you need a more complex model or better features.
- **Overfitting:** training error stays much lower than validation error, with a clear gap. **More data helps** (the curves converge as data grows), and so does regularisation or a simpler model.

```python
from sklearn.model_selection import learning_curve
sizes, train_scores, valid_scores = learning_curve(
    model, X, y, train_sizes=np.linspace(0.01, 1.0, 40), cv=5,
    scoring="neg_root_mean_squared_error")
```

## The bias–variance trade-off

Statistics gives us a precise way to think about under- and overfitting. Imagine you could draw many different training sets from the same source and train the same kind of model on each. For a new point $\mathbf{x}$ with true value $y = f(\mathbf{x}) + \varepsilon$ (noise variance $\sigma^2$), the expected squared error of the trained model's prediction $\hat{f}(\mathbf{x})$ splits into three parts:

$$\mathbb{E}\left[(y-\hat{f}(\mathbf{x}))^2\right] = \underbrace{\left(f(\mathbf{x}) - \mathbb{E}[\hat{f}(\mathbf{x})]\right)^2}_{\text{bias}^2} + \underbrace{\mathbb{E}\left[\left(\hat{f}(\mathbf{x})-\mathbb{E}[\hat{f}(\mathbf{x})]\right)^2\right]}_{\text{variance}} + \underbrace{\sigma^2}_{\text{irreducible error}} .$$

- **Bias** is error from wrong assumptions: how far the *average* model is from the truth. A straight line fitted to a sine wave is biased however much data you give it.
- **Variance** is error from sensitivity to the particular training sample: how much the model changes from one training set to another. A degree-20 polynomial changes wildly.
- **Irreducible error** is noise in the data itself. Only cleaning the data (better sensors, fixing labels) reduces it.

@fig f09_darts | The dartboard picture. Bias is about where the throws land on average; variance is how scattered they are.

@fig f09_bv_sim | Twenty-five models of each kind, each trained on a different random sample of the same sine-shaped data. Degree 1: low variance, high bias. Degree 12: low bias, high variance.

Increasing model complexity typically lowers bias and raises variance. The total error is minimised somewhere in between: that's the **bias–variance trade-off**.

@fig f09_tradeoff | As complexity grows, bias² falls and variance rises. The best model balances the two.

!!! math "Where the decomposition comes from"
    Write $\bar{f} = \mathbb{E}[\hat{f}]$. Then $y - \hat{f} = (f - \bar{f}) + (\bar{f}-\hat{f}) + \varepsilon$. Square and take expectations. The cross terms vanish because $\varepsilon$ has mean zero and is independent of the training set, and $\mathbb{E}[\bar{f}-\hat{f}] = 0$. What's left is $(f-\bar{f})^2 + \mathbb{E}[(\hat{f}-\bar{f})^2] + \sigma^2$.

!!! intuition "Modern twist: double descent"
    Very large models such as deep neural networks sometimes break the classic U-curve: past the point where they can fit the training data exactly, test error can *decrease again* as they grow. This "double descent" is an active research area, but for classic ML and for choosing hyperparameters, the trade-off picture remains the right working model.

## Regularisation: constraining the model

A good way to reduce overfitting is to **regularise** the model: constrain it so it has fewer effective degrees of freedom. For polynomial models, lower the degree. For linear models, constrain the weights. Three standard ways follow; each adds a penalty term to the cost function **during training only** (you evaluate the final model with the plain, unregularised metric). All of them require scaled features, since the penalty treats all weights alike.

### Ridge regression (L2, Tikhonov)

$$J(\boldsymbol\theta) = \text{MSE}(\boldsymbol\theta) + \alpha\sum_{i=1}^{n}\theta_i^2 \quad\left(= \text{MSE} + \alpha\,\|\mathbf{w}\|_2^2\right).$$

The penalty pushes all weights towards zero, keeping them as small as possible while still fitting the data. The bias term $\theta_0$ is not regularised. The hyperparameter $\alpha$ controls the strength: $\alpha = 0$ gives ordinary linear regression; a huge $\alpha$ makes all weights almost zero and the model predicts roughly the mean.

@fig f09_ridge_fits | A degree-12 polynomial with different ridge penalties. Increasing α flattens the curve, trading variance for bias.

Ridge has a closed form that looks like the normal equation with a twist:

$$\hat{\boldsymbol\theta} = (\mathbf{X}^\top\mathbf{X} + \alpha\mathbf{A})^{-1}\mathbf{X}^\top\mathbf{y},$$

where $\mathbf{A}$ is the identity matrix with a 0 in the top-left (so the bias isn't penalised). Adding $\alpha$ to the diagonal also makes the matrix **always invertible**, which is why ridge is the go-to fix for multicollinearity: coefficients of correlated features stop exploding and share the effect.

@fig f09_ridge_path | The ridge path. As α grows, every coefficient shrinks smoothly towards zero, but none becomes exactly zero.

### Lasso regression (L1)

**Lasso** (Least Absolute Shrinkage and Selection Operator) uses the L1 norm:

$$J(\boldsymbol\theta) = \text{MSE}(\boldsymbol\theta) + 2\alpha\sum_{i=1}^{n}|\theta_i| .$$

Its signature property: it tends to set the weights of the least important features **exactly to zero**. Lasso performs automatic **feature selection** and outputs a **sparse** model (see the Lasso path in Chapter 6).

Why exactly zero? Two explanations:

- **Geometry.** Minimising MSE + penalty is equivalent to minimising MSE subject to keeping the weights inside a region: a circle (sphere) for L2, a diamond (cross-polytope) for L1. The solution is where the expanding MSE contours first touch the region. A circle has no corners, so the touch point generally has all coordinates non-zero. A diamond's corners stick out along the axes, so the contours very often touch a corner, where some coordinates are exactly zero.
- **Gradients.** The L2 penalty's gradient $2\alpha\theta_i$ shrinks as $\theta_i$ shrinks, so it never quite pushes the weight to zero. The L1 penalty's gradient is $\pm\alpha$ whatever the size of $\theta_i$: a constant push towards zero that can overpower a small data gradient and pin the weight at zero.

@fig f09_l1_l2_geometry | Constrained-optimisation view. The MSE contours (purple) meet the L2 circle at a point with both weights non-zero, and the L1 diamond at a corner where θ₂ = 0.

The L1 penalty isn't differentiable at zero, so lasso is fitted with **subgradients** or, more commonly, **coordinate descent** (optimise one weight at a time, which has a simple closed-form "soft-thresholding" update).

### Elastic net

**Elastic net** mixes the two penalties with a ratio $r$:

$$J(\boldsymbol\theta) = \text{MSE}(\boldsymbol\theta) + r\cdot2\alpha\sum|\theta_i| + (1-r)\,\alpha\sum\theta_i^2 .$$

$r = 0$ is ridge and $r = 1$ is lasso. Elastic net is preferred over lasso when there are more features than instances or when several features are strongly correlated: lasso tends to pick one of a correlated group arbitrarily and behave erratically, while elastic net keeps or drops the group together.

```python
from sklearn.linear_model import Ridge, Lasso, ElasticNet, RidgeCV, LassoCV
Ridge(alpha=1.0, solver="cholesky")          # closed form
Lasso(alpha=0.1)
ElasticNet(alpha=0.1, l1_ratio=0.5)
RidgeCV(alphas=np.logspace(-4, 4, 50))       # built-in efficient CV
SGDRegressor(penalty="l2", alpha=0.1 / m)    # regularised gradient descent
```

!!! intuition "Which one should I use?"
    Some regularisation is almost always better than none. **Ridge** is a good default. If you suspect only a few features matter, use **lasso** or, more safely, **elastic net**. Choose α by cross-validation.

@fig f09_validation_curve | A validation curve over α. Small α overfits (low training error, higher validation error); large α underfits. Cross-validation picks the minimum.

## Early stopping

A completely different way to regularise iterative learners (gradient descent, boosting, neural networks) is to **stop training when the validation error reaches its minimum**. Early in training, both errors fall. Eventually the model starts fitting noise: training error keeps falling while validation error turns upwards. Stop there and keep the best model seen.

@fig f09_early_stopping | Early stopping: keep the parameters from the epoch with the lowest validation error.

Geoffrey Hinton called early stopping a "beautiful free lunch". In practice, with noisy curves, you wait a number of epochs (*patience*) after the last improvement before stopping, then roll back to the best checkpoint.

```python
from copy import deepcopy
best_rmse, best_model = float("inf"), None
sgd = SGDRegressor(penalty=None, eta0=0.002, random_state=42)
for epoch in range(500):
    sgd.partial_fit(X_train_prep, y_train)          # one more epoch
    rmse = mean_squared_error(y_valid, sgd.predict(X_valid_prep)) ** 0.5
    if rmse < best_rmse:
        best_rmse, best_model = rmse, deepcopy(sgd)
```

## Regularisation as a prior belief

CS229 offers a Bayesian reading. Maximum likelihood (Chapter 7) picks the $\boldsymbol\theta$ that maximises $p(\text{data}\mid\boldsymbol\theta)$. A Bayesian adds a **prior** $p(\boldsymbol\theta)$, a belief about plausible parameters before seeing data, and picks the **maximum a posteriori (MAP)** estimate:

$$\hat{\boldsymbol\theta}_{\text{MAP}} = \arg\max_{\boldsymbol\theta}\; p(\text{data}\mid\boldsymbol\theta)\,p(\boldsymbol\theta) = \arg\min_{\boldsymbol\theta}\;\left[-\log p(\text{data}\mid\boldsymbol\theta) - \log p(\boldsymbol\theta)\right].$$

- A Gaussian prior $\theta_i\sim\mathcal{N}(0,\tau^2)$ gives $-\log p(\boldsymbol\theta) = \frac{1}{2\tau^2}\sum\theta_i^2 + \text{const}$: **ridge**, with $\alpha \propto \sigma^2/\tau^2$.
- A Laplace prior $p(\theta_i)\propto e^{-|\theta_i|/b}$ gives an L1 penalty: **lasso**. Its sharp peak at zero is why lasso likes exact zeros.

@fig f09_priors | Gaussian and Laplace priors. The Laplace prior concentrates more mass exactly at zero.

So regularisation is not an arbitrary hack: it encodes the belief that, before seeing data, small weights are more plausible than huge ones. A stronger prior (smaller $\tau$) means more regularisation; with lots of data the likelihood dominates the prior, which is why regularisation matters most for small datasets.

!!! fun "Occam's razor, ML edition"
    Among models that explain the data equally well, prefer the simplest. Or, as every ML teacher eventually says: "If your model needs 47 features to predict whether it'll rain, it is not a weather model, it's a conspiracy theory."

!!! summary
    - **Polynomial regression** adds powers and interactions as features, then fits a linear model.
    - **Learning curves**: close and high → underfitting (need more power); big gap → overfitting (more data or regularisation).
    - Expected error = **bias² + variance + noise**. Complexity trades bias for variance.
    - **Ridge (L2)** shrinks weights smoothly, always invertible, great with multicollinearity. **Lasso (L1)** zeros out weights (feature selection) due to the diamond's corners. **Elastic net** mixes both; robust with correlated features. Scale features; tune α by CV.
    - **Early stopping** halts iterative training at minimum validation error.
    - Regularisation = **MAP** estimation: Gaussian prior ↔ ridge, Laplace prior ↔ lasso.

!!! check
    1. Training RMSE 0.4, validation RMSE 2.9. What two remedies do learning curves suggest? <span class="ans">Answer: it's overfitting; get more data and/or regularise or simplify the model.</span>
    2. Why must you scale features before ridge regression? <span class="ans">Answer: the penalty treats all weights equally; a feature in small units needs a large weight and would be unfairly penalised.</span>
    3. Which regulariser would you use to find the 10 relevant features among 1,000? <span class="ans">Answer: lasso or elastic net (L1 component gives sparsity).</span>
    4. What prior corresponds to ridge regression? <span class="ans">Answer: a zero-mean Gaussian prior on the weights.</span>

!!! interview
    - *"Explain the bias–variance trade-off."* Use the dartboard; give the decomposition; relate it to model complexity, data size and regularisation.
    - *"L1 vs L2 regularisation?"* Sparsity vs smooth shrinkage; diamond vs circle; Laplace vs Gaussian prior; behaviour with correlated features.
    - *"How do you know your model is overfitting?"* Training–validation gap, learning curves, validation curves.

!!! source
    Based on Géron Chapter 4 (polynomial regression, learning curves, the bias/variance trade-off, ridge, lasso, elastic net, early stopping); CampusX *100 Days of ML*, Days 54–58 (polynomial regression, bias–variance trade-off, ridge regression parts 1–4, lasso and why it creates sparsity, elastic net); and Stanford CS229 Lectures 8–9 (bias/variance, regularisation, MAP estimation and Bayesian view).
