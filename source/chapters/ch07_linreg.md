---
title: Linear Regression
short: Linear Regression
subtitle: The straight line that launched a thousand models
quip: "Linear regression: the 'hello world' of machine learning. Simple enough to derive by hand, powerful enough to still be used in every bank on Earth."
learn: Fit simple and multiple linear regression and interpret their coefficients | Derive the least-squares solution (normal equation) by calculus and as a geometric projection | Explain why least squares follows from Gaussian noise via maximum likelihood | Check the assumptions with residual plots and spot multicollinearity | Evaluate regression with MAE, MSE, RMSE, R² and adjusted R² | Use locally weighted regression for non-linear data
mood: happy
---

## The model

Linear regression predicts a number as a **weighted sum of the input features plus a constant**:

$$\hat{y} = \theta_0 + \theta_1x_1 + \theta_2x_2 + \cdots + \theta_nx_n .$$

- $\hat{y}$ is the predicted value,
- $n$ is the number of features and $x_i$ the $i$-th feature value,
- $\theta_0$ is the **bias** or **intercept** (the prediction when every feature is zero),
- $\theta_1, \ldots, \theta_n$ are the **weights** or **coefficients**.

Adding a dummy feature $x_0 = 1$ to every instance lets us write this compactly as a dot product:

$$\hat{y} = h_{\boldsymbol\theta}(\mathbf{x}) = \boldsymbol\theta^\top\mathbf{x}, \qquad \boldsymbol\theta = [\theta_0,\theta_1,\ldots,\theta_n]^\top,\quad \mathbf{x} = [1, x_1,\ldots,x_n]^\top.$$

For all $m$ training instances at once, stack the feature vectors as rows of a matrix $\mathbf{X}$ ($m\times(n+1)$, first column all ones). The vector of predictions is simply $\hat{\mathbf{y}} = \mathbf{X}\boldsymbol\theta$.

### Interpreting coefficients

Each weight says how much the prediction changes when its feature increases by one unit **with all other features held fixed**. If a house-price model has a coefficient of 0.12 lakh for area in square feet, each extra square foot adds ₹12,000 to the predicted price, other things equal. The sign tells you the direction. Coefficients are only comparable across features if the features are on the same scale; standardise first if you want to compare their sizes.

## Simple linear regression

With a single feature, the model is a line, $\hat{y} = \theta_0 + \theta_1x$, and the job is to choose the line that best fits a cloud of points. "Best" needs a definition. For each point, the **residual** $e^{(i)} = y^{(i)} - \hat{y}^{(i)}$ is the vertical gap between the actual value and the line. **Ordinary least squares (OLS)** chooses the line that minimises the sum of squared residuals.

@fig f07_residuals | Left: residuals are the vertical distances from each point to the line. Right: least squares minimises the total area of the squares built on those residuals.

Why squares rather than absolute values? Squaring keeps every error positive, penalises big errors more than small ones, gives a smooth function we can differentiate, and (as we'll see) corresponds to assuming Gaussian noise. The cost function is the **mean squared error**:

$$J(\theta_0,\theta_1) = \frac{1}{m}\sum_{i=1}^{m}\left(\theta_0+\theta_1x^{(i)}-y^{(i)}\right)^2 .$$

(CS229 writes $\frac12\sum$ instead of $\frac1m\sum$; constant factors don't change where the minimum is, and the ½ cancels nicely when differentiating.)

### Deriving the formulas

Set both partial derivatives to zero. From $\partial J/\partial\theta_0 = 0$:

$$\sum_i\left(\theta_0+\theta_1x^{(i)}-y^{(i)}\right) = 0 \;\Rightarrow\; \theta_0 = \bar{y}-\theta_1\bar{x},$$

so the best line always passes through the point of means $(\bar{x},\bar{y})$. Substituting into $\partial J/\partial\theta_1 = 0$ and simplifying gives

$$\theta_1 = \frac{\sum_i (x^{(i)}-\bar{x})(y^{(i)}-\bar{y})}{\sum_i (x^{(i)}-\bar{x})^2} = \frac{\operatorname{Cov}(x,y)}{\operatorname{Var}(x)} = r\,\frac{\sigma_y}{\sigma_x}.$$

So the slope is the correlation coefficient scaled by the ratio of standard deviations. Two lines of arithmetic, no iteration required.

!!! example "By hand"
    Hours studied $x = [1,2,3,4,5]$, scores $y = [52,55,61,64,68]$. Means: $\bar{x}=3$, $\bar{y}=60$. Deviations of $x$: $[-2,-1,0,1,2]$; of $y$: $[-8,-5,1,4,8]$. Numerator: $16+5+0+4+16 = 41$. Denominator: $4+1+0+1+4 = 10$. Slope $\theta_1 = 4.1$, intercept $\theta_0 = 60-4.1\cdot3 = 47.7$. Prediction for 6 hours: $47.7+4.1\cdot6 = 72.3$. Each extra hour of study is worth about 4 marks.

### The cost surface

Plot $J$ as a function of $(\theta_0,\theta_1)$ and you get a smooth bowl. Because it is **convex** (a quadratic function of the parameters), there is exactly one minimum and no local traps, so both the closed-form solution and gradient descent find the same answer.

@fig f07_cost_bowl | The MSE cost of linear regression is a convex bowl in parameter space. Its single lowest point is the least-squares solution.

## Multiple linear regression and the normal equation

With $n$ features the model fits a **hyperplane** instead of a line (a flat plane in 3-D, and its higher-dimensional analogue beyond).

@fig f07_plane | With two features, linear regression fits a plane through the cloud of points.

The cost in matrix form is

$$J(\boldsymbol\theta) = \frac{1}{m}\,\|\mathbf{X}\boldsymbol\theta - \mathbf{y}\|^2 = \frac1m(\mathbf{X}\boldsymbol\theta-\mathbf{y})^\top(\mathbf{X}\boldsymbol\theta-\mathbf{y}).$$

!!! math "Deriving the normal equation"
    Expand: $(\mathbf{X}\boldsymbol\theta-\mathbf{y})^\top(\mathbf{X}\boldsymbol\theta-\mathbf{y}) = \boldsymbol\theta^\top\mathbf{X}^\top\mathbf{X}\boldsymbol\theta - 2\boldsymbol\theta^\top\mathbf{X}^\top\mathbf{y} + \mathbf{y}^\top\mathbf{y}$.

    Use two matrix-calculus facts: $\nabla_{\boldsymbol\theta}(\boldsymbol\theta^\top\mathbf{A}\boldsymbol\theta) = 2\mathbf{A}\boldsymbol\theta$ for symmetric $\mathbf{A}$, and $\nabla_{\boldsymbol\theta}(\boldsymbol\theta^\top\mathbf{b}) = \mathbf{b}$. The gradient is
    $$\nabla_{\boldsymbol\theta}J = \tfrac{2}{m}\left(\mathbf{X}^\top\mathbf{X}\boldsymbol\theta - \mathbf{X}^\top\mathbf{y}\right).$$
    Setting it to zero gives the **normal equations** $\mathbf{X}^\top\mathbf{X}\boldsymbol\theta = \mathbf{X}^\top\mathbf{y}$, and if $\mathbf{X}^\top\mathbf{X}$ is invertible,
    $$\boxed{\;\hat{\boldsymbol\theta} = (\mathbf{X}^\top\mathbf{X})^{-1}\mathbf{X}^\top\mathbf{y}\;}$$

### The geometric picture

There's a lovely way to see the normal equation. The vector of predictions $\mathbf{X}\boldsymbol\theta$ can only be a combination of the columns of $\mathbf{X}$; the set of all such combinations is a flat subspace (the *column space*). The target vector $\mathbf{y}$ usually sticks out of it. The closest point in the subspace to $\mathbf{y}$ is its **orthogonal projection**, and "closest" in Euclidean distance is exactly "smallest sum of squared residuals". At the projection, the residual vector $\mathbf{y}-\mathbf{X}\boldsymbol\theta$ is perpendicular to every column of $\mathbf{X}$, i.e. $\mathbf{X}^\top(\mathbf{y}-\mathbf{X}\boldsymbol\theta) = \mathbf{0}$: the normal equations again. ("Normal" means perpendicular.)

@fig f07_projection | Least squares projects the target vector onto the space of possible predictions. The residual is perpendicular to that space.

### In code

```python
import numpy as np
rng = np.random.default_rng(42)
X = 2 * rng.random((100, 1))
y = 4 + 3 * X[:, 0] + rng.normal(0, 1, 100)        # true θ0 = 4, θ1 = 3

X_b = np.c_[np.ones((100, 1)), X]                  # add x0 = 1
theta = np.linalg.inv(X_b.T @ X_b) @ X_b.T @ y      # normal equation -> ~[4.2, 2.8]
theta = np.linalg.lstsq(X_b, y, rcond=None)[0]      # better: SVD-based least squares

from sklearn.linear_model import LinearRegression
lr = LinearRegression().fit(X, y)
lr.intercept_, lr.coef_                              # same answer
```

Noise means you never recover the exact true parameters, but with enough data you get close.

### When $\mathbf{X}^\top\mathbf{X}$ isn't invertible, and computational cost

If some features are exact linear combinations of others (a duplicated column, all one-hot columns plus an intercept) or there are more features than instances, $\mathbf{X}^\top\mathbf{X}$ is singular. scikit-learn's `LinearRegression` uses the SVD to compute the **pseudoinverse** $\mathbf{X}^+$, which always exists and gives the minimum-norm solution. Regularisation (Chapter 9) also fixes the problem.

Inverting $\mathbf{X}^\top\mathbf{X}$ costs roughly $O(n^{2.4})$ to $O(n^3)$ in the number of features, and the SVD approach about $O(n^2)$. So the closed form is fast for up to a few thousand features but slow for 100,000. It is linear in the number of instances, but needs all of them in memory. With very many features or instances, or for online learning, use **gradient descent** instead (Chapter 8). Predictions are cheap either way: linear in the number of features.

## Why least squares? The probabilistic view

Least squares was chosen for convenience, right? CS229 shows a deeper justification. Assume each target is generated by the linear model plus random noise:

$$y^{(i)} = \boldsymbol\theta^\top\mathbf{x}^{(i)} + \varepsilon^{(i)}, \qquad \varepsilon^{(i)} \sim \mathcal{N}(0,\sigma^2) \text{ independently}.$$

@fig f07_gauss_noise | Under the probabilistic model, each y is drawn from a bell curve centred on the regression line.

!!! math "Least squares = maximum likelihood under Gaussian noise"
    The density of one target given its features is
    $$p(y^{(i)}\mid\mathbf{x}^{(i)};\boldsymbol\theta) = \frac{1}{\sqrt{2\pi}\sigma}\exp\!\left(-\frac{(y^{(i)}-\boldsymbol\theta^\top\mathbf{x}^{(i)})^2}{2\sigma^2}\right).$$
    By independence the likelihood is the product over all instances, and the log-likelihood is
    $$\ell(\boldsymbol\theta) = m\log\frac{1}{\sqrt{2\pi}\sigma} - \frac{1}{2\sigma^2}\sum_{i=1}^m\left(y^{(i)}-\boldsymbol\theta^\top\mathbf{x}^{(i)}\right)^2 .$$
    The first term doesn't depend on $\boldsymbol\theta$. So maximising the likelihood is the same as **minimising the sum of squared errors**. Notice that $\sigma$ doesn't affect the answer.

This connection explains when least squares is the right tool (roughly symmetric, constant-variance noise) and when it isn't (heavy-tailed noise with outliers, where minimising absolute errors corresponds to assuming Laplace-distributed noise). The same recipe with a different noise assumption gives logistic regression (Chapter 10).

## Assumptions and diagnostics

The predictions of linear regression can be useful even when its assumptions are violated, but **inference** (trusting coefficients, p-values and confidence intervals) relies on them. Remember the acronym **LINE** plus one:

1. **Linearity:** the expected value of $y$ is a linear function of the features. (You can still model curves by adding transformed features; it's the parameters that must enter linearly.)
2. **Independence** of errors: no autocorrelation, as often happens with time series.
3. **Normality** of errors: needed for exact confidence intervals in small samples.
4. **Equal variance** (*homoscedasticity*): the spread of residuals doesn't change with the fitted value.
5. **No (severe) multicollinearity** among features.

The main diagnostic tool is the **residuals-vs-fitted plot**: it should look like a shapeless cloud around zero.

@fig f07_diagnostics | Residuals vs fitted values. A curved pattern means the model misses non-linearity (add features or transform); a funnel means heteroscedasticity (try transforming y, e.g. log, or use weighted least squares).

A **Q–Q plot of residuals** checks normality (Chapter 5). The **Durbin–Watson** statistic checks autocorrelation.

### Multicollinearity

When two features are highly correlated, the model can't tell their effects apart: raising one coefficient and lowering the other gives almost the same predictions. Coefficients become unstable (they swing wildly with small data changes and can even flip sign), and their standard errors blow up, even though overall predictions may be fine.

@fig f07_multicollinear | With uncorrelated features the estimate of x₁'s coefficient is tight around 1. As correlation between x₁ and x₂ approaches 1 the estimates spread out enormously.

Detect it with the correlation matrix or the **variance inflation factor**, $\text{VIF}_j = 1/(1-R_j^2)$, where $R_j^2$ is the R² from regressing feature $j$ on all the others. VIF above 5–10 signals trouble. Fixes: drop one of the correlated features, combine them, use PCA, or use ridge regression.

```python
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
ols = sm.OLS(y, sm.add_constant(X)).fit()
print(ols.summary())          # coefficients, std errors, t-stats, p-values, R², adj R²
vif = [variance_inflation_factor(X.values, j) for j in range(X.shape[1])]
```

`statsmodels` gives the statistician's view (standard errors and p-values for each coefficient: is it significantly different from zero?), while scikit-learn focuses on prediction.

## Evaluating a regression model

| Metric | Formula | Units | Notes |
|---|---|---|---|
| **MAE** | $\frac1m\sum\lvert y-\hat{y}\rvert$ | target's | robust to outliers; "average miss" |
| **MSE** | $\frac1m\sum(y-\hat{y})^2$ | squared | used as training loss; punishes big errors |
| **RMSE** | $\sqrt{\text{MSE}}$ | target's | most common report |
| **MAPE** | $\frac{100}{m}\sum\left\lvert\frac{y-\hat{y}}{y}\right\rvert$ | % | intuitive; breaks when $y\approx0$ |
| **R²** | $1-\frac{SS_{\text{res}}}{SS_{\text{tot}}}$ | none | share of variance explained |
| **Adjusted R²** | $1-(1-R^2)\frac{m-1}{m-n-1}$ | none | penalises useless features |

### R², the coefficient of determination

$SS_{\text{tot}} = \sum(y-\bar{y})^2$ is the error of the dumbest possible model, one that always predicts the mean. $SS_{\text{res}} = \sum(y-\hat{y})^2$ is your model's error. $R^2 = 1 - SS_{\text{res}}/SS_{\text{tot}}$ is the fraction of the target's variance your model explains: 1 is perfect, 0 is no better than the mean, and on test data it can even be negative (worse than the mean).

@fig f07_r2 | R² compares the regression line's errors with the errors of a flat line at the mean.

The catch: on training data, adding *any* feature, even random noise, can never decrease R², because least squares can always set the new coefficient to zero. **Adjusted R²** charges a penalty per feature, so it only rises if a new feature improves the fit more than chance would.

@fig f07_adj_r2 | Adding pure-noise features steadily increases R² on training data, while adjusted R² drops.

```python
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
y_pred = lr.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
rmse = mean_squared_error(y_test, y_pred) ** 0.5
r2 = r2_score(y_test, y_pred)
adj_r2 = 1 - (1 - r2) * (len(y_test) - 1) / (len(y_test) - X_test.shape[1] - 1)
```

## Locally weighted regression

What if the relationship clearly isn't a straight line, and you don't want to hand-craft features? **Locally weighted linear regression (LWR)**, from CS229 Lecture 3, fits a *separate* straight line for every query point, giving more weight to training points near it:

$$\text{minimise}\;\sum_i w^{(i)}\left(y^{(i)}-\boldsymbol\theta^\top\mathbf{x}^{(i)}\right)^2, \qquad w^{(i)} = \exp\!\left(-\frac{\|\mathbf{x}^{(i)}-\mathbf{x}\|^2}{2\tau^2}\right).$$

Points close to the query $\mathbf{x}$ get weight near 1, distant points near 0. The **bandwidth** $\tau$ controls how local the fit is: small $\tau$ follows every wiggle (risking overfitting), large $\tau$ approaches ordinary linear regression.

@fig f07_lwr | Locally weighted regression. To predict at x₀, nearby points (larger dots) dominate a weighted fit; repeating this at every x traces a smooth curve.

LWR is a **non-parametric** algorithm: the amount of stuff it must keep grows with the training set, because it needs all the data at prediction time (like k-nearest neighbours). Ordinary linear regression is **parametric**: once fitted, a fixed number of parameters is all you need.

!!! fun "Regression to the mean (the original 'regression')"
    The word "regression" comes from Francis Galton, who noticed in the 1880s that very tall parents tend to have children who are tall, but less extremely so: heights "regress" towards the average. That's also why the rookie who has a stellar first season usually has a slightly worse second one, and why a cricket team that sacks its coach after a terrible run often "improves" whatever the new coach does.

!!! summary
    - Linear regression predicts $\hat{y} = \boldsymbol\theta^\top\mathbf{x}$; coefficients are effects per unit change with other features held fixed.
    - **OLS** minimises the sum of squared residuals. Simple LR: slope = Cov(x, y)/Var(x), the line passes through the means.
    - **Normal equation:** $\hat{\boldsymbol\theta} = (\mathbf{X}^\top\mathbf{X})^{-1}\mathbf{X}^\top\mathbf{y}$, the orthogonal projection of $\mathbf{y}$ onto the column space of $\mathbf{X}$. Use pseudoinverse/lstsq in practice; costly for many features.
    - Least squares is **maximum likelihood** under Gaussian noise.
    - Check **assumptions** with residual plots; watch for **multicollinearity** (VIF).
    - Evaluate with **MAE, RMSE, R², adjusted R²**.
    - **LWR** fits a weighted local line at each query point: non-parametric, flexible.

!!! check
    1. A coefficient for "years of experience" is 0.8 (salary in lakh). Interpret it. <span class="ans">Answer: each extra year adds about ₹80,000 to predicted salary, holding other features fixed.</span>
    2. Why does R² never decrease on training data when you add a feature? <span class="ans">Answer: the least-squares fit could always set the new coefficient to zero, so the training error can't get worse.</span>
    3. Your residual plot is funnel-shaped. What does it indicate and what might you do? <span class="ans">Answer: heteroscedasticity; transform the target (e.g. log) or use weighted least squares.</span>
    4. When would you prefer gradient descent over the normal equation? <span class="ans">Answer: with very many features, very many instances (memory), or when learning online.</span>
    5. Is LWR parametric or non-parametric? <span class="ans">Answer: non-parametric; it keeps all training data to make predictions.</span>

!!! interview
    - *"Derive the normal equation."* Write the cost in matrix form, take the gradient, set it to zero.
    - *"What are the assumptions of linear regression?"* LINE + no multicollinearity; explain how to check each.
    - *"R² vs adjusted R²?"* Adjusted R² penalises extra predictors; use it to compare models with different numbers of features.
    - *"Why squared error?"* Smooth and convex, unique closed-form solution, and MLE under Gaussian noise.

!!! source
    Based on CampusX *100 Days of ML*, Days 48–52 (simple linear regression with code from scratch, regression metrics, multiple linear regression and its mathematical formulation); Stanford CS229 Lectures 2–3 (LMS, normal equations, probabilistic interpretation, locally weighted regression); and Géron Chapter 4 (linear regression, the normal equation, computational complexity).
