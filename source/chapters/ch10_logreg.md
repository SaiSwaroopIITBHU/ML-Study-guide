---
title: Logistic Regression, Softmax and GLMs
short: Logistic Regression
subtitle: From predicting numbers to predicting probabilities
quip: "Logistic regression is a classifier wearing a regression costume. It fooled the naming committee. It will not fool you."
learn: Explain why linear regression is a poor classifier | Model class probabilities with the sigmoid and read decision boundaries | Derive the log-loss cost from maximum likelihood and its gradient | Train and regularise logistic regression (C, L1/L2) and handle non-linear boundaries | Extend to many classes with one-vs-rest and softmax regression with cross-entropy | See linear, logistic, softmax and Poisson regression as one family, the Generalised Linear Models; know the perceptron
mood: smirk
---

## From numbers to classes

In **binary classification** the label is $y\in\{0,1\}$: spam or not, malignant or benign, default or repay. We want a model that outputs the **probability** that an instance belongs to the positive class, $P(y=1\mid\mathbf{x})$, and then decides with a threshold.

Why not just use linear regression on 0/1 labels and threshold at 0.5? Two problems. First, its outputs aren't probabilities: they go below 0 and above 1. Second, it's fragile: a single very easy example far to the right pulls the fitted line down and shifts the threshold, so the model starts misclassifying examples it previously got right, even though the new point told us nothing surprising.

@fig f10_linreg_fails | Adding one far, obviously positive example tilts the linear fit and moves its 0.5 threshold; the logistic curve is unaffected.

## The logistic model

Logistic regression computes the same weighted sum as linear regression, $z = \boldsymbol\theta^\top\mathbf{x}$ (called the **logit**), but passes it through the **sigmoid** (logistic) function:

$$\hat{p} = h_{\boldsymbol\theta}(\mathbf{x}) = \sigma(\boldsymbol\theta^\top\mathbf{x}), \qquad \sigma(z) = \frac{1}{1+e^{-z}}.$$

@fig f10_sigmoid | The sigmoid squashes any real number into (0, 1). Its derivative, σ(z)(1−σ(z)), is largest at z = 0.

The sigmoid is S-shaped: very negative $z$ gives a probability near 0, very positive $z$ near 1, and $z=0$ gives exactly 0.5. The prediction rule with the default threshold is

$$\hat{y} = \begin{cases}1 & \text{if } \hat{p}\ge0.5 \iff \boldsymbol\theta^\top\mathbf{x}\ge0\\ 0 & \text{otherwise.}\end{cases}$$

### Log-odds: interpreting the weights

Invert the sigmoid and you get $z = \log\frac{p}{1-p}$, the **log-odds**. So logistic regression assumes the log-odds of the positive class is a linear function of the features. A weight $\theta_j$ means: one more unit of $x_j$ adds $\theta_j$ to the log-odds, i.e. multiplies the odds by $e^{\theta_j}$. If $\theta_{\text{smoker}} = 0.7$, smokers have $e^{0.7}\approx2$ times the odds of the outcome, all else equal. This interpretability is why logistic regression is beloved in medicine, finance and credit scoring.

### Decision boundaries

The boundary where $\hat{p} = 0.5$ is the set of points with $\boldsymbol\theta^\top\mathbf{x} = 0$: a straight line in 2-D, a plane or hyperplane in higher dimensions. Logistic regression is a **linear classifier**. Probabilities change smoothly as you move away from the boundary.

@fig f10_boundary | The 0.5 line (solid) is the decision boundary. The dotted lines show where the model is 10% and 90% sure.

## Training: the log-loss cost

We want high probabilities for positive examples and low ones for negative examples. The cost for a single example is

$$c(\boldsymbol\theta) = \begin{cases}-\log(\hat{p}) & \text{if } y=1\\ -\log(1-\hat{p}) & \text{if } y=0.\end{cases}$$

If a positive example gets $\hat{p}$ close to 1, the cost is near 0; if it gets $\hat{p}$ close to 0, the cost shoots towards infinity. Averaging over the training set gives the **log loss**, also called **binary cross-entropy**:

$$J(\boldsymbol\theta) = -\frac1m\sum_{i=1}^{m}\left[y^{(i)}\log\hat{p}^{(i)} + (1-y^{(i)})\log(1-\hat{p}^{(i)})\right].$$

@fig f10_cost | The two halves of the log loss. Confident wrong answers are punished extremely hard.

!!! math "Log loss is maximum likelihood"
    Model each label as a Bernoulli variable: $P(y\mid\mathbf{x};\boldsymbol\theta) = \hat{p}^{\,y}(1-\hat{p})^{1-y}$, which equals $\hat{p}$ when $y=1$ and $1-\hat{p}$ when $y=0$. The log-likelihood of the whole training set is
    $$\ell(\boldsymbol\theta) = \sum_i\left[y^{(i)}\log\hat{p}^{(i)} + (1-y^{(i)})\log(1-\hat{p}^{(i)})\right],$$
    exactly the negative of the log loss (times m). Minimising log loss = maximising likelihood.

There is no closed-form solution, but the cost is **convex**, so gradient descent (or Newton's method) is guaranteed to find the global minimum. And the gradient is strikingly familiar:

$$\frac{\partial J}{\partial\theta_j} = \frac1m\sum_{i=1}^{m}\left(\sigma(\boldsymbol\theta^\top\mathbf{x}^{(i)}) - y^{(i)}\right)x_j^{(i)} .$$

!!! math "Deriving the gradient"
    Use $\sigma'(z) = \sigma(z)(1-\sigma(z))$. For one example, $\frac{\partial}{\partial\theta_j}\left[-y\log\sigma(z)-(1-y)\log(1-\sigma(z))\right] = -y(1-\sigma(z))x_j + (1-y)\sigma(z)x_j = (\sigma(z)-y)\,x_j$. The messy sigmoid derivatives cancel completely.

This is the *same form* as the LMS rule for linear regression, (prediction − target) × feature, only with a different prediction function. CS229 points out this is no coincidence: both are Generalised Linear Models, as we'll see at the end of the chapter.

CS229 fits logistic regression with **Newton's method**, where the Hessian is $\mathbf{H} = \frac1m\mathbf{X}^\top\mathbf{S}\mathbf{X}$ with $\mathbf{S}$ diagonal, $S_{ii} = \hat{p}^{(i)}(1-\hat{p}^{(i)})$. It converges in a handful of iterations for moderately sized feature sets.

```python
from sklearn.linear_model import LogisticRegression
from sklearn.datasets import load_iris
iris = load_iris(as_frame=True)
X = iris.data[["petal width (cm)"]].values
y = (iris.target == 2).values                  # Iris virginica or not
log_reg = LogisticRegression().fit(X, y)
log_reg.predict_proba([[1.5], [1.7]])          # [[0.69, 0.31], [0.45, 0.55]]
log_reg.predict([[1.5], [1.7]])                # [False, True]
```

## Regularisation and non-linear boundaries

scikit-learn's `LogisticRegression` applies an L2 penalty by default. Its strength is set by **C, the inverse of α**: *smaller C means stronger regularisation*. You can choose `penalty="l1"` (with the `liblinear` or `saga` solvers) for sparse models, or `"elasticnet"`.

@fig f10_regC | Logistic regression on degree-5 polynomial features with different C. Small C gives a simple, smooth boundary; large C bends around individual points.

Like linear regression, logistic regression becomes far more flexible when you give it polynomial or other non-linear features. The boundary is still a hyperplane in the expanded feature space, but it curves in the original one.

@fig f10_nonlinear | Two interleaved half-moons. A plain linear boundary can't separate them; with polynomial features the boundary curves to follow the data.

```python
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
clf = make_pipeline(PolynomialFeatures(3), StandardScaler(),
                    LogisticRegression(C=10, max_iter=2000))
```

!!! pitfall "Perfect separation"
    If a feature (or combination) separates the training classes perfectly, unregularised logistic regression's weights grow without bound: the sigmoid keeps getting steeper to push probabilities to exactly 0 and 1. Regularisation (the default) prevents this. If you see enormous coefficients or convergence warnings, check for a leaky feature.

## More than two classes

### One-vs-rest and one-vs-one

Any binary classifier can be extended to $K$ classes:

- **One-vs-rest (OvR)**, or one-vs-all: train $K$ binary classifiers, one per class ("class 3 vs everything else"), and pick the class whose classifier is most confident.
- **One-vs-one (OvO):** train a classifier for every pair of classes, $K(K-1)/2$ in total, and let them vote. Each is trained on less data, which suits algorithms that scale badly with dataset size, such as SVMs.

### Softmax regression (multinomial logistic regression)

Logistic regression generalises directly to multiple classes without combining binary models. For each class $k$ the model computes a score (logit) $s_k(\mathbf{x}) = \boldsymbol\theta^{(k)\top}\mathbf{x}$, with a separate weight vector per class (stored as rows of a parameter matrix $\boldsymbol\Theta$). It then turns the scores into probabilities with the **softmax** function:

$$\hat{p}_k = \operatorname{softmax}(\mathbf{s})_k = \frac{\exp(s_k)}{\sum_{j=1}^{K}\exp(s_j)} .$$

Exponentiating makes every score positive and exaggerates differences; dividing by the sum makes them add up to 1. The prediction is the class with the highest probability (equivalently, the highest score).

@fig f10_softmax_bars | Softmax in three steps: raw scores, exponentials, normalised probabilities.

The cost function is the **cross-entropy**, which generalises the log loss:

$$J(\boldsymbol\Theta) = -\frac1m\sum_{i=1}^{m}\sum_{k=1}^{K}y_k^{(i)}\log\hat{p}_k^{(i)},$$

where $y_k^{(i)}$ is 1 if instance $i$ belongs to class $k$ and 0 otherwise (one-hot labels). Only the log-probability of the true class counts. Its gradient for class $k$ is again (prediction − target) × feature: $\nabla_{\boldsymbol\theta^{(k)}}J = \frac1m\sum_i(\hat{p}_k^{(i)}-y_k^{(i)})\mathbf{x}^{(i)}$.

@fig f10_softmax_regions | Softmax regression with three classes. Each pair of classes is separated by a straight line, and probability changes smoothly between regions.

```python
softmax_reg = LogisticRegression(C=30)       # multinomial by default for >2 classes
softmax_reg.fit(iris.data[["petal length (cm)", "petal width (cm)"]], iris.target)
softmax_reg.predict_proba([[5, 2]]).round(2)  # [[0.  , 0.04, 0.96]]
```

!!! intuition "You'll meet softmax again, everywhere"
    The last layer of every neural-network classifier is a softmax regression on learned features. A language model choosing the next word is a softmax over 50,000–250,000 words. Attention weights in transformers are softmaxes over positions. And the training loss of all of them is the cross-entropy you just learned.

!!! pitfall "Numerical stability"
    Computing $e^{1000}$ overflows. Implementations subtract the largest score before exponentiating ($\operatorname{softmax}(\mathbf{s}) = \operatorname{softmax}(\mathbf{s}-\max\mathbf{s})$, mathematically identical) and fuse softmax with the log in the loss (`log_softmax`, `CrossEntropyLoss` taking raw logits). Never apply softmax yourself and then pass probabilities to a loss that expects logits.

## The perceptron

CS229 introduces a historical cousin. The **perceptron** (Rosenblatt, 1957) uses a hard threshold instead of the sigmoid: $h(\mathbf{x}) = 1$ if $\boldsymbol\theta^\top\mathbf{x}\ge0$, else 0 (or ±1). Its learning rule looks just like logistic regression's:

$$\boldsymbol\theta \leftarrow \boldsymbol\theta + \eta\left(y^{(i)} - h(\mathbf{x}^{(i)})\right)\mathbf{x}^{(i)},$$

which only changes anything when an example is misclassified. If the classes are linearly separable, the perceptron is guaranteed to find a separating boundary in a finite number of mistakes. But it outputs no probabilities, it isn't derived from a likelihood, and on non-separable data it never settles. It is, however, the ancestor of the artificial neuron (Chapter 20).

@fig f10_perceptron | The perceptron learning separable data. Each mistake rotates the boundary until every point is on the right side.

## Generalised Linear Models

Step back and look at what we have: linear regression (Gaussian noise, output = $\boldsymbol\theta^\top\mathbf{x}$), logistic regression (Bernoulli labels, output = $\sigma(\boldsymbol\theta^\top\mathbf{x})$), softmax regression (categorical labels, output = softmax). CS229 shows these are all members of one family, the **Generalised Linear Models (GLMs)**.

### The exponential family

A distribution belongs to the **exponential family** if it can be written

$$p(y;\eta) = b(y)\exp\left(\eta^\top T(y) - a(\eta)\right),$$

with natural parameter $\eta$, sufficient statistic $T(y)$ (often just $y$), and log-partition function $a(\eta)$ that makes it sum to 1. The Gaussian, Bernoulli, categorical, Poisson, exponential, gamma, beta and Dirichlet distributions all fit this form. For the Bernoulli, rewriting $\phi^y(1-\phi)^{1-y}$ gives $\eta = \log\frac{\phi}{1-\phi}$, so $\phi = \frac{1}{1+e^{-\eta}}$: the sigmoid falls out of the maths, it wasn't an arbitrary choice.

### Three assumptions make a GLM

1. $y\mid\mathbf{x};\boldsymbol\theta$ follows an exponential-family distribution with natural parameter $\eta$.
2. We want to predict $\mathbb{E}[T(y)\mid\mathbf{x}]$ (usually the mean).
3. The natural parameter is linear in the inputs: $\eta = \boldsymbol\theta^\top\mathbf{x}$.

The function mapping $\eta$ to the mean, $g(\eta) = \mathbb{E}[y;\eta]$, is the **canonical response function** (its inverse is the **link function**).

@fig f10_glm | The GLM recipe and its most common members.

Every GLM has the same beautiful properties: the log-likelihood is concave (so training finds the global optimum), and the gradient update is always $\boldsymbol\theta \leftarrow \boldsymbol\theta + \eta\,(y - h_{\boldsymbol\theta}(\mathbf{x}))\,\mathbf{x}$. Pick the distribution that matches your target and the model designs itself:

- Counts (website visits per hour, insurance claims, accidents): **Poisson regression**, $\mathbb{E}[y] = e^{\boldsymbol\theta^\top\mathbf{x}}$, always positive.
- Positive, right-skewed amounts (claim sizes, durations): **Gamma regression** with a log link.
- Zero-inflated mixtures of the two (total claims): **Tweedie** regression.

@fig f10_poisson | Accident counts against traffic. Linear regression predicts negative counts at the left; Poisson regression's exponential mean stays positive and curves with the data.

```python
from sklearn.linear_model import PoissonRegressor, GammaRegressor, TweedieRegressor
PoissonRegressor(alpha=1e-3).fit(X, counts)
```

!!! fun "The most honest classifier"
    Ask logistic regression whether your startup will succeed and it won't say "yes" or "no". It'll say "0.31". Then it'll show you the coefficient for "has a working product" and quietly let you draw your own conclusions.

!!! summary
    - Logistic regression models $P(y=1\mid\mathbf{x}) = \sigma(\boldsymbol\theta^\top\mathbf{x})$; the decision boundary $\boldsymbol\theta^\top\mathbf{x}=0$ is linear; weights change the **log-odds**.
    - Train by minimising **log loss / binary cross-entropy** = maximum Bernoulli likelihood; convex; gradient = (p̂ − y)·x.
    - Regularised by default; **C = 1/α**; add polynomial features for curved boundaries.
    - Multiclass: **OvR, OvO**, or **softmax regression** with **cross-entropy** loss.
    - The **perceptron** uses a hard threshold and only updates on mistakes.
    - **GLMs** unify linear, logistic, softmax, Poisson and gamma regression via the **exponential family** and a linear natural parameter.

!!! check
    1. If $\boldsymbol\theta^\top\mathbf{x} = 0$, what probability does logistic regression output? <span class="ans">Answer: 0.5.</span>
    2. A coefficient of 1.1 for a binary feature means what for the odds? <span class="ans">Answer: the odds are multiplied by e^1.1 ≈ 3.</span>
    3. You decrease C from 1 to 0.01. What happens to the model? <span class="ans">Answer: stronger regularisation; smaller weights, simpler boundary, possibly underfitting.</span>
    4. Why does softmax use exponentials? <span class="ans">Answer: to make all scores positive and differentiable while preserving their order, so they can be normalised into probabilities.</span>
    5. Which GLM would you use for the number of customer calls per hour? <span class="ans">Answer: Poisson regression.</span>

!!! interview
    - *"Why is it called logistic *regression* if it's a classifier?"* It regresses the log-odds (a continuous quantity) on the features.
    - *"Derive the gradient of the log loss."* Show the σ' cancellation.
    - *"Why not use MSE for logistic regression?"* With the sigmoid, MSE is non-convex (many local minima) and gives tiny gradients for confident mistakes; log loss is convex and matches the Bernoulli likelihood.
    - *"Softmax vs multiple sigmoids?"* Softmax for mutually exclusive classes; independent sigmoids for multi-label problems where several can be true.

!!! source
    Based on Géron Chapter 4 (logistic regression, estimating probabilities, training and cost function, decision boundaries, softmax regression); Stanford CS229 Lectures 3–4 (logistic regression, Newton's method, the perceptron, exponential family and GLMs, softmax regression); and CampusX *100 Days of ML*, Days 59–63 (logistic regression: perceptron trick, sigmoid, loss function, gradient descent, softmax regression, polynomial features and hyperparameters).
