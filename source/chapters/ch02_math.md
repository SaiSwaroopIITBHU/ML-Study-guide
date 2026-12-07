---
title: The Maths You Actually Need
short: Maths Essentials
subtitle: Vectors, slopes, chances and surprises, minus the fear
quip: "Don't panic. Every equation in this book is just a sentence written in a very compact language. I'll translate."
learn: Read vector and matrix notation and know what a dot product and matrix multiply *mean* | Explain derivatives, gradients and the chain rule, the engine of all model training | Use probability rules, Bayes' theorem and common distributions | Summarise data with statistics and run a basic hypothesis test | Understand entropy, cross-entropy and KL divergence, the losses behind classifiers and LLMs
mood: worried
---

## Why bother with maths?

You can train a model in three lines of scikit-learn without knowing any maths. You cannot, however, tell *why* it fails, choose between two models sensibly, read a paper, or answer the interviewer who asks "why does Lasso produce sparse weights?". This chapter gives you the minimum maths that makes the rest of the book readable. Each topic comes with the reason it matters.

@fig f02_mathmap | Each branch of maths and where it shows up in machine learning.

If you have studied these topics before, skim the figures and the boxes and move on. If not, read slowly; every later chapter leans on this one.

## Linear algebra: data as arrows and tables

### Scalars, vectors, matrices and tensors

- A **scalar** is a single number, like a temperature: $x = 23.5$. We write scalars in italic lowercase.
- A **vector** is an ordered list of numbers, like the features of one house: $\mathbf{x} = [1200, 3, 2.5]$ (area, bedrooms, distance to metro). We write vectors in bold lowercase. A vector with $n$ entries lives in $n$-dimensional space, written $\mathbf{x} \in \mathbb{R}^n$. By convention vectors are **columns**; the transpose $\mathbf{x}^\top$ turns a column into a row.
- A **matrix** is a rectangular table of numbers, written in bold uppercase. A dataset with $m$ rows (instances) and $n$ columns (features) is a matrix $\mathbf{X} \in \mathbb{R}^{m \times n}$. The entry in row $i$, column $j$ is $X_{ij}$.
- A **tensor** generalises to more axes. A colour image is a 3-D tensor (height × width × 3 colour channels); a batch of 32 images is a 4-D tensor. Deep-learning libraries such as PyTorch and TensorFlow are named after tensors because everything flowing through them is one.

You can picture a vector in two ways, both useful: as a **point** in space, or as an **arrow** from the origin to that point. The arrow picture makes operations visual.

### Vector operations

**Addition** adds entries one by one, $\mathbf{a} + \mathbf{b} = [a_1+b_1, \ldots, a_n+b_n]$. Geometrically you place the arrows tip to tail. **Scalar multiplication** $c\,\mathbf{a}$ stretches (or flips, if $c<0$) the arrow.

The **dot product** (or inner product) multiplies matching entries and adds them up:

$$\mathbf{a}\cdot\mathbf{b} = \mathbf{a}^\top\mathbf{b} = \sum_{i=1}^{n} a_i b_i .$$

It is the single most important operation in this book. A linear model's prediction is a dot product between a weight vector and a feature vector; every neuron computes one; attention in transformers compares words with dot products. Geometrically,

$$\mathbf{a}\cdot\mathbf{b} = \|\mathbf{a}\|\,\|\mathbf{b}\|\cos\theta,$$

where $\theta$ is the angle between the arrows. So the dot product is large and positive when the vectors point the same way, zero when they are perpendicular (*orthogonal*), and negative when they point in opposite directions. It measures **alignment**, which is why it is used as a similarity score.

@fig f02_vectors | Left: adding vectors tip to tail. Right: the dot product relates to the angle between two vectors and to the projection of one onto the other.

!!! example "Dot product as a recommendation score"
    Rate a movie on three features (action, romance, comedy): $\mathbf{m} = [0.9, 0.1, 0.4]$. Rate a user's taste on the same features: $\mathbf{u} = [0.8, 0.0, 0.6]$. Their dot product is $0.9\cdot0.8 + 0.1\cdot0 + 0.4\cdot0.6 = 0.96$, high, so recommend it. For a romance lover $\mathbf{u}' = [0.1, 0.9, 0.2]$ the score is $0.09 + 0.09 + 0.08 = 0.26$, low. Recommender systems learn such vectors automatically (Chapter 26).

### Norms: how long is a vector?

A **norm** measures the size of a vector. The two you will meet constantly are:

- **L2 norm** (Euclidean length): $\|\mathbf{x}\|_2 = \sqrt{\sum_i x_i^2}$. It's the straight-line distance from the origin, Pythagoras in $n$ dimensions.
- **L1 norm** (Manhattan length): $\|\mathbf{x}\|_1 = \sum_i |x_i|$. It's the distance a taxi drives on a grid of streets.

The distance between two points is the norm of their difference, $\|\mathbf{a}-\mathbf{b}\|$. Dividing a vector by its L2 norm gives a **unit vector** of length 1. The **cosine similarity** $\frac{\mathbf{a}\cdot\mathbf{b}}{\|\mathbf{a}\|\|\mathbf{b}\|} = \cos\theta$ is the dot product of the two unit vectors; it ignores length and only compares direction, which is how text embeddings are usually compared.

@fig f02_norms | The "unit circle" looks different for each norm. The pointy corners of the L1 diamond explain why L1 regularisation (Lasso) pushes weights to exactly zero (Chapter 9).

### Matrices as machines that transform space

Multiplying a matrix $\mathbf{A}$ by a vector $\mathbf{x}$ produces a new vector. Each entry of the result is the dot product of a row of $\mathbf{A}$ with $\mathbf{x}$:

$$(\mathbf{A}\mathbf{x})_i = \sum_j A_{ij}x_j .$$

A beautiful way to see this (popularised by 3Blue1Brown) is that a matrix **transforms the whole space**: it moves every point, keeping grid lines parallel and evenly spaced. The first column of $\mathbf{A}$ tells you where the horizontal unit vector lands, and the second column where the vertical one lands. Rotations, stretches, shears and reflections are all matrices.

@fig f02_matrix_transform | A 2×2 matrix as a transformation. The yellow unit square becomes a parallelogram whose area is multiplied by the determinant of A.

**Matrix–matrix multiplication** $\mathbf{C} = \mathbf{A}\mathbf{B}$ composes two transformations (first $\mathbf{B}$, then $\mathbf{A}$). Entry $C_{ij}$ is the dot product of row $i$ of $\mathbf{A}$ with column $j$ of $\mathbf{B}$, so the number of columns of $\mathbf{A}$ must equal the number of rows of $\mathbf{B}$. An $(m\times n)$ matrix times an $(n\times p)$ matrix gives an $(m\times p)$ matrix. Order matters: in general $\mathbf{A}\mathbf{B} \neq \mathbf{B}\mathbf{A}$.

@fig f02_matmul | Each output entry is a row-times-column dot product. Checking shapes like this catches most bugs in ML code.

!!! intuition "Why matrix multiplication is everywhere"
    If $\mathbf{X}$ holds 1,000 houses (rows) and 3 features (columns), and $\boldsymbol\theta$ holds 3 weights, then $\mathbf{X}\boldsymbol\theta$ is a vector of 1,000 predictions computed in one go. A neural-network layer with 3 inputs and 64 outputs is a $3\times64$ weight matrix; pushing a batch of 1,000 examples through it is a single $(1000\times3)(3\times64)$ multiplication. GPUs are, at heart, machines for multiplying matrices fast.

A few more facts you'll need:

- **Transpose:** $(\mathbf{A}^\top)_{ij} = A_{ji}$ (flip rows and columns), and $(\mathbf{A}\mathbf{B})^\top = \mathbf{B}^\top\mathbf{A}^\top$.
- **Identity:** $\mathbf{I}$ has ones on the diagonal and zeros elsewhere; $\mathbf{I}\mathbf{x} = \mathbf{x}$.
- **Inverse:** $\mathbf{A}^{-1}$ undoes $\mathbf{A}$, so $\mathbf{A}^{-1}\mathbf{A} = \mathbf{I}$. Only square matrices that don't squash space into a lower dimension have inverses.
- **Determinant** $\det(\mathbf{A})$: the factor by which $\mathbf{A}$ scales areas (volumes in 3-D). If it is zero, the matrix squashes space flat and has no inverse; we call it *singular*. This is what happens when two features are perfect copies of each other.
- **Rank:** the number of independent directions the matrix's output spans. A data matrix with redundant (linearly dependent) columns is *rank deficient*.
- **Symmetric** matrices satisfy $\mathbf{A} = \mathbf{A}^\top$. Covariance matrices are symmetric.

### Solving linear systems

Many problems boil down to "find $\mathbf{x}$ such that $\mathbf{A}\mathbf{x} = \mathbf{b}$". If $\mathbf{A}$ is invertible the answer is $\mathbf{x} = \mathbf{A}^{-1}\mathbf{b}$. Linear regression's closed-form solution (the *normal equation*, Chapter 7) is exactly such a system. In code you should almost never compute an inverse explicitly; use `np.linalg.solve` or a least-squares routine, which are faster and numerically safer.

### Eigenvectors and eigenvalues

Most vectors change direction when a matrix acts on them. A few special vectors only get stretched or shrunk. These are the **eigenvectors**, and the stretch factor is the **eigenvalue**:

$$\mathbf{A}\mathbf{v} = \lambda\mathbf{v}.$$

@fig f02_eigen | The matrix [[2,1],[1,2]] turns the unit circle into an ellipse. The two eigenvectors (red, blue) point along the ellipse's axes and are only stretched, by factors 3 and 1.

For a symmetric matrix, the eigenvectors are perpendicular to each other and form a natural set of axes for the data. **Principal Component Analysis** (Chapter 17) is literally "find the eigenvectors of the data's covariance matrix and keep the ones with the largest eigenvalues". Eigenvalues also describe curvature in optimisation (the Hessian's eigenvalues tell you whether a valley is a round bowl or a long narrow ravine) and stability of recurrent networks (Chapter 24).

A closely related tool is the **singular value decomposition (SVD)**, which factorises *any* matrix as $\mathbf{X} = \mathbf{U}\boldsymbol\Sigma\mathbf{V}^\top$: a rotation, a stretch along the axes, and another rotation. It is how PCA is computed in practice, and it powers recommender systems and data compression.

```python
import numpy as np
A = np.array([[2., 1.], [1., 2.]])
vals, vecs = np.linalg.eig(A)        # eigenvalues [3., 1.]
x = np.linalg.solve(A, [3., 3.])     # solves A x = b  -> [1., 1.]
U, S, Vt = np.linalg.svd(A)          # singular value decomposition
print(A @ vecs[:, 0], vals[0] * vecs[:, 0])   # identical: only stretched
```

## Calculus: the mathematics of change

Training a model means adjusting parameters to reduce an error. To know which way to adjust them, we need to know how the error *changes* when a parameter changes. That is exactly what derivatives measure.

### Derivatives

The **derivative** of a function $f(x)$ at a point is the slope of the curve there: how much $f$ changes per small change in $x$.

$$f'(x) = \frac{df}{dx} = \lim_{h\to0}\frac{f(x+h)-f(x)}{h}.$$

@fig f02_derivative | Left: the derivative is the slope of the tangent line, positive where the curve rises, negative where it falls, zero at the top of a hill or bottom of a valley. Right: the definition in action, slopes of ever-shorter secant lines approach the true slope.

The rules you'll use most:

| Function | Derivative | Note |
|---|---|---|
| $c$ (constant) | $0$ | |
| $x^n$ | $n x^{n-1}$ | power rule |
| $e^x$ | $e^x$ | its own derivative |
| $\ln x$ | $1/x$ | |
| $\sigma(x)=\frac{1}{1+e^{-x}}$ | $\sigma(x)(1-\sigma(x))$ | the sigmoid, used in logistic regression |
| $\tanh x$ | $1-\tanh^2 x$ | activation function |
| $\max(0,x)$ (ReLU) | $1$ if $x>0$, else $0$ | the most common activation |
| $a\,f + b\,g$ | $a f' + b g'$ | linearity |
| $f\,g$ | $f'g + f g'$ | product rule |

### The chain rule

Functions in ML are built by stacking simple functions: a neural network is a function of a function of a function. The **chain rule** says how to differentiate such compositions. If $y = f(u)$ and $u = g(x)$, then

$$\frac{dy}{dx} = \frac{dy}{du}\cdot\frac{du}{dx}.$$

In words: the overall rate of change is the product of the local rates along the path.

@fig f02_chain | The chain rule. Backpropagation (Chapter 21) is nothing more than applying this rule systematically, from the output back to every weight.

!!! example "Chain rule by hand"
    Let $y = (3x+1)^2$. Set $u = 3x+1$, so $y = u^2$. Then $dy/du = 2u$ and $du/dx = 3$, so $dy/dx = 2u\cdot3 = 6(3x+1)$. At $x=1$ the slope is 24. A neural network does exactly this, except with millions of nested functions, and a computer keeps track of the bookkeeping.

### Partial derivatives and the gradient

Models have many parameters, so the error is a function of many variables, $J(\theta_1, \theta_2, \ldots, \theta_n)$. The **partial derivative** $\partial J/\partial\theta_j$ is the slope along one axis while all other variables are frozen. Stack all partial derivatives into a vector and you get the **gradient**:

$$\nabla_{\boldsymbol\theta} J = \left[\frac{\partial J}{\partial\theta_1}, \frac{\partial J}{\partial\theta_2}, \ldots, \frac{\partial J}{\partial\theta_n}\right]^\top.$$

The gradient has a magic property: **it points in the direction of steepest ascent**, and its length says how steep the slope is. So to go downhill as fast as possible, step in the direction of the *negative* gradient. That one sentence is the whole of **gradient descent**, the algorithm that trains almost every model in this book:

$$\boldsymbol\theta \leftarrow \boldsymbol\theta - \eta\,\nabla_{\boldsymbol\theta}J(\boldsymbol\theta),$$

where $\eta$ (eta) is the step size, called the **learning rate**. Chapter 8 is devoted to it.

@fig f02_gradient | A loss surface seen from above (darker = higher). The red arrows show the gradient at each point, always pointing uphill and perpendicular to the contour lines. Gradient descent walks against them, towards the star.

!!! fun "The blindfolded hiker"
    You are blindfolded on a foggy mountain and want to reach the valley. You can't see anything, but you can feel the slope under your feet. Sensible plan: feel which way is steepest downhill, take a step, repeat. That is gradient descent. Taking giant leaps (high learning rate) might send you over the valley onto the next mountain; taking baby steps (low learning rate) means you'll arrive sometime next year.

### Jacobians and Hessians (just the names)

When a function outputs a vector instead of a number, its matrix of partial derivatives is the **Jacobian**. The matrix of *second* derivatives of a scalar function, $H_{ij} = \partial^2 J/\partial\theta_i\partial\theta_j$, is the **Hessian**; it describes curvature. Newton's method (Chapter 8) uses the Hessian to take smarter steps, and the CS229 derivation of logistic regression uses it. You won't need to compute these by hand.

### Convexity

A function is **convex** if the straight line between any two points on its graph lies above the graph, like a bowl. Convex functions have one global minimum and no traps, so gradient descent is guaranteed to find the bottom (with a suitable learning rate). The cost functions of linear regression, logistic regression and SVMs are convex. Neural network losses are not: they have many local minima, saddle points and plateaus, yet in practice gradient descent still finds very good solutions.

@fig f02_convex | Convex vs non-convex functions. On the right, a gradient-descent walker starting on the right-hand slope would settle in the local minimum.

## Probability: reasoning under uncertainty

Data is noisy, the future is uncertain, and many models output probabilities. Probability is the language for all of this.

### Events and the basic rules

A probability $P(A)$ is a number between 0 and 1 that measures how likely event $A$ is. The core rules:

- **Complement:** $P(\text{not }A) = 1 - P(A)$.
- **Addition:** $P(A \text{ or } B) = P(A) + P(B) - P(A \text{ and } B)$.
- **Conditional probability:** the probability of $A$ given that $B$ happened is $P(A\mid B) = \dfrac{P(A \text{ and } B)}{P(B)}$.
- **Multiplication:** $P(A \text{ and } B) = P(A\mid B)\,P(B)$.
- **Independence:** $A$ and $B$ are independent if knowing one tells you nothing about the other, i.e. $P(A\mid B) = P(A)$, equivalently $P(A\text{ and }B) = P(A)P(B)$.
- **Law of total probability:** $P(A) = \sum_k P(A\mid B_k)P(B_k)$ when the $B_k$ cover all possibilities without overlap.

### Bayes' theorem

Combining the multiplication rule written both ways gives **Bayes' theorem**, the formula for flipping a conditional probability around:

$$P(A\mid B) = \frac{P(B\mid A)\,P(A)}{P(B)}.$$

In ML language: $P(\text{hypothesis}\mid\text{data}) \propto P(\text{data}\mid\text{hypothesis})\times P(\text{hypothesis})$, or **posterior ∝ likelihood × prior**. Naive Bayes classifiers (Chapter 12) are built directly on it.

!!! example "The medical test that fools almost everyone"
    A disease affects 1% of people. A test catches 99% of sick people (*sensitivity*) but also wrongly flags 5% of healthy people (*false-positive rate*). You test positive. How worried should you be?

    Most people guess about 95–99%. Bayes says:
    $$P(\text{sick}\mid +) = \frac{0.99\times0.01}{0.99\times0.01 + 0.05\times0.99} = \frac{0.0099}{0.0594} \approx 0.17.$$
    Only 17%! Because healthy people vastly outnumber sick ones, the 5% of false alarms among the healthy swamp the true positives. Always ask about the **base rate**. This exact effect is why accuracy is a terrible metric for rare-event problems such as fraud (Chapter 11).

@fig f02_bayes | The same calculation with counts instead of percentages, which is the easiest way to get Bayes problems right.

### Random variables and distributions

A **random variable** is a quantity whose value depends on chance, such as the number of heads in ten flips or tomorrow's temperature. Its **distribution** says how likely each value is.

- A **discrete** variable takes countable values; its distribution is a **probability mass function** (PMF) giving $P(X=k)$ for each $k$.
- A **continuous** variable takes values on a continuum; its distribution is a **probability density function** (PDF) $p(x)$. Probabilities are *areas* under the density: $P(a\le X\le b) = \int_a^b p(x)\,dx$. The density itself can exceed 1; only the total area must equal 1.
- The **cumulative distribution function** (CDF) $F(x) = P(X\le x)$ works for both and rises from 0 to 1.

@fig f02_distributions | The distributions you will meet most often. Top: discrete. Bottom: continuous.

| Distribution | Models… | Parameters | Mean | Variance |
|---|---|---|---|---|
| Bernoulli | one yes/no trial (click or not) | $p$ | $p$ | $p(1-p)$ |
| Binomial | number of successes in $n$ trials | $n, p$ | $np$ | $np(1-p)$ |
| Categorical | one roll of a $K$-sided die (a word chosen by an LLM) | $p_1..p_K$ | | |
| Poisson | counts of rare events per interval (calls per hour) | $\lambda$ | $\lambda$ | $\lambda$ |
| Uniform | "anything in $[a,b]$ equally likely" | $a, b$ | $\frac{a+b}{2}$ | $\frac{(b-a)^2}{12}$ |
| Normal (Gaussian) | sums of many small effects (heights, errors) | $\mu, \sigma$ | $\mu$ | $\sigma^2$ |
| Exponential | waiting time between random events | $\lambda$ | $1/\lambda$ | $1/\lambda^2$ |

The **normal distribution** deserves special attention:

$$p(x) = \frac{1}{\sigma\sqrt{2\pi}}\exp\!\left(-\frac{(x-\mu)^2}{2\sigma^2}\right).$$

It is symmetric and bell-shaped, centred on the mean $\mu$, with spread set by the standard deviation $\sigma$. Linear regression assumes errors are normal (Chapter 7); Gaussian Discriminant Analysis and Gaussian mixtures assume each class or cluster is normal (Chapters 12, 18); and weights in neural networks are initialised from normal distributions. The **standard normal** has $\mu=0,\sigma=1$, and converting a value to it, $z = (x-\mu)/\sigma$, is called a **z-score**, the basis of *standardisation* in preprocessing (Chapter 5).

@fig f02_normal_rule | For any normal distribution, about 68% of values fall within one standard deviation of the mean, 95% within two and 99.7% within three. Values beyond three standard deviations are often treated as outliers.

### Expectation, variance and covariance

The **expected value** (mean) is the probability-weighted average: $\mathbb{E}[X] = \sum_k k\,P(X=k)$ or $\int x\,p(x)\,dx$. Expectation is linear: $\mathbb{E}[aX+bY] = a\mathbb{E}[X]+b\mathbb{E}[Y]$ always, even for dependent variables.

The **variance** measures spread around the mean: $\operatorname{Var}(X) = \mathbb{E}[(X-\mu)^2] = \mathbb{E}[X^2]-\mu^2$. The **standard deviation** $\sigma = \sqrt{\operatorname{Var}(X)}$ is in the same units as $X$.

**Covariance** measures whether two variables move together: $\operatorname{Cov}(X,Y) = \mathbb{E}[(X-\mu_X)(Y-\mu_Y)]$. Positive means they rise together; negative means one rises as the other falls. For a vector of features, all pairwise covariances form the **covariance matrix** $\boldsymbol\Sigma$, symmetric with variances on the diagonal. It is the matrix whose eigenvectors PCA finds.

### Joint, marginal and conditional distributions

With two variables, the **joint** distribution $p(x,y)$ gives the probability of each combination. Summing (or integrating) out one variable gives the **marginal**: $p(x) = \sum_y p(x,y)$. Dividing the joint by a marginal gives the **conditional**: $p(y\mid x) = p(x,y)/p(x)$. Supervised learning is often framed as estimating $p(y\mid\mathbf{x})$, the distribution of the label given the features. *Discriminative* models learn $p(y\mid\mathbf{x})$ directly; *generative* models learn $p(\mathbf{x}\mid y)$ and $p(y)$ and then apply Bayes (Chapter 12).

### Maximum likelihood estimation

Suppose you flip a coin 10 times and see 7 heads. What is your best estimate of $p$, the probability of heads? The **likelihood** of the data for a given $p$ is $L(p) = p^7(1-p)^3$. **Maximum likelihood estimation (MLE)** picks the $p$ that makes the observed data most probable. Because logs turn products into sums and don't change where the maximum is, we maximise the **log-likelihood** $\ell(p) = 7\ln p + 3\ln(1-p)$. Setting $\ell'(p) = 7/p - 3/(1-p) = 0$ gives $p = 0.7$, the obvious answer, now with a principled justification.

!!! intuition "MLE is the secret behind most loss functions"
    Assume Gaussian noise and maximise likelihood: you get **mean squared error** (linear regression). Assume Bernoulli labels: you get **log loss / binary cross-entropy** (logistic regression). Assume a categorical distribution over the next word: you get the **cross-entropy loss used to train every LLM**. CS229 derives all of these from one recipe, which we'll follow in Chapters 7 and 10.

## Statistics: describing data and drawing conclusions

Probability goes from a known model to data ("if the coin is fair, how likely are 7 heads?"). Statistics goes the other way, from data to conclusions about the model ("I saw 7 heads; is the coin fair?").

### Descriptive statistics

- **Central tendency:** the **mean** (average) is sensitive to outliers; the **median** (middle value when sorted) is robust to them; the **mode** is the most frequent value. Salaries are a classic case where mean ≫ median because a few huge values pull the mean up.
- **Spread:** **range** (max − min), **variance** and **standard deviation**, and the **interquartile range** IQR = Q3 − Q1, where Q1 and Q3 are the 25th and 75th **percentiles**. IQR is robust to outliers and is used to detect them (Chapter 5).
- **Shape:** **skewness** measures asymmetry (a long right tail means positive skew, common for incomes and prices); **kurtosis** measures how heavy the tails are.

The *sample* variance divides by $m-1$ instead of $m$ (Bessel's correction) because the sample mean is itself estimated from the same data, which makes the raw spread look slightly too small.

### Samples, populations and the Central Limit Theorem

We almost never see the whole **population**; we see a **sample** and estimate population quantities (*parameters*) from sample quantities (*statistics*). The magic that makes this work is the **Central Limit Theorem (CLT)**: whatever the shape of the population, the *average* of a large enough random sample is approximately normally distributed around the true mean, with standard deviation $\sigma/\sqrt{n}$, called the **standard error**.

@fig f02_clt | The Central Limit Theorem in action. The population is heavily skewed, yet averages of samples become more and more bell-shaped (and narrower) as the sample size n grows.

### Confidence intervals and hypothesis tests

A **95% confidence interval** for a mean is roughly $\bar{x}\pm1.96\,\frac{s}{\sqrt{n}}$. Its correct interpretation: if you repeated the whole sampling procedure many times, 95% of the intervals built this way would contain the true mean.

**Hypothesis testing** asks whether an observed effect could plausibly be due to chance:

1. State a **null hypothesis** $H_0$ (no effect: "the new website design has the same conversion rate") and an **alternative** $H_1$.
2. Compute a **test statistic** from the data.
3. Compute the **p-value**: the probability of seeing a result at least this extreme *if $H_0$ were true*.
4. If the p-value is below a pre-chosen **significance level** $\alpha$ (often 0.05), reject $H_0$.

Two errors are possible: a **Type I error** (false positive: rejecting a true $H_0$, probability $\alpha$) and a **Type II error** (false negative: missing a real effect). The **power** of a test is the probability of detecting a real effect.

| Test | Use it to… | Example |
|---|---|---|
| z-test / t-test | compare a mean to a value, or two means | Is average delivery time different after the change? |
| Paired t-test | compare before/after on the same subjects | Model A vs model B errors on the same test cases |
| Chi-square test | test independence of two categorical variables | Is churn related to subscription plan? |
| ANOVA | compare means of 3+ groups | Do three marketing campaigns differ in spend? |
| Mann–Whitney U | compare two groups without assuming normality | Skewed revenue per user |

!!! pitfall "What a p-value is NOT"
    A p-value of 0.03 does **not** mean "there is a 3% chance the null hypothesis is true", and it says nothing about how *big* or important the effect is. With huge samples, tiny useless effects become "significant". Always report effect sizes and confidence intervals too. And if you test 20 hypotheses at $\alpha = 0.05$, expect one false positive by luck alone.

### Correlation is not causation

The **Pearson correlation coefficient** is covariance rescaled to lie between −1 and +1:

$$r = \frac{\operatorname{Cov}(X,Y)}{\sigma_X\sigma_Y}.$$

$r=+1$ is a perfect increasing line, $r=-1$ a perfect decreasing line, $r=0$ no *linear* relationship. **Spearman's** correlation does the same on ranks and catches any monotonic relationship.

@fig f02_correlation | Scatter plots with different correlations. The last panel has a perfect (curved) relationship but correlation near zero: r only measures linear association.

Ice-cream sales and drownings are positively correlated, but ice cream doesn't cause drowning; hot weather drives both. A hidden common cause like this is called a **confounder**. Predictive models happily exploit correlations, which is fine for prediction but dangerous if you use the model to decide *interventions*. Causal questions need experiments (A/B tests) or causal-inference methods.

## Information theory: measuring surprise

Information theory, founded by Claude Shannon in 1948, provides the loss functions used to train classifiers and language models.

### Entropy

The **information** (surprise) of an event with probability $p$ is $-\log p$: rare events are surprising, certain events carry no information. **Entropy** is the average surprise of a distribution:

$$H(P) = -\sum_k p_k\log p_k .$$

With $\log_2$ it is measured in bits. A fair coin has entropy 1 bit; a coin that always lands heads has entropy 0. Decision trees use entropy to choose splits that make groups "purer" (Chapter 15).

### Cross-entropy and KL divergence

If the true distribution is $P$ but you use a model $Q$ to encode or predict it, your average surprise is the **cross-entropy**:

$$H(P,Q) = -\sum_k p_k\log q_k .$$

For classification, $P$ is the one-hot true label (all probability on the correct class $c$), so cross-entropy simplifies to $-\log q_c$: *minus the log of the probability the model gave the right answer*. Give the right class probability 0.9 and the loss is 0.105; give it 0.01 and the loss is 4.6. Confident mistakes are punished hard.

The extra surprise caused by using $Q$ instead of $P$ is the **Kullback–Leibler (KL) divergence**:

$$D_{\mathrm{KL}}(P\,\|\,Q) = \sum_k p_k\log\frac{p_k}{q_k} = H(P,Q) - H(P) \;\ge 0 .$$

It is zero only when $Q = P$, and it is not symmetric. KL divergence appears in variational autoencoders (Chapter 31), in t-SNE (Chapter 17), in knowledge distillation, and in RLHF, where it stops a fine-tuned LLM from drifting too far from its original behaviour (Chapter 30).

@fig f02_entropy | Left: entropy is highest when outcomes are equally likely. Right: the binary cross-entropy loss. Predicting 0.01 for the true class costs far more than predicting 0.4.

!!! example "Why LLM training loss is a cross-entropy"
    A language model reads "The cat sat on the" and outputs a probability for every word in its vocabulary. If the next word in the training text is "mat" and the model gave "mat" probability 0.25, the loss for this position is $-\ln 0.25 = 1.39$. Averaged over trillions of positions, training minimises exactly this number. The exponential of the average loss is called **perplexity**: a perplexity of 10 means the model is, on average, as uncertain as if it were choosing uniformly among 10 words.

!!! summary
    - **Vectors** are lists of numbers (points/arrows); **matrices** are tables that transform space. The **dot product** measures alignment and is the basic computation of linear models, neurons and attention.
    - **Norms** measure length (L2 = straight line, L1 = city blocks). **Cosine similarity** compares directions.
    - **Eigenvectors** are directions a matrix only stretches; PCA keeps the covariance matrix's top eigenvectors.
    - The **derivative** is a slope; the **gradient** collects partial derivatives and points uphill; **gradient descent** steps against it. The **chain rule** multiplies local slopes and powers backpropagation.
    - **Bayes' theorem**: posterior ∝ likelihood × prior. Watch base rates.
    - Know the **normal**, Bernoulli, binomial, categorical and Poisson distributions. **MLE** chooses parameters that make the data most probable, and it generates MSE and cross-entropy losses.
    - Describe data with mean/median, standard deviation/IQR and skew. The **CLT** makes sample means approximately normal. Use p-values carefully; correlation ≠ causation.
    - **Entropy** measures uncertainty; **cross-entropy** is the classification and LLM loss; **KL divergence** measures how far one distribution is from another.

!!! check
    1. What is the shape of $\mathbf{X}\boldsymbol\theta$ if $\mathbf{X}$ is $500\times8$ and $\boldsymbol\theta$ is $8\times1$? <span class="ans">Answer: 500×1, one prediction per instance.</span>
    2. Two embedding vectors have cosine similarity 0. What does that mean? <span class="ans">Answer: they are perpendicular, i.e. unrelated directions.</span>
    3. Differentiate $J(\theta) = (2\theta - 4)^2$ and find its minimum. <span class="ans">Answer: $J' = 4(2\theta-4) = 0 \Rightarrow \theta = 2$.</span>
    4. A model gives the true class probability 0.5. What is the cross-entropy loss (natural log)? <span class="ans">Answer: $-\ln0.5 \approx 0.693$.</span>
    5. Why is the median preferred over the mean for house prices? <span class="ans">Answer: house prices are right-skewed with extreme values; the median is robust to them.</span>

!!! interview
    - *"Explain Bayes' theorem with an example."* Use the medical-test example and emphasise the base rate.
    - *"What is a p-value?"* The probability of data at least this extreme if the null hypothesis is true, not the probability the null is true.
    - *"Why do we use log-likelihood instead of likelihood?"* Products of many small probabilities underflow to zero; logs turn them into sums, which are numerically stable and easier to differentiate, without moving the maximum.
    - *"What is the difference between covariance and correlation?"* Correlation is covariance normalised by both standard deviations, so it is unit-free and lies in [−1, 1].

!!! source
    Built from Stanford CS229 Lecture 2 and the linear-algebra/probability review sessions; CampusX *100 Days of ML* (descriptive statistics, distributions, Bayes and the statistics primers used before EDA); 3Blue1Brown's visual intuition for vectors, matrices and gradients; Géron Chapter 4 (gradients) and the information-theory sidebar on entropy and cross-entropy; Alammar & Grootendorst Chapter 3 (probability distributions over tokens).
