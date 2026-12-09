---
title: Generative Classifiers: GDA and Naive Bayes
short: GDA and Naive Bayes
subtitle: Model what each class looks like, then let Bayes decide
quip: "Instead of asking 'is this a cat or a dog?', I'll learn what cats look like, learn what dogs look like, and see which one this thing resembles more. Very scientific. Slightly judgemental."
learn: Contrast discriminative models, p(y|x), with generative models, p(x|y)p(y) | Fit Gaussian Discriminant Analysis and explain why a shared covariance gives a linear boundary (LDA) and separate ones a quadratic boundary (QDA) | Show that GDA implies a logistic posterior, and when to prefer each | Build a Naive Bayes spam filter with Bernoulli and multinomial event models | Apply Laplace smoothing and log-probabilities | Use Gaussian Naive Bayes for continuous features
mood: smirk
---

## Two ways to build a classifier

Every classifier so far has been **discriminative**: it models $p(y\mid\mathbf{x})$ directly, or simply learns a boundary. Logistic regression asks "given these features, how likely is each class?" and draws a line.

A **generative** classifier takes the opposite route. It models how the data of each class is *generated*: the class prior $p(y)$ (how common each class is) and the class-conditional distribution $p(\mathbf{x}\mid y)$ (what instances of that class look like). To classify a new instance, it applies Bayes' rule:

$$p(y\mid\mathbf{x}) = \frac{p(\mathbf{x}\mid y)\,p(y)}{p(\mathbf{x})}, \qquad \hat{y} = \arg\max_y\; p(\mathbf{x}\mid y)\,p(y).$$

The denominator $p(\mathbf{x}) = \sum_y p(\mathbf{x}\mid y)p(y)$ is the same for every class, so we can ignore it when we only need the most likely class.

@fig f12_disc_gen | Discriminative models learn the boundary; generative models learn a description of each class and derive the boundary from it.

Generative models can do things discriminative ones can't: generate new examples, detect inputs unlike any class (low $p(\mathbf{x})$), and handle missing features naturally. They're also extremely data-efficient when their assumptions are roughly right. Modern generative AI (Chapter 32) takes the "model $p(\mathbf{x})$" idea to its extreme.

## Gaussian Discriminant Analysis

### The multivariate normal distribution

GDA assumes each class's features follow a **multivariate Gaussian** with mean vector $\boldsymbol\mu\in\mathbb{R}^n$ and covariance matrix $\boldsymbol\Sigma\in\mathbb{R}^{n\times n}$:

$$p(\mathbf{x};\boldsymbol\mu,\boldsymbol\Sigma) = \frac{1}{(2\pi)^{n/2}|\boldsymbol\Sigma|^{1/2}}\exp\!\left(-\tfrac12(\mathbf{x}-\boldsymbol\mu)^\top\boldsymbol\Sigma^{-1}(\mathbf{x}-\boldsymbol\mu)\right).$$

The mean sets the centre; the covariance sets the shape. Its diagonal holds each feature's variance (the spread along each axis) and its off-diagonal entries the covariances (the tilt). The quantity $(\mathbf{x}-\boldsymbol\mu)^\top\boldsymbol\Sigma^{-1}(\mathbf{x}-\boldsymbol\mu)$ is the squared **Mahalanobis distance**: a distance that accounts for spread and correlation.

@fig f12_mvn | Contours of 2-D Gaussians. Changing the covariance stretches the bell along the axes or tilts it.

### The model

For binary classification, GDA assumes

$$y\sim\text{Bernoulli}(\phi), \qquad \mathbf{x}\mid y=0\sim\mathcal{N}(\boldsymbol\mu_0,\boldsymbol\Sigma), \qquad \mathbf{x}\mid y=1\sim\mathcal{N}(\boldsymbol\mu_1,\boldsymbol\Sigma).$$

Note the **shared covariance** $\boldsymbol\Sigma$. Maximising the joint likelihood $\prod_i p(\mathbf{x}^{(i)}, y^{(i)})$ gives intuitive closed-form answers, no gradient descent needed:

$$\phi = \frac1m\sum_i\mathbb{1}\{y^{(i)}=1\}, \qquad \boldsymbol\mu_k = \frac{\sum_i\mathbb{1}\{y^{(i)}=k\}\,\mathbf{x}^{(i)}}{\sum_i\mathbb{1}\{y^{(i)}=k\}}, \qquad \boldsymbol\Sigma = \frac1m\sum_i(\mathbf{x}^{(i)}-\boldsymbol\mu_{y^{(i)}})(\mathbf{x}^{(i)}-\boldsymbol\mu_{y^{(i)}})^\top .$$

In words: $\phi$ is the fraction of positive examples, each $\boldsymbol\mu_k$ is the average of its class, and $\boldsymbol\Sigma$ is the pooled covariance around the class means. Training is a single pass over the data.

@fig f12_gda_fit | GDA fits one Gaussian per class (sharing the same shape). The resulting boundary is a straight line, close to the one logistic regression finds.

### LDA and QDA

Because the two Gaussians share $\boldsymbol\Sigma$, the quadratic terms cancel when you compare their log-densities, and the decision boundary is **linear**. In scikit-learn this is `LinearDiscriminantAnalysis` (**LDA**). If each class gets its own covariance $\boldsymbol\Sigma_k$, the boundary becomes a quadratic curve: **Quadratic Discriminant Analysis (QDA)**. QDA is more flexible but has many more parameters to estimate ($n(n+1)/2$ per class), so it needs more data.

@fig f12_lda_qda | When one class is tight and the other spread out, QDA's curved boundary fits much better than LDA's straight line.

LDA has a second life as a **supervised dimensionality-reduction** technique: it projects data onto the directions that best separate the classes (at most $K-1$ of them), which is useful before visualisation or another classifier (Chapter 17).

```python
from sklearn.discriminant_analysis import (LinearDiscriminantAnalysis,
                                           QuadraticDiscriminantAnalysis)
lda = LinearDiscriminantAnalysis().fit(X_train, y_train)
lda.means_, lda.covariance_          # learned μ_k and shared Σ (store_covariance=True)
X_2d = LinearDiscriminantAnalysis(n_components=2).fit_transform(X, y)   # projection
qda = QuadraticDiscriminantAnalysis(reg_param=0.1).fit(X_train, y_train)
```

### GDA versus logistic regression

Here is a remarkable fact from CS229. If you take the GDA model and compute $p(y=1\mid\mathbf{x})$ with Bayes' rule, you get exactly

$$p(y=1\mid\mathbf{x}) = \frac{1}{1+\exp(-\boldsymbol\theta^\top\mathbf{x})}$$

for some $\boldsymbol\theta$ that depends on $\phi$, $\boldsymbol\mu_0$, $\boldsymbol\mu_1$ and $\boldsymbol\Sigma$. **GDA's posterior is a logistic function.**

@fig f12_posterior_sigmoid | Two Gaussian classes with equal variance. Applying Bayes' rule at every x produces a sigmoid-shaped posterior.

But the converse is false: a logistic posterior does not imply Gaussian classes (Poisson classes, for example, also give a logistic posterior). So:

- **GDA makes stronger assumptions.** When they hold (or nearly hold), GDA is *asymptotically efficient*: no model does better with lots of data, and it needs less data than logistic regression to reach good performance.
- **Logistic regression makes weaker assumptions**, so it is more **robust** when the data isn't Gaussian. With plenty of data, logistic regression is usually the safer default.

This is a recurring theme: stronger modelling assumptions mean better data efficiency when you're right, and worse performance when you're wrong.

## Naive Bayes

What if $\mathbf{x}$ is high-dimensional and discrete, like a document described by which of 50,000 vocabulary words it contains? Modelling $p(\mathbf{x}\mid y)$ in full would need $2^{50000}$ parameters per class. **Naive Bayes** makes a bold simplification.

### The naive assumption

Assume the features are **conditionally independent given the class**:

$$p(x_1,\ldots,x_n\mid y) = \prod_{j=1}^{n}p(x_j\mid y).$$

For spam: once you know an email is spam, knowing it contains "winner" tells you nothing more about whether it contains "free". That's obviously false (spammy words travel together), which is why the method is called *naive*. Yet it works remarkably well for text classification, and the reason is instructive: the classifier only needs to get the *ranking* of classes right, not the exact probabilities. Correlated evidence gets double-counted, which makes the probabilities over-confident but usually leaves the winner unchanged.

@fig f12_naive_assumption | Naive Bayes replaces a correlated joint distribution with a product of independent pieces.

### A spam filter by hand

Represent each email as a binary vector: $x_j = 1$ if vocabulary word $j$ appears. Training is just counting:

$$\phi_{j\mid y=1} = \frac{\#\{\text{spam emails containing word } j\}}{\#\{\text{spam emails}\}}, \quad \phi_{j\mid y=0} = \frac{\#\{\text{ham emails containing word } j\}}{\#\{\text{ham emails}\}}, \quad \phi_y = \frac{\#\{\text{spam}\}}{m}.$$

@fig f12_nb_words | The learned word probabilities for each class.

To classify a new email, multiply the prior by the probability of each word's presence (and of each absent word's absence, in the full Bernoulli model) and compare classes:

@fig f12_nb_calc | Naive Bayes on a three-word email (showing only the words present). Spam wins by a mile.

### Laplace smoothing

Now an email arrives containing "NeurIPS", a word that never appeared in any training spam. The estimate $p(\text{NeurIPS}\mid\text{spam}) = 0/n = 0$, so the product for spam is zero, and the same happens for ham if the word never appeared there either: $0/0$, and the classifier breaks. Even worse, a single unseen word can veto an otherwise overwhelming case.

**Laplace smoothing** (add-one smoothing) pretends every outcome was seen once more than it was:

$$\phi_{j\mid y=1} = \frac{1 + \#\{\text{spam emails containing word } j\}}{2 + \#\{\text{spam emails}\}}$$

(the 2 is the number of possible values of $x_j$; with $k$ possible values you add $k$). Seen words barely change; unseen words get a small non-zero probability. The general version adds $\alpha$ instead of 1 (`alpha` in scikit-learn), and is the MAP estimate under a uniform Dirichlet prior.

@fig f12_laplace | Without smoothing, an unseen word gets probability zero and destroys the product. Add-one smoothing fixes this.

### Work in log space

Multiplying hundreds of probabilities like 0.001 underflows to 0.0 in floating point. Always sum logs instead:

$$\hat{y} = \arg\max_y\left[\log p(y) + \sum_j\log p(x_j\mid y)\right].$$

This also reveals that Naive Bayes is a **linear classifier** in log space: a weighted sum of features plus a bias.

### Event models: Bernoulli vs multinomial

There are two common ways to model text:

- **Multivariate Bernoulli:** each vocabulary word is present or absent (counts ignored). Absent words also contribute evidence.
- **Multinomial:** the document is a sequence of words drawn from a class-specific word distribution, so counts matter: "free" appearing five times is stronger evidence than once. Smoothed estimate: $\phi_{k\mid y} = \frac{1+\text{count of word }k\text{ in class }y}{|V| + \text{total words in class }y}$.

The multinomial model usually wins for text classification. Variants include **Complement NB** (better with imbalanced classes) and the **Categorical NB** for general categorical features.

@fig f12_event_models | The same email under the two event models.

```python
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB, BernoulliNB, GaussianNB, ComplementNB
from sklearn.pipeline import make_pipeline

spam_clf = make_pipeline(CountVectorizer(stop_words="english"), MultinomialNB(alpha=1.0))
spam_clf.fit(train_texts, train_labels)
spam_clf.predict(["Congratulations, you are a winner! Click for free money"])
```

### Gaussian Naive Bayes

For continuous features, model each one, within each class, as a 1-D Gaussian with its own mean and variance. This is GDA with a **diagonal** covariance matrix (no correlations). It's fast, needs very little data, and is a decent baseline.

@fig f12_gaussian_nb | Gaussian Naive Bayes on two iris features: one bell curve per feature per class.

### Strengths and weaknesses

| Strengths | Weaknesses |
|---|---|
| Trains in one pass (just counts); extremely fast | Independence assumption is usually false |
| Works with tiny datasets and huge vocabularies | Probabilities are poorly calibrated (over-confident) |
| Handles many classes naturally; easy online updates | Can't learn feature interactions |
| Robust to irrelevant features | Continuous features need a distribution assumption |
| A strong baseline for text (spam, sentiment, topic) | Usually beaten by logistic regression with enough data |

A classic study by Ng and Jordan (2002) showed the generative–discriminative trade-off in action: Naive Bayes reaches its (higher) asymptotic error much faster, while logistic regression eventually wins with enough data.

!!! fun "Naive Bayes, the overconfident friend"
    Sees the word "free" in your email: "SPAM. 99.97% sure." Sees "free" and "lunch" from your manager: "SPAM. 99.4% sure." It's not *wrong* that often, but it is never, ever unsure.

!!! summary
    - **Discriminative** models learn $p(y\mid\mathbf{x})$; **generative** models learn $p(\mathbf{x}\mid y)$ and $p(y)$ and use **Bayes' rule**.
    - **GDA** models each class as a Gaussian. Shared covariance → linear boundary (**LDA**); per-class covariance → quadratic (**QDA**). Parameters have closed forms (class fractions, means, pooled covariance).
    - GDA implies a **logistic posterior**; GDA is more data-efficient when Gaussian assumptions hold, logistic regression is more robust otherwise.
    - **Naive Bayes** assumes conditional independence of features given the class; training is counting.
    - Use **Laplace smoothing** for unseen values and **log probabilities** to avoid underflow.
    - **Bernoulli** vs **multinomial** event models for text; **Gaussian NB** for continuous features.

!!! check
    1. What are the parameters of a two-class GDA model? <span class="ans">Answer: φ (class prior), μ₀, μ₁ (class means) and the shared covariance Σ.</span>
    2. Why is LDA's boundary linear? <span class="ans">Answer: with a shared covariance, the quadratic terms in the two log-densities cancel when compared.</span>
    3. Why does Naive Bayes need Laplace smoothing? <span class="ans">Answer: an unseen word would get probability 0 and zero out the whole product.</span>
    4. Which Naive Bayes variant would you use for word counts? <span class="ans">Answer: multinomial NB.</span>
    5. Logistic regression or GDA with 1 million examples of clearly non-Gaussian data? <span class="ans">Answer: logistic regression; it makes weaker assumptions and has enough data.</span>

!!! interview
    - *"What's 'naive' about Naive Bayes, and why does it still work?"* Conditional independence; classification needs only the argmax, not calibrated probabilities.
    - *"Generative vs discriminative models?"* p(x|y)p(y) vs p(y|x); data efficiency vs robustness; GDA vs logistic regression.
    - *"How would you build a quick spam classifier?"* Bag-of-words / TF-IDF + multinomial Naive Bayes or logistic regression as a baseline.

!!! source
    Based on Stanford CS229 Lecture 5 (generative learning algorithms: GDA, the GDA–logistic regression relationship, Naive Bayes, Laplace smoothing) and Lecture 6 (multinomial event model); CampusX *100 Days of ML* (Naive Bayes series: probability recap, intuition, the mathematics, Gaussian NB, text classification with NB); and scikit-learn's discriminant analysis and naive Bayes modules.
