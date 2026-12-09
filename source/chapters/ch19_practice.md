---
title: Learning Theory and Practical ML Advice
short: Practical ML
subtitle: Why learning works at all, and what to do when it doesn't
quip: "When my model fails, I used to try random things until it worked. Andrew Ng calls this 'not a strategy'. This chapter is the strategy."
learn: Explain the gap between training error and generalisation error, and the role of model complexity and sample size | Read Hoeffding-style bounds and the idea of VC dimension | Diagnose bias, variance, avoidable bias and data mismatch, and choose the right fix | Run error analysis, ablative analysis and ceiling analysis | Tell whether a problem lies in the optimiser or the objective | Design, deploy, A/B test, monitor and govern ML systems responsibly
mood: worried
---

## Why does learning work at all?

We train on a finite sample and hope the model works on data it has never seen. Why should that be possible? Learning theory, covered in CS229 Lecture 9, makes the question precise.

### Training error vs generalisation error

Assume training and test examples are drawn **independently from the same distribution** $\mathcal{D}$ (the IID assumption; everything below breaks without it). For a hypothesis (model) $h$:

- The **training error** (empirical risk) is the fraction of training examples it gets wrong: $\hat\varepsilon(h) = \frac1m\sum_{i=1}^m\mathbb{1}\{h(\mathbf{x}^{(i)})\neq y^{(i)}\}$.
- The **generalisation error** is the probability of a mistake on a fresh example: $\varepsilon(h) = P_{(\mathbf{x},y)\sim\mathcal{D}}(h(\mathbf{x})\neq y)$.

**Empirical risk minimisation (ERM)** picks the hypothesis with the lowest training error from a class $\mathcal{H}$ (all linear classifiers, all depth-5 trees…). The question is how far $\varepsilon$ can be from $\hat\varepsilon$.

@fig f19_gap | The generalisation gap shrinks as the training set grows, roughly like the square root of model complexity divided by m.

### Two tools: the union bound and Hoeffding's inequality

- **Union bound:** $P(A_1\cup\cdots\cup A_k)\le P(A_1)+\cdots+P(A_k)$.
- **Hoeffding's inequality:** the average of $m$ independent Bernoulli($\phi$) variables, $\hat\phi$, satisfies
$$P(|\phi-\hat\phi|>\gamma)\le2\exp(-2\gamma^2m).$$
Averages concentrate around their mean exponentially fast as $m$ grows. For one fixed hypothesis, training error is an average of Bernoulli "mistake" variables, so it is close to the true error with high probability.

@fig f19_hoeffding | Running averages of coin flips with a 30% chance of "error". All of them settle inside the shrinking Hoeffding band.

### Uniform convergence for a finite hypothesis class

ERM picks the *best-looking* hypothesis, so we need *every* hypothesis's training error to be accurate at once. Applying Hoeffding to each of the $k = |\mathcal{H}|$ hypotheses and the union bound over them gives: with probability at least $1-\delta$, for all $h\in\mathcal{H}$,

$$|\varepsilon(h)-\hat\varepsilon(h)|\le\sqrt{\frac{1}{2m}\log\frac{2k}{\delta}}.$$

Consequently, the hypothesis $\hat h$ chosen by ERM is nearly as good as the best one in the class, $h^*$:

$$\varepsilon(\hat h)\le\underbrace{\varepsilon(h^*)}_{\text{bias-like}} + \underbrace{2\sqrt{\frac{1}{2m}\log\frac{2k}{\delta}}}_{\text{variance-like}} .$$

This is the bias–variance trade-off in theorem form. A bigger class (larger $k$) can only lower the first term (a better best hypothesis) but raises the second; more data shrinks the second. Turning it around gives the **sample complexity**: to guarantee the gap is at most $\gamma$ with probability $1-\delta$ you need $m \ge \frac{1}{2\gamma^2}\log\frac{2k}{\delta}$ examples, only **logarithmic** in the number of hypotheses.

### Infinite classes and the VC dimension

Linear classifiers form an infinite class. The trick is to measure a class's capacity by how many points it can **shatter**: a class shatters a set of points if, for *every* possible labelling of those points, some hypothesis in the class realises it. The **Vapnik–Chervonenkis (VC) dimension** is the size of the largest set the class can shatter. Lines in 2-D can shatter 3 points (in general position) but no set of 4, so their VC dimension is 3; linear classifiers in $n$ dimensions have VC dimension $n+1$.

@fig f19_shatter | Three points, eight labellings, a separating line for each: the points are shattered.

Vapnik's theorem replaces $\log k$ with the VC dimension $d$: the gap is roughly $O\left(\sqrt{\frac{d}{m}\log\frac{m}{d}}\right)$. Practical takeaway: **the number of training examples needed grows roughly linearly with the number of (effective) parameters.**

!!! intuition "What theory does and doesn't tell you"
    These bounds are usually far too loose to predict actual test error, and deep networks with millions of parameters generalise much better than VC bounds suggest (because of implicit regularisation, data structure and the optimiser). But the qualitative lessons hold: more complex models need more data, IID data is essential, and the gap between training and test error is the quantity to watch.

## Diagnosing a model: bias, variance and beyond

Andrew Ng's practical advice, given in CS229 and his *Machine Learning Yearning*, centres on diagnosing **what kind of problem you have before trying fixes**. Teams waste months collecting more data for a model that underfits, or building bigger models when the data is mislabelled.

### Avoidable bias and variance

Compare three numbers:

- **Human-level (or best achievable) error**, a proxy for the irreducible **Bayes error**.
- **Training error.**
- **Dev (validation) error.**

The gap between human-level and training error is **avoidable bias**; the gap between training and dev error is **variance**. Work on whichever is larger.

@fig f19_avoidable | Left: training error is far above human level, so reduce bias. Right: training error is near human level but dev error is much higher, so reduce variance.

| Problem | Symptoms | Fixes |
|---|---|---|
| High avoidable bias (underfitting) | training error ≫ human level | bigger/more flexible model, better features, train longer, better optimiser, less regularisation, different architecture |
| High variance (overfitting) | dev error ≫ training error | more data, data augmentation, regularisation (L2, dropout, early stopping), feature selection, simpler model, ensembles |
| Both | both gaps large | fix bias first, then variance |

@fig f19_recipe | A basic recipe for improving a model, in the order of the questions to ask.

### Data mismatch and the train-dev set

When training data comes from a different distribution than production (Chapter 1's web photos vs phone photos), carve a **train-dev set** out of the training distribution. Now you have four errors to compare:

@fig f19_mismatch | Comparing human, train, train-dev, dev and test errors isolates avoidable bias, variance, data mismatch and dev-set overfitting.

If dev error is much higher than train-dev error, the problem is **data mismatch**: make the training data more like the production data (collect more of it, synthesise it, or transform the training data). If test error is much higher than dev error, you have overfit the dev set by tuning on it too much; get a fresh, larger dev set.

### Is it the algorithm or the objective?

CS229's helicopter-control and spam examples teach a subtle diagnostic. Suppose you trained with Bayesian logistic regression (objective $J$) and it's worse than an SVM on what you actually care about (say, weighted accuracy). Is the **optimiser** not converging, or is the **objective** the wrong thing to optimise? Compare the objective values: if the SVM's parameters achieve a *higher* $J$ than your trained model, your optimiser failed to find the maximum (run longer, use Newton's method). If your model achieves higher $J$ but worse accuracy, then maximising $J$ isn't what you want: **change the objective** (different loss, regulariser, or class weights).

## Error analysis

When performance stalls, look at the mistakes. Ng's procedure:

1. Take a sample of around 100 dev-set examples the model gets wrong.
2. Look at each by hand and tag the possible causes in a spreadsheet (blurry image, label error, rare category, unusual lighting…). An example can have several tags.
3. Count. The proportions tell you the **ceiling** on improvement from fixing each category.

@fig f19_error_analysis | Error analysis for a cat classifier. Fixing dogs-mislabelled-as-cats can remove at most 8% of errors; fixing blurry images up to 61%.

If only 5% of errors are dogs, even a perfect dog fix lowers a 10% error rate to 9.5%. Error analysis prevents months of work on the wrong thing. It also reveals **label noise**: if a significant fraction of "errors" are actually mislabelled examples, fix the labels in the dev and test sets (and consider the training set). Random label noise in large training sets is fairly tolerable; systematic noise is not.

### Ablative analysis

To understand which components of a working system matter, start from the full system and **remove** components one at a time, measuring the drop. If removing your fancy feature costs 0.1% while removing basic preprocessing costs 5%, you know where the value is. Ablations are standard in research papers.

### Ceiling analysis for pipelines

Many systems are pipelines (photo → background removal → face detection → feature segmentation → classifier). Which stage deserves effort? Replace each stage's output with ground truth, one stage at a time, and see how much the overall accuracy rises. The stage whose perfection would help most is where to work.

@fig f19_ceiling | Ceiling analysis. Perfect face detection would add almost 6 points; perfect background removal only 0.1.

## Practical data strategy

- **Set up dev and test sets early,** from the distribution you care about, big enough to detect the improvements you want (1,000–10,000 examples is common; 1% differences need thousands). Pick a **single-number evaluation metric** (or one optimising metric plus satisficing constraints such as "latency < 100 ms").
- **Iterate fast:** build a quick baseline in days, not weeks, then let error analysis guide you.
- **Data-centric AI:** for many applications, improving data quality (consistent labelling guidelines, relabelling ambiguous cases, covering rare cases) beats model tweaks.
- **Data augmentation and synthesis:** transform training examples in label-preserving ways (flips, crops, noise, paraphrases) or generate synthetic data, being careful the synthetic data covers the real variety.
- **Transfer learning:** start from a pretrained model when you have little data (Chapters 23 and 31).

## ML systems in production

A trained model is a small part of a working ML system. The rest is data pipelines, feature computation, serving, monitoring and governance, often called **MLOps**.

@fig f19_mlops | The ML system lifecycle. Every artefact (data, code, features, models) is versioned, and monitoring feeds back into retraining.

### Deployment patterns

- **Batch prediction:** score a whole table on a schedule (nightly churn scores). Simple and robust.
- **Online (real-time) serving:** a REST/gRPC API returns predictions in milliseconds (fraud checks at payment time). Requires features available at request time, with identical computation in training and serving to avoid **training–serving skew**; feature stores help.
- **Edge deployment:** models run on phones or devices (quantised, pruned, distilled models).
- **Rollout strategies:** shadow mode (new model runs silently alongside the old one), canary releases (a small percentage of traffic), blue–green switches, and rollback plans.

### A/B testing

Offline metrics don't guarantee business impact. An **A/B test** randomly splits users between the current model (A) and the new one (B) and compares a business metric (conversion, revenue, retention) with a statistical test (Chapter 2). Decide the sample size and duration in advance (power analysis), avoid peeking and stopping early, and watch guardrail metrics. Multi-armed bandits adaptively shift traffic towards the better variant.

@fig f19_ab | An A/B test. The observed lift is well outside what chance alone would produce.

### Monitoring and drift

- **Data drift (covariate shift):** the input distribution $P(\mathbf{x})$ changes (new customer segment, new device, inflation).
- **Concept drift:** the relationship $P(y\mid\mathbf{x})$ changes (fraudsters adapt; a pandemic changes buying behaviour).
- **Label shift:** class proportions change.

Monitor input feature distributions (statistical tests such as Kolmogorov–Smirnov, or the **Population Stability Index**, $\text{PSI} = \sum_b(a_b-e_b)\ln\frac{a_b}{e_b}$ over bins), prediction distributions, data-quality checks (missing values, out-of-range values), latency, and, when labels arrive, actual performance. Alert, investigate, retrain.

@fig f19_drift | Left: a feature's live distribution has shifted. Right: the PSI quantifies the shift (rule of thumb: < 0.1 stable, 0.1–0.25 watch, > 0.25 significant).

### Reproducibility

Fix random seeds, pin library versions, version datasets and models (DVC, MLflow, Weights & Biases), track every experiment's parameters and metrics, and keep training code in version control. Future-you will be grateful.

## Responsible ML

Models affect people's loans, jobs, medical care and freedom. Responsible practice includes:

- **Fairness:** models can reproduce or amplify historical biases in data. Audit performance across groups. Common criteria include *demographic parity* (equal positive rates), *equal opportunity* (equal true-positive rates) and *equalised odds* (equal TPR and FPR); they generally can't all hold at once, so choose consciously with stakeholders. Simply removing a sensitive attribute doesn't help if proxies (postcode, name) remain.
- **Interpretability:** use SHAP, permutation importance and partial dependence (Chapter 6) to explain models; prefer simpler models when stakes are high and accuracy is similar.
- **Privacy:** minimise and protect personal data; anonymise carefully (re-identification is easy); consider differential privacy and federated learning for sensitive data.
- **Robustness and safety:** test on edge cases and adversarial inputs; set fallbacks for low-confidence predictions; keep humans in the loop where errors are costly.
- **Documentation:** *model cards* and *datasheets* record intended use, training data, evaluation by subgroup and known limitations.

@fig f19_fairness | A fairness audit of a loan model. Group B is approved less often and, among people who would repay, approved less often too: an equal-opportunity gap worth investigating.

!!! fun "The ML engineer's three laws"
    1. It's always the data. 2. If it's not the data, it's a bug in the data pipeline. 3. If it's not a bug in the pipeline, check whether the test set was accidentally the training set. (It usually was.)

!!! summary
    - Under the **IID** assumption, training error estimates generalisation error; **Hoeffding** + **union bound** give uniform convergence; the gap grows with model capacity (log |H| or **VC dimension**) and shrinks with $\sqrt{m}$.
    - Diagnose before fixing: **avoidable bias** (human vs train), **variance** (train vs dev), **data mismatch** (train-dev vs dev), dev overfitting (dev vs test).
    - **Error analysis** on ~100 mistakes sets priorities; **ablative** and **ceiling analysis** find what matters in systems and pipelines.
    - Ask whether the **optimiser** or the **objective** is at fault.
    - Production ML needs versioning, appropriate **deployment patterns**, **A/B tests**, **drift monitoring** (PSI, KS) and retraining.
    - Build responsibly: **fairness** audits, interpretability, privacy, robustness, documentation.

!!! check
    1. Human error 0.5%, training 0.7%, dev 6%. What should you work on? <span class="ans">Answer: variance (overfitting): more data, regularisation, augmentation.</span>
    2. What's the VC dimension of linear classifiers in 3-D? <span class="ans">Answer: 4.</span>
    3. Train-dev error 2%, dev error 9%, training error 1.5%. Diagnosis? <span class="ans">Answer: data mismatch between training and dev distributions.</span>
    4. What is training–serving skew? <span class="ans">Answer: features or preprocessing computed differently in production than in training, degrading live performance.</span>
    5. Why might removing a "gender" column not make a model fair? <span class="ans">Answer: other features can act as proxies; fairness must be measured on outcomes across groups.</span>

!!! interview
    - *"Your model performs well offline but poorly in production. What could be wrong?"* Leakage, training–serving skew, data drift, distribution mismatch, wrong metric, bugs in feature pipelines.
    - *"How would you prioritise improvements to a model?"* Bias/variance diagnosis + error analysis on dev mistakes.
    - *"How do you monitor a deployed model?"* Input drift (PSI/KS), prediction drift, data quality, latency, delayed-label performance, business KPIs, alerting and retraining triggers.

!!! source
    Based on Stanford CS229 Lecture 9 (approximation/estimation error, ERM, union bound, Hoeffding's inequality, uniform convergence, sample complexity, VC dimension) and Lecture 13 (debugging ML algorithms, diagnostics for bias vs variance, optimisation vs objective, error analysis, ablative analysis, ceiling analysis); Géron Chapters 1–2 (testing and validating, data mismatch, launch/monitor/maintain); and CampusX's ML deployment and MLOps videos.
