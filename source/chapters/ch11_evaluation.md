---
title: Evaluating and Tuning Models
short: Evaluation
subtitle: Confusion matrices, curves, cross-validation and honest scores
quip: "My spam filter is 99% accurate! …it just marks everything as 'not spam' and 99% of email isn't spam. Please don't promote me yet."
learn: Explain why accuracy misleads on imbalanced data | Read a confusion matrix and compute precision, recall, specificity, F1 and F-beta | Trade precision against recall by moving the decision threshold | Draw and interpret ROC and precision–recall curves and their AUCs | Evaluate multiclass, multilabel and probabilistic predictions (macro/micro averages, log loss, calibration) | Choose the right cross-validation scheme and tune hyperparameters without leaking information
mood: worried
---

## Accuracy is a trap

Classification **accuracy**, the fraction of correct predictions, is the first metric everybody reaches for. It is often the wrong one. Géron's example: on the MNIST handwritten-digit dataset, build a "5-detector" that answers "is this image a 5?". A classifier that *always says "not 5"* is right about 90% of the time, because only about 10% of the images are fives. In fraud detection with 0.1% fraud, the useless always-negative model scores 99.9%.

Accuracy is only meaningful when classes are balanced and all errors cost the same. Neither is usually true: missing a cancer (false negative) is far worse than a false alarm that leads to one more test. We need richer tools.

## The confusion matrix

Count, for each actual class, how many instances were predicted as each class. For binary problems this gives four numbers:

@fig f11_confusion | The confusion matrix. Rows are actual classes, columns are predicted classes (scikit-learn's convention).

- **True positives (TP):** positives correctly flagged.
- **True negatives (TN):** negatives correctly left alone.
- **False positives (FP, Type I error):** negatives wrongly flagged, false alarms.
- **False negatives (FN, Type II error):** positives missed.

```python
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
y_pred = cross_val_predict(clf, X_train, y_train, cv=3)   # clean out-of-fold predictions
confusion_matrix(y_train, y_pred)
# [[53892,   687],     TN  FP
#  [ 1891,  3530]]     FN  TP
```

### Metrics built from the confusion matrix

| Metric | Formula | Question it answers |
|---|---|---|
| **Accuracy** | $\frac{TP+TN}{TP+TN+FP+FN}$ | How often is the model right? |
| **Precision** | $\frac{TP}{TP+FP}$ | When it says "positive", how often is it right? |
| **Recall** (sensitivity, TPR) | $\frac{TP}{TP+FN}$ | Of all actual positives, how many did it catch? |
| **Specificity** (TNR) | $\frac{TN}{TN+FP}$ | Of all actual negatives, how many did it leave alone? |
| **False positive rate** | $\frac{FP}{FP+TN} = 1-\text{specificity}$ | How often are negatives falsely flagged? |
| **F1 score** | $\frac{2}{1/P + 1/R} = \frac{2PR}{P+R}$ | Harmonic mean of precision and recall |

@fig f11_prec_recall_visual | Precision looks inside the predicted-positive region: how many are truly positive? Recall looks at all true positives: how many were captured?

With the numbers above: precision = 3530 / (3530 + 687) = 84%, recall = 3530 / (3530 + 1891) = 65%. When this detector claims an image is a 5, it is right 84% of the time, but it only finds 65% of the fives.

The **F1 score** is the harmonic mean, which is dragged down by whichever of the two is lower: you only get a high F1 if both precision and recall are high. The general **F-beta** score lets you weigh recall $\beta$ times as much as precision:

$$F_\beta = (1+\beta^2)\frac{P\cdot R}{\beta^2P + R}.$$

Use $F_2$ when missing positives is costly (disease screening), $F_{0.5}$ when false alarms are costly (flagging a video as unsafe for kids, where you'd rather reject some safe ones than show one unsafe one).

@fig f11_fbeta | How F0.5, F1 and F2 respond to recall when precision is fixed.

!!! intuition "Which do I care about?"
    **Precision** matters when false positives are expensive: a spam filter that deletes your job offer, a recommendation that annoys the user, a fraud block on a genuine purchase. **Recall** matters when false negatives are expensive: cancer screening, detecting shoplifters, safety-critical defects. Ask: "Which mistake hurts more, and by how much?"

## The precision–recall trade-off

Most classifiers compute a **score** (a probability or a raw decision value) and compare it to a **threshold**. Raising the threshold makes the model more conservative: fewer, more confident positive predictions, so precision tends to rise and recall falls. Lowering it does the opposite. You cannot have both for free.

@fig f11_threshold | Moving the decision threshold along the score axis trades precision for recall.

scikit-learn's `predict()` uses a default threshold (0 for decision functions, 0.5 for probabilities), but you can choose your own:

```python
from sklearn.metrics import precision_recall_curve
y_scores = cross_val_predict(clf, X_train, y_train, cv=3, method="decision_function")
precisions, recalls, thresholds = precision_recall_curve(y_train, y_scores)
idx = (precisions >= 0.90).argmax()            # first threshold giving 90% precision
threshold_90 = thresholds[idx]
y_pred_90 = (y_scores >= threshold_90)
```

@fig f11_pr_threshold | Precision and recall as functions of the threshold. Precision can be bumpy (it may dip when the threshold rises), while recall can only go down.

!!! pitfall "Tune the threshold on validation data, never on the test set"
    The threshold is a hyperparameter. Pick it with cross-validated predictions or a validation set. Newer scikit-learn versions offer `TunedThresholdClassifierCV` to do this properly.

## ROC and precision–recall curves

### The ROC curve

The **receiver operating characteristic (ROC)** curve plots the **true positive rate** (recall) against the **false positive rate** for every possible threshold. A perfect classifier hugs the top-left corner; a random one follows the diagonal.

The **area under the ROC curve (ROC AUC)** summarises it in one number between 0.5 (random) and 1 (perfect). It has a lovely interpretation: **the probability that a randomly chosen positive gets a higher score than a randomly chosen negative.** It is threshold-independent and insensitive to class balance.

### The precision–recall curve

Plotting precision against recall directly gives the **PR curve**, summarised by **average precision** (AP, roughly the area under it). A random classifier's PR curve is a flat line at the positive-class rate.

@fig f11_pr_roc | Left: ROC curves and their AUCs. Right: the same models as precision–recall curves.

!!! intuition "ROC or PR?"
    When the positive class is **rare** or you care more about false positives than false negatives, prefer the **PR curve**. ROC curves can look great on very imbalanced data because the FPR's denominator (all the negatives) is huge, so many false positives barely move it. With 1 million negatives and 100 positives, 1,000 false alarms is an FPR of only 0.1%, yet precision is below 10%.

```python
from sklearn.metrics import roc_curve, roc_auc_score, average_precision_score
fpr, tpr, thresholds = roc_curve(y_train, y_scores)
roc_auc_score(y_train, y_scores)
average_precision_score(y_train, y_scores)
```

## Beyond binary

### Multiclass metrics

With $K$ classes the confusion matrix is $K\times K$. Per-class precision and recall are computed by treating each class as "positive" in turn, then combined:

- **Macro average:** mean of the per-class scores; every class counts equally (good when small classes matter).
- **Weighted average:** per-class scores weighted by class frequency.
- **Micro average:** pool all TP, FP and FN first; equals accuracy for single-label multiclass problems.

```python
from sklearn.metrics import classification_report
print(classification_report(y_test, y_pred, digits=3))   # per class + macro/weighted
```

### Error analysis

The confusion matrix is also a diagnostic tool. Normalise it by row and zero out the diagonal to see which mistakes dominate. On MNIST, typical confusions are 3↔5, 4↔9 and 7↔9. That suggests concrete fixes: more training examples of those digits, features that capture the differences (count closed loops: 8 has two, 6 one, 5 none), or preprocessing that centres and deskews digits.

@fig f11_multiclass_cm | A 10-class confusion matrix for digit recognition. Normalising rows and hiding the diagonal makes the main confusions jump out.

### Multilabel and multioutput

In **multilabel** classification each instance can have several labels at once (a photo containing Alice *and* Bob; a news article about politics *and* sport). Train one binary classifier per label (or a model that outputs several sigmoids) and evaluate each label's F1, then average. **Multioutput** classification generalises further: each output can be multiclass, such as a model that cleans noise from an image by predicting every pixel's intensity.

### Probabilistic predictions and calibration

When you use predicted probabilities directly (risk scores, expected costs, ranking), check them with **log loss** (cross-entropy, lower is better) and the **Brier score** (mean squared error of probabilities). Also check **calibration**: among all cases predicted at 70%, about 70% should be positive. A **reliability diagram** plots predicted probability against observed frequency.

@fig f11_calibration | A reliability diagram. Points below the diagonal at high probabilities mean the model is over-confident.

Logistic regression is usually well calibrated. Naive Bayes, SVMs, boosted trees and modern deep networks are often not. Fix with `CalibratedClassifierCV` (Platt scaling, a logistic fit on the scores, or isotonic regression), or temperature scaling for neural networks.

## Cross-validation done right

We met k-fold cross-validation in Chapters 1 and 3. Here are the variants and when to use each.

@fig f11_kfold | k-fold cross-validation. Every example is used for validation exactly once; the k scores give a mean and a spread.

- **KFold (k = 5 or 10):** the default for regression.
- **StratifiedKFold:** keeps class proportions in every fold; the default for classification in `cross_val_score`.
- **Leave-one-out (LOOCV):** k = m. Nearly unbiased but very expensive and high-variance; only for tiny datasets.
- **GroupKFold:** when several rows belong to the same entity (patient, user, machine), keep each group in a single fold, otherwise the model is validated on people it has already seen.
- **TimeSeriesSplit:** train on the past, validate on the following block; never shuffle time.
- **Repeated k-fold:** repeat with different shuffles to reduce the noise of the estimate.

@fig f11_cv_variants | Time-ordered splits and group splits prevent two common forms of leakage.

### Nested cross-validation

If you tune hyperparameters with cross-validation and report that same CV score, it is optimistically biased: you picked the best of many tries. To estimate how well the *whole tuning procedure* generalises, use **nested CV**: an inner loop chooses hyperparameters, and an outer loop evaluates the chosen configuration on folds the inner loop never saw.

@fig f11_nested | Nested cross-validation separates choosing hyperparameters from estimating performance.

```python
from sklearn.model_selection import GridSearchCV, cross_val_score, StratifiedKFold
inner = GridSearchCV(model, param_grid, cv=StratifiedKFold(3))
outer_scores = cross_val_score(inner, X, y, cv=StratifiedKFold(5), scoring="f1")
```

## Hyperparameter tuning

- **Grid search** tries every combination of the values you list. Exhaustive, but the cost multiplies with each hyperparameter, and it wastes trials on unimportant ones.
- **Random search** samples combinations from distributions (e.g. log-uniform for learning rates and regularisation strengths). With the same budget it tests many more distinct values of each hyperparameter, which matters because usually only a few hyperparameters really matter. Bergstra and Bengio showed it beats grid search in most practical settings.
- **Successive halving / Hyperband:** start many configurations on a small budget (few samples or epochs), keep the best fraction, give them more budget, repeat.
- **Bayesian optimisation** (Optuna, scikit-optimize, Hyperopt): build a model of "hyperparameters → score" from past trials and pick the next trial where improvement looks most likely.

@fig f11_grid_vs_random | With nine trials, grid search tests only three values of the important hyperparameter; random search tests nine.

```python
from scipy.stats import loguniform, randint
from sklearn.model_selection import RandomizedSearchCV
param_dist = {"clf__C": loguniform(1e-3, 1e3),
              "clf__gamma": loguniform(1e-4, 1e1)}
search = RandomizedSearchCV(pipe, param_dist, n_iter=50, cv=5,
                            scoring="roc_auc", n_jobs=-1, random_state=42)
search.fit(X_train, y_train)

import optuna
def objective(trial):
    C = trial.suggest_float("C", 1e-3, 1e3, log=True)
    return cross_val_score(make_model(C), X, y, cv=5).mean()
optuna.create_study(direction="maximize").optimize(objective, n_trials=100)
```

### Comparing two models fairly

If model A scores 0.871 and model B 0.868 in cross-validation, is A better? Check the fold-to-fold standard deviation. To be more rigorous, use the same folds for both and apply a **paired test** on the per-fold scores (a corrected resampled t-test), or McNemar's test on a single test set. Small differences are often noise.

!!! fun "Metric speed-dating"
    Accuracy: "I'm simple and easy to explain!" Precision: "I never cry wolf." Recall: "I never miss a wolf." F1: "I'm in a committed relationship with both of them." ROC AUC: "I don't believe in thresholds." Log loss: "How *sure* were you, exactly?"

!!! summary
    - Accuracy misleads on imbalanced data. Start from the **confusion matrix** (TP, TN, FP, FN).
    - **Precision** = TP/(TP+FP); **recall** = TP/(TP+FN); **F1** = harmonic mean; **F-beta** weighs recall β times more.
    - Moving the **threshold** trades precision against recall; tune it on validation data.
    - **ROC curve** (TPR vs FPR) and **ROC AUC** (probability a positive outranks a negative); prefer **PR curves / average precision** for rare positives.
    - Multiclass: **macro/micro/weighted** averages; use the confusion matrix for **error analysis**. Multilabel: per-label metrics.
    - Probabilities: **log loss**, **Brier score**, **calibration**.
    - Use the right **CV** (stratified, group, time series); **nested CV** for honest estimates; tune with **random search** or **Bayesian optimisation**.

!!! check
    1. TP = 40, FP = 10, FN = 40. Compute precision, recall and F1. <span class="ans">Answer: P = 0.8, R = 0.5, F1 = 2·0.4/1.3 ≈ 0.615.</span>
    2. A model has ROC AUC 0.5. What does that mean? <span class="ans">Answer: it ranks positives above negatives no better than chance.</span>
    3. For a cancer-screening model, which metric would you emphasise? <span class="ans">Answer: recall (or F2), keeping precision acceptable.</span>
    4. Patient records have several rows per patient. Which CV splitter? <span class="ans">Answer: GroupKFold (or StratifiedGroupKFold).</span>
    5. Why is random search often better than grid search? <span class="ans">Answer: it explores more distinct values of each hyperparameter for the same budget, and usually only a few hyperparameters matter.</span>

!!! interview
    - *"Precision vs recall, give a business example for each."* Spam (precision), fraud/cancer (recall).
    - *"What does ROC AUC mean intuitively? When is it misleading?"* Ranking probability; misleading with heavy class imbalance (use PR AUC).
    - *"How would you choose a classification threshold?"* From business costs: minimise expected cost or meet a precision/recall constraint, using validation data.
    - *"Your model has 98% accuracy. Is it good?"* It depends on the base rate and on the cost of each error type.

!!! source
    Based on Géron Chapter 3 (MNIST, measuring accuracy with cross-validation, confusion matrix, precision/recall and their trade-off, ROC curve, multiclass, error analysis, multilabel and multioutput classification) and Chapter 2 (grid and randomised search); CampusX *100 Days of ML* (accuracy and confusion matrix, precision, recall and F1, ROC-AUC, hyperparameter tuning with GridSearchCV/RandomizedSearchCV, cross-validation); and Stanford CS229 Lecture 13 (debugging ML models and error analysis).
