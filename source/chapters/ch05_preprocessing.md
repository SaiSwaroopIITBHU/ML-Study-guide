---
title: Data Preprocessing and Cleaning
short: Preprocessing
subtitle: Missing values, outliers, scaling, encoding and imbalance
quip: "Real-world data arrives like a teenager's bedroom: things missing, things in the wrong place, and one sock that's somehow 40 metres long. Let's tidy up."
learn: Classify missing data (MCAR, MAR, MNAR) and choose deletion or imputation (mean, median, mode, KNN, iterative) | Detect outliers with z-scores, IQR and percentiles, and trim or cap them | Scale features with standardisation, min-max, robust and unit-norm scaling, and know which models need it | Encode categories with ordinal, one-hot, frequency, target and hashing encoders | Reduce skew with log, Box–Cox, Yeo–Johnson and quantile transforms; discretise with binning | Handle imbalanced classes and avoid data leakage
mood: worried
---

## The golden rule of preprocessing

Every technique in this chapter learns something from the data: a median to fill gaps, a mean and standard deviation to scale, a list of categories to encode. Each must be learned **from the training set only** and then applied unchanged to the validation set, test set and production data. In scikit-learn terms: call `fit` (or `fit_transform`) on training data, and only `transform` on everything else. Wrapping your steps in a `Pipeline` (Chapter 3) does this automatically, even inside cross-validation.

@fig f05_leakage | Fitting preprocessing on all the data before splitting leaks test information into training. Split first, then fit transformers on the training part only.

## Missing values

Missing values appear as `NaN`, `None`, empty strings, or sneaky placeholder codes like −1, 0, 999 or "unknown". Find them all (`df.isnull().sum()`, plus a look at suspicious values), then think about *why* they are missing, because that determines the safe fix.

### Why is it missing?

@fig f05_missing_types | The three mechanisms of missingness. The further right, the more biased naive fixes become.

- **MCAR (Missing Completely At Random):** missingness has nothing to do with any value. Dropping rows loses data but doesn't bias results.
- **MAR (Missing At Random):** missingness depends on *other observed* variables (older respondents skip a question more often). Imputation using those other variables works well.
- **MNAR (Missing Not At Random):** missingness depends on the missing value itself (people with very high incomes decline to report income). Every simple method is biased here; often the best you can do is add a "was missing" indicator so the model can learn from the pattern itself.

### Option 1: delete

**Complete-case analysis (CCA)**, also called *listwise deletion*, drops every row with a missing value. It is simple and keeps the original distributions intact *if* the data is MCAR and only a small fraction (a common rule of thumb is under 5%) of rows is affected. Its drawbacks: you lose data, the model can't handle missing values in production, and if data isn't MCAR the remaining rows are biased. **Dropping a column** makes sense when most of it is missing (Titanic's `Cabin` is 77% empty), although even then the fact "cabin known or not" may be predictive.

```python
df.dropna(subset=["Embarked"])          # drop the 2 rows missing Embarked
df.drop(columns=["Cabin"])               # or keep df["has_cabin"] = df.Cabin.notna()
```

### Option 2: simple (univariate) imputation

Fill each column using only that column's own values:

| Strategy | For | Notes |
|---|---|---|
| **Mean** | numerical, roughly symmetric | sensitive to outliers |
| **Median** | numerical, skewed | the robust default |
| **Mode (most frequent)** | categorical | can over-represent the top category |
| **Constant / arbitrary value** (e.g. −1, "Missing") | numerical or categorical | lets the model treat "missing" as its own value; good with trees |
| **End of distribution** (e.g. mean + 3σ) | numerical | flags missing values as extreme; tree-friendly |
| **Random sample** | numerical or categorical | draw random observed values; preserves the distribution's shape |

@fig f05_mean_impute | Median imputation creates a tall artificial spike and shrinks the variance; it also weakens correlations with other columns. Random-sample imputation keeps the shape but adds randomness.

Mean/median imputation is fine when few values are missing. When many are, it distorts the distribution and the column's relationships with other variables. Combine it with a **missing indicator**, a new binary column that is 1 where the value was missing, so the model can still tell imputed from real values:

```python
from sklearn.impute import SimpleImputer, MissingIndicator
imp = SimpleImputer(strategy="median", add_indicator=True)
X_train_imp = imp.fit_transform(X_train)   # learns medians on train
X_test_imp = imp.transform(X_test)         # reuses them
```

### Option 3: multivariate imputation

Better estimates come from using the *other* columns.

**KNN imputation** finds the k most similar rows (using the columns that are present) and fills the gap with their average. It respects relationships between features but is slow on large datasets and needs scaled features, because it relies on distances.

@fig f05_knn_impute | KNN imputation. The star's missing x₂ is estimated from its three nearest neighbours along x₁.

**Iterative imputation** (also called **MICE**, Multivariate Imputation by Chained Equations) models each column with missing values as a function of all the others. It starts with simple fills, then repeatedly trains a regression model for one column on the rest, predicts its missing entries, moves to the next column, and cycles until the values stabilise.

```python
from sklearn.impute import KNNImputer
from sklearn.experimental import enable_iterative_imputer   # noqa
from sklearn.impute import IterativeImputer
KNNImputer(n_neighbors=5).fit_transform(X_train_scaled)
IterativeImputer(max_iter=10, random_state=0).fit_transform(X_train)
```

!!! intuition "Some models don't need imputation at all"
    Gradient-boosting libraries (XGBoost, LightGBM, CatBoost) and scikit-learn's `HistGradientBoosting` handle `NaN` natively: at each split they learn which side missing values should go to. For them, leaving values missing is often the best option.

## Outliers

An **outlier** is a value far from the rest. Some are errors (a typo, a broken sensor), some are rare but genuine (a billionaire), and some are exactly what you're looking for (fraud). Outliers hurt models that minimise squared error (linear regression, and anything using mean/standard deviation such as standard scaling), as well as distance-based models such as k-NN and k-means. Tree-based models are far less sensitive.

### Detecting outliers

- **z-score:** for roughly normal data, flag values with $|z| = |x-\mu|/\sigma > 3$.
- **IQR rule:** flag values below $Q_1 - 1.5\,\text{IQR}$ or above $Q_3 + 1.5\,\text{IQR}$. Works for skewed data and is what box plots use.
- **Percentiles:** flag values below the 1st or above the 99th percentile (thresholds chosen by domain knowledge).
- **Model-based:** Isolation Forest, Local Outlier Factor, DBSCAN or Gaussian mixtures for multivariate outliers that look normal on each axis separately (Chapter 18).

@fig f05_outlier_methods | The z-score rule (left) assumes a bell shape; the IQR rule (right) uses quartiles and works for any shape.

### Treating outliers

- **Trimming:** remove the rows. Simple, but loses data, and it is wrong if the outliers are genuine and will appear in production.
- **Capping (winsorising):** replace values beyond a threshold with the threshold itself (e.g. clip at the 1st and 99th percentiles, or at the IQR fences). Keeps the rows but limits their influence.
- **Transforming:** a log or other power transform pulls in long tails (see below).
- **Treating as missing** and imputing, when the value is clearly an error.
- **Using robust methods:** median instead of mean, `RobustScaler`, Huber loss, tree-based models.

```python
q1, q3 = df["fare"].quantile([0.25, 0.75]); iqr = q3 - q1
lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
df["fare_capped"] = df["fare"].clip(lo, hi)            # capping
df_trimmed = df[df["fare"].between(lo, hi)]            # trimming
```

@fig f05_capping | Two extreme points pull a regression line away from the true relationship. Capping them limits the damage.

## Feature scaling

Many algorithms compare or combine features numerically, so a feature measured in lakhs will drown one measured in single digits. Scaling puts features on comparable ranges.

| Scaler | Formula | Output | When |
|---|---|---|---|
| **StandardScaler** (z-score) | $\frac{x-\mu}{\sigma}$ | mean 0, std 1 | default for most models |
| **MinMaxScaler** | $\frac{x-x_{\min}}{x_{\max}-x_{\min}}$ | [0, 1] | bounded inputs (images: pixels/255), some neural nets |
| **RobustScaler** | $\frac{x-\text{median}}{\text{IQR}}$ | centred, IQR 1 | data with outliers |
| **MaxAbsScaler** | $\frac{x}{\max\lvert x\rvert}$ | [−1, 1] | sparse data (keeps zeros zero) |
| **Normalizer** | $\frac{\mathbf{x}}{\lVert\mathbf{x}\rVert}$ (per *row*) | unit-length rows | text vectors, cosine similarity |

@fig f05_scalers | The same two features under three scalers. Red points are outliers: they squash MinMax-scaled data into a corner, while RobustScaler ignores them when choosing the scale.

### Who needs scaling?

- **Needs it:** k-NN, k-means and anything distance-based; SVMs; PCA; linear and logistic regression trained with gradient descent or with regularisation (the penalty should treat all weights fairly); neural networks.
- **Doesn't care:** decision trees, random forests, gradient boosting. Splits like "income > 5.3" don't change when you rescale income.

@fig f05_scaling_gd | Why gradient descent loves scaled features. With very different scales the cost surface is a long narrow valley and gradient descent zig-zags; scaled, it's a round bowl and the path heads straight to the minimum.

!!! pitfall "Scaling the target and the test set"
    Scale the test set with the training set's statistics (`scaler.transform(X_test)`), never refit. If you scale the *target* for training (useful for neural networks), remember to invert the scaling on predictions (`TransformedTargetRegressor` does this for you).

## Encoding categorical variables

### Ordinal encoding

For ordered categories (education: school < bachelor's < master's < PhD), map them to integers that respect the order. Pass the order explicitly; alphabetical order is almost never right.

```python
from sklearn.preprocessing import OrdinalEncoder
enc = OrdinalEncoder(categories=[["school", "bachelor", "master", "phd"]])
```

scikit-learn's `LabelEncoder` does the same for the **target** variable in classification; it is not meant for features.

### One-hot encoding

For nominal categories, create one binary column per category. Each row has exactly one 1.

@fig f05_onehot | One-hot encoding turns a categorical column into several binary indicator columns.

With $k$ categories, the $k$ columns always sum to 1, so any one of them is predictable from the others. For unregularised linear regression this perfect multicollinearity (the **dummy variable trap**) makes the solution non-unique, so drop one column (`drop="first"`). Regularised models and trees don't need this.

```python
from sklearn.preprocessing import OneHotEncoder
ohe = OneHotEncoder(drop="first", handle_unknown="ignore",   # unseen city -> all zeros
                    min_frequency=20, sparse_output=False)  # rare cities -> "infrequent"
pd.get_dummies(df, columns=["city"], drop_first=True)       # quick pandas version
```

`handle_unknown="ignore"` matters in production: a category never seen in training must not crash the pipeline. Grouping rare categories (here, those seen fewer than 20 times) keeps the number of columns manageable.

### Encoders for high-cardinality features

One-hot encoding a column with 10,000 product IDs would create 10,000 sparse columns. Alternatives:

@fig f05_encoders | A menu of categorical encoders and when to reach for each.

- **Count / frequency encoding:** replace each category with how often it appears. Cheap and works well with trees, but different categories with the same count become indistinguishable.
- **Target (mean) encoding:** replace each category with the average target value for that category. Very powerful, but it uses the target, so it can leak and overfit badly. Rare categories give noisy averages, so **smooth** them towards the global mean, $\text{enc}(c) = \frac{n_c\,\bar{y}_c + m\,\bar{y}}{n_c + m}$, and compute encodings **out-of-fold** (each row's encoding uses only other folds). scikit-learn's `TargetEncoder` does both.
- **Hashing:** map categories through a hash function into a fixed number of columns. Handles unlimited, ever-growing vocabularies; collisions add a little noise.
- **Embeddings:** let a neural network learn a small dense vector for each category (Chapter 26). Similar categories end up with similar vectors.

@fig f05_target_enc | Target encoding. Category C appears once, so its raw mean of 1.00 is unreliable; smoothing shrinks it towards the overall mean.

## Mathematical transformations

Linear models, and anything that assumes normally distributed inputs or errors, often work better when skewed features are made more symmetric. Transformations also turn multiplicative relationships into additive ones (log of price vs log of area).

- **Log** $\log(x)$ or $\log(1+x)$ for data with zeros: the workhorse for right-skewed positive data (prices, incomes, counts, durations).
- **Square root** and **reciprocal** $1/x$: milder or stronger alternatives.
- **Square/power** $x^2$: for left-skewed data.
- **Box–Cox** transform, for strictly positive data, with a parameter $\lambda$ chosen automatically to make the result as normal as possible:
$$x^{(\lambda)} = \begin{cases}\dfrac{x^\lambda-1}{\lambda} & \lambda\neq0\\[4pt] \ln x & \lambda = 0\end{cases}$$
- **Yeo–Johnson** generalises Box–Cox to zero and negative values.
- **Quantile transformer** maps values through their ranks onto a uniform or normal distribution. It is very robust to outliers but distorts distances and linear relationships.

How do you check normality? A **Q–Q plot** compares the quantiles of your data with those of a normal distribution. If the points lie on a straight line, the data is close to normal; curves at the ends reveal skew or heavy tails.

@fig f05_log_qq | Top: a right-skewed variable before and after a log transform. Bottom: Q–Q plots; after the log the points follow the straight line.

@fig f05_power | Power transforms in scikit-learn. Each turns the same skewed variable into something close to a bell curve.

```python
from sklearn.preprocessing import FunctionTransformer, PowerTransformer, QuantileTransformer
FunctionTransformer(np.log1p)
PowerTransformer(method="yeo-johnson")     # also standardises by default
QuantileTransformer(output_distribution="normal")
```

## Discretisation (binning) and binarisation

**Binning** converts a continuous variable into intervals. It can make relationships easier for linear models to capture (age → age group with a different effect per group), reduce the impact of outliers, and match how a business thinks (income brackets).

- **Equal-width (uniform)** bins: same range each. Sensitive to outliers; some bins may be empty.
- **Equal-frequency (quantile)** bins: same number of points each. Spreads data evenly.
- **K-means** bins: cluster the values in one dimension; bin edges sit between cluster centres.
- **Custom / domain** bins: "child, teen, adult, senior".

@fig f05_binning | Three ways to cut the same variable into five bins.

**Binarisation** applies a threshold to create a 0/1 feature ("has more than zero purchases", "pixel value above 128").

```python
from sklearn.preprocessing import KBinsDiscretizer, Binarizer
KBinsDiscretizer(n_bins=5, encode="ordinal", strategy="quantile")
Binarizer(threshold=0)
pd.cut(df["age"], bins=[0, 12, 19, 60, 120], labels=["child", "teen", "adult", "senior"])
```

## Imbalanced classes

In fraud detection, rare-disease screening or churn prediction, the positive class may be 1% of the data or less. A model that always predicts "not fraud" scores 99% accuracy and is useless. Ways to cope:

1. **Choose the right metrics:** precision, recall, F1, PR-AUC instead of accuracy (Chapter 11).
2. **Class weights:** tell the model that mistakes on the minority class cost more (`class_weight="balanced"` in many scikit-learn models, `scale_pos_weight` in XGBoost).
3. **Undersample** the majority class (fast, but throws data away).
4. **Oversample** the minority class: duplicate examples, or generate synthetic ones with **SMOTE** (Synthetic Minority Over-sampling Technique), which creates new points on the line segments between a minority example and its minority-class neighbours. Variants include Borderline-SMOTE and ADASYN.
5. **Adjust the decision threshold** after training instead of using 0.5 (Chapter 11).
6. **Anomaly-detection** methods when positives are extremely rare.

@fig f05_smote | SMOTE interpolates between neighbouring minority points to create synthetic examples.

```python
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline   # resamples only during fit
model = ImbPipeline([("prep", preprocessing),
                     ("smote", SMOTE(random_state=42)),
                     ("clf", LogisticRegression(max_iter=1000))])
```

!!! pitfall "Never resample before splitting"
    If you apply SMOTE to the whole dataset and then split, synthetic test points are interpolations of training points: your test score becomes fantasy. Resample only the training folds (imbalanced-learn's pipeline does this). Never resample the test set.

## Other housekeeping

- **Duplicates:** `df.drop_duplicates()`; but check first whether duplicates are legitimate (two identical purchases).
- **Data types:** parse dates (`pd.to_datetime`), convert numeric strings ("1,200", "₹5k"), use `category` dtype for low-cardinality strings to save memory.
- **Inconsistent labels:** normalise case and whitespace, map synonyms ("M", "Male", "male" → "male").
- **Constant and quasi-constant columns:** drop them; they carry no information.
- **Units and scales:** make sure a column doesn't mix metres and feet, or rupees and thousands of rupees.

## Putting it all together

A realistic preprocessing pipeline for a mixed dataset:

```python
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder, PowerTransformer

skewed  = ["fare", "income"]
numeric = ["age", "n_children"]
nominal = ["city", "embarked"]
ordinal = ["education"]

prep = ColumnTransformer([
    ("skew", make_pipeline(SimpleImputer(strategy="median"),
                           PowerTransformer()), skewed),
    ("num",  make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                           StandardScaler()), numeric),
    ("nom",  make_pipeline(SimpleImputer(strategy="most_frequent"),
                           OneHotEncoder(handle_unknown="ignore", min_frequency=20)), nominal),
    ("ord",  make_pipeline(SimpleImputer(strategy="most_frequent"),
                           OrdinalEncoder(categories=[["school", "bachelor", "master", "phd"]])), ordinal),
], remainder="drop")
```

!!! fun "Data cleaning, explained by a data scientist"
    "I spent 80% of my time cleaning data and 20% complaining about cleaning data." Which, you'll notice, adds up to 100% and leaves no time for modelling. That's not a joke; that's a calendar.

!!! summary
    - **Fit preprocessing on training data only**; apply it unchanged elsewhere. Pipelines make this automatic.
    - **Missing data:** understand MCAR/MAR/MNAR; delete only when little is missing and MCAR; impute with median/mode/constant, random sample, KNN or iterative imputation; add missing indicators.
    - **Outliers:** detect with z-scores, IQR, percentiles or models; trim, cap, transform, or use robust methods. Decide whether they're errors or signal.
    - **Scaling:** standardise by default; min-max for bounded inputs; robust scaling with outliers. Needed by distance-based, gradient-based and regularised models, not by trees.
    - **Encoding:** ordinal for ordered categories, one-hot for nominal ones (drop one for unregularised linear models), frequency/target/hashing/embeddings for high cardinality.
    - **Transformations:** log, Box–Cox, Yeo–Johnson, quantile; check with Q–Q plots. **Binning** and **binarisation** when useful.
    - **Imbalance:** better metrics, class weights, under/oversampling (SMOTE), threshold tuning; resample inside training folds only.

!!! check
    1. Why might median imputation hurt a model when 40% of a column is missing? <span class="ans">Answer: it creates a large artificial spike, shrinks variance and weakens correlations; add an indicator or use multivariate imputation.</span>
    2. Does a random forest need feature scaling? <span class="ans">Answer: no, tree splits are invariant to monotonic rescaling of a feature.</span>
    3. What is the dummy variable trap? <span class="ans">Answer: with all k one-hot columns plus an intercept, the columns are perfectly collinear; drop one column for unregularised linear models.</span>
    4. Which scaler would you pick for income data with a few extreme earners? <span class="ans">Answer: RobustScaler (or a log transform followed by StandardScaler).</span>
    5. Why is target encoding risky? <span class="ans">Answer: it uses the label, so without smoothing and out-of-fold computation it leaks target information and overfits, especially for rare categories.</span>

!!! interview
    - *"How do you handle missing values?"* Ask why they're missing, quantify them, then choose deletion, simple imputation with indicators, KNN/iterative imputation, or models that handle NaNs natively; validate the choice with cross-validation.
    - *"Standardisation vs normalisation?"* Standardisation gives mean 0 and std 1 and is less sensitive to outliers; min-max normalisation squeezes to [0, 1] and is sensitive to extremes.
    - *"How do you deal with class imbalance?"* Metrics first, then class weights, resampling within folds, threshold tuning.

!!! source
    Based on CampusX *100 Days of ML*, Days 24–40 (standardisation, normalisation, ordinal and one-hot encoding, column transformer, function and power transformers, binning and binarisation, handling mixed and date variables, complete-case analysis, univariate imputation, missing indicator, KNN imputer, MICE, outlier handling with z-score, IQR and percentiles); Géron Chapter 2 (data cleaning, categorical attributes, feature scaling, custom transformers and pipelines); and the scikit-learn and imbalanced-learn documentation.
