---
title: Feature Engineering and Feature Selection
short: Feature Engineering
subtitle: Giving your model better things to look at
quip: "A model is only as smart as the features you feed it. I once tried to predict cricket scores from the umpire's shoe size. Do not recommend."
learn: Build new features from ratios, interactions, polynomials, dates, aggregations, text and locations | Encode cyclical quantities like hours and months properly | Extract compact features with clustering similarity, PCA and embeddings | Select features with filter, wrapper and embedded methods | Measure feature importance with permutation importance, partial dependence and SHAP
mood: smirk
---

## What feature engineering is

Andrew Ng once summarised applied machine learning as "basically feature engineering". **Features** are the inputs a model sees. **Feature engineering** is everything you do to make those inputs as informative as possible: creating new ones, transforming existing ones, compressing many into a few, and selecting the best subset.

@fig f06_overview | The four activities of feature engineering. Chapter 5 covered transformations; this chapter covers the other three.

Why does it matter so much, given that powerful models can learn complicated functions? Because good features make the pattern **easier to learn**: a simpler model will do, less data is needed, training is faster, and the result is more interpretable and robust. Deep learning automates feature learning for images, audio and text, but for tabular data (still the bulk of industry ML) human-designed features regularly beat fancier algorithms.

## Feature construction: creating new features

### Ratios and differences

Raw totals often hide the real signal. Dividing by a sensible denominator removes the effect of size. In the housing data, total rooms in a district says little, but rooms per household says a lot.

@fig f06_ratio | A ratio feature can be far more predictive than the raw counts it was built from.

Common examples: price per square foot, debt-to-income ratio, clicks per impression (click-through rate), revenue per customer, goals per match, BMI (weight / height²), time between two events (days since last purchase), difference between two readings (temperature change).

### Interactions

Two features **interact** when the effect of one depends on the value of the other. A discount might boost sales a lot on weekends and barely on weekdays. A linear model can't capture this from the two features separately; give it their product $x_1 \times x_2$ and it can.

@fig f06_interaction | An interaction effect. If discounts helped equally on all days, the two lines would be parallel.

### Polynomial features

Adding powers and products of features ($x_1^2$, $x_1x_2$, $x_2^2$, …) lets a linear model fit curves and curved decision boundaries. This idea, lifting data into a higher-dimensional space where it becomes linearly separable, returns in SVM kernels (Chapter 14) and is, in a sense, what the hidden layers of a neural network learn automatically.

@fig f06_poly_lift | In one dimension, the red points sit on both sides of the blue ones. Adding x² as a second feature makes a straight line enough to separate them.

```python
from sklearn.preprocessing import PolynomialFeatures
poly = PolynomialFeatures(degree=2, include_bias=False)
poly.fit_transform([[2, 3]])      # -> [[2, 3, 4, 6, 9]] = x1, x2, x1², x1·x2, x2²
```

The number of features grows quickly: degree $d$ with $n$ features creates $\binom{n+d}{d}$ columns, so 100 features at degree 3 gives over 170,000. Use with regularisation and care.

### Date and time features

A timestamp is a goldmine: year, month, day of month, day of week, hour, minute, week of year, quarter, is_weekend, is_holiday, is_month_end, season, time since a reference date (account age), time until an event (days to festival).

Some of these are **cyclical**: hour 23 is next to hour 0, and December is next to January. Encoding hour as 0–23 tells a model they are maximally far apart. The fix is to place them on a circle with two features:

$$\text{hour}_{\sin} = \sin\!\left(\frac{2\pi\cdot\text{hour}}{24}\right), \qquad \text{hour}_{\cos} = \cos\!\left(\frac{2\pi\cdot\text{hour}}{24}\right).$$

@fig f06_cyclical | Cyclical encoding puts hours on a clock face, so 23:00 and 00:00 end up neighbours.

```python
df["date"] = pd.to_datetime(df["date"])
df["dow"] = df["date"].dt.dayofweek
df["is_weekend"] = df["dow"] >= 5
df["month_sin"] = np.sin(2 * np.pi * df["date"].dt.month / 12)
df["month_cos"] = np.cos(2 * np.pi * df["date"].dt.month / 12)
df["days_since_signup"] = (df["date"] - df["signup_date"]).dt.days
```

### Aggregations over groups

When your data has several rows per entity (transactions per customer, readings per machine, orders per shop), summarise them with `groupby`: counts, sums, means, standard deviations, minimum, maximum, most recent value, trends. These often become the most important features in fraud, churn and recommendation models.

@fig f06_aggregate | Turning a transaction log into one row per customer with aggregate features.

```python
agg = tx.groupby("customer_id")["amount"].agg(["count", "sum", "mean", "max", "std"])
agg["days_since_last"] = (today - tx.groupby("customer_id")["date"].max()).dt.days
```

!!! pitfall "Aggregations can leak the future"
    When predicting an event at time t, aggregate only over data available *before* t. "Average spend over the customer's whole history" includes purchases made after the prediction moment if you're careless.

### Splitting and parsing mixed variables

Some columns pack several pieces of information together. Titanic cabin "C85" holds a deck letter (C) and a number; a ticket like "PC 17599" has a prefix; a name contains a title ("Mrs."); an address contains a city and PIN code; a product code may encode category and size. Extract the parts:

```python
df["deck"] = df["Cabin"].str[0]                                   # 'C'
df["title"] = df["Name"].str.extract(r",\s*([^\.]+)\.")            # 'Mrs'
df["family_size"] = df["SibSp"] + df["Parch"] + 1
df["is_alone"] = (df["family_size"] == 1).astype(int)
```

### Location features

Latitude and longitude as raw numbers can be learned by trees, but derived features are often much stronger: distance to the city centre, to the nearest metro station or to the coast (use the **haversine** formula for great-circle distance), cluster IDs of locations, or density of shops nearby.

### Simple text features

Before reaching for language models (Part VI), simple features can go a long way: text length, word count, number of capital letters, exclamation marks, presence of keywords, sentiment scores. The classic way to turn text into many numeric features is the **bag of words**: one column per vocabulary word, counting occurrences. **TF-IDF** reweights counts so that words frequent in one document but rare overall get more weight: $\text{tfidf}(w,d) = \text{tf}(w,d)\times\log\frac{N}{\text{df}(w)}$, where $N$ is the number of documents and df is the number of documents containing $w$.

@fig f06_bow | Bag-of-words: each document becomes a vector of word counts. Simple and effective, but blind to word order and meaning. Chapter 26 shows how embeddings fix this.

```python
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
TfidfVectorizer(lowercase=True, stop_words="english", ngram_range=(1, 2), min_df=2)
```

## Feature extraction: compressing information

**Feature extraction** derives a smaller set of informative features from many raw ones.

- **Similarity features:** measure how close each instance is to some landmarks. A Gaussian **radial basis function (RBF)** feature $\exp(-\gamma\,\|\mathbf{x}-\mathbf{c}\|^2)$ is 1 at the landmark $\mathbf{c}$ and decays with distance. Using k-means cluster centres as landmarks gives a compact, non-linear representation (Géron uses exactly this for housing locations).
- **PCA** and other dimensionality reduction (Chapter 17) compress correlated features into a few uncorrelated components.
- **Embeddings** from neural networks turn text, images, users or products into dense vectors (Chapter 26); you can feed these to any model.

@fig f06_rbf | An RBF similarity feature centred on age 35. Larger γ makes the bump narrower.

```python
from sklearn.metrics.pairwise import rbf_kernel
age_simil_35 = rbf_kernel(df[["age"]], [[35]], gamma=0.1)
```

## Feature selection: keeping what helps

Why throw features away? Because irrelevant and redundant features:

- **increase overfitting** (the model can find spurious patterns in noise columns);
- suffer from the **curse of dimensionality** (in high dimensions data becomes sparse and distances lose meaning; Chapter 17);
- **slow down** training and inference and cost money to collect and store;
- make models **harder to explain**.

There are three families of selection methods.

@fig f06_selection_types | Filter, wrapper and embedded feature selection.

### Filter methods

Score each feature on its own using a statistic, then keep the best. They're fast and model-agnostic but ignore interactions between features.

- **Variance threshold:** drop constant or nearly constant features.
- **Correlation:** drop one of each pair of highly correlated features (|r| > 0.9); rank features by correlation with the target (linear relationships only).
- **ANOVA F-test** (numerical feature, categorical target): do the class means of this feature differ?
- **Chi-square test** (categorical/count feature, categorical target): is the feature independent of the target?
- **Mutual information (MI):** how much knowing the feature reduces uncertainty about the target. MI catches any kind of dependency, including non-linear ones that correlation misses.

@fig f06_mutual_info | Correlation only sees straight lines; mutual information also detects the U-shaped relationship, and correctly gives near zero to noise.

```python
from sklearn.feature_selection import (VarianceThreshold, SelectKBest,
                                       f_classif, chi2, mutual_info_classif)
VarianceThreshold(threshold=0.01).fit_transform(X)
SelectKBest(mutual_info_classif, k=10).fit(X_train, y_train).get_support()
```

### Wrapper methods

Train a model on different subsets of features and keep the subset with the best validation score. They account for interactions but are expensive.

- **Forward selection:** start with no features; at each step add the one that improves the CV score most; stop when nothing helps.
- **Backward elimination:** start with all features; repeatedly remove the least useful one.
- **Recursive Feature Elimination (RFE):** fit a model, drop the features with the smallest importance or coefficients, refit, repeat. `RFECV` chooses the number of features by cross-validation.
- **Exhaustive search:** try every subset; only feasible for a handful of features ($2^n$ subsets).

@fig f06_forward | A forward-selection curve. Scores rise quickly, plateau, then dip as noise features start to cause overfitting.

```python
from sklearn.feature_selection import SequentialFeatureSelector, RFECV
sfs = SequentialFeatureSelector(LogisticRegression(max_iter=1000),
                                n_features_to_select="auto", direction="forward", cv=5)
rfe = RFECV(RandomForestClassifier(n_estimators=200), step=1, cv=5)
```

### Embedded methods

Some models select features as part of training:

- **Lasso (L1) regression** drives the weights of unhelpful features to exactly zero (Chapter 9). `SelectFromModel(Lasso(alpha=...))` keeps the non-zero ones.
- **Tree-based models** report feature importances (how much each feature reduces impurity across all splits). Handy, but biased towards high-cardinality and continuous features.
- **Regularised gradient boosting** and neural networks with sparsity penalties.

@fig f06_lasso_path | The Lasso path. As regularisation grows (moving left), coefficients shrink and drop to exactly zero one at a time; the features that survive longest are the most useful.

## Understanding what your model uses

Feature selection and model interpretation overlap. Three tools every practitioner should know:

- **Permutation importance:** shuffle one feature's values in the validation set and measure how much the score drops. A big drop means the model relies on that feature. It works with any model and is computed on held-out data, so it's more trustworthy than impurity-based importances. Correlated features share importance, which can make each look less important than it is.
- **Partial dependence plots (PDP)** show how the average prediction changes as one feature varies, holding the others at their observed values. *Individual conditional expectation (ICE)* curves do the same per instance.
- **SHAP values** (SHapley Additive exPlanations) split each individual prediction into contributions from each feature, based on Shapley values from cooperative game theory. They give both local explanations ("this loan was rejected mainly because of high debt-to-income") and global importance.

@fig f06_perm_importance | Left: permutation importance; a deliberately added random-noise column gets zero importance, a useful sanity check. Right: a partial dependence plot shows the shape of a feature's effect.

```python
from sklearn.inspection import permutation_importance, PartialDependenceDisplay
r = permutation_importance(model, X_val, y_val, n_repeats=10, random_state=0)
PartialDependenceDisplay.from_estimator(model, X_val, ["median_income"])
import shap
shap.TreeExplainer(xgb_model).shap_values(X_val)
```

!!! intuition "The random-column trick"
    Add a column of pure random numbers to your data before computing importances. Any real feature that scores below the random column is probably useless.

## Feature engineering inside pipelines

To keep everything reproducible and leak-free, put feature construction in the pipeline too. Stateless transformations (ratios, logs, date parts) can use `FunctionTransformer`; transformations that learn something (cluster centres, target encodings) should be classes with `fit` and `transform`.

```python
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import rbf_kernel

class ClusterSimilarity(BaseEstimator, TransformerMixin):
    def __init__(self, n_clusters=10, gamma=1.0, random_state=None):
        self.n_clusters, self.gamma, self.random_state = n_clusters, gamma, random_state
    def fit(self, X, y=None):
        self.kmeans_ = KMeans(self.n_clusters, n_init=10,
                              random_state=self.random_state).fit(X)
        return self
    def transform(self, X):
        return rbf_kernel(X, self.kmeans_.cluster_centers_, gamma=self.gamma)

geo_features = ClusterSimilarity(n_clusters=10, gamma=1.0, random_state=42)
```

Now `n_clusters` and `gamma` can even be tuned by grid search like any hyperparameter.

!!! fun "Feature engineering, Kaggle edition"
    Step 1: create 400 features. Step 2: feature importance says the best one is `customer_id`. Step 3: realise customer IDs were assigned in order of sign-up date, and your target is churn. Step 4: congratulations, you have accidentally engineered a time machine. (Always ask *why* a feature is important.)

!!! summary
    - Features matter more than algorithms for most tabular problems.
    - **Construct** features: ratios, differences, interactions, polynomials, date parts with **cyclical sin/cos encoding**, group **aggregations**, parsed sub-fields, distances, text counts and TF-IDF.
    - **Extract** compact features: RBF similarity to landmarks or cluster centres, PCA, embeddings.
    - **Select** features to reduce overfitting and cost: **filter** (variance, correlation, ANOVA, χ², mutual information), **wrapper** (forward, backward, RFE), **embedded** (Lasso, tree importances).
    - **Interpret** with permutation importance, partial dependence and SHAP; sanity-check with a random column.
    - Keep feature engineering **inside pipelines** and avoid **future leakage** in aggregations.

!!! check
    1. How would you encode "month" for a linear model? <span class="ans">Answer: as sin(2π·month/12) and cos(2π·month/12), or one-hot if the effect is irregular.</span>
    2. Why might correlation-based filtering miss a useful feature? <span class="ans">Answer: correlation only captures linear relationships; a strong non-linear (e.g. U-shaped) dependency can have near-zero correlation.</span>
    3. How does Lasso perform feature selection? <span class="ans">Answer: its L1 penalty drives some coefficients exactly to zero, removing those features.</span>
    4. What is a risk of impurity-based tree importances? <span class="ans">Answer: they are biased towards continuous and high-cardinality features and are computed on training data.</span>

!!! interview
    - *"Give examples of features you engineered and why they helped."* Have one concrete story: e.g. recency/frequency/monetary aggregates for churn.
    - *"Filter vs wrapper vs embedded selection?"* Speed vs accuracy trade-off; filter ignores interactions; wrapper is costly; embedded is built into training.
    - *"How do you explain a model's prediction to a business user?"* SHAP waterfall for a single case, permutation importance and PDPs globally.

!!! source
    Based on CampusX *100 Days of ML* (feature construction and splitting, handling date-time and mixed variables, feature selection series: filter, wrapper and embedded methods, forward/backward selection, RFE); Géron Chapter 2 (attribute combinations, custom transformers, cluster-similarity features) and Chapter 4 (polynomial features); and scikit-learn's inspection tools.
