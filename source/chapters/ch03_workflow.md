---
title: Your Toolkit and an End-to-End Project
short: End-to-End Project
subtitle: From a raw CSV to a model in production, in one sitting
quip: "Today we build a real model, start to finish. I've packed snacks, a laptop, and absolutely no idea what the data looks like. Perfect."
learn: Use NumPy, pandas, Matplotlib and scikit-learn for everyday ML work | Frame a business problem as an ML task and pick a performance measure (RMSE, MAE) | Create a fair test set with random or stratified sampling | Explore, clean and transform data with scikit-learn pipelines | Compare models with cross-validation, tune them with grid/random search, and evaluate once on the test set | Know what deployment, monitoring and retraining involve
mood: smirk
---

## The toolkit

Almost all practical ML in Python sits on a small stack of libraries. You don't need to master them before starting; you'll pick them up as you go. Here is what each layer does.

@fig f03_stack | The Python ML stack. Each layer builds on the ones below it.

### Jupyter notebooks

A notebook mixes code cells, their outputs (tables, plots) and text, which makes it ideal for exploration. Google Colab and Kaggle Notebooks give you free notebooks with GPUs in the browser. For production you usually move the final code into ordinary `.py` files.

### NumPy: fast arrays

NumPy's `ndarray` is a grid of numbers of one type, stored compactly and processed by optimised C code. Operations apply to whole arrays at once (*vectorisation*), which is often 50–100× faster than a Python loop.

```python
import numpy as np
a = np.array([[1, 2, 3], [4, 5, 6]])   # shape (2, 3)
a.shape, a.dtype                         # ((2, 3), dtype('int64'))
a.mean(axis=0)                           # column means -> [2.5, 3.5, 4.5]
a @ np.ones(3)                           # matrix-vector product -> [6., 15.]
a[a > 2]                                 # boolean masking -> [3, 4, 5, 6]
np.random.default_rng(42).normal(0, 1, size=(1000, 5))   # random data
```

**Broadcasting** lets NumPy combine arrays of different shapes by virtually stretching the smaller one. It is how you subtract a mean vector from every row of a data matrix in one line, `X - X.mean(axis=0)`.

@fig f03_broadcast | Broadcasting a (1, 3) row across a (3, 3) matrix. Shapes are compared from the right; a dimension of size 1 is stretched to match.

### pandas: tables with labels

A pandas `DataFrame` is a table with named columns, an index, and a type per column, like a spreadsheet you can program. You will load CSVs with it, filter rows, compute group statistics and handle missing values.

```python
import pandas as pd
df = pd.read_csv("housing.csv")
df.head()                  # first 5 rows
df.info()                  # columns, types, non-null counts
df.describe()              # count, mean, std, min, quartiles, max
df["ocean_proximity"].value_counts()
df[df["median_income"] > 6]                     # filter rows
df.groupby("ocean_proximity")["median_house_value"].median()
df["rooms_per_house"] = df["total_rooms"] / df["households"]   # new column
```

@fig f03_df_anatomy | Anatomy of a DataFrame. Real data almost always has missing values and text columns that need work before a model can use them.

### Matplotlib and Seaborn: pictures

Matplotlib draws any plot you like; Seaborn adds beautiful statistical plots (histograms, box plots, pair plots, heatmaps) with one call. Chapter 4 is entirely about using them to understand data.

### scikit-learn: classic ML with one consistent API

scikit-learn (imported as `sklearn`) implements almost every classical algorithm in this book behind three simple interfaces. Learning these interfaces once lets you use 200 algorithms.

@fig f03_sklearn_api | scikit-learn's design. Every object is an estimator; some also transform data, some also predict.

- **Estimators** learn from data with `fit(X, y)` (or `fit(X)` for unsupervised ones). Hyperparameters are set in the constructor, e.g. `RandomForestRegressor(n_estimators=100)`.
- **Transformers** change data with `transform(X)`; `fit_transform(X)` does both steps at once and is often faster.
- **Predictors** produce predictions with `predict(X)` and a default quality score with `score(X, y)`.
- Anything learned during `fit` is stored in an attribute ending with an underscore, like `coef_` or `mean_`, so you can always inspect what was learned.

For deep learning we'll use **PyTorch** and **Keras** (Part V), and for language models the **Hugging Face** `transformers` and `sentence-transformers` libraries (Part VI).

## Look at the big picture

Now let's do a real project, following the checklist from Chapter 1. Imagine you have just joined a property-analytics company. Your first task: **build a model that predicts the median house price in any district**, using census data (population, median income, number of rooms and so on, per district). We'll use the well-known California housing dataset from the 1990 census, which scikit-learn can download with `fetch_california_housing`, and which contains about 20,000 districts.

### Frame the problem

The first question is never "which algorithm?". It is "**what is the business objective, and how will the output be used?**". Suppose your manager explains that the predicted price will be fed, together with other signals, into a downstream system that decides whether to invest in an area. Today, prices are estimated manually by experts who are often off by 30% or more. That tells you:

- Accuracy matters because money depends on it, and the current baseline is weak (good news: it's easy to beat).
- Your output is a *number* that feeds another system: this is one component of a **pipeline**, a sequence of data-processing steps. Components usually run asynchronously and communicate through data stores, which makes the architecture robust but also means a broken component can go unnoticed for a while, so monitoring matters.

Now classify the task. It is **supervised** (each district comes with its known median price), it is **regression** (predicting a number), more precisely **multiple regression** (several input features) and **univariate regression** (one output per district). The data is small and static, so plain **batch learning** is fine.

@fig f03_checklist | A decision flow for framing an ML problem.

!!! pitfall "Check what the downstream system actually needs"
    If the downstream system just converts your prices into categories ("cheap", "medium", "expensive"), then predicting exact prices is wasted effort and you should frame it as a classification task instead. Five minutes of conversation can save weeks of work.

### Select a performance measure

The standard measure for regression is the **Root Mean Square Error (RMSE)**:

$$\text{RMSE}(\mathbf{X}, h) = \sqrt{\frac{1}{m}\sum_{i=1}^{m}\left(h(\mathbf{x}^{(i)}) - y^{(i)}\right)^2}.$$

It gives an idea of how large the typical error is, in the same units as the target. Because errors are squared, large errors weigh heavily. If your data has many outliers, the **Mean Absolute Error (MAE)** is more robust:

$$\text{MAE}(\mathbf{X}, h) = \frac{1}{m}\sum_{i=1}^{m}\left|h(\mathbf{x}^{(i)}) - y^{(i)}\right|.$$

@fig f03_rmse_mae | Absolute versus squared penalties. RMSE corresponds to the L2 norm of the error vector, MAE to the L1 norm.

Both are ways of measuring the distance between the vector of predictions and the vector of targets. RMSE corresponds to the L2 norm and MAE to the L1 norm. In general the higher the norm index, the more it focuses on large values and neglects small ones. Chapter 7 lists more regression metrics (R², adjusted R², MAPE).

### Check the assumptions

List and verify your assumptions early. Is the downstream system really using the numeric value? Is the census data representative of today's districts? Are prices capped anywhere (we'll see they are)? Catching a wrong assumption now costs a phone call; catching it after launch costs a lot more.

## Get the data and take a quick look

```python
from sklearn.datasets import fetch_california_housing
housing = fetch_california_housing(as_frame=True).frame   # or pd.read_csv(...)
housing.info()
housing.describe()
housing.hist(bins=50, figsize=(12, 8))
```

`info()` reveals the number of rows, each column's type and how many values are missing. In the CSV version used in Géron's book, `total_bedrooms` has about 200 missing values and `ocean_proximity` is a text column with five categories, two things we must handle. `describe()` summarises each numeric column, and histograms show shapes at a glance.

@fig f03_hist | What the histograms reveal: income is right-skewed and was rescaled by whoever prepared the data; the target is capped at a maximum value; heavy-tailed features become bell-shaped after a log transform.

The quick look teaches us several things:

1. **Median income is not in plain currency.** It was scaled and capped by the data team. Preprocessed attributes are common; just make sure you know how they were computed.
2. **The target (house value) is capped.** The data has a hard ceiling at 500,000. Your model might learn that prices never go beyond it. If the downstream team needs precise predictions above the cap, you must either collect proper labels for those districts or remove them from training and testing.
3. **Features have very different scales**, which many algorithms dislike (we'll scale them).
4. **Many histograms are skewed (tail-heavy).** Some algorithms find patterns harder to detect then, so we'll transform them towards bell shapes.

## Create a test set, now

It may seem odd to set data aside before you've even explored it, but your brain is an amazing pattern detector, and therefore very prone to overfitting. If you look at the test set, you may notice some pattern that leads you to a particular model. Your test estimate will then be too optimistic. This is **data snooping bias**. So: split first, explore only the training set.

The simplest approach is a random split:

```python
from sklearn.model_selection import train_test_split
train_set, test_set = train_test_split(housing, test_size=0.2, random_state=42)
```

Setting `random_state` makes the split reproducible. (If your dataset gets updated over time, a more robust approach hashes a stable ID per row and assigns rows to the test set based on the hash, so rows never jump between sets.)

### Stratified sampling

Random sampling is fine for large datasets, but with a few thousand rows it can produce a skewed test set by bad luck. Survey companies avoid this with **stratified sampling**: divide the population into homogeneous subgroups (*strata*) and sample the right number from each. Suppose experts tell you median income is the most important predictor. Then the test set should have the same proportion of low, medium and high-income districts as the full data.

```python
housing["income_cat"] = pd.cut(housing["MedInc"],
                               bins=[0., 1.5, 3.0, 4.5, 6., np.inf],
                               labels=[1, 2, 3, 4, 5])
strat_train, strat_test = train_test_split(
    housing, test_size=0.2, stratify=housing["income_cat"], random_state=42)
for s in (strat_train, strat_test):
    s.drop("income_cat", axis=1, inplace=True)   # was only needed for the split
```

@fig f03_split_strat | Left: income categories in the full data. Right: how far the test set's income mix can drift from the truth with random splits, versus stratified splitting, which matches the proportions almost exactly.

!!! intuition "Stratify classification splits too"
    For classification with imbalanced classes (say 2% fraud), always pass `stratify=y` to `train_test_split`, otherwise your test set might contain hardly any positive examples.

## Explore the training data

Work on a copy of the training set and start asking questions. Chapter 4 covers exploratory data analysis in depth; here are the highlights.

### Visualise geography

Because the data has latitude and longitude, a scatter plot coloured by price, with circle size showing population, is very revealing.

@fig f03_geo | A map-style scatter plot (synthetic data in the same spirit). Prices are highest near the dense coastal cities, which suggests a "distance to city centre" feature could help.

### Look for correlations

The **correlation matrix** (`df.corr()`) gives the Pearson coefficient between every pair of numeric columns. Look at the column for the target: median income has by far the strongest positive correlation with house value. Remember that correlation only captures *linear* relationships and can miss everything else, so plot the most promising pairs too (`pandas.plotting.scatter_matrix` or `seaborn.pairplot`).

@fig f03_corr | Left: a correlation heatmap. Right: income vs value. Notice the horizontal line at the cap; you may want to remove those districts so your model does not learn the artificial ceiling.

### Try attribute combinations

Raw counts per district aren't very meaningful: the total number of rooms in a district says little if you don't know how many households live there. Ratios often work better:

```python
housing["rooms_per_house"] = housing["total_rooms"] / housing["households"]
housing["bedrooms_ratio"] = housing["total_bedrooms"] / housing["total_rooms"]
housing["people_per_house"] = housing["population"] / housing["households"]
```

In the original data, `bedrooms_ratio` correlates more strongly (negatively) with value than either total rooms or bedrooms: houses with fewer bedrooms per room tend to be pricier. This kind of **feature engineering** is often worth more than switching algorithms. Chapter 6 is dedicated to it.

## Prepare the data for ML algorithms

Write functions (better: scikit-learn transformers) for every preparation step instead of doing it by hand. That way you can reproduce the transformations on new data, reuse them in future projects, apply them in the live system, and try different options easily.

First separate predictors from labels:

```python
X = strat_train.drop("median_house_value", axis=1)
y = strat_train["median_house_value"].copy()
```

### Clean missing values

Three options for the missing `total_bedrooms` values: drop the rows, drop the column, or **impute** (fill in) a value such as the median. Imputing is usually least destructive.

```python
from sklearn.impute import SimpleImputer
imputer = SimpleImputer(strategy="median")
X_num = X.select_dtypes(include=[np.number])
imputer.fit(X_num)               # learns each column's median from TRAINING data
imputer.statistics_              # the learned medians
X_num_tr = imputer.transform(X_num)
```

!!! pitfall "Fit on training data only"
    The imputer must learn the medians from the training set and then apply those same numbers to the validation set, the test set and production data. Computing statistics on the full dataset leaks information from the test set into training (**data leakage**) and makes your evaluation dishonest.

### Handle text and categorical attributes

`ocean_proximity` is a categorical attribute. Most ML algorithms need numbers. `OrdinalEncoder` would map the categories to 0, 1, 2…, but that suggests "INLAND" is closer to "<1H OCEAN" than to "NEAR BAY" just because of the order. For unordered categories use **one-hot encoding**: one binary column per category, with a single 1 in each row.

```python
from sklearn.preprocessing import OneHotEncoder
cat_encoder = OneHotEncoder(handle_unknown="ignore")
X_cat_1hot = cat_encoder.fit_transform(X[["ocean_proximity"]])   # sparse matrix
cat_encoder.categories_
```

If a categorical feature has thousands of possible values (country, product ID, profession), one-hot encoding creates thousands of columns. Then consider replacing the category by a meaningful number (e.g. country → population), target encoding, or a learned low-dimensional **embedding** (Chapters 6 and 26).

### Feature scaling

Machine-learning algorithms often perform badly when numeric features have very different scales: in this data, rooms range from about 6 to 39,320 while incomes range from 0 to 15. Two standard fixes:

- **Min-max scaling (normalisation):** $x' = \frac{x - \min}{\max - \min}$, squeezes values into [0, 1] (`MinMaxScaler`).
- **Standardisation:** $x' = \frac{x - \mu}{\sigma}$, gives mean 0 and standard deviation 1 (`StandardScaler`). It is much less affected by outliers and is the default choice for most models, especially neural networks, SVMs, k-NN and regularised linear models.

Tree-based models (decision trees, random forests, gradient boosting) don't care about feature scales. Chapter 5 covers more transformations (log, Box–Cox, Yeo–Johnson, robust scaling, quantile transforms).

### Custom transformers

Sometimes you need your own transformation, such as computing ratio features or taking logs. `FunctionTransformer` wraps any function; for transformations that need to learn something (like cluster centres), write a small class with `fit` and `transform` methods.

```python
from sklearn.preprocessing import FunctionTransformer
log_tf = FunctionTransformer(np.log, inverse_func=np.exp)
ratio_tf = FunctionTransformer(lambda X: X[:, [0]] / X[:, [1]])
```

### Transformation pipelines

Chaining all these steps by hand is error-prone. A `Pipeline` runs a sequence of transformers (and optionally a final model) in order; a `ColumnTransformer` applies different pipelines to different columns and concatenates the results.

```python
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.preprocessing import StandardScaler, OneHotEncoder

num_pipeline = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
cat_pipeline = make_pipeline(SimpleImputer(strategy="most_frequent"),
                             OneHotEncoder(handle_unknown="ignore"))

preprocessing = ColumnTransformer([
    ("num", num_pipeline, make_column_selector(dtype_include=np.number)),
    ("cat", cat_pipeline, make_column_selector(dtype_include=object)),
])
X_prepared = preprocessing.fit_transform(X)
```

@fig f03_pipeline | The preprocessing pipeline. Numeric and categorical columns get different treatment, then everything is concatenated and fed to the model.

!!! intuition "Why pipelines prevent leakage"
    When you cross-validate a pipeline, scikit-learn refits the imputer and scaler *inside* each fold using only that fold's training part. Doing the preprocessing once on the whole training set before cross-validation would let each validation fold peek at statistics computed partly from itself.

## Select and train a model

With the data prepared, training is almost an anticlimax.

```python
from sklearn.linear_model import LinearRegression
from sklearn.metrics import root_mean_squared_error

lin_reg = make_pipeline(preprocessing, LinearRegression())
lin_reg.fit(X, y)
preds = lin_reg.predict(X)
root_mean_squared_error(y, preds)     # about 68,600 on the training set
```

An RMSE of about 68,600 when most districts are worth 120,000–265,000 is not great: the model **underfits**. The features may not carry enough information, or the model is too simple. Let's try a more powerful one, a decision tree, which can capture non-linear relationships (Chapter 15).

```python
from sklearn.tree import DecisionTreeRegressor
tree_reg = make_pipeline(preprocessing, DecisionTreeRegressor(random_state=42))
tree_reg.fit(X, y)
root_mean_squared_error(y, tree_reg.predict(X))   # 0.0 (!)
```

Zero error? Far more likely than a perfect model, the tree has badly **overfit**. We need a trustworthy evaluation that doesn't touch the test set.

### Better evaluation with cross-validation

**k-fold cross-validation** splits the training set into k folds (often 5 or 10), trains k times, each time holding out a different fold for evaluation, and returns k scores.

```python
from sklearn.model_selection import cross_val_score
scores = -cross_val_score(tree_reg, X, y, cv=10,
                          scoring="neg_root_mean_squared_error")
scores.mean(), scores.std()           # about 71,400 ± 2,400
```

(scikit-learn's scoring convention is "greater is better", so error metrics are returned negated.) The tree is actually *worse* than linear regression. Now try a **random forest**, which averages many trees trained on random subsets of the data (Chapter 16):

```python
from sklearn.ensemble import RandomForestRegressor
forest_reg = make_pipeline(preprocessing, RandomForestRegressor(random_state=42))
forest_rmses = -cross_val_score(forest_reg, X, y, cv=10,
                                scoring="neg_root_mean_squared_error")
```

@fig f03_model_compare | Training error versus cross-validated error for each model. A big gap between the two means overfitting.

The forest's CV error (around 50,000) is much better. Its training error (around 18,000) is far lower than its CV error, so it still overfits somewhat. Options: simplify or regularise it, or get more data. Before diving deep, the standard advice is to **try many models from different families quickly** (SVMs, gradient boosting, neural networks…) and shortlist two to five promising ones.

## Fine-tune your model

### Grid search

Rather than fiddling with hyperparameters by hand, let `GridSearchCV` try every combination you list and cross-validate each one.

```python
from sklearn.model_selection import GridSearchCV
full_pipeline = Pipeline([("preprocessing", preprocessing),
                          ("forest", RandomForestRegressor(random_state=42))])
param_grid = [{"forest__n_estimators": [30, 100, 300],
               "forest__max_features": [4, 6, 8]}]
grid = GridSearchCV(full_pipeline, param_grid, cv=3,
                    scoring="neg_root_mean_squared_error")
grid.fit(X, y)
grid.best_params_, -grid.best_score_
```

The double underscore syntax `step__param` reaches inside the pipeline. You can even tune preprocessing choices (e.g. which imputation strategy) as hyperparameters.

@fig f03_gridsearch | Grid search results. Each cell is the cross-validated RMSE of one hyperparameter combination; the best is outlined.

### Randomized search

When the search space is large, `RandomizedSearchCV` samples a fixed number of random combinations. It explores many more values per hyperparameter for the same budget, and you control the cost directly with `n_iter`. Newer methods such as successive halving (`HalvingRandomSearchCV`) and Bayesian optimisation (e.g. Optuna) spend more of the budget on promising regions.

### Ensembles and error analysis

Combining your best models into an **ensemble** often beats any single one, especially when they make different kinds of errors (Chapter 16). Inspect your best model too: a random forest reports `feature_importances_`, which might show that some features are useless (drop them) or that the model leans heavily on something suspicious (a possible leak). Look at the districts where the model is worst and ask why.

### Evaluate on the test set, once

When you are happy, run the final model on the test set:

```python
final_model = grid.best_estimator_
X_test = strat_test.drop("median_house_value", axis=1)
y_test = strat_test["median_house_value"]
root_mean_squared_error(y_test, final_model.predict(X_test))   # ~ 41,000-48,000
```

You can also compute a 95% confidence interval for the generalisation error (for example with `scipy.stats.t.interval` on the squared errors) to see how precise the estimate is. If the test score is a little worse than the CV score, that's normal: you tuned on validation folds. **Resist the urge to tweak hyperparameters to improve the test score**; the improvements would not carry over to new data.

## Launch, monitor and maintain

Before launch you present your solution: what you learned, what worked and didn't, assumptions made, the system's limitations, with clear visualisations and memorable statements ("median income is the number-one predictor of house prices").

Then you deploy. The simplest approach saves the trained pipeline (with `joblib.dump`) and loads it in a web service that receives features and returns predictions. Alternatives include cloud services such as Vertex AI or SageMaker, batch jobs that score a whole table every night, or exporting the model to run on phones or in browsers.

```python
import joblib
joblib.dump(final_model, "housing_model.pkl")
# --- later, in the web service ---
model = joblib.load("housing_model.pkl")
model.predict(new_districts_df)
```

@fig f03_deploy | A typical deployment. The pipeline is saved as one object so the exact same preprocessing runs in production.

Deployment is not the finish line. Models **rot** because the world changes: a model trained on last year's data slowly loses accuracy. You need monitoring that checks live performance (from downstream metrics, or from human-labelled samples of predictions) and that checks the input data for **drift**, missing features, or values outside the training range. You will also want to automate collecting fresh data, retraining, comparing the new model against the old one on a test set, and rolling back if a new version is worse. Keep backups of every model and every dataset version. This discipline is called **MLOps**.

@fig f03_drift | Live accuracy drifting down over time. A sudden drop after a market change triggers an alert and retraining.

!!! fun "The three stages of every ML project"
    Week 1: "The model is 99% accurate!" Week 2: "Ah. The label was accidentally included as a feature." Week 6: "The model is 81% accurate, and that's genuinely great."

!!! summary
    - Core tools: **NumPy** for arrays, **pandas** for tables, **Matplotlib/Seaborn** for plots, **scikit-learn** for classic ML (estimators `fit`, transformers `transform`, predictors `predict`).
    - **Frame** the problem from the business goal; pick a **metric** (RMSE punishes big errors, MAE is robust to outliers).
    - **Split off a test set immediately**; use **stratified** sampling to keep key proportions.
    - **Explore** only the training data: histograms, maps, correlation matrices, attribute combinations.
    - **Prepare** with transformers inside a **Pipeline / ColumnTransformer**: impute, encode categories (one-hot), scale numbers. Fit them on training data only.
    - **Train** several model families, compare with **cross-validation**, tune with **grid/random search**, then test **once**.
    - **Deploy** the whole pipeline, **monitor** for drift, **retrain** regularly.

!!! check
    1. Why should you create the test set before exploring the data? <span class="ans">Answer: to avoid data snooping bias, where patterns you notice in the test set influence your modelling choices and inflate the test score.</span>
    2. A decision tree gets 0 training error and a high CV error. Diagnosis? <span class="ans">Answer: severe overfitting.</span>
    3. Why is one-hot encoding preferred to integer codes for "city"? <span class="ans">Answer: integer codes impose a fake order and fake distances between cities.</span>
    4. What does `forest__max_features` mean in a param grid? <span class="ans">Answer: the `max_features` hyperparameter of the pipeline step named "forest".</span>
    5. Name two things to monitor after deployment. <span class="ans">Answer: live model performance and input-data drift (distributions, missing values, out-of-range inputs).</span>

!!! interview
    - *"Walk me through an end-to-end ML project you'd do."* Follow this chapter's structure: framing → metric → data → split → EDA → preparation → models → CV → tuning → test → deploy → monitor.
    - *"What is data leakage? Give two examples."* Fitting a scaler on the whole dataset before splitting; including a feature that is only known after the outcome (e.g. "account closed date" when predicting churn).
    - *"When would you prefer MAE over RMSE?"* When the data has outliers you don't want to dominate the metric, or when the cost of errors is linear.

!!! source
    Based on Géron, *Hands-On ML*, Chapter 2 (End-to-End Machine Learning Project) and the published edition's Appendix B (ML project checklist); CampusX *100 Days of ML*, Days 7–18 (tools, framing a problem, getting data from CSV/JSON/SQL/APIs, pandas profiling, train/test split, column transformer and pipelines); and the deployment videos of the same series.
