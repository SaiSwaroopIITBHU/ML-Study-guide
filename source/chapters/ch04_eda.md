---
title: Exploratory Data Analysis
short: EDA
subtitle: Interrogate your data before you trust it
quip: "Rule one of data science: the data is lying to you. Rule two: it's not doing it on purpose. Let's find out how."
learn: Recognise numerical, categorical, ordinal, date and text data | Ask the right first questions of any new dataset | Perform univariate, bivariate and multivariate analysis with the right plot for each case | Read histograms, KDEs, box plots, violin plots, crosstabs, pair plots and heatmaps | Spot skew, outliers, missing values and suspicious patterns early
mood: wow
---

## Why explore before modelling?

**Exploratory data analysis (EDA)** is the detective work you do before building any model: summarising, plotting and questioning the data until you understand what is in it, what is wrong with it, and what might predict the target. EDA decides most of what you'll do in preprocessing (Chapter 5) and feature engineering (Chapter 6), and it often reveals that the problem is easier, harder or simply different from what everyone assumed.

A famous warning comes from the statistician Francis Anscombe, who built four tiny datasets with practically identical means, variances, correlations and regression lines. Plotted, they look nothing alike: one is a clean linear trend, one a smooth curve, one a line with a single outlier, and one is a vertical stack with one far-away point that creates the entire "correlation".

@fig f04_anscombe | Anscombe's quartet. Summary statistics alone can be completely misleading; always plot your data.

EDA has three goals: **understand** each variable (type, range, distribution), **find problems** (missing values, outliers, duplicates, wrong types, leakage), and **generate hypotheses** about relationships that a model could exploit.

## Know your data types

The right summary and the right plot depend on the kind of variable.

@fig f04_datatypes | The main types of data you will meet.

- **Numerical (quantitative)** variables are numbers where arithmetic makes sense. *Continuous* ones can take any value in a range (height, price, temperature); *discrete* ones are counts (number of children, number of purchases).
- **Categorical (qualitative)** variables are labels. *Nominal* categories have no order (city, blood group, colour). *Ordinal* categories have a natural order but the gaps aren't meaningful numbers (education level, T-shirt size, star rating).
- **Date/time** values hide many features (day of week, month, hour, holidays, time since an event).
- **Text, images and audio** need specialised processing (Chapters 23–32), though simple features such as text length can still be explored with ordinary tools.

!!! pitfall "Numbers that aren't numerical"
    PIN codes, phone numbers, product IDs and "customer segment 1/2/3" are stored as numbers but are categorical. Taking their mean is meaningless, and feeding them to a linear model as numbers implies that PIN 400050 is "bigger" than 110001. Check what each column *means*, not just its dtype.

## The first ten minutes with any dataset

Before plotting anything, ask these questions (each is one line of pandas). We'll use the classic Titanic passenger dataset, a favourite of the CampusX series and Kaggle beginners, where the target is whether a passenger survived.

```python
df = pd.read_csv("train.csv")
df.shape                       # 1. How big is it?          -> (891, 12)
df.head(); df.sample(5)        # 2. What does it look like?
df.info()                      # 3. Column types? Non-null counts?
df.describe(include="all")     # 4. Summary statistics
df.isnull().sum()              # 5. Missing values per column
df.duplicated().sum()          # 6. Duplicate rows?
df.nunique()                   # 7. Cardinality of each column
df["Survived"].value_counts(normalize=True)   # 8. Class balance of the target
df.corr(numeric_only=True)     # 9. Linear relationships
df.memory_usage(deep=True)     # 10. Memory footprint (big data!)
```

For Titanic this already teaches a lot: 891 rows; `Age` is missing for about 20% of passengers, `Cabin` for about 77%, `Embarked` for two; about 38% survived, so the classes are somewhat imbalanced; `PassengerId` and `Name` are unique per row (useless as raw features, though names contain titles like "Mr", "Mrs" and "Master" that turn out to be very predictive).

@fig f04_missing | A missing-value map. Cabin is mostly empty, Age has a scattering of gaps, and Embarked has two. Each pattern calls for a different fix (Chapter 5).

!!! code "Automated EDA reports"
    The `ydata-profiling` package (formerly pandas-profiling) generates an HTML report with every column's distribution, missing values, correlations and warnings in one line: `ProfileReport(df).to_file("report.html")`. Sweetviz and D-Tale are alternatives. They are excellent for a first pass, but don't let them replace thinking.

## Univariate analysis: one variable at a time

### Numerical variables

The **histogram** cuts the range into bins and counts how many values fall in each. It shows centre, spread, skew, multiple peaks (*modes*) and gaps. The number of bins matters: too few hide structure; too many show noise.

A **kernel density estimate (KDE)** places a small smooth bump (usually a Gaussian) on every data point and adds them up, producing a smooth estimate of the probability density. Its *bandwidth* plays the same role as bin width.

@fig f04_hist_kde | The same ages with too few bins, too many bins, and a histogram with a KDE overlay.

**Skewness** tells you whether a distribution has a long tail. In right-skewed data (incomes, prices, fares, counts of anything) the mean is pulled above the median. Many models, especially linear ones, work better if you reduce strong skew with a log or power transform (Chapter 5). A rough rule: |skew| < 0.5 is fairly symmetric, 0.5–1 moderately skewed, > 1 highly skewed.

@fig f04_skew | Left skew, symmetry and right skew. The mean (navy) chases the long tail; the median (yellow) stays with the bulk.

The **box plot** summarises a distribution with five numbers: the median, the quartiles Q1 and Q3 (edges of the box), and "whiskers" that reach the most extreme points within 1.5 × IQR of the box. Points beyond the whiskers are drawn individually as potential **outliers**. Box plots are compact, which makes them great for comparing many groups side by side.

@fig f04_boxplot_anatomy | How to read a box plot. The 1.5 × IQR rule is the most common rule of thumb for flagging outliers.

But a box plot can hide important structure. A **violin plot** draws a mirrored KDE around the box, revealing multiple peaks that a box plot conceals.

@fig f04_box_violin | Two very different distributions with nearly the same box plot. The violin plot shows that one of them has two separate groups.

```python
import seaborn as sns
sns.histplot(df["Age"], kde=True)
sns.boxplot(x=df["Fare"])
sns.violinplot(x=df["Age"])
df["Fare"].skew(), df["Fare"].kurt()
```

### Categorical variables

For a categorical variable, count how often each category occurs with a **bar chart** (Seaborn's `countplot`) or `value_counts()`. A **pie chart** shows proportions but humans compare angles poorly, so use pies only with two to four categories. Watch for: very rare categories (which you may group into "Other"), unexpected spellings of the same category ("Male", "male", "M"), and a dominant category that makes the variable nearly constant.

@fig f04_categorical | A count plot and a pie chart of passenger class. The bar chart is easier to read precisely.

## Bivariate analysis: two variables at a time

Now look at relationships, especially between each feature and the target. The right plot depends on the pair of types.

| Pair | Plots | Numbers |
|---|---|---|
| Numerical vs numerical | scatter plot, hexbin or 2-D KDE for big data, line plot over time | Pearson/Spearman correlation |
| Numerical vs categorical | box/violin/strip plot per category, overlaid histograms or KDEs, bar of group means | group means/medians, t-test or ANOVA |
| Categorical vs categorical | crosstab with heatmap, stacked or grouped bar chart | proportions, chi-square test |

@fig f04_scatter_hue | A scatter plot of age against fare, coloured by survival. A third (categorical) variable can be added through colour, marker shape or size.

@fig f04_box_by_cat | Left: age distribution in each class (first-class passengers were older). Right: survival rate by class and sex, the single most revealing chart in the Titanic data.

@fig f04_crosstab | A crosstab counts each combination of two categorical variables. Normalising by row turns counts into rates.

```python
sns.scatterplot(data=df, x="Age", y="Fare", hue="Survived")
sns.boxplot(data=df, x="Pclass", y="Age")
sns.barplot(data=df, x="Pclass", y="Survived", hue="Sex")   # mean = survival rate
pd.crosstab(df["Pclass"], df["Survived"], normalize="index")
sns.heatmap(pd.crosstab(df["Pclass"], df["Survived"]), annot=True, fmt="d")
```

!!! intuition "What the Titanic plots tell a model builder"
    Sex and class are hugely predictive (women and first-class passengers survived far more often), age matters (children were prioritised), and fare is correlated with class. That suggests: encode sex and class carefully, consider an interaction between them, don't throw away age just because 20% is missing, and extract the title from the name since it combines sex, age and status.

## Multivariate analysis

With more variables, two tools give you an overview quickly:

- A **pair plot** (`sns.pairplot(df, hue="target")`) draws a scatter plot for every pair of numeric features and a histogram on the diagonal, coloured by the target. It shows which pairs separate the classes and which features are redundant.
- A **correlation heatmap** (`sns.heatmap(df.corr(), annot=True)`) shows all pairwise correlations. Pairs of features with |r| > 0.9 are nearly duplicates (**multicollinearity**), which destabilises linear models' coefficients.

@fig f04_pairplot | A pair plot of four measurements of three iris species. Petal length and petal width separate the species almost perfectly; sepal width does not.

For more than a handful of features, use dimensionality reduction (PCA, t-SNE, UMAP; Chapter 17) to project the data to 2-D and colour it by the target.

## Time series and dates

When rows are ordered in time, always plot the target against time. Look for:

- **Trend:** a long-term rise or fall.
- **Seasonality:** patterns that repeat at fixed periods (daily, weekly, yearly).
- **Cycles and shocks:** irregular rises and falls, sudden level shifts (a pandemic, a price change).
- **Noise.**

A **rolling mean** smooths noise and makes the trend visible. Extract date parts (`df["date"].dt.dayofweek`, `.dt.month`, `.dt.hour`) and plot the target by each to see seasonal effects.

@fig f04_timeseries | A synthetic daily sales series with an upward trend, yearly seasonality and weekend bumps. The rolling mean reveals the trend under the noise.

!!! pitfall "Time series need time-based splits"
    If rows are ordered in time and you will predict the future, never split randomly: you'd be training on tomorrow to predict yesterday. Train on the past and validate on a later period (`TimeSeriesSplit` in scikit-learn).

## Outliers, anomalies and sanity checks

EDA is the moment to find values that cannot be right: negative ages, a house with 0 rooms, a temperature of 999 (a common "missing" code), a birth date in the future, or a sudden spike when a sensor was replaced. Decide case by case:

- **Errors** (typos, sensor glitches, placeholder codes): fix them or treat them as missing.
- **Genuine but extreme values** (a billionaire's income): keep them, but consider robust models, transformations or capping.
- **Interesting anomalies** (fraud!): sometimes the outliers *are* the point of the project.

Also check for **leakage** during EDA. If one feature predicts the target almost perfectly, be suspicious. A column like "refund_issued" when predicting "complaint filed" might only be known *after* the outcome, so it won't be available at prediction time.

## An EDA checklist

1. Shape, types, memory; read the data dictionary if one exists.
2. Missing values (how many, where, and is "missingness" itself informative?).
3. Duplicates and constant or near-constant columns.
4. Target: distribution, imbalance, skew, caps.
5. Each numerical feature: histogram/KDE, box plot, skew, outliers, units.
6. Each categorical feature: counts, rare levels, inconsistent spellings, cardinality.
7. Each feature against the target (the most important step).
8. Feature–feature correlations; redundant groups.
9. Time structure, groups (several rows per customer?), and potential leakage.
10. Write down hypotheses and preprocessing decisions as you go.

!!! fun "Torture the data long enough…"
    …and it will confess to anything. Exploring is for generating hypotheses. If you test fifty of them on the same data, a few will look significant by pure chance, so confirm important findings on held-out data.

!!! summary
    - EDA = understanding variables, finding problems and generating hypotheses before modelling. Always **plot**; summaries can mislead (Anscombe's quartet).
    - Data types: numerical (continuous/discrete), categorical (nominal/ordinal), dates, text. Choose summaries and plots accordingly.
    - **Univariate:** histograms/KDE, box and violin plots, skewness for numbers; count plots for categories.
    - **Bivariate:** scatter (num–num), box/violin per group (num–cat), crosstab/heatmap (cat–cat). Compare every feature with the target.
    - **Multivariate:** pair plots, correlation heatmaps, colour by target, PCA/t-SNE projections.
    - Check missing values, duplicates, outliers, time structure and **leakage**.

!!! check
    1. Which plot would you use to compare salary distributions across five departments? <span class="ans">Answer: side-by-side box plots or violin plots.</span>
    2. Mean income is 9 lakh and median is 5 lakh. What does that say about the distribution? <span class="ans">Answer: strongly right-skewed with a long tail of high earners.</span>
    3. Two features have correlation 0.98. Why might that matter? <span class="ans">Answer: they are nearly redundant (multicollinearity), which makes linear model coefficients unstable; consider dropping one or combining them.</span>
    4. Why can a box plot be misleading? <span class="ans">Answer: it hides multimodality; two very different distributions can have the same quartiles.</span>

!!! interview
    - *"You get a new dataset. What are the first things you do?"* Walk through the ten-question list above, then target analysis and feature–target plots.
    - *"How do you detect outliers?"* IQR rule, z-scores (|z| > 3), visual inspection with box plots, and model-based methods such as Isolation Forest (Chapter 18). Then decide whether they are errors or real.

!!! source
    Based on CampusX *100 Days of ML*, Days 19–22 (understanding your data, EDA using univariate, bivariate and multivariate analysis, pandas profiling) using the Titanic and Iris datasets; Géron Chapter 2 (discover and visualise the data); and general statistical-graphics practice (Anscombe 1973).
