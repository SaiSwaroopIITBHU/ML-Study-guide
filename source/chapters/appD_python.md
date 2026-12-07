---
title: Python for Machine Learning, a Crash Course
short: Python Crash Course
subtitle: Just enough Python, NumPy, pandas and plotting to follow every chapter
quip: "If code in this book looked like hieroglyphics, start here. Thirty minutes from now you'll be slicing DataFrames like a pro. Or at least like a confident amateur."
learn: Write basic Python: types, lists, dictionaries, loops, comprehensions, functions and classes | Use NumPy arrays, indexing, axes, broadcasting and vectorisation | Load, select, filter, group, merge and reshape data with pandas | Make standard plots with Matplotlib and Seaborn | Set up a working environment (Colab, Jupyter, virtual environments, GPUs) and organise an ML project
mood: happy
---

## Python essentials

Python is the language of machine learning because it's readable and has superb libraries. You only need a small part of it to follow this book.

### Values, variables and types

```python
x = 42              # int
pi = 3.14159        # float
name = "Gradi"      # str
is_robot = True     # bool
nothing = None      # the absence of a value

type(x), type(name)                 # (<class 'int'>, <class 'str'>)
f"{name} is {x} years old"          # f-strings insert values: 'Gradi is 42 years old'
7 / 2, 7 // 2, 7 % 2, 2 ** 10       # (3.5, 3, 1, 1024)
```

### Collections

```python
scores = [88, 72, 95]               # list: ordered, mutable
scores.append(64); scores[0]; scores[-1]; scores[1:3]   # index from 0; slicing excludes the end
point = (3, 4)                      # tuple: ordered, immutable
ages = {"Asha": 21, "Ben": 23}      # dict: key -> value
ages["Chen"] = 22; ages.get("Dev", 0)
cities = {"Pune", "Delhi", "Pune"}  # set: unique items -> {'Pune', 'Delhi'}
```

### Control flow and comprehensions

```python
for s in scores:
    if s >= 90:
        print("excellent")
    elif s >= 70:
        print("good")
    else:
        print("keep going")

squares = [i ** 2 for i in range(5)]                 # [0, 1, 4, 9, 16]
passed = [s for s in scores if s >= 70]              # filter
name_len = {n: len(n) for n in ["Asha", "Ben"]}      # dict comprehension
for i, s in enumerate(scores): ...                   # index and value
for a, b in zip([1, 2], ["x", "y"]): ...             # iterate in parallel
```

### Functions and classes

```python
def standardise(values, eps=1e-8):
    """Return values rescaled to mean 0 and std 1."""
    mean = sum(values) / len(values)
    std = (sum((v - mean) ** 2 for v in values) / len(values)) ** 0.5
    return [(v - mean) / (std + eps) for v in values]

class Counter:
    def __init__(self):            # constructor
        self.count = 0             # attribute
    def add(self, n=1):            # method
        self.count += n
        return self

c = Counter().add().add(5); c.count      # 6
```

scikit-learn estimators, PyTorch modules and Keras models are all classes: you create an object (`model = RandomForestClassifier()`), then call its methods (`model.fit(...)`).

!!! pitfall "Indentation is syntax"
    Python uses indentation (4 spaces) to define blocks. Mixing tabs and spaces, or misaligning a line, changes the meaning or raises an error.

## NumPy

NumPy arrays are fast, fixed-type, n-dimensional grids of numbers. Nearly everything in ML is an array underneath.

### Creating arrays

```python
import numpy as np
a = np.array([[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12]])
a.shape, a.ndim, a.dtype, a.size        # ((3, 4), 2, dtype('int64'), 12)
np.zeros((2, 3)); np.ones(5); np.eye(3)
np.arange(0, 10, 2)                     # [0 2 4 6 8]
np.linspace(0, 1, 5)                    # [0. 0.25 0.5 0.75 1.]
rng = np.random.default_rng(42)
rng.normal(0, 1, size=(100, 3)); rng.integers(0, 10, 5); rng.permutation(10)
```

### Indexing, slicing and masks

```python
a[0, 1]          # 2   (row 0, column 1)
a[:, 0]          # [1 5 9]   (first column)
a[1]             # [5 6 7 8] (second row)
a[:2, 1:3]       # rows 0-1, columns 1-2
a[a > 6]         # boolean mask -> [ 7  8  9 10 11 12]
a[[0, 2]]        # fancy indexing: rows 0 and 2
```

### Axes and aggregation

Many functions take an `axis` argument: `axis=0` collapses the rows (computes per column), `axis=1` collapses the columns (computes per row).

@fig fd_axes | Axis 0 runs down the rows; axis 1 runs across the columns.

```python
a.sum(), a.mean(axis=0), a.max(axis=1), a.argmax(axis=1)
a.reshape(4, 3); a.T; a.ravel()          # reshape, transpose, flatten
np.concatenate([a, a], axis=0); np.stack([a, a])
```

### Vectorisation and broadcasting

Write operations on whole arrays instead of Python loops: they run in optimised C and are often 100× faster.

```python
x = rng.normal(size=1_000_000)
y = 3 * x + 2                         # elementwise, no loop
X = rng.normal(size=(500, 3))
X_std = (X - X.mean(axis=0)) / X.std(axis=0)     # broadcasting: (500,3) with (3,)
X @ np.array([0.5, -1.0, 2.0])        # matrix-vector product -> (500,)
```

Broadcasting compares shapes from the right; dimensions match if they're equal or one of them is 1 (Chapter 3 has a picture). When in doubt, print `.shape`.

## pandas

pandas adds labelled tables (`DataFrame`) and columns (`Series`).

### Loading and inspecting

```python
import pandas as pd
df = pd.read_csv("students.csv")            # also read_excel, read_json, read_parquet, read_sql
df.head(); df.tail(3); df.sample(5)
df.shape; df.columns; df.dtypes
df.info(); df.describe(); df["city"].value_counts()
```

### Selecting rows and columns

```python
df["score"]                      # one column -> Series
df[["name", "score"]]            # several columns -> DataFrame
df[df["score"] > 80]             # filter rows
df[(df["city"] == "Pune") & (df["score"] > 80)]     # combine with & and |, parentheses required
df.query("city == 'Pune' and score > 80")
```

`.loc` selects by **labels**, `.iloc` by **integer positions**:

@fig fd_loc_iloc | loc uses index labels and column names (end included); iloc uses positions (end excluded).

```python
df.loc["b":"c", ["name", "score"]]
df.iloc[1:3, [0, 2]]
df.loc[df["score"] < 70, "status"] = "retest"      # conditional assignment
```

### Creating and transforming columns

```python
df["score_pct"] = df["score"] / 100
df["grade"] = np.where(df["score"] >= 90, "A", "B")
df["name_len"] = df["name"].str.len()               # string methods via .str
df["date"] = pd.to_datetime(df["date"]); df["month"] = df["date"].dt.month   # dates via .dt
df["city"] = df["city"].astype("category")
df["bucket"] = pd.cut(df["score"], bins=[0, 60, 80, 100], labels=["low", "mid", "high"])
df.rename(columns={"score": "marks"}); df.drop(columns=["name_len"])
df.sort_values("score", ascending=False)
df["score"].apply(lambda s: s + 5)                   # use sparingly; vectorise when possible
```

### Missing values and duplicates

```python
df.isna().sum(); df.dropna(subset=["score"]); df["score"].fillna(df["score"].median())
df.duplicated().sum(); df.drop_duplicates()
```

### Group, aggregate, merge and reshape

**Group-by** follows the *split–apply–combine* pattern:

@fig fd_groupby | Split rows by key, apply a function to each group, combine the results.

```python
df.groupby("city")["score"].mean()
df.groupby("city").agg(n=("score", "size"), avg=("score", "mean"), best=("score", "max"))
df.groupby("city")["score"].transform("mean")        # broadcast group stat back to rows
```

**Merging** joins tables on keys, like SQL:

@fig fd_joins | The four join types: keep matching keys only, all left keys, all right keys, or everything.

```python
pd.merge(students, marks, on="student_id", how="left")
pd.concat([df_2024, df_2025], ignore_index=True)       # stack rows
df.pivot_table(index="city", columns="month", values="score", aggfunc="mean")
df.melt(id_vars="name", var_name="subject", value_name="marks")   # wide -> long
```

!!! pitfall "SettingWithCopyWarning"
    Chained indexing like `df[df.score > 80]["grade"] = "A"` may modify a temporary copy and silently do nothing. Use `df.loc[df.score > 80, "grade"] = "A"`.

## Plotting

### Matplotlib

A **Figure** is the canvas; an **Axes** is one plot within it. Prefer the explicit object-oriented style.

@fig fd_plot_anatomy | The parts of a Matplotlib plot and the calls that set them.

```python
import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(x, y, label="model"); ax.scatter(x, y_true, s=10, alpha=0.5, label="data")
ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_title("Fit"); ax.legend()
fig.savefig("fit.png", dpi=150, bbox_inches="tight")

fig, axs = plt.subplots(1, 3, figsize=(12, 3))      # a row of three plots
axs[0].hist(df["score"], bins=20); axs[1].boxplot(df["score"]); axs[2].bar(["a", "b"], [3, 5])
```

### Seaborn

Seaborn builds statistical plots directly from DataFrames:

```python
import seaborn as sns
sns.histplot(data=df, x="score", hue="city", kde=True)
sns.boxplot(data=df, x="city", y="score")
sns.scatterplot(data=df, x="hours", y="score", hue="passed")
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="coolwarm")
sns.pairplot(df, hue="city")
```

## Your working environment

### Notebooks

- **Google Colab** (free, browser-based, with GPUs under *Runtime → Change runtime type*) is the easiest place to run every example in this book; Kaggle Notebooks are similar.
- **Jupyter** locally: `pip install jupyterlab`, then `jupyter lab`. Useful magics: `%timeit` to time code, `%matplotlib inline`, `!pip install package` inside a cell.
- Restart and "run all" before trusting a notebook's results: out-of-order execution creates hidden state bugs.

### Packages and environments

Keep each project's packages separate so versions don't clash:

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install numpy pandas scikit-learn matplotlib seaborn jupyterlab
pip install torch torchvision                           # see pytorch.org for the right CUDA build
pip install transformers sentence-transformers datasets accelerate peft trl
pip freeze > requirements.txt                           # record exact versions
```

(Conda/mamba environments are an alternative, convenient for packages with complex native dependencies.)

### GPUs

Deep learning is dramatically faster on GPUs. In PyTorch, move both the model and the data to the same device:

```python
device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
model = model.to(device); xb, yb = xb.to(device), yb.to(device)
```

`CUDA out of memory` errors: reduce the batch size, use mixed precision, gradient accumulation or checkpointing, or a smaller/quantised model (Chapters 22 and 30).

### Organising an ML project

```text
my-project/
├── data/            raw/ (never edited) and processed/
├── notebooks/       exploration only
├── src/             reusable code: data.py, features.py, train.py, evaluate.py
├── models/          saved models and their configs
├── reports/         figures and results
├── requirements.txt
└── README.md        what, why, how to run
```

Use **git** for code (not for large data or models), commit small logical changes with clear messages, fix random seeds, and log every experiment's parameters and metrics (MLflow, Weights & Biases, or even a CSV).

!!! fun "The three hardest problems in programming"
    Naming things, cache invalidation, and off-by-one errors. Python's zero-based indexing and end-exclusive slicing will introduce you to the third one very quickly. `range(1, 10)` stops at 9. It always has. It always will.

!!! summary
    - Python basics: types, lists/dicts/sets, loops, comprehensions, functions, classes.
    - NumPy: arrays, shapes, indexing and masks, axes, vectorisation and broadcasting, matrix products.
    - pandas: read and inspect, select with `[]`, `.loc` (labels) and `.iloc` (positions), create columns, handle missing values, group-by, merge, pivot/melt.
    - Plotting: Matplotlib's Figure/Axes model; Seaborn for statistical plots from DataFrames.
    - Environment: Colab/Jupyter, virtual environments and `requirements.txt`, GPU device placement, a tidy project layout, git and experiment logging.

!!! check
    1. What does `a.mean(axis=0)` compute for a 2-D array? <span class="ans">Answer: the mean of each column.</span>
    2. What's the difference between `df.loc` and `df.iloc`? <span class="ans">Answer: label-based (inclusive end) vs position-based (exclusive end) selection.</span>
    3. How do you compute the average score per city? <span class="ans">Answer: df.groupby("city")["score"].mean().</span>
    4. Which join keeps every row of the left table? <span class="ans">Answer: how="left".</span>

!!! source
    Written for this guide; it covers the tooling used throughout Géron's book, the CampusX series (which opens with Python/NumPy/pandas sessions) and Alammar & Grootendorst's Colab-based code.
