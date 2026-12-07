from figkit import *
from scipy import stats


def titanic(n=890, seed=7):
    rng = np.random.default_rng(seed)
    pclass = rng.choice([1, 2, 3], n, p=[0.24, 0.21, 0.55])
    sex = rng.choice(["male", "female"], n, p=[0.65, 0.35])
    age = np.clip(rng.normal(30 - 4 * (pclass - 2), 13, n), 0.5, 80)
    fare = np.exp(rng.normal(4.2 - 0.9 * (pclass - 1), 0.6, n))
    logit = 1.2 - 1.0 * (pclass - 1) + 2.4 * (sex == "female") - 0.02 * (age - 30) - 1.2
    surv = rng.uniform(size=n) < 1 / (1 + np.exp(-logit))
    age_m = age.copy(); age_m[rng.uniform(size=n) < 0.2] = np.nan
    return pclass, sex, age, age_m, fare, surv


@fig("f04_datatypes")
def _():
    return '''digraph G { rankdir=TB; nodesep=0.2; ranksep=0.35;
    d [label="Data" fillcolor="#1D3557" fontcolor="white"];
    n [label="Numerical\\n(quantitative)" fillcolor="#DCEEFB"]; c [label="Categorical\\n(qualitative)" fillcolor="#FFE3E3"]; o [label="Other" fillcolor="#FFF1CC"];
    n1 [label="Continuous\\nheight, price" fillcolor="#F2F8FE"]; n2 [label="Discrete\\n# children" fillcolor="#F2F8FE"];
    c1 [label="Nominal\\ncity, colour" fillcolor="#FFF5F5"]; c2 [label="Ordinal\\nsmall < medium < large" fillcolor="#FFF5F5"];
    o1 [label="Date / time" fillcolor="#FFF9E6"]; o2 [label="Text" fillcolor="#FFF9E6"]; o3 [label="Images, audio" fillcolor="#FFF9E6"];
    d->{n c o}; n->{n1 n2}; c->{c1 c2}; o->{o1 o2 o3}; }'''


@fig("f04_hist_kde")
def _():
    _, _, age, _, fare, _ = titanic()
    f, axs = plt.subplots(1, 3, figsize=(8.6, 2.8))
    for ax, b in zip(axs[:2], [5, 40]):
        ax.hist(age, bins=b, color=SKY, ec="white"); axes_clean(ax, "age", title=f"{b} bins")
    axs[2].hist(age, bins=25, density=True, color=SOFT[PURPLE], ec="white")
    xx = np.linspace(0, 80, 300); axs[2].plot(xx, stats.gaussian_kde(age)(xx), color=PURPLE)
    axes_clean(axs[2], "age", title="Histogram + KDE")
    f.tight_layout(); return f


@fig("f04_boxplot_anatomy")
def _():
    rng = np.random.default_rng(3)
    d = np.concatenate([rng.normal(50, 10, 200), [95, 102, 8]])
    f, ax = plt.subplots(figsize=(6.8, 2.6))
    ax.boxplot(d, vert=False, widths=0.5, patch_artist=True, boxprops=dict(fc=SOFT[TEAL], ec=TEAL, lw=2),
               medianprops=dict(color=CORAL, lw=2.5), whiskerprops=dict(color=NAVY), capprops=dict(color=NAVY),
               flierprops=dict(marker="o", mfc=CORAL, mec=NAVY, ms=7))
    q1, q2, q3 = np.percentile(d, [25, 50, 75]); iqr = q3 - q1
    for x, t, ha in [(q1 - 1.0, "Q1 (25%) →", "right"), (q2, "median", "center"), (q3 + 1.0, "← Q3 (75%)", "left")]:
        ax.text(x, 1.36, t, ha=ha, fontsize=9.5)
    ax.text(q1 - 1.5 * iqr, 0.55, "Q1 − 1.5·IQR", ha="center", fontsize=9); ax.text(q3 + 1.5 * iqr, 0.55, "Q3 + 1.5·IQR", ha="center", fontsize=9)
    ax.text(100, 1.25, "outliers", ha="center", color=CORAL, fontsize=10); ax.text(8, 1.25, "outlier", ha="center", color=CORAL, fontsize=10)
    ax.annotate("", (q3, 0.72), (q1, 0.72), arrowprops=dict(arrowstyle="<->", color=PURPLE)); ax.text(q2, 0.62, "IQR", color=PURPLE, ha="center", fontsize=10)
    ax.set_yticks([]); ax.set_ylim(0.4, 1.6); axes_clean(ax, "value", title="Anatomy of a box plot")
    return f


@fig("f04_box_violin")
def _():
    rng = np.random.default_rng(2)
    a = np.concatenate([rng.normal(30, 5, 300), rng.normal(60, 5, 300)])
    b = rng.normal(45, 16, 600)
    f, axs = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
    axs[0].boxplot([a, b], widths=0.5, patch_artist=True, boxprops=dict(fc=SOFT[SKY], ec=SKY), medianprops=dict(color=CORAL, lw=2))
    axs[0].set_xticklabels(["bimodal", "normal"]); axes_clean(axs[0], title="Box plots: look identical!")
    v = axs[1].violinplot([a, b], showmedians=True)
    for b_ in v["bodies"]:
        b_.set_facecolor(SOFT[PURPLE]); b_.set_edgecolor(PURPLE); b_.set_alpha(1)
    axs[1].set_xticks([1, 2]); axs[1].set_xticklabels(["bimodal", "normal"]); axes_clean(axs[1], title="Violin plots: shape revealed")
    f.tight_layout(); return f


@fig("f04_categorical")
def _():
    pclass, sex, *_ = titanic()
    f, axs = plt.subplots(1, 2, figsize=(7.4, 2.9))
    v, c = np.unique(pclass, return_counts=True)
    axs[0].bar(["1st", "2nd", "3rd"], c, color=[SUN, SKY, CORAL], ec=NAVY)
    for i, n in enumerate(c):
        axs[0].text(i, n + 8, str(n), ha="center", fontsize=10)
    axes_clean(axs[0], "passenger class", "count", "Count plot")
    axs[1].pie(c, labels=["1st", "2nd", "3rd"], colors=[SUN, SKY, CORAL], autopct="%1.0f%%", wedgeprops=dict(ec="white", lw=2), textprops=dict(fontsize=10))
    axs[1].set_title("Pie chart (use sparingly)")
    f.tight_layout(); return f


@fig("f04_skew")
def _():
    rng = np.random.default_rng(0)
    f, axs = plt.subplots(1, 3, figsize=(8.6, 2.5))
    for ax, d, t, c in [(axs[0], -rng.gamma(2, 2, 4000), "left (negative) skew", CORAL), (axs[1], rng.normal(0, 1, 4000), "symmetric", TEAL), (axs[2], rng.gamma(2, 2, 4000), "right (positive) skew", SKY)]:
        ax.hist(d, bins=50, color=c, ec="white", density=True)
        ax.axvline(np.mean(d), color=NAVY, lw=2, label="mean"); ax.axvline(np.median(d), color=SUN, lw=2, ls="--", label="median")
        axes_clean(ax, title=f"{t}\nskew = {stats.skew(d):.2f}", ticks=False)
    axs[2].legend(fontsize=8.5)
    f.tight_layout(); return f


@fig("f04_scatter_hue")
def _():
    pclass, sex, age, _, fare, surv = titanic()
    f, ax = plt.subplots(figsize=(6.4, 3.4))
    for s, c, m, l in [(False, CORAL, "x", "died"), (True, TEAL, "o", "survived")]:
        k = surv == s; ax.scatter(age[k], fare[k], s=14, color=c, marker=m, alpha=0.6, label=l)
    ax.set_yscale("log"); ax.legend(); axes_clean(ax, "age", "fare (log scale)", "Numerical vs numerical, coloured by a category")
    return f


@fig("f04_box_by_cat")
def _():
    pclass, sex, age, _, fare, surv = titanic()
    f, axs = plt.subplots(1, 2, figsize=(7.6, 3.0))
    axs[0].boxplot([age[pclass == k] for k in [1, 2, 3]], widths=0.5, patch_artist=True, boxprops=dict(fc=SOFT[SKY], ec=SKY), medianprops=dict(color=CORAL, lw=2))
    axs[0].set_xticklabels(["1st", "2nd", "3rd"]); axes_clean(axs[0], "class", "age", "Numerical vs categorical")
    rates = [[surv[(pclass == k) & (sex == s)].mean() for k in [1, 2, 3]] for s in ["female", "male"]]
    x = np.arange(3)
    axs[1].bar(x - 0.2, rates[0], 0.4, color=PINK, label="female", ec=NAVY); axs[1].bar(x + 0.2, rates[1], 0.4, color=SKY, label="male", ec=NAVY)
    axs[1].set_xticks(x); axs[1].set_xticklabels(["1st", "2nd", "3rd"]); axs[1].set_ylim(0, 1.25); axs[1].legend(ncol=2, loc="upper right"); axes_clean(axs[1], "class", "survival rate", "Survival rate by class and sex")
    f.tight_layout(); return f


@fig("f04_crosstab")
def _():
    pclass, sex, *_rest = titanic(); surv = _rest[-1]
    tab = np.array([[np.sum((pclass == k) & (surv == s)) for s in [False, True]] for k in [1, 2, 3]])
    f, ax = plt.subplots(figsize=(4.2, 3.0))
    ax.imshow(tab, cmap="Blues")
    for i in range(3):
        for j in range(2):
            ax.text(j, i, tab[i, j], ha="center", va="center", fontsize=12, color="white" if tab[i, j] > 200 else INK)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["died", "survived"]); ax.set_yticks([0, 1, 2]); ax.set_yticklabels(["1st", "2nd", "3rd"]); ax.grid(False)
    ax.set_title("Categorical vs categorical: crosstab")
    return f


@fig("f04_pairplot")
def _():
    rng = np.random.default_rng(4)
    n = 150; k = np.repeat([0, 1, 2], n // 3)
    mu = np.array([[5.0, 3.4, 1.5, 0.2], [5.9, 2.8, 4.3, 1.3], [6.6, 3.0, 5.6, 2.0]])
    X = mu[k] + rng.normal(0, [0.35, 0.3, 0.35, 0.18], (n, 4))
    names = ["sepal len", "sepal wid", "petal len", "petal wid"]; cols = [SKY, CORAL, TEAL]
    f, axs = plt.subplots(4, 4, figsize=(7, 6.4))
    for i in range(4):
        for j in range(4):
            ax = axs[i, j]; ax.set_xticks([]); ax.set_yticks([])
            if i == j:
                for c in range(3):
                    ax.hist(X[k == c, i], bins=12, color=cols[c], alpha=0.6)
            else:
                for c in range(3):
                    ax.scatter(X[k == c, j], X[k == c, i], s=5, color=cols[c])
            if i == 3: ax.set_xlabel(names[j], fontsize=9)
            if j == 0: ax.set_ylabel(names[i], fontsize=9)
    f.suptitle("Pair plot: every pair of features at once (3 flower species)", fontsize=12, weight="bold", color=NAVY)
    f.tight_layout(); return f


@fig("f04_missing")
def _():
    rng = np.random.default_rng(1)
    cols = ["PassengerId", "Survived", "Pclass", "Name", "Sex", "Age", "SibSp", "Fare", "Cabin", "Embarked"]
    miss = np.zeros((60, 10), bool); miss[:, 5] = rng.uniform(size=60) < 0.2; miss[:, 8] = rng.uniform(size=60) < 0.77; miss[[7, 40], 9] = True
    f, axs = plt.subplots(1, 2, figsize=(8.4, 3.2), gridspec_kw=dict(width_ratios=[1.4, 1]))
    axs[0].imshow(miss.T, aspect="auto", cmap=matplotlib.colors.ListedColormap(["#EEF2F7", CORAL]))
    axs[0].set_yticks(range(10)); axs[0].set_yticklabels(cols, fontsize=8.5); axs[0].set_xlabel("rows"); axs[0].grid(False); axs[0].set_title("Missing-value map (red = NaN)")
    pct = [0, 0, 0, 0, 0, 19.9, 0, 0, 77.1, 0.2]
    axs[1].barh(cols, pct, color=[CORAL if p > 50 else SUN if p > 0 else GREY for p in pct]); axs[1].invert_yaxis()
    for i, p in enumerate(pct):
        if p: axs[1].text(p + 1, i, f"{p}%", va="center", fontsize=9)
    axs[1].set_yticklabels([]); axes_clean(axs[1], "% missing", title="Missing per column")
    f.tight_layout(); return f


@fig("f04_timeseries")
def _():
    rng = np.random.default_rng(3)
    t = np.arange(365 * 2)
    y = 100 + 0.05 * t + 12 * np.sin(2 * np.pi * t / 365) + 6 * (t % 7 >= 5) + rng.normal(0, 4, len(t))
    f, ax = plt.subplots(figsize=(7.4, 2.8))
    ax.plot(t, y, color="#B9DCF5", lw=1, label="daily sales")
    r = np.convolve(y, np.ones(30) / 30, mode="valid"); ax.plot(t[29:], r, color=NAVY, lw=2.2, label="30-day rolling mean")
    ax.plot(t, 100 + 0.05 * t, color=CORAL, ls="--", lw=1.6, label="trend")
    ax.legend(ncol=3, loc="upper left", fontsize=9); axes_clean(ax, "day", "sales", "Trend + yearly seasonality + weekend bumps + noise")
    return f


@fig("f04_anscombe")
def _():
    x = np.array([10, 8, 13, 9, 11, 14, 6, 4, 12, 7, 5])
    ys = [np.array([8.04, 6.95, 7.58, 8.81, 8.33, 9.96, 7.24, 4.26, 10.84, 4.82, 5.68]),
          np.array([9.14, 8.14, 8.74, 8.77, 9.26, 8.10, 6.13, 3.10, 9.13, 7.26, 4.74]),
          np.array([7.46, 6.77, 12.74, 7.11, 7.81, 8.84, 6.08, 5.39, 8.15, 6.42, 5.73])]
    x4 = np.array([8, 8, 8, 8, 8, 8, 8, 19, 8, 8, 8]); y4 = np.array([6.58, 5.76, 7.71, 8.84, 8.47, 7.04, 5.25, 12.5, 5.56, 7.91, 6.89])
    f, axs = plt.subplots(1, 4, figsize=(9, 2.4), sharey=True)
    for ax, (xx, yy), c in zip(axs, [(x, ys[0]), (x, ys[1]), (x, ys[2]), (x4, y4)], [SKY, CORAL, TEAL, PURPLE]):
        ax.scatter(xx, yy, color=c, ec=NAVY, s=22, zorder=3); t = np.linspace(3, 20, 2); ax.plot(t, 3 + 0.5 * t, color=GREY, lw=1.4)
        axes_clean(ax, ticks=False)
    f.suptitle("Same mean, variance, correlation (0.82) and regression line, completely different data", fontsize=11, color=NAVY, weight="bold")
    f.tight_layout(); return f
