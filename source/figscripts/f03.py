from figkit import *


def housing(n=2500, seed=42):
    rng = np.random.default_rng(seed)
    coast = rng.uniform(0, 1, n)
    lon = -124 + 10 * rng.beta(2, 2, n); lat = 32.5 + 9.5 * (1 - (lon + 124) / 10) * rng.uniform(0.3, 1, n) + rng.normal(0, 0.4, n)
    cities = np.array([[-118.3, 34.0], [-122.3, 37.8], [-117.2, 32.8]])
    d = np.min(np.linalg.norm(np.stack([lon, lat], 1)[:, None] - cities[None], axis=2), 1)
    income = np.clip(rng.lognormal(1.25, 0.45, n) + 2.5 * np.exp(-d), 0.5, 15)
    pop = rng.lognormal(7, 0.6, n) * (1 + 3 * np.exp(-d))
    value = np.clip(40 * income + 180 * np.exp(-d) + rng.normal(0, 40, n), 15, 500)
    return lon, lat, income, pop, value


@fig("f03_stack")
def _():
    f, ax = canvas(7.2, 3.6, (0, 14), (0, 7))
    layers = [("Python + Jupyter notebooks", NAVY, 0.3), ("NumPy (arrays & maths)", SKY, 1.5), ("pandas (tables)   ·   Matplotlib / Seaborn (plots)", TEAL, 2.7),
              ("scikit-learn (classic ML)", PURPLE, 3.9), ("PyTorch / TensorFlow-Keras (deep learning)", CORAL, 5.1)]
    for i, (t, c, y) in enumerate(layers):
        box(ax, 1 + i * 0.35, y, 12 - i * 0.7, 1.0, t, c, fs=11, weight="bold")
    hand(ax, 13.3, 6.6, "Hugging Face\n(LLMs) on top", fs=12, color=GREEN, ha="right")
    return f


@fig("f03_checklist")
def _():
    return '''digraph G { rankdir=TB; nodesep=0.2; ranksep=0.28;
    q1 [label="What is the business objective?\\nHow will predictions be used?" fillcolor="#DCEEFB"];
    q2 [label="Are there labels?" shape=diamond style="filled" fillcolor="#FFF1CC"];
    s [label="Supervised" fillcolor="#D7F5F2"]; u [label="Unsupervised" fillcolor="#FFE3E3"];
    q3 [label="Predict a number\\nor a category?" shape=diamond style="filled" fillcolor="#FFF1CC"];
    r [label="Regression" fillcolor="#E8E3FF"]; c [label="Classification" fillcolor="#E8E3FF"];
    q4 [label="Does data stream in fast /\\nchange quickly?" shape=diamond style="filled" fillcolor="#FFF1CC"];
    on [label="Online learning" fillcolor="#DDF2EA"]; b [label="Batch learning" fillcolor="#DDF2EA"];
    pm [label="Pick a performance measure\\n(RMSE, MAE, F1, AUC…)" fillcolor="#FDDDEB"];
    q1->q2; q2->s [label="yes"]; q2->u [label="no"]; s->q3; q3->r [label="number"]; q3->c [label="category"];
    {r c u}->q4; q4->on [label="yes"]; q4->b [label="no"]; {on b}->pm; }'''


@fig("f03_rmse_mae")
def _():
    f, ax = plt.subplots(figsize=(6.4, 3.0))
    e = np.linspace(-4, 4, 300)
    ax.plot(e, np.abs(e), color=SKY, label="absolute error |e|  (→ MAE)")
    ax.plot(e, e ** 2 / 2, color=CORAL, label="squared error e²/2  (→ MSE / RMSE)")
    ax.legend(loc="upper center"); ax.set_ylim(0, 6)
    ax.annotate("big errors explode\nwhen squared", (3.35, 5.6), (2.2, 0.35), fontsize=9.5, arrowprops=dict(arrowstyle="->"))
    axes_clean(ax, "prediction error e = ŷ − y", "penalty", "Squared errors punish outliers much more")
    return f


@fig("f03_df_anatomy")
def _():
    f, ax = canvas(7.4, 3.3, (0, 15), (0, 6.6))
    cols = ["longitude", "latitude", "median_income", "ocean_proximity", "median_house_value"]
    rows = [["-122.23", "37.88", "8.33", "NEAR BAY", "452600"], ["-122.22", "37.86", "8.30", "NEAR BAY", "358500"],
            ["-118.25", "34.05", "NaN", "<1H OCEAN", "251300"], ["-117.16", "32.71", "3.91", "NEAR OCEAN", "174800"]]
    w = [2.2, 2.0, 2.6, 2.9, 3.4]; x0 = 1.2
    xs = np.cumsum([x0] + w[:-1])
    for j, (c, x) in enumerate(zip(cols, xs)):
        box(ax, x, 4.6, w[j] - 0.06, 0.8, c, NAVY if j < 4 else CORAL, fc=SOFT[NAVY] if j < 4 else SOFT[CORAL], fs=9, r=0.05)
        for i, row in enumerate(rows):
            col = CORAL if row[j] == "NaN" else GREY
            box(ax, x, 3.7 - i * 0.85, w[j] - 0.06, 0.78, row[j], col, fc="white" if row[j] != "NaN" else SOFT[CORAL], fs=9, r=0.04)
    for i in range(4):
        label(ax, 0.75, 4.1 - i * 0.85, str(i), fs=9.5, color=GREY)
    hand(ax, 0.6, 5.0, "index", fs=12, color=GREY)
    hand(ax, 5.5, 6.25, "columns = features", fs=14, color=NAVY); hand(ax, 12.8, 6.25, "target (label)", fs=14, color=CORAL)
    hand(ax, 4.4, 0.45, "missing value", fs=13, color=CORAL); arrow(ax, (5.2, 0.75), (6.3, 1.95), color=CORAL)
    hand(ax, 11.2, 0.45, "text category → must be encoded", fs=13, color=PURPLE); arrow(ax, (9.2, 0.75), (9.5, 1.12), color=PURPLE)
    return f


@fig("f03_broadcast")
def _():
    f, ax = canvas(7.4, 2.6, (0, 15), (0, 5.2))
    A = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]]); b = np.array([[10, 20, 30]])
    grid(ax, A, 0.4, 1.0, cell=0.9, fs=11)
    label(ax, 3.4, 2.35, "+", fs=20)
    grid(ax, b, 4.0, 2.8, cell=0.9, color=TEAL, fs=11)
    for k in range(2):
        grid(ax, b, 4.0, 1.9 - k * 0.9, cell=0.9, color=TEAL, fs=11)
    ax.add_patch(Rectangle((4.0, 1.0), 2.7, 1.8, fc="white", alpha=0.55, ec=TEAL, ls="--", lw=1.5, zorder=4))
    label(ax, 7.4, 2.35, "=", fs=20)
    grid(ax, A + b, 8.0, 1.0, cell=0.9, color=PURPLE, fs=11)
    hand(ax, 5.35, 0.45, "row is 'stretched'\n(no copy made)", fs=12, color=TEAL)
    hand(ax, 12.9, 3.6, "shape (3,3) + (1,3)\n→ (3,3)", fs=14, color=NAVY)
    hand(ax, 12.9, 1.6, "no Python loop\nneeded: fast!", fs=14, color=CORAL)
    return f


@fig("f03_hist")
def _():
    lon, lat, income, pop, value = housing()
    f, axs = plt.subplots(1, 3, figsize=(8.4, 2.8))
    axs[0].hist(income, bins=40, color=SKY, ec="white"); axes_clean(axs[0], "median income (×10k)", title="Right-skewed")
    axs[1].hist(value, bins=40, color=CORAL, ec="white"); axs[1].axvline(500, color=NAVY, ls="--"); axs[1].text(470, axs[1].get_ylim()[1] * 0.8, "capped\nat 500!", ha="right", fontsize=9.5)
    axes_clean(axs[1], "median house value (k)", title="Capped target")
    axs[2].hist(np.log(pop), bins=40, color=TEAL, ec="white"); axes_clean(axs[2], "log(population)", title="Log makes it bell-shaped")
    f.tight_layout(); return f


@fig("f03_split_strat")
def _():
    lon, lat, income, pop, value = housing()
    cat = np.digitize(income, [1.5, 3, 4.5, 6]) + 1
    f, axs = plt.subplots(1, 2, figsize=(7.8, 2.9))
    vals, cnt = np.unique(cat, return_counts=True)
    axs[0].bar(vals, cnt / cnt.sum(), color=CYCLE[:5], ec=NAVY); axes_clean(axs[0], "income category", "share of districts", "Income strata in the full data")
    rng = np.random.default_rng(1)
    errs_r, errs_s = [], []
    full = cnt / cnt.sum()
    for _ in range(300):
        idx = rng.choice(len(cat), 200, replace=False)
        p = np.array([(cat[idx] == v).mean() for v in vals]); errs_r.append(np.abs(p - full).max() * 100)
        p2 = np.round(full * 200) / 200; errs_s.append(np.abs(p2 - full).max() * 100)
    axs[1].hist(errs_r, bins=25, color=CORAL, alpha=0.85, label="random split")
    axs[1].axvline(np.mean(errs_s), color=TEAL, lw=3, label="stratified split")
    axs[1].legend(); axes_clean(axs[1], "worst stratum error (%)", "count", "Test-set skew over 300 splits")
    f.tight_layout(); return f


@fig("f03_geo")
def _():
    lon, lat, income, pop, value = housing()
    f, ax = plt.subplots(figsize=(5.6, 4.6))
    sc = ax.scatter(lon, lat, s=pop / 250, c=value, cmap="plasma", alpha=0.45, ec="none")
    cb = plt.colorbar(sc, ax=ax, shrink=0.8); cb.set_label("median house value (k)")
    for (x, y), n in zip([(-118.3, 34.0), (-122.3, 37.8), (-117.2, 32.8)], ["big city A", "big city B", "big city C"]):
        ax.annotate(n, (x, y), (x + 1.2, y + 1.2), fontsize=9.5, arrowprops=dict(arrowstyle="->", color=NAVY))
    axes_clean(ax, "longitude", "latitude", "Prices by location (circle size = population)")
    return f


@fig("f03_corr")
def _():
    lon, lat, income, pop, value = housing()
    rng = np.random.default_rng(3)
    rooms = 5 + 0.3 * income + rng.normal(0, 1, len(income)); age = rng.uniform(1, 52, len(income))
    D = np.stack([value, income, rooms, age, lat], 1); names = ["value", "income", "rooms", "age", "latitude"]
    C = np.corrcoef(D.T)
    f, axs = plt.subplots(1, 2, figsize=(8.2, 3.5), gridspec_kw=dict(width_ratios=[1, 1.1]))
    im = axs[0].imshow(C, cmap="RdBu_r", vmin=-1, vmax=1)
    for i in range(5):
        for j in range(5):
            axs[0].text(j, i, f"{C[i,j]:.2f}", ha="center", va="center", fontsize=8.5, color="white" if abs(C[i, j]) > 0.6 else INK)
    axs[0].set_xticks(range(5)); axs[0].set_xticklabels(names, rotation=40, fontsize=8.5); axs[0].set_yticks(range(5)); axs[0].set_yticklabels(names, fontsize=8.5)
    axs[0].grid(False); axs[0].set_title("Correlation matrix")
    axs[1].scatter(income, value, s=5, alpha=0.3, color=PURPLE); axes_clean(axs[1], "median income", "house value", "The strongest predictor")
    f.tight_layout(); return f


@fig("f03_sklearn_api")
def _():
    f, ax = canvas(7.6, 3.4, (0, 15), (0, 6.8))
    box(ax, 0.3, 4.3, 4.4, 2.0, "Estimator\n.fit(X, y)\nlearns parameters", NAVY, fs=11)
    box(ax, 5.3, 4.3, 4.4, 2.0, "Transformer\n.transform(X)\n.fit_transform(X)", TEAL, fs=11)
    box(ax, 10.3, 4.3, 4.4, 2.0, "Predictor\n.predict(X)\n.score(X, y)", CORAL, fs=11)
    hand(ax, 2.5, 3.6, "every object", fs=12, color=NAVY); hand(ax, 7.5, 3.6, "imputers, scalers,\nencoders, PCA", fs=12, color=TEAL)
    hand(ax, 12.5, 3.6, "LinearRegression,\nRandomForest…", fs=12, color=CORAL)
    box(ax, 1.2, 0.5, 12.6, 1.6, "Learned parameters end with an underscore:  imputer.statistics_,  model.coef_,  scaler.mean_", PURPLE, fs=10.5)
    return f


@fig("f03_pipeline")
def _():
    return '''digraph G { rankdir=LR; nodesep=0.2; ranksep=0.35;
    raw [label="raw DataFrame" fillcolor="#FFF8E7" shape=cylinder];
    subgraph cluster_ct { label="ColumnTransformer" fontname="Nunito" fontsize=14 style="rounded,dashed" color="#7B61FF";
      n1 [label="numeric cols:\\nSimpleImputer(median)" fillcolor="#DCEEFB"]; n2 [label="StandardScaler" fillcolor="#DCEEFB"];
      c1 [label="categorical cols:\\nOneHotEncoder" fillcolor="#FFE3E3"]; n1->n2; }
    m [label="model\\n(e.g. RandomForest)" fillcolor="#D7F5F2" style="rounded,filled,bold"]; out [label="predictions" fillcolor="#DDF2EA"];
    raw->n1; raw->c1; n2->m; c1->m; m->out; }'''


@fig("f03_model_compare")
def _():
    f, ax = plt.subplots(figsize=(6.4, 3.2))
    names = ["Linear\nregression", "Decision\ntree", "Random\nforest", "Tuned\nforest"]
    train = [68.6, 0.0, 18.6, 17.0]; cv = [69.1, 71.4, 50.4, 47.9]; sd = [2.7, 2.4, 2.0, 1.8]
    x = np.arange(4)
    ax.bar(x - 0.2, train, 0.38, color=SKY, ec=NAVY, label="training RMSE")
    ax.bar(x + 0.2, cv, 0.38, yerr=sd, color=CORAL, ec=NAVY, capsize=4, label="10-fold CV RMSE")
    ax.set_xticks(x); ax.set_xticklabels(names); ax.legend(loc="upper right")
    ax.text(1 - 0.2, 3, "0 ?!", ha="center", fontsize=10, weight="bold", color=NAVY)
    axes_clean(ax, ylabel="RMSE (×1000)", title="Training error lies; cross-validation tells the truth")
    return f


@fig("f03_gridsearch")
def _():
    f, ax = plt.subplots(figsize=(5.2, 3.6))
    ne = [10, 30, 100, 300]; mf = [2, 4, 6, 8]
    rng = np.random.default_rng(0)
    S = np.array([[56, 53, 52, 52.5], [52, 49.5, 48.8, 49], [51.5, 49, 47.9, 48.3], [51.2, 48.8, 48.0, 48.2]]).T + rng.normal(0, 0.15, (4, 4))
    im = ax.imshow(S, cmap="YlGnBu_r")
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{S[i,j]:.1f}", ha="center", va="center", fontsize=10, color="white" if S[i, j] < 49.5 else INK)
    i, j = np.unravel_index(S.argmin(), S.shape); ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec=CORAL, lw=3))
    ax.set_xticks(range(4)); ax.set_xticklabels(ne); ax.set_yticks(range(4)); ax.set_yticklabels(mf); ax.grid(False)
    axes_clean(ax, "n_estimators", "max_features", "Grid search: CV RMSE for each combo")
    return f


@fig("f03_deploy")
def _():
    return '''digraph G { rankdir=LR; nodesep=0.25;
    app [label="Web / mobile app" fillcolor="#FFF1CC"]; api [label="REST API\\n(FastAPI / Flask)" fillcolor="#DCEEFB"];
    mdl [label="model.pkl\\n(full pipeline)" fillcolor="#D7F5F2" shape=box3d style=filled]; db [label="Logging &\\nmonitoring" fillcolor="#FFE3E3" shape=cylinder];
    retrain [label="Scheduled\\nretraining" fillcolor="#E8E3FF"];
    app->api [label="features"]; api->mdl; mdl->api; api->app [label="prediction"]; api->db; db->retrain [label="drift?"]; retrain->mdl [label="new version" style=dashed]; }'''


@fig("f03_drift")
def _():
    rng = np.random.default_rng(5)
    t = np.arange(0, 52); acc = 0.91 - 0.0025 * t + rng.normal(0, 0.006, 52); acc[30:] -= 0.03
    f, ax = plt.subplots(figsize=(6.4, 2.8))
    ax.plot(t, acc, "-o", ms=3, color=PURPLE); ax.axhline(0.85, color=CORAL, ls="--"); ax.text(1, 0.853, "alert threshold", color=CORAL, fontsize=9.5)
    ax.axvline(30, color=GREY, ls=":"); ax.text(31, 0.893, "new competitor\nlaunches", fontsize=9, va="top")
    i = np.argmax(acc < 0.85); ax.scatter([t[i]], [acc[i]], s=150, marker="*", color=SUN, ec=NAVY, zorder=3); ax.text(t[i] + 1, acc[i] - 0.012, "retrain!", fontsize=10, weight="bold")
    axes_clean(ax, "weeks since deployment", "live accuracy", "Models rot: monitor them")
    return f
