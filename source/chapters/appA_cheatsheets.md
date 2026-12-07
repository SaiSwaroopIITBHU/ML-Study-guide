---
title: Cheat Sheets
short: Cheat Sheets
subtitle: The whole book on a few pages
quip: "Exam tomorrow? Interview in an hour? Deep breath. Everything important is on these pages. Probably. Mostly. Read Chapter 1 later, I won't tell."
learn: Choose an algorithm for a new problem | Choose an evaluation metric | Recall the key formulas of every part of the book | Remember sensible default hyperparameters | Find the right scikit-learn, PyTorch, Keras or Hugging Face call quickly
mood: smirk
---

## Choosing an algorithm

@fig fa_choose_algo | A starting point for picking a model family. Always begin with a simple baseline.

| Algorithm | Type | Needs scaling? | Handles non-linearity? | Interpretable? | Typical use |
|---|---|---|---|---|---|
| Linear / logistic regression | supervised | yes (with regularisation/GD) | only via features | high | baselines, risk scores, inference |
| k-NN | supervised | yes | yes | medium | small data, similarity, recommendations |
| Naive Bayes | supervised | no | limited | high | text baselines, spam |
| SVM (RBF) | supervised | yes | yes | low | small/medium data, many features |
| Decision tree | supervised | no | yes | high | explainable rules |
| Random forest | supervised | no | yes | medium | robust tabular default |
| Gradient boosting | supervised | no | yes | medium (SHAP) | best tabular accuracy |
| MLP | supervised | yes | yes | low | large data, mixed inputs |
| CNN / ViT | supervised / self-sup. | normalise pixels | yes | low (Grad-CAM) | images, video |
| RNN / LSTM | supervised | yes | yes | low | streams, small sequence models |
| Transformer / LLM | self-supervised + fine-tuning | n/a | yes | low | text, code, multimodal |
| K-means / GMM / DBSCAN | unsupervised | yes | GMM/DBSCAN: yes | medium | segmentation, anomalies |
| PCA / UMAP / t-SNE | unsupervised | yes | UMAP/t-SNE: yes | PCA: medium | compression, visualisation |

## Choosing a metric

@fig fa_choose_metric | Common metrics by task.

## Key formulas

### Part I: foundations

| Concept | Formula |
|---|---|
| Dot product / cosine | $\mathbf{a}\cdot\mathbf{b} = \sum a_ib_i = \lVert\mathbf{a}\rVert\lVert\mathbf{b}\rVert\cos\theta$ |
| Gradient descent | $\boldsymbol\theta\leftarrow\boldsymbol\theta-\eta\nabla_{\boldsymbol\theta}J$ |
| Bayes' theorem | $P(A\mid B) = P(B\mid A)P(A)/P(B)$ |
| Normal density | $\frac{1}{\sigma\sqrt{2\pi}}e^{-(x-\mu)^2/2\sigma^2}$ |
| Entropy | $H = -\sum p_k\log p_k$ |
| Cross-entropy | $H(P,Q) = -\sum p_k\log q_k$ |
| KL divergence | $D_{\mathrm{KL}}(P\lVert Q) = \sum p_k\log\frac{p_k}{q_k}$ |
| z-score / standardisation | $z = (x-\mu)/\sigma$ |
| Min-max scaling | $(x-x_{\min})/(x_{\max}-x_{\min})$ |
| IQR outlier fences | $Q_1-1.5\,\text{IQR},\;Q_3+1.5\,\text{IQR}$ |

### Part III: supervised learning

| Concept | Formula |
|---|---|
| Linear regression | $\hat{y} = \boldsymbol\theta^\top\mathbf{x}$ |
| Normal equation | $\hat{\boldsymbol\theta} = (\mathbf{X}^\top\mathbf{X})^{-1}\mathbf{X}^\top\mathbf{y}$ |
| Simple LR slope | $\theta_1 = \text{Cov}(x,y)/\text{Var}(x)$ |
| MSE gradient | $\frac2m\mathbf{X}^\top(\mathbf{X}\boldsymbol\theta-\mathbf{y})$ |
| R² / adjusted R² | $1-\frac{SS_{res}}{SS_{tot}}$; $1-(1-R^2)\frac{m-1}{m-n-1}$ |
| Ridge / Lasso | $\text{MSE}+\alpha\sum\theta_i^2$; $\text{MSE}+2\alpha\sum\lvert\theta_i\rvert$ |
| Ridge closed form | $(\mathbf{X}^\top\mathbf{X}+\alpha\mathbf{A})^{-1}\mathbf{X}^\top\mathbf{y}$ |
| Bias–variance | $\mathbb{E}[(y-\hat f)^2] = \text{bias}^2+\text{variance}+\sigma^2$ |
| Sigmoid | $\sigma(z) = 1/(1+e^{-z})$, $\sigma' = \sigma(1-\sigma)$ |
| Log loss | $-\frac1m\sum[y\log\hat p+(1-y)\log(1-\hat p)]$ |
| Softmax | $e^{s_k}/\sum_je^{s_j}$ |
| Precision / recall / F1 | $\frac{TP}{TP+FP}$; $\frac{TP}{TP+FN}$; $\frac{2PR}{P+R}$ |
| Gini / entropy (trees) | $1-\sum p_k^2$; $-\sum p_k\log_2p_k$ |
| CART split cost | $\frac{m_L}{m}G_L+\frac{m_R}{m}G_R$ |
| AdaBoost predictor weight | $\alpha_j = \eta\log\frac{1-r_j}{r_j}$ |
| Gradient boosting | $F_j = F_{j-1}+\eta\,h_j$, $h_j$ fits $-\partial L/\partial F$ |
| SVM (soft margin) | $\min\frac12\lVert\mathbf{w}\rVert^2+C\sum\max(0,1-t\,(\mathbf{w}^\top\mathbf{x}+b))$ |
| RBF kernel | $K(\mathbf{a},\mathbf{b}) = e^{-\gamma\lVert\mathbf{a}-\mathbf{b}\rVert^2}$ |
| Naive Bayes | $\hat y = \arg\max_y\log p(y)+\sum_j\log p(x_j\mid y)$ |
| Laplace smoothing | $\frac{1+\text{count}}{k+\text{total}}$ |

### Part IV: unsupervised learning and practice

| Concept | Formula |
|---|---|
| K-means inertia | $\sum_i\lVert\mathbf{x}^{(i)}-\boldsymbol\mu_{c^{(i)}}\rVert^2$ |
| Silhouette | $s = (b-a)/\max(a,b)$ |
| PCA | top eigenvectors of $\boldsymbol\Sigma$, i.e. rows of $\mathbf{V}^\top$ from SVD |
| EM E-step | $w_j^{(i)} = \frac{\phi_j\mathcal{N}(\mathbf{x}^{(i)};\boldsymbol\mu_j,\boldsymbol\Sigma_j)}{\sum_l\phi_l\mathcal{N}(\mathbf{x}^{(i)};\boldsymbol\mu_l,\boldsymbol\Sigma_l)}$ |
| BIC | $\log(m)\,p-2\log\hat L$ |
| Hoeffding | $P(\lvert\phi-\hat\phi\rvert>\gamma)\le2e^{-2\gamma^2m}$ |
| PSI (drift) | $\sum(a-e)\ln(a/e)$ |

### Parts V–VI: deep learning and LLMs

| Concept | Formula |
|---|---|
| Neuron / layer | $\mathbf{a}^{(l)} = \varphi(\mathbf{W}^{(l)}\mathbf{a}^{(l-1)}+\mathbf{b}^{(l)})$ |
| Backprop | $\boldsymbol\delta^{(l)} = (\mathbf{W}^{(l+1)\top}\boldsymbol\delta^{(l+1)})\odot\varphi'(\mathbf{z}^{(l)})$, $\partial L/\partial\mathbf{W}^{(l)} = \boldsymbol\delta^{(l)}\mathbf{a}^{(l-1)\top}$ |
| Softmax + CE gradient | $\hat{\mathbf{y}}-\mathbf{y}$ |
| He / Glorot init | $\sigma^2 = 2/\text{fan}_{in}$; $1/\text{fan}_{avg}$ |
| Batch norm | $\gamma\frac{x-\mu_B}{\sqrt{\sigma_B^2+\epsilon}}+\beta$ |
| Momentum | $\mathbf{m}\leftarrow\beta\mathbf{m}-\eta\nabla J$, $\boldsymbol\theta\leftarrow\boldsymbol\theta+\mathbf{m}$ |
| Adam | $\mathbf{m},\mathbf{s}$ moving averages; $\boldsymbol\theta\leftarrow\boldsymbol\theta-\eta\hat{\mathbf{m}}/\sqrt{\hat{\mathbf{s}}+\epsilon}$ |
| Conv output size | $\lfloor(n+2p-k)/s\rfloor+1$ |
| Conv parameters | $(k^2C_{in}+1)C_{out}$ |
| LSTM cell | $\mathbf{c}_t = \mathbf{f}\odot\mathbf{c}_{t-1}+\mathbf{i}\odot\mathbf{g}$, $\mathbf{h}_t = \mathbf{o}\odot\tanh\mathbf{c}_t$ |
| Attention | $\text{softmax}(\mathbf{Q}\mathbf{K}^\top/\sqrt{d_k})\mathbf{V}$ |
| Sinusoidal positions | $\sin(p/10000^{2i/d})$, $\cos(p/10000^{2i/d})$ |
| Perplexity | $\exp(\text{mean cross-entropy})$ |
| Temperature | $p_i\propto e^{z_i/T}$ |
| Chinchilla | ≈ 20 training tokens per parameter; $C\approx6ND$ |
| LoRA | $\mathbf{W}\mathbf{x}+\frac{\alpha}{r}\mathbf{B}\mathbf{A}\mathbf{x}$ |
| DPO | $-\log\sigma(\beta[\log\frac{\pi(y_c)}{\pi_{ref}(y_c)}-\log\frac{\pi(y_r)}{\pi_{ref}(y_r)}])$ |
| VAE loss | reconstruction $+\frac12\sum(\sigma^2+\mu^2-1-\log\sigma^2)$ |
| Bellman optimality | $V^*(s) = R(s)+\gamma\max_a\sum_{s'}P_{sa}(s')V^*(s')$ |
| Q-learning | $Q\leftarrow Q+\alpha[r+\gamma\max_{a'}Q(s',a')-Q]$ |

## Default hyperparameters to start from

| Model | Start with |
|---|---|
| Logistic regression | `C=1.0`, L2, scaled features; tune C on a log scale |
| Random forest | `n_estimators=300–500`, `max_features="sqrt"`, `min_samples_leaf=1–5` |
| Gradient boosting | `learning_rate=0.05`, many trees + early stopping, `max_depth=4–8` or `num_leaves=31`, `subsample=0.8`, `colsample_bytree=0.8` |
| SVM (RBF) | scaled features; `C` and `gamma` on log grids (1e-2…1e3, 1e-4…1e1) |
| k-NN | scaled features; `k≈√m`, odd; try `weights="distance"` |
| K-means | k-means++, `n_init=10`; pick k by silhouette/elbow |
| DBSCAN | `min_samples≈2×dims`; ε from the k-distance elbow |
| MLP | He init + ReLU, AdamW lr 1e-3, batch 32–256, early stopping, dropout 0.1–0.5 if overfitting |
| CNN fine-tuning | freeze backbone, train head (lr 1e-3), then unfreeze top with lr 1e-4–1e-5 |
| BERT fine-tuning | lr 2e-5–5e-5, 2–4 epochs, batch 16–32, warm-up 6–10% |
| LoRA / QLoRA | r 8–64, alpha 16–64, all linear projections, lr 1e-4–2e-4, cosine schedule |
| LLM sampling | T 0–0.3 for facts/code; T 0.7–1.0 + top-p 0.9 for creative text |

## Library quick reference

```python
# scikit-learn
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV, RandomizedSearchCV
from sklearn.pipeline import make_pipeline; from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder; from sklearn.impute import SimpleImputer
model = make_pipeline(preprocessing, RandomForestClassifier()).fit(X_train, y_train)
cross_val_score(model, X, y, cv=5, scoring="f1"); model.predict_proba(X_test)

# PyTorch training step
logits = model(xb); loss = loss_fn(logits, yb)
opt.zero_grad(); loss.backward(); opt.step(); sched.step()
model.eval()                      # BN/dropout in inference mode
with torch.no_grad(): preds = model(x_test).argmax(-1)

# Keras
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
model.fit(X, y, validation_split=0.1, epochs=50,
          callbacks=[keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True)])

# Hugging Face
from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM
pipeline("sentiment-analysis")("I love this book!")
tok = AutoTokenizer.from_pretrained(name); llm = AutoModelForCausalLM.from_pretrained(name, device_map="auto")
from sentence_transformers import SentenceTransformer
SentenceTransformer("all-mpnet-base-v2").encode(["text one", "text two"])
```

## Debugging checklist

1. Is the data what you think? Look at raw rows, label distribution, duplicates, leakage.
2. Is there a simple baseline (mean, majority class, seasonal naive, logistic regression)?
3. Train vs validation error: bias or variance? (Chapter 19)
4. Neural nets: initial loss ≈ ln K? Can you overfit 10 examples? Learning rate sane? `model.eval()` at test time?
5. Look at 100 errors and categorise them.
6. Check preprocessing is identical in training and serving.
7. Compare with cross-validation and confidence intervals, not single runs.

!!! summary
    Keep this appendix open while you work. When in doubt: start simple, split carefully, measure honestly, look at your errors, and only then reach for something bigger.

!!! source
    Condensed from every chapter of this guide.
