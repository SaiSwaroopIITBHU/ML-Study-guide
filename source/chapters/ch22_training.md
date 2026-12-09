---
title: Training Deep Networks
short: Training Deep Nets
subtitle: Initialisation, normalisation, optimisers and regularisation
quip: "Training a deep network is like baking a soufflé: the recipe is simple, but if the oven, timing or eggs are slightly off, it collapses. Here are the oven settings."
learn: Explain vanishing and exploding gradients and how initialisation (Xavier/Glorot, He) prevents them | Use batch normalisation, layer normalisation and gradient clipping | Compare SGD, momentum, Nesterov, AdaGrad, RMSProp, Adam and AdamW | Choose learning rates with range tests, warm-up and schedules | Regularise with weight decay, dropout, early stopping, data augmentation and label smoothing | Debug training systematically and know sensible defaults
mood: worried
---

## Why deep networks are hard to train

Stacking many layers lets a network learn rich features, but it introduces problems a shallow model never faces:

- **Vanishing and exploding gradients:** gradients shrink or grow exponentially as they flow back through many layers, so early layers learn nothing or training blows up.
- **Slow training:** millions of parameters and ill-conditioned loss surfaces.
- **Overfitting:** millions of parameters can memorise the training set.
- **Not enough labelled data:** addressed by transfer learning and self-supervised pretraining (Chapters 23, 26–31).

This chapter is the toolkit that makes deep learning work in practice. Most of it was developed between 2010 and 2017 and is now standard in every framework.

## Vanishing and exploding gradients

Backprop multiplies gradients by each layer's weights and activation derivatives (Chapter 21, equation 2). Multiply many numbers smaller than 1 and you get almost zero; many numbers larger than 1 and you get infinity.

The sigmoid makes vanishing gradients almost inevitable: its derivative is at most 0.25, and for large $|z|$ it's nearly 0. In 2010, Xavier Glorot and Yoshua Bengio showed another cause: with the then-popular initialisation (weights from a normal distribution with standard deviation 1), the **variance of activations grows layer after layer**, pushing sigmoids and tanhs into saturation, where gradients die.

@fig f22_vanish | How gradient size changes as it flows back through 20 layers. Sigmoid shrinks it exponentially; tanh with proper initialisation and ReLU with He initialisation keep it roughly constant.

@fig f22_act_hist | Activation histograms in a 10-layer network. With badly scaled weights, tanh units saturate at ±1; with He initialisation, ReLU activations keep a healthy spread.

### Glorot (Xavier) and He initialisation

For signals to flow well in both directions, each layer's output variance should equal its input variance, and gradients should keep the same variance before and after flowing backwards through a layer. That's impossible exactly unless a layer has equal inputs and outputs, but a good compromise is to initialise weights randomly with variance depending on the number of inputs ($\text{fan}_{\text{in}}$) and outputs ($\text{fan}_{\text{out}}$), $\text{fan}_{\text{avg}} = (\text{fan}_{\text{in}}+\text{fan}_{\text{out}})/2$:

| Initialisation | Activation functions | Variance $\sigma^2$ (normal) |
|---|---|---|
| **Glorot / Xavier** | none, tanh, sigmoid, softmax | $1/\text{fan}_{\text{avg}}$ |
| **He / Kaiming** | ReLU and variants, GELU, Swish | $2/\text{fan}_{\text{in}}$ |
| **LeCun** | SELU | $1/\text{fan}_{\text{in}}$ |

(For a uniform distribution on $[-r, r]$, use $r = \sqrt{3\sigma^2}$.) ReLU zeros out half its inputs, which is why He initialisation doubles the variance. Biases are usually initialised to zero. Keras defaults to Glorot uniform; PyTorch's `Linear` uses a Kaiming-style uniform; you can set either explicitly.

```python
layers.Dense(100, activation="relu", kernel_initializer="he_normal")     # Keras
torch.nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")         # PyTorch
```

!!! pitfall "Never initialise all weights to the same value"
    If every weight in a layer starts equal, every neuron computes the same thing and receives the same gradient: they stay identical forever (the **symmetry problem**). Random initialisation breaks the symmetry.

### Non-saturating activations

The second fix is activations that don't saturate (Chapter 20): ReLU and its relatives. ReLU's weakness is **dying ReLUs**: if a neuron's weights shift so its input is negative for every training example, it outputs 0 and gets zero gradient forever. Leaky ReLU, ELU, SELU, GELU and Swish keep a small gradient for negative inputs. A rough preference order for hidden layers: ReLU for a fast, simple baseline; Swish/GELU for best accuracy in larger models; SELU for plain deep MLPs (with LeCun init and no other normalisation).

## Normalisation layers

### Batch normalisation

Even with good initialisation, the distribution of each layer's inputs shifts during training as earlier layers change. In 2015, Sergey Ioffe and Christian Szegedy introduced **batch normalisation (BN)**: just before or after each hidden layer's activation, normalise each feature over the current mini-batch, then let the model rescale and shift it:

$$\boldsymbol\mu_B = \frac{1}{m_B}\sum_i\mathbf{x}^{(i)},\qquad \boldsymbol\sigma_B^2 = \frac{1}{m_B}\sum_i(\mathbf{x}^{(i)}-\boldsymbol\mu_B)^2,\qquad \hat{\mathbf{x}}^{(i)} = \frac{\mathbf{x}^{(i)}-\boldsymbol\mu_B}{\sqrt{\boldsymbol\sigma_B^2+\varepsilon}},\qquad \mathbf{z}^{(i)} = \boldsymbol\gamma\odot\hat{\mathbf{x}}^{(i)}+\boldsymbol\beta .$$

$\boldsymbol\gamma$ (scale) and $\boldsymbol\beta$ (offset) are learned per feature, so the network can undo the normalisation if that's best. At **inference** there may be no batch (or a batch of one), so BN uses **running averages** of the mean and variance collected during training.

@fig f22_batchnorm | Batch normalisation in four steps. At inference time, running averages replace batch statistics.

Benefits: much less sensitivity to initialisation, much larger learning rates, faster convergence, and a mild regularising effect (each instance's normalisation depends on the random batch it's in). Costs: extra computation, behaviour that differs between training and inference (a classic source of bugs: always call `model.eval()` in PyTorch before evaluating), and poor performance with very small batches.

@fig f22_bn_curves | Training with and without batch normalisation.

```python
model = keras.Sequential([
    layers.Flatten(input_shape=[28, 28]),
    layers.Dense(300, kernel_initializer="he_normal", use_bias=False),
    layers.BatchNormalization(),
    layers.Activation("relu"),
    layers.Dense(100, kernel_initializer="he_normal", use_bias=False),
    layers.BatchNormalization(),
    layers.Activation("relu"),
    layers.Dense(10, activation="softmax")])
```

(The layer before BN doesn't need a bias, since BN's β plays that role.)

### Layer normalisation and friends

**Layer normalisation** normalises across the *features of each instance* instead of across the batch. It behaves identically in training and inference, works with any batch size, and suits sequences of varying length, so it's the standard in RNNs and **transformers** (Chapter 25). Modern LLMs often use **RMSNorm**, which skips the mean subtraction and only divides by the root mean square. *Group* and *instance* normalisation are used in vision models with small batches and in style transfer.

## Gradient clipping

Exploding gradients are common in recurrent networks. **Gradient clipping** caps them: clipping by value limits each component (which can change the gradient's direction); **clipping by norm** rescales the whole gradient vector if its norm exceeds a threshold, preserving direction. Norm clipping (e.g. at 1.0) is standard in transformer and LLM training.

@fig f22_clipping | Clipping by norm keeps the gradient's direction; clipping by value can distort it.

```python
optimizer = keras.optimizers.SGD(clipnorm=1.0)                       # Keras
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)     # PyTorch, before opt.step()
```

## Faster optimisers

Plain gradient descent (Chapter 8) takes steps proportional to the current gradient only. On loss surfaces with ravines, plateaus and saddles it's slow. These optimisers fix that.

### Momentum

Imagine a ball rolling down a hill: it starts slowly, then picks up speed. **Momentum optimisation** (Polyak, 1964) keeps a velocity vector that accumulates past gradients:

$$\mathbf{m}\leftarrow\beta\mathbf{m}-\eta\nabla_{\boldsymbol\theta}J(\boldsymbol\theta), \qquad \boldsymbol\theta\leftarrow\boldsymbol\theta+\mathbf{m},$$

with momentum $\beta$ typically 0.9. Gradients act like acceleration rather than speed. In consistent directions, steps grow up to $1/(1-\beta)$ times larger (10× for β = 0.9); oscillating components cancel out. It rolls through ravines, plateaus and small bumps.

@fig f22_momentum_ball | Momentum lets the optimiser coast through small bumps that would stop plain gradient descent.

**Nesterov accelerated gradient (NAG)** evaluates the gradient slightly ahead, at $\boldsymbol\theta+\beta\mathbf{m}$, where momentum is about to take you. This small change corrects course earlier and almost always speeds convergence (`SGD(momentum=0.9, nesterov=True)`).

### Adaptive learning rates: AdaGrad and RMSProp

In an elongated valley, a single learning rate is too large for the steep direction and too small for the flat one. **AdaGrad** scales each parameter's step by the inverse square root of the sum of its past squared gradients:

$$\mathbf{s}\leftarrow\mathbf{s}+\nabla J\odot\nabla J, \qquad \boldsymbol\theta\leftarrow\boldsymbol\theta-\eta\,\nabla J\oslash\sqrt{\mathbf{s}+\varepsilon}.$$

Steep dimensions get smaller steps, flat ones larger. But the sum only grows, so the learning rate eventually shrinks to nothing; AdaGrad often stops too early for deep nets (it's still good for sparse problems).

**RMSProp** (Hinton) fixes this by using an exponentially decaying average of recent squared gradients, $\mathbf{s}\leftarrow\rho\mathbf{s}+(1-\rho)\nabla J\odot\nabla J$ with $\rho\approx0.9$.

### Adam and AdamW

**Adam** (adaptive moment estimation, Kingma and Ba 2014) combines momentum and RMSProp:

$$\begin{aligned}
\mathbf{m}&\leftarrow\beta_1\mathbf{m}+(1-\beta_1)\nabla J && \text{(momentum: mean of gradients)}\\
\mathbf{s}&\leftarrow\beta_2\mathbf{s}+(1-\beta_2)\nabla J\odot\nabla J && \text{(RMSProp: mean of squared gradients)}\\
\hat{\mathbf{m}}&=\frac{\mathbf{m}}{1-\beta_1^t},\quad\hat{\mathbf{s}}=\frac{\mathbf{s}}{1-\beta_2^t} && \text{(bias correction for early steps)}\\
\boldsymbol\theta&\leftarrow\boldsymbol\theta-\eta\,\hat{\mathbf{m}}\oslash\sqrt{\hat{\mathbf{s}}+\varepsilon}
\end{aligned}$$

Defaults: $\beta_1 = 0.9$, $\beta_2 = 0.999$, $\varepsilon = 10^{-7}$ or $10^{-8}$, $\eta = 0.001$. Because it adapts per parameter, Adam needs much less learning-rate tuning. Variants: **Nadam** (Adam + Nesterov), **AdaMax**, and **AdamW**, which fixes how weight decay interacts with Adam (below). **AdamW is the default optimiser for training transformers and LLMs.**

@fig f22_optimizers | Four optimisers on the same narrow valley. SGD zig-zags; momentum overshoots then settles; RMSProp and Adam adapt each direction's step size.

| Optimiser | Convergence speed | Quality of solution | Notes |
|---|---|---|---|
| SGD | slow | good | robust, simple; needs tuning |
| SGD + momentum (+Nesterov) | faster | good | strong for CNNs with a schedule |
| AdaGrad | fast early | often stops too early | sparse features |
| RMSProp | fast | ok–good | RNNs |
| Adam / Nadam | fast | ok–good | great default |
| AdamW | fast | good | transformers, LLMs |

!!! intuition "Adaptive methods don't always generalise best"
    A 2017 study found adaptive optimisers can generalise slightly worse than well-tuned SGD with momentum on some problems. If you're squeezing out the last percent on image classification, try SGD + Nesterov momentum with a good schedule; otherwise Adam(W) is the sensible default.

### Second-order methods

Methods using the Hessian (Newton, Chapter 8) need $n^2$ memory and $n^3$ compute, impossible for millions of parameters. Approximations (L-BFGS, K-FAC, Shampoo) exist but are rarely used in everyday deep learning.

## Learning rates and schedules

The learning rate remains the most important hyperparameter. A robust way to find a good one is the **learning-rate range test**: train for a few hundred iterations while increasing $\eta$ exponentially from tiny (1e-6) to large (10), plot loss against $\eta$, and pick a value roughly 10× below the point where the loss is lowest (just before it shoots up).

@fig f22_lr_finder | The learning-rate range test.

Then vary $\eta$ during training with a **schedule** (Chapter 8 introduced several):

- **Exponential / step decay:** divide by 10 every few epochs.
- **Performance scheduling** (`ReduceLROnPlateau`): divide when validation loss stops improving.
- **1cycle** (Leslie Smith): increase $\eta$ linearly to a maximum over half of training, decrease it back, then drop it further for the last few epochs; momentum does the opposite. Often trains much faster.
- **Linear warm-up + cosine decay:** the standard for transformers. Warm-up avoids huge, destabilising updates while Adam's statistics are still unreliable at the start.

@fig f22_warmup_cosine | Warm-up + cosine and 1cycle schedules.

```python
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-2, total_steps=n_steps)
from transformers import get_cosine_schedule_with_warmup
sched = get_cosine_schedule_with_warmup(opt, num_warmup_steps=500, num_training_steps=n_steps)
```

## Regularisation for deep networks

### L1/L2 penalties and weight decay

Add $\lambda\sum w^2$ (or $\sum|w|$) to the loss as in Chapter 9, typically on weights but not biases or normalisation parameters. **Weight decay** directly shrinks weights each step, $\boldsymbol\theta\leftarrow(1-\eta\lambda)\boldsymbol\theta - \eta\nabla J$. For plain SGD this equals L2 regularisation; for Adam it does not (the adaptive scaling distorts the L2 gradient), which is why **AdamW** applies weight decay *decoupled* from the gradient update. Typical values: 0.01–0.1 for AdamW.

### Dropout

**Dropout** (Hinton et al., 2012) is one of the most popular regularisers. At every training step, each neuron (excluding output neurons) is temporarily "dropped out" with probability $p$ (the **dropout rate**, typically 10–50%): it outputs 0 for this step. After training, all neurons are used.

@fig f22_dropout | Dropout randomly silences neurons at each training step.

Why does it work? Neurons can't co-adapt with specific neighbours, because those might vanish at any moment; each must be useful on its own and robust to missing inputs. Each training step uses a different random sub-network, so the final network acts like an averaged **ensemble** of an enormous number of thinned networks. Implementation detail: to keep the expected input to each neuron the same, surviving activations are divided by $1-p$ during training ("inverted dropout"), so nothing changes at inference.

```python
layers.Dropout(rate=0.2)                 # Keras
torch.nn.Dropout(p=0.2)                  # PyTorch: active only in model.train() mode
```

Tips: if the model overfits, raise the rate; if it underfits, lower it. Use higher rates for large layers, lower for small ones. Dropout slows convergence but usually gives a better model. **Monte Carlo dropout** keeps dropout active at inference and averages many stochastic predictions, giving better probability estimates and an uncertainty measure for free.

@fig f22_reg_curves | Without regularisation the validation loss turns upwards; with dropout and weight decay the curves stay close.

### Early stopping, max-norm and data augmentation

- **Early stopping** (Chapter 9) is essentially free and should almost always be used.
- **Max-norm regularisation** constrains each neuron's incoming weight vector to $\|\mathbf{w}\|_2\le r$, rescaling after each step. It helps against unstable gradients too.
- **Data augmentation** generates new training instances by applying label-preserving transformations: for images, flips, crops, rotations, scaling, colour jitter, cutout, mixup; for audio, time shifts and noise; for text, synonym replacement, back-translation. The model becomes invariant to those transformations and overfits less. Augment only the training set, on the fly each epoch.

@fig f22_augment | One photo, many training examples.

### Label smoothing

With one-hot targets, cross-entropy pushes the model to make its correct-class logit infinitely larger than the others, encouraging over-confidence. **Label smoothing** replaces the target 1 with $1-\varepsilon$ and spreads $\varepsilon$ evenly over all classes. It improves calibration and often accuracy; it's standard in large image classifiers and translation models.

@fig f22_label_smooth | A hard one-hot target and a smoothed one.

## Putting it together: defaults and debugging

A sensible default configuration, adapted from Géron's recommendations:

| Hyperparameter | Default |
|---|---|
| Initialisation | He (ReLU family) / Glorot (tanh, sigmoid) |
| Activation | ReLU for shallow nets; Swish/GELU for deep ones |
| Normalisation | batch norm for deep CNN/MLPs; layer norm for transformers/RNNs |
| Regularisation | early stopping; weight decay; dropout if overfitting |
| Optimiser | AdamW (or SGD + Nesterov momentum with a schedule) |
| Learning-rate schedule | warm-up + cosine, 1cycle, or ReduceLROnPlateau |
| Batch size | as large as fits on the GPU (with warm-up), or 32–256 |

**Debugging recipe** when training misbehaves:

1. **Check the initial loss.** For $K$ balanced classes it should be about $\ln K$ (2.30 for 10 classes). Far off means a bug in data, labels or the output layer.
2. **Overfit a tiny batch** (say, 10 examples). If the model can't reach near-zero loss, something is broken: learning rate, architecture, gradients, or the data pipeline.
3. **Visualise inputs right before they enter the model** (after preprocessing and augmentation).
4. **Watch learning curves, gradient norms and activation statistics** (TensorBoard, Weights & Biases).
5. **Change one thing at a time.**

### Mixed precision and batch size

Modern GPUs compute much faster in 16-bit floats. **Mixed-precision training** keeps a 32-bit master copy of the weights but runs most operations in FP16 or BF16 (with loss scaling for FP16), roughly doubling speed and halving memory. Larger batches use hardware better and give smoother gradients but may generalise slightly worse; scale the learning rate with the batch size and use warm-up. **Gradient accumulation** simulates large batches on small GPUs by summing gradients over several mini-batches before each optimiser step.

```python
scaler = torch.cuda.amp.GradScaler()
with torch.autocast(device_type="cuda", dtype=torch.float16):
    loss = loss_fn(model(xb), yb)
scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); opt.zero_grad()
```

!!! fun "The five stages of training a neural network"
    Denial ("the loss will go down eventually"). Anger ("why is it NaN?"). Bargaining ("what if I lower the learning rate by 10×?"). Depression ("it's 9% accuracy, which is literally random"). Acceptance ("ah. I forgot to shuffle the labels together with the images").

!!! summary
    - **Vanishing/exploding gradients** come from multiplying many small or large factors; fix with **Glorot/He initialisation**, non-saturating activations, normalisation and **gradient clipping**.
    - **Batch norm** normalises per feature over the batch (running stats at inference); **layer norm/RMSNorm** per instance (transformers).
    - Optimisers: **momentum/Nesterov** add velocity; **AdaGrad/RMSProp** adapt per-parameter step sizes; **Adam** combines both; **AdamW** decouples weight decay.
    - Find learning rates with a **range test**; use **warm-up + cosine**, **1cycle** or plateau schedules.
    - Regularise with **weight decay**, **dropout** (inverted; MC dropout for uncertainty), **early stopping**, **max-norm**, **data augmentation**, **label smoothing**.
    - Debug: initial loss ≈ ln K, overfit a tiny batch, inspect inputs and curves; speed up with **mixed precision**.

!!! check
    1. Which initialisation for a ReLU network? <span class="ans">Answer: He (Kaiming): variance 2/fan_in.</span>
    2. Why does batch norm behave differently at inference? <span class="ans">Answer: it uses running averages of mean and variance instead of the current batch's statistics.</span>
    3. What two ideas does Adam combine? <span class="ans">Answer: momentum (first moment) and RMSProp-style adaptive scaling (second moment), plus bias correction.</span>
    4. Why divide by (1 − p) in dropout during training? <span class="ans">Answer: to keep the expected activation the same as at inference, when no units are dropped.</span>
    5. Your 10-class model starts at loss 9.8. What do you suspect? <span class="ans">Answer: a bug: expected ≈ 2.3; check labels, the output layer/loss (e.g. softmax applied twice), or initialisation scale.</span>

!!! interview
    - *"What is the vanishing gradient problem and how do you fix it?"* Saturating activations and poor init; ReLU, He/Xavier init, BN/LN, residual connections (Chapter 23), LSTMs (Chapter 24).
    - *"Batch norm vs layer norm?"* Normalise across the batch vs across features; train/inference difference; LN for sequences and transformers.
    - *"Explain Adam. Why AdamW?"* Moments + bias correction; decoupled weight decay works correctly with adaptive scaling.
    - *"How does dropout regularise?"* Prevents co-adaptation; implicit ensemble of thinned networks.

!!! source
    Based on Géron's published 2nd edition, Chapter 11 (vanishing/exploding gradients, Glorot and He initialisation, non-saturating activations, batch normalisation, gradient clipping, reusing pretrained layers, momentum, Nesterov, AdaGrad, RMSProp, Adam/Nadam/AdamW, learning-rate scheduling, ℓ1/ℓ2 regularisation, dropout, MC dropout, max-norm, practical guidelines); CampusX *100 Days of Deep Learning* (improving neural network performance, vanishing gradients, early stopping, data scaling, dropout, regularisation, activation functions, weight initialisation, batch normalisation, optimisers from EWMA through SGD with momentum, NAG, AdaGrad, RMSProp and Adam, Keras Tuner); and Alammar & Grootendorst Chapter 3 (RMSNorm and normalisation in transformer blocks).
