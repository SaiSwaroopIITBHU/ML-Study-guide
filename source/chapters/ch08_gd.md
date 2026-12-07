---
title: Gradient Descent
short: Gradient Descent
subtitle: Walking downhill, one careful step at a time
quip: "This is my favourite chapter. It's literally about me. I go down slopes. Sometimes gracefully. Sometimes off a cliff."
learn: Explain gradient descent intuitively and write its update rule | Derive the gradient of the MSE cost and implement batch gradient descent from scratch | Choose a learning rate by reading loss curves | Compare batch, stochastic and mini-batch gradient descent, epochs and learning schedules | Recognise local minima, saddle points and plateaus | Understand Newton's method and why it converges faster but costs more
mood: wow
---

## The idea

**Gradient descent** is a general algorithm for finding the parameters that minimise a cost function. It is used to train linear models with millions of features, logistic regression, SVMs and, above all, every neural network including LLMs with hundreds of billions of parameters. The idea fits on a postcard:

1. Start with some (often random) parameters $\boldsymbol\theta$.
2. Compute the gradient of the cost, $\nabla_{\boldsymbol\theta}J(\boldsymbol\theta)$, which points uphill.
3. Take a small step in the opposite direction:
$$\boldsymbol\theta^{(\text{next})} = \boldsymbol\theta - \eta\,\nabla_{\boldsymbol\theta}J(\boldsymbol\theta).$$
4. Repeat until the steps become tiny (convergence).

The size of each step is the gradient's magnitude times the **learning rate** $\eta$, the most important hyperparameter you'll tune. Near the minimum the slope flattens, so steps automatically get smaller even with a fixed $\eta$.

@fig f08_steps_1d | Gradient descent on a one-dimensional cost with three learning rates. Too small takes forever; too large overshoots and diverges.

!!! intuition "Why not just set the gradient to zero and solve?"
    For linear regression we can (that's the normal equation, Chapter 7). For almost every other model, the equation $\nabla J = 0$ has no closed-form solution. Even when it does, solving it costs too much with many features. Gradient descent only ever needs the gradient at the current point, which is cheap to compute, so it scales to enormous models.

## Batch gradient descent for linear regression

To use gradient descent we need the partial derivative of the cost with respect to every parameter. For the MSE cost $J(\boldsymbol\theta) = \frac1m\sum_i(\boldsymbol\theta^\top\mathbf{x}^{(i)}-y^{(i)})^2$:

$$\frac{\partial J}{\partial\theta_j} = \frac{2}{m}\sum_{i=1}^{m}\left(\boldsymbol\theta^\top\mathbf{x}^{(i)}-y^{(i)}\right)x_j^{(i)} .$$

In vector form, for all parameters at once:

$$\nabla_{\boldsymbol\theta}J(\boldsymbol\theta) = \frac{2}{m}\,\mathbf{X}^\top(\mathbf{X}\boldsymbol\theta-\mathbf{y}).$$

!!! intuition "Reading the update rule"
    Each parameter $\theta_j$ is nudged by (prediction error) × (feature value), averaged over all examples. If the model predicts too high on examples where $x_j$ is large, $\theta_j$ goes down. If an example is predicted perfectly, it contributes nothing. CS229 calls this the **LMS (least mean squares)** or **Widrow–Hoff** rule: the update is proportional to the error.

This version is called **batch gradient descent** because every step uses the full training set. It is slow on very large datasets but scales well with the number of features, and on a convex cost such as linear regression's it reaches the global minimum (given a reasonable learning rate).

```python
eta = 0.1                    # learning rate
n_epochs = 1000
m = len(X_b)
rng = np.random.default_rng(42)
theta = rng.normal(size=2)   # random initialisation

for epoch in range(n_epochs):
    gradients = 2 / m * X_b.T @ (X_b @ theta - y)
    theta = theta - eta * gradients
print(theta)                 # ~[4.2, 2.8], same as the normal equation
```

@fig f08_gd_from_scratch | Batch gradient descent on a small dataset. Left: the fitted line after 1, 3, 6, 16 and 60 steps. Right: the loss drops quickly and levels off.

### Choosing the learning rate

The learning rate makes or breaks training. Plot the **loss against iterations** (a *learning curve over time*) and read it:

- Falls slowly in a straight-ish line: $\eta$ too small; increase it.
- Falls fast and flattens smoothly: good.
- Falls but bounces around: a bit too high; decrease it or use a schedule.
- Goes up or becomes `NaN`: much too high; divide by 10.

@fig f08_loss_curves | Typical loss curves for different learning rates.

A practical recipe: try values on a log scale (0.0001, 0.001, 0.01, 0.1, 1) for a few hundred steps and pick the largest one that decreases smoothly. In deep learning, the "learning-rate range test" raises $\eta$ exponentially during a short run and picks a value just before the loss blows up.

### When to stop

Set a large number of iterations but stop when the gradient's norm (or the improvement in validation loss) falls below a tolerance $\epsilon$. With a convex cost and a fixed learning rate, batch gradient descent reaches within $\epsilon$ of the optimum in roughly $O(1/\epsilon)$ iterations; for very smooth, well-conditioned costs it's much faster.

### Feature scaling matters

When features have very different scales, the cost bowl becomes a long, narrow valley. Gradients point mostly across the valley rather than along it, so gradient descent zig-zags and takes ages to reach the bottom. Standardise your features before gradient descent (see the scaling section of Chapter 5).

## Stochastic gradient descent

Batch gradient descent computes the gradient over *all* $m$ examples for each step. With a million examples, that's a million calculations per tiny step. **Stochastic gradient descent (SGD)** goes to the other extreme: at each step it picks **one random example** and computes the gradient on it alone:

$$\boldsymbol\theta \leftarrow \boldsymbol\theta - \eta\cdot 2\left(\boldsymbol\theta^\top\mathbf{x}^{(i)}-y^{(i)}\right)\mathbf{x}^{(i)} .$$

Each step is extremely cheap, and the algorithm can process huge datasets that don't fit in memory (out-of-core learning) or learn from a stream (online learning). The price is noise: single-example gradients point in roughly the right direction on average but jitter around, so the cost bounces up and down instead of decreasing smoothly, and the final parameters hover near the minimum rather than settling on it.

That noise has a bonus: on irregular (non-convex) cost functions it can kick the parameters out of shallow local minima, so SGD has a better chance of finding a good minimum than batch gradient descent.

### Learning schedules

To get the best of both worlds, start with a large learning rate (fast progress, escape bad regions) and gradually reduce it (settle down near the minimum). The function that sets $\eta$ at each step is a **learning schedule**. Reduce too fast and you freeze before reaching the minimum; too slowly and you keep bouncing around.

@fig f08_schedule | Common learning-rate schedules. Cosine and step schedules are popular for deep networks; LLM training usually adds a short linear "warm-up" at the start.

```python
n_epochs, t0, t1 = 50, 5, 50
def learning_schedule(t):            # power schedule
    return t0 / (t + t1)

theta = rng.normal(size=2)
for epoch in range(n_epochs):
    for i in rng.permutation(m):     # shuffle each epoch
        xi, yi = X_b[i:i+1], y[i:i+1]
        gradients = 2 * xi.T @ (xi @ theta - yi)
        theta -= learning_schedule(epoch * m + i) * gradients

from sklearn.linear_model import SGDRegressor
sgd = SGDRegressor(max_iter=1000, tol=1e-5, penalty=None, eta0=0.01,
                   n_iter_no_change=100, random_state=42).fit(X, y)
```

By convention we iterate in rounds of $m$ steps; each round through the data is called an **epoch**. Shuffle the data every epoch so the model doesn't see examples in a fixed (possibly sorted) order. SGD also assumes the training instances are independent and identically distributed (IID); if your data is sorted by label, unshuffled SGD will first optimise for one class, then the next, and never converge to a good solution.

## Mini-batch gradient descent

**Mini-batch gradient descent** computes each gradient on a small random subset, typically 32 to 1,024 examples. It is the default in practice, and especially in deep learning, because:

- matrix operations on a batch are hugely efficient on GPUs, so a batch of 64 costs about as much time as one example;
- averaging over a batch reduces the noise compared with pure SGD, so convergence is steadier;
- it still processes data in small pieces, so it handles huge and streaming data.

@fig f08_epochs | Epochs and mini-batches. With 1,000 examples and batch size 100, one epoch is 10 gradient steps.

@fig f08_paths | Paths taken through parameter space by batch, mini-batch and stochastic gradient descent towards the same minimum. Batch is smooth; mini-batch is a bit wobbly; stochastic wanders.

@fig f08_sgd_noise | The loss curve during training is smoothest for batch gradient descent and noisiest for SGD.

| Algorithm | Examples per step | Large m | Out-of-core | Large n | Notes |
|---|---|---|---|---|---|
| Normal equation | all (once) | fast | no | slow | no hyperparameters, no scaling needed |
| SVD (`LinearRegression`) | all (once) | fast | no | slow | handles singular matrices |
| Batch GD | all | slow | no | fast | smooth convergence; needs scaling |
| Stochastic GD | 1 | fast | yes | fast | noisy; needs a schedule |
| Mini-batch GD | b (e.g. 32–512) | fast | yes | fast | GPU-friendly; the deep-learning default |

The batch size itself is a hyperparameter. Smaller batches add noise that sometimes helps generalisation; larger batches give more accurate gradients and use hardware better but may need a larger learning rate (a common heuristic scales $\eta$ roughly linearly with batch size) and warm-up.

## Hazards on non-convex surfaces

For linear and logistic regression the cost is convex, and gradient descent is guaranteed to approach the global minimum. Neural network losses are not convex. Several features of their landscapes cause trouble:

- **Local minima:** valleys that aren't the deepest. In very high dimensions, true bad local minima turn out to be rarer than once feared; most critical points are saddle points.
- **Saddle points:** the gradient is zero, but the surface curves up in some directions and down in others, like a horse saddle or a mountain pass. Plain gradient descent slows to a crawl near them.
- **Plateaus:** large flat regions with tiny gradients, where progress stalls.
- **Cliffs and ravines:** sudden steep regions where a normal-sized step overshoots enormously (common in recurrent networks; gradient clipping helps).

@fig f08_saddle | Left: a saddle point. Right: a plateau slows descent dramatically before the loss drops again.

The optimisers of Chapter 22 (momentum, RMSProp, Adam) are all modifications of gradient descent designed to move faster through ravines, plateaus and saddles.

## Newton's method

Gradient descent uses only the slope. **Newton's method** also uses the curvature. In one dimension, to minimise $J(\theta)$ we look for a zero of $J'(\theta)$; Newton's root-finding update is

$$\theta \leftarrow \theta - \frac{J'(\theta)}{J''(\theta)}.$$

Geometrically, it fits a parabola to the function at the current point (matching value, slope and curvature) and jumps straight to that parabola's minimum. With many parameters, the second derivative becomes the **Hessian** matrix $\mathbf{H}$:

$$\boldsymbol\theta \leftarrow \boldsymbol\theta - \mathbf{H}^{-1}\nabla_{\boldsymbol\theta}J(\boldsymbol\theta).$$

@fig f08_newton | Newton's method. Each dashed parabola matches the function's slope and curvature at the current point; the next point is the parabola's minimum.

Near the optimum, Newton's method converges **quadratically**: the number of correct digits roughly doubles each iteration, so it typically needs only a handful of steps where gradient descent needs hundreds. CS229 uses it to fit logistic regression (Chapter 10), where it is known as *Fisher scoring* or *IRLS*. The catch is cost: with $n$ parameters the Hessian has $n^2$ entries and inverting it costs about $O(n^3)$. That is fine for 50 parameters and impossible for a neural network with millions. **Quasi-Newton** methods such as **L-BFGS** build a cheap approximation of the Hessian from recent gradients; L-BFGS is the default solver for scikit-learn's `LogisticRegression`.

!!! fun "Gradient descent's dating profile"
    Enjoys: long walks downhill, convex functions, normalised features. Dislikes: saddle points, plateaus, people who set the learning rate to 10. Looking for: someone who'll stick around until convergence (estimated: 3 to 3,000 epochs).

!!! summary
    - Gradient descent repeats $\boldsymbol\theta \leftarrow \boldsymbol\theta - \eta\nabla J(\boldsymbol\theta)$. For MSE, $\nabla J = \frac2m\mathbf{X}^\top(\mathbf{X}\boldsymbol\theta-\mathbf{y})$ (the LMS rule).
    - The **learning rate** controls step size: read the loss curve to tune it. **Scale features** first.
    - **Batch GD** uses all data per step (smooth, slow per step); **SGD** uses one example (fast, noisy, escapes shallow minima, needs a **learning schedule**); **mini-batch GD** uses small batches (the practical default). An **epoch** is one pass over the data; shuffle every epoch.
    - Non-convex losses have local minima, **saddle points** and **plateaus**.
    - **Newton's method** uses curvature (Hessian) for quadratic convergence but costs $O(n^3)$ per step; quasi-Newton (L-BFGS) approximates it.

!!! check
    1. Your training loss is increasing every epoch. What is the most likely cause? <span class="ans">Answer: the learning rate is too high.</span>
    2. With 50,000 examples and batch size 500, how many steps are in one epoch? <span class="ans">Answer: 100.</span>
    3. Why does SGD's final solution bounce around the minimum? <span class="ans">Answer: each step uses a noisy single-example gradient; a decreasing learning rate is needed to settle.</span>
    4. Why don't we use Newton's method for neural networks? <span class="ans">Answer: the Hessian is n×n; computing and inverting it for millions of parameters is infeasible.</span>
    5. Would gradient descent on linear regression's MSE get stuck in a local minimum? <span class="ans">Answer: no, the cost is convex with a single global minimum.</span>

!!! interview
    - *"Explain SGD vs mini-batch vs batch gradient descent."* Use the table above; mention GPU efficiency and noise.
    - *"What happens if the learning rate is too high or too low?"* Divergence/oscillation vs slow convergence or getting stuck.
    - *"Why must data be shuffled for SGD?"* To keep gradient estimates unbiased (IID); sorted data biases successive updates.

!!! source
    Based on Géron Chapter 4 (gradient descent: batch, stochastic, mini-batch; learning schedules; complexity comparison table); CampusX *100 Days of ML*, Days 51–53 (gradient descent from scratch, batch/stochastic/mini-batch variants with animations); Stanford CS229 Lectures 2–3 (LMS rule, batch vs stochastic gradient descent, Newton's method); and 3Blue1Brown's *Gradient descent, how neural networks learn*.
