---
title: Backpropagation
short: Backpropagation
subtitle: The chain rule, applied a billion times very efficiently
quip: "Backprop is how a network figures out which of its million knobs to blame. It's like a very fair, very fast office post-mortem."
learn: Represent computations as graphs and propagate gradients through them with the chain rule | Work through a forward and backward pass by hand | State the backpropagation equations in vector form for an MLP | Implement backprop from scratch in NumPy and check it with numerical gradients | Explain why reverse-mode automatic differentiation is so efficient and how PyTorch's autograd uses it | Build intuition with 3Blue1Brown's "nudges" picture
mood: worried
---

## The problem backprop solves

Training a network means gradient descent on the loss $L$. For that we need $\partial L/\partial w$ for **every** weight and bias, at every step. A small network has thousands of parameters; GPT-3 has 175 billion.

The naive approach is **numerical differentiation**: nudge one parameter by a tiny $\epsilon$, recompute the loss, and take the difference, $\frac{\partial L}{\partial w}\approx\frac{L(w+\epsilon)-L(w)}{\epsilon}$. That needs one forward pass *per parameter*, so cost grows with the square of the network size. Hopeless.

**Backpropagation** (popularised by Rumelhart, Hinton and Williams in 1986, building on earlier work) computes *all* the gradients with **one forward pass and one backward pass**, about the cost of two or three evaluations of the network. That efficiency is why deep learning exists.

@fig f21_cost | Numerical gradients cost about P forward passes; backprop costs a small constant number.

## Computational graphs

Any computation can be drawn as a **graph** whose nodes are simple operations. Take $f(x,y,z) = (x+y)\cdot z$ with $x=-2$, $y=5$, $z=-4$. Name the intermediate $q = x+y$.

- **Forward pass:** compute values left to right: $q = 3$, $f = -12$.
- **Backward pass:** compute gradients right to left. Start with $\partial f/\partial f = 1$. At the multiply node, $f = q\cdot z$, so $\partial f/\partial q = z = -4$ and $\partial f/\partial z = q = 3$. At the add node, $q = x+y$, so $\partial q/\partial x = \partial q/\partial y = 1$; by the chain rule $\partial f/\partial x = \frac{\partial f}{\partial q}\cdot\frac{\partial q}{\partial x} = -4$, and likewise $\partial f/\partial y = -4$.

@fig f21_graph | Forward values (green) and backward gradients (red) on a tiny computational graph.

The key insight: **each node only needs its local derivative**. It receives the gradient of the final output with respect to its own output (the *upstream gradient*), multiplies by its local derivative, and passes the result to its inputs. No node needs to know anything about the rest of the graph.

### Patterns worth memorising

@fig f21_gates | How common operations route gradients backwards.

- **Add** distributes the upstream gradient unchanged to all inputs.
- **Multiply** sends each input the upstream gradient times the *other* input (a "swap").
- **Max** (and ReLU, which is $\max(0,z)$) routes the gradient only to the input that won; the others get zero.
- **Branching:** if a variable feeds into several places, its gradient is the **sum** of the gradients from every path (multivariable chain rule).

@fig f21_paths | When a value influences the loss along several paths, add the contributions.

## A tiny network, by hand

Let's train one step of the smallest interesting network: two inputs, one hidden ReLU neuron, one linear output, squared-error loss.

!!! example "Forward pass"
    Inputs $x_1 = 0.5$, $x_2 = 1.0$; target $y = 1.0$. Weights $w_1 = w_2 = 0.4$, hidden bias $b_1 = 0$, output weight $v = 2.0$, output bias $b_2 = 0$.

    - Hidden pre-activation: $z = w_1x_1 + w_2x_2 + b_1 = 0.2 + 0.4 = 0.6$.
    - Hidden activation: $a = \text{ReLU}(0.6) = 0.6$.
    - Output: $\hat{y} = v\,a + b_2 = 1.2$.
    - Loss: $L = \tfrac12(\hat{y}-y)^2 = \tfrac12(0.2)^2 = 0.02$.

!!! example "Backward pass"
    - $\partial L/\partial\hat{y} = \hat{y}-y = 0.2$.
    - Output layer: $\partial L/\partial v = 0.2\cdot a = 0.12$; $\partial L/\partial b_2 = 0.2$.
    - Into the hidden neuron: $\partial L/\partial a = 0.2\cdot v = 0.4$.
    - Through ReLU (slope 1 since $z>0$): $\partial L/\partial z = 0.4$.
    - Hidden weights: $\partial L/\partial w_1 = 0.4\cdot x_1 = 0.2$; $\partial L/\partial w_2 = 0.4\cdot x_2 = 0.4$; $\partial L/\partial b_1 = 0.4$.

    With learning rate 0.1: $v\to1.988$, $w_1\to0.38$, $w_2\to0.36$, $b_1\to-0.04$, $b_2\to-0.02$. New forward pass: $z = 0.19+0.36-0.04 = 0.51$, so $\hat{y} = 1.988\times0.51-0.02\approx0.994$. The loss drops from 0.02 to about 0.00002 in a single step.

@fig f21_worked | The worked example as a picture.

## The backpropagation equations

For an MLP with layers $l = 1..L$, pre-activations $\mathbf{z}^{(l)} = \mathbf{W}^{(l)}\mathbf{a}^{(l-1)}+\mathbf{b}^{(l)}$ and activations $\mathbf{a}^{(l)} = \varphi(\mathbf{z}^{(l)})$, define the **error signal** of layer $l$:

$$\boldsymbol\delta^{(l)} = \frac{\partial L}{\partial\mathbf{z}^{(l)}}.$$

Then four equations do everything:

1. **Output layer:** $\boldsymbol\delta^{(L)} = \nabla_{\mathbf{a}^{(L)}}L\odot\varphi'(\mathbf{z}^{(L)})$. For softmax + cross-entropy (or sigmoid + binary cross-entropy) this simplifies beautifully to $\boldsymbol\delta^{(L)} = \hat{\mathbf{y}}-\mathbf{y}$.
2. **Propagate backwards:** $\boldsymbol\delta^{(l)} = \left(\mathbf{W}^{(l+1)\top}\boldsymbol\delta^{(l+1)}\right)\odot\varphi'(\mathbf{z}^{(l)})$.
3. **Weight gradients:** $\dfrac{\partial L}{\partial\mathbf{W}^{(l)}} = \boldsymbol\delta^{(l)}\,\mathbf{a}^{(l-1)\top}$.
4. **Bias gradients:** $\dfrac{\partial L}{\partial\mathbf{b}^{(l)}} = \boldsymbol\delta^{(l)}$.

Here $\odot$ is element-wise multiplication. For a mini-batch, average the gradients over the instances (in matrix form, $\partial L/\partial\mathbf{W}^{(l)} = \frac1m\boldsymbol\Delta^{(l)\top}\mathbf{A}^{(l-1)}$ with instances as rows).

@fig f21_delta_flow | The forward pass caches every z and a; the backward pass sends δ from the loss back through each layer.

!!! intuition "Reading equation 2"
    The error at a hidden neuron is the weighted sum of the errors of the neurons it feeds, scaled by how responsive that neuron currently is ($\varphi'$). A neuron with a big weight into a very wrong output gets a lot of blame. A saturated sigmoid neuron ($\varphi'\approx0$) passes almost no blame backwards, which is the vanishing-gradient problem in one line.

!!! math "Why softmax + cross-entropy gives ŷ − y"
    With $\hat{y}_k = e^{z_k}/\sum_je^{z_j}$ and $L = -\sum_ky_k\log\hat{y}_k$ (one-hot $\mathbf{y}$): $\partial\hat{y}_k/\partial z_j = \hat{y}_k(\mathbb{1}_{k=j}-\hat{y}_j)$, so
    $$\frac{\partial L}{\partial z_j} = -\sum_k\frac{y_k}{\hat{y}_k}\hat{y}_k(\mathbb{1}_{k=j}-\hat{y}_j) = -y_j + \hat{y}_j\sum_ky_k = \hat{y}_j-y_j .$$
    Clean, cheap and numerically stable when computed from logits, which is why frameworks fuse softmax with the loss.

## 3Blue1Brown's intuition: nudges and desires

3Blue1Brown describes backprop without symbols. Take one training image of a "2". The output neuron for "2" is at 0.2 and *wants* to be 1.0; the others want to go down. How can the "2" neuron increase? Three ways:

1. **Increase its bias.**
2. **Increase the weights from neurons that are bright** (active). A weight connected to a dim neuron barely matters, so changes should be proportional to the previous activation. ("Neurons that fire together wire together", loosely.)
3. **Change the previous layer's activations**: brighten neurons with positive weights into "2", dim those with negative weights, in proportion to those weights.

We can't change activations directly, but option 3 becomes a *desire* passed back to the previous layer. Each output neuron has its own wishes for the previous layer; add them up and you get how that layer "wants" to change. Repeat recursively back to the first layer. Do this for every training example, average the desired nudges, and you have (proportionally) the negative gradient. Mini-batches average over a random subset instead, making each step a quick, slightly drunk stumble downhill rather than a slow careful march.

@fig f21_nudges | How one output neuron's "desire" turns into nudges for its bias, its weights and the previous layer.

## Backprop from scratch

Here is a complete two-layer network (tanh hidden layer, sigmoid output, binary cross-entropy) trained with backprop in plain NumPy.

```python
import numpy as np
from sklearn.datasets import make_moons
X, y = make_moons(400, noise=0.2, random_state=0); Y = y[:, None]
rng = np.random.default_rng(0)
W1, b1 = rng.normal(0, 1, (2, 16)), np.zeros(16)
W2, b2 = rng.normal(0, 0.3, (16, 1)), np.zeros(1)
sigmoid = lambda z: 1 / (1 + np.exp(-z))

for it in range(3000):
    # ---- forward (cache everything) ----
    z1 = X @ W1 + b1;  a1 = np.tanh(z1)
    z2 = a1 @ W2 + b2; p = sigmoid(z2)
    loss = -np.mean(Y * np.log(p) + (1 - Y) * np.log(1 - p))
    # ---- backward ----
    dz2 = (p - Y) / len(X)              # δ at the output: ŷ − y (averaged)
    dW2 = a1.T @ dz2;  db2 = dz2.sum(0)
    da1 = dz2 @ W2.T                    # send the error back
    dz1 = da1 * (1 - a1 ** 2)           # tanh'(z) = 1 − tanh²(z)
    dW1 = X.T @ dz1;   db1 = dz1.sum(0)
    # ---- gradient-descent step ----
    for P, G in ((W1, dW1), (b1, db1), (W2, dW2), (b2, db2)):
        P -= 1.0 * G
```

@fig f21_scratch_train | The loss of the NumPy network and the boundary it learns on the half-moons.

### Gradient checking

Backprop code is easy to get subtly wrong (a missing transpose, a forgotten average) while still "kind of" training. Verify it on a tiny network with **centred numerical differences**:

$$\frac{\partial L}{\partial\theta}\approx\frac{L(\theta+\epsilon)-L(\theta-\epsilon)}{2\epsilon},\qquad\epsilon\approx10^{-5},$$

and compare with your analytic gradient using the relative error $\frac{|g_a-g_n|}{\max(|g_a|,|g_n|)}$. Values around $10^{-7}$ are great; above $10^{-3}$ something is wrong. Use double precision, and remember that kinks (ReLU at 0) can cause harmless mismatches.

## Automatic differentiation

You'll rarely write backward passes by hand. Frameworks implement **automatic differentiation (autodiff)**: as your code runs, they record the operations in a graph (PyTorch builds it dynamically on every forward pass) and every operation knows its local derivative. Calling `.backward()` traverses the graph in reverse.

There are two modes:

- **Forward-mode** autodiff pushes derivatives forward alongside values; one pass gives derivatives of all outputs with respect to *one* input.
- **Reverse-mode** autodiff (backprop) does a forward pass, then a reverse pass; one pass gives derivatives of *one* output with respect to *all* inputs.

A network has millions of inputs (parameters) and one output (the scalar loss), so reverse mode wins massively.

@fig f21_modes | Forward vs reverse mode: neural networks are the perfect case for reverse mode.

```python
import torch
x = torch.tensor(-2.0, requires_grad=True)
y = torch.tensor(5.0, requires_grad=True)
z = torch.tensor(-4.0, requires_grad=True)
f = (x + y) * z
f.backward()                         # reverse-mode autodiff through the recorded graph
x.grad, y.grad, z.grad               # tensor(-4.), tensor(-4.), tensor(3.)
```

Some practical consequences:

- Gradients **accumulate** in `.grad` until you zero them (hence `optimizer.zero_grad()`).
- The forward pass must **store intermediate activations** for the backward pass, which is why training uses far more memory than inference. *Gradient checkpointing* trades compute for memory by recomputing some activations during backprop.
- Use `torch.no_grad()` (or `model.eval()` plus `inference_mode`) at inference to skip graph building.
- Operations that aren't differentiable (argmax, sampling, rounding) block gradients; tricks such as the straight-through estimator or reparameterisation (Chapter 31) work around them.

!!! pitfall "Backprop is not the learning algorithm"
    Backpropagation only **computes gradients**. The learning is done by the optimiser (SGD, Adam…) that uses them. People often say "trained with backprop" to mean "trained with gradient descent using gradients computed by backprop".

!!! fun "The office post-mortem"
    The project (loss) failed. The CEO (output) blames each VP in proportion to how much they influenced the final decision. Each VP passes the blame down to their managers, in proportion to how much each manager's report swayed the VP. Repeat down to the interns. Then everyone adjusts slightly. Next quarter, the same thing happens with a fresh batch of failures. After a few thousand quarters, the company is excellent at its job and nobody remembers why.

!!! summary
    - Backprop computes all gradients in one forward + one backward pass by applying the **chain rule** on a **computational graph**; each node only needs its local derivative.
    - Gates: add copies, multiply swaps, max routes; branches **sum** their gradients.
    - MLP equations: $\boldsymbol\delta^{(L)} = \hat{\mathbf{y}}-\mathbf{y}$ (softmax/sigmoid + cross-entropy); $\boldsymbol\delta^{(l)} = (\mathbf{W}^{(l+1)\top}\boldsymbol\delta^{(l+1)})\odot\varphi'(\mathbf{z}^{(l)})$; $\partial L/\partial\mathbf{W}^{(l)} = \boldsymbol\delta^{(l)}\mathbf{a}^{(l-1)\top}$; $\partial L/\partial\mathbf{b}^{(l)} = \boldsymbol\delta^{(l)}$.
    - Verify hand-written gradients with **gradient checking**.
    - Frameworks use **reverse-mode autodiff**; activations are cached (memory cost); gradients accumulate.
    - Backprop computes gradients; the **optimiser** updates the weights.

!!! check
    1. For $f = x\cdot y$ with $x = 3$, $y = -2$, what are $\partial f/\partial x$ and $\partial f/\partial y$? <span class="ans">Answer: −2 and 3.</span>
    2. Why does a ReLU neuron with negative pre-activation pass zero gradient back? <span class="ans">Answer: ReLU's derivative is 0 for negative inputs (the max gate routes nothing to it).</span>
    3. What is δ at the output for a softmax + cross-entropy layer? <span class="ans">Answer: ŷ − y.</span>
    4. Why does training need more memory than inference? <span class="ans">Answer: intermediate activations must be stored for the backward pass.</span>
    5. Why is reverse mode preferred over forward mode for neural networks? <span class="ans">Answer: one scalar output and millions of inputs; reverse mode gets all gradients in one backward pass.</span>

!!! interview
    - *"Explain backpropagation."* Computational graph, chain rule, local gradients, upstream × local, cache activations, cost ≈ 2–3 forward passes.
    - *"Derive the gradient of softmax + cross-entropy."* Show ŷ − y.
    - *"How would you debug a model whose loss doesn't decrease?"* Overfit a tiny batch, check gradients numerically, inspect the learning rate, check data/labels, look for exploding/vanishing gradients.

!!! source
    Based on 3Blue1Brown *Deep Learning* chapters 3–4 (what backpropagation is really doing; backpropagation calculus); CampusX *100 Days of Deep Learning* (backpropagation parts 1–3: the what, the how, the why; memoization; forward-propagation recap); Géron's published 2nd edition, Chapter 10 (the backpropagation algorithm, reverse-mode autodiff) and Appendix D on autodiff; and Stanford CS229 Lecture 12 (backpropagation, vectorised derivation).
