---
title: Neural Networks from Scratch
short: Neural Networks
subtitle: From one artificial neuron to deep networks
quip: "Deep learning sounds terrifying, but a neural network is just logistic regression that joined a band, added more members, and stopped explaining its lyrics."
learn: Describe the artificial neuron, the perceptron and why a single layer can't solve XOR | Build multilayer perceptrons and compute a forward pass in matrix form | Choose activation functions (sigmoid, tanh, ReLU and its variants, GELU, softmax) and know their trade-offs | Explain the universal approximation idea and what hidden layers learn | Pick the right output layer and loss for regression, binary, multiclass and multilabel tasks | Build and train a network in Keras and PyTorch
mood: wow
---

## From brains to artificial neurons

Birds inspired us to fly; brains inspired neural networks. A biological neuron receives electrical signals from other neurons through branches called **dendrites**. When the combined input is strong enough, it fires a spike along its **axon**, which passes signals to thousands of other neurons through **synapses**. Learning, roughly, adjusts the strength of synapses. Billions of these simple units, wired together, produce thought.

@fig f20_bio | A biological neuron, very loosely: inputs, a cell body that sums them, and an output that fires when the sum is large enough.

Artificial neural networks keep the idea and drop the biology. An **artificial neuron** computes a weighted sum of its inputs plus a bias, then applies a non-linear **activation function**:

$$z = \mathbf{w}^\top\mathbf{x} + b, \qquad a = \varphi(z).$$

@fig f20_neuron | An artificial neuron. With φ = sigmoid this is exactly logistic regression (Chapter 10).

That's it. Everything in Part V, including transformers with billions of parameters, is built from this unit, arranged cleverly and trained with gradient descent.

!!! fun "A short history of hype"
    1943: McCulloch and Pitts model a neuron with logic. 1957: Rosenblatt's perceptron makes headlines; newspapers predict machines that will walk, talk and be conscious. 1969: Minsky and Papert show a single perceptron can't learn XOR; funding freezes. 1986: backpropagation popularised; hype returns. 1990s: SVMs win; hype freezes again. 2012: GPUs + big data + deep nets win ImageNet. The hype has not frozen since.

## The perceptron and its limits

Rosenblatt's **perceptron** is a single layer of neurons with a **step** activation (output 1 if $z\ge0$, else 0), trained with the rule from Chapter 10: when the prediction is wrong, nudge the weights towards the right answer, $\mathbf{w}\leftarrow\mathbf{w}+\eta(y-\hat{y})\mathbf{x}$. Each output neuron draws a straight line (hyperplane) through input space.

The problem: many simple functions aren't linearly separable. The classic example is **XOR** (exclusive or): output 1 when exactly one input is 1. No straight line separates {(0,1), (1,0)} from {(0,0), (1,1)}.

@fig f20_xor | AND and OR can be computed by a single neuron; XOR cannot.

The fix is to **stack** neurons. A hidden neuron computing OR and another computing AND, combined by an output neuron that says "OR but not AND", computes XOR. Each hidden neuron draws one line; the output neuron combines the half-planes into a band.

@fig f20_xor_mlp | A two-layer network solves XOR. The hidden layer creates new features (OR, AND) in which the problem becomes linearly separable.

This is the key insight of deep learning: **hidden layers learn new representations of the data in which the task becomes easy.** Until 1986, though, nobody knew how to *train* the hidden layers' weights; backpropagation (Chapter 21) solved that.

## The multilayer perceptron

A **multilayer perceptron (MLP)**, also called a *fully connected* or *dense* feedforward network, has:

- an **input layer** (the features; it does no computation),
- one or more **hidden layers** of neurons, each connected to every neuron in the previous layer,
- an **output layer**.

Signals flow in one direction, input to output, so it's a **feedforward** network. With two or more hidden layers it's usually called a **deep neural network (DNN)**.

3Blue1Brown's classic example recognises handwritten digits: 28×28 = 784 input pixels (brightness between 0 and 1), two hidden layers of 16 neurons, and 10 output neurons, one per digit. The brightest output is the prediction. Even this tiny network has $784\cdot16 + 16\cdot16 + 16\cdot10$ weights and $16+16+10$ biases: 13,002 parameters.

@fig f20_mnist_net | The 784–16–16–10 digit network. Every line is a weight to learn.

### The forward pass in matrix form

Let $\mathbf{a}^{(0)} = \mathbf{x}$. Layer $l$ has weight matrix $\mathbf{W}^{(l)}$ (shape: neurons in layer $l$ × neurons in layer $l-1$) and bias vector $\mathbf{b}^{(l)}$. Then

$$\mathbf{z}^{(l)} = \mathbf{W}^{(l)}\mathbf{a}^{(l-1)}+\mathbf{b}^{(l)}, \qquad \mathbf{a}^{(l)} = \varphi\left(\mathbf{z}^{(l)}\right),$$

for $l = 1,\ldots,L$, and the output is $\hat{\mathbf{y}} = \mathbf{a}^{(L)}$. For a batch, stack instances as rows of $\mathbf{X}$ and compute $\mathbf{Z} = \mathbf{X}\mathbf{W}^\top+\mathbf{b}$ for all of them at once: one matrix multiplication per layer, which GPUs do blazingly fast.

@fig f20_forward_matrix | One layer of the forward pass: multiply by the weight matrix, add the bias, apply the activation.

```python
import numpy as np
def relu(z): return np.maximum(0, z)
def softmax(z):
    e = np.exp(z - z.max(axis=1, keepdims=True)); return e / e.sum(axis=1, keepdims=True)

def forward(X, params):
    a = X
    for W, b in params[:-1]:
        a = relu(a @ W + b)          # hidden layers
    W, b = params[-1]
    return softmax(a @ W + b)        # output probabilities

rng = np.random.default_rng(0)
sizes = [784, 16, 16, 10]
params = [(rng.normal(0, np.sqrt(2 / m), (m, n)), np.zeros(n))
          for m, n in zip(sizes[:-1], sizes[1:])]
probs = forward(rng.random((5, 784)), params)     # 5 images -> (5, 10) probabilities
```

### What do hidden layers learn?

The hopeful story (told by 3Blue1Brown, and only partly true in practice) is a **hierarchy of features**: the first hidden layer detects little edges, the second combines edges into loops and lines, and the output combines those into digits ("9 = loop on top + line on the right"). In real trained networks, individual neurons are messier than that, but the principle that **deeper layers compute increasingly abstract features** holds strongly in convolutional networks (Chapter 23) and language models (Chapter 28).

@fig f20_hierarchy | The intuition of feature hierarchies: each layer builds on the representations of the previous one.

## Activation functions

Without non-linear activations, stacking layers is pointless: a composition of linear maps is a single linear map, so a 100-layer linear network is just linear regression. The activation function is what gives depth its power. Backpropagation also needs it to have useful derivatives.

@fig f20_activations | Common activation functions (solid) and their derivatives (dashed).

| Activation | Formula | Range | Pros | Cons |
|---|---|---|---|---|
| **Sigmoid** | $\frac{1}{1+e^{-z}}$ | (0, 1) | probability output | saturates (gradient ≈ 0 for large \|z\|), not zero-centred |
| **Tanh** | $\frac{e^z-e^{-z}}{e^z+e^{-z}}$ | (−1, 1) | zero-centred | still saturates |
| **ReLU** | $\max(0,z)$ | [0, ∞) | cheap; no saturation for z > 0; sparse; the default | "dying ReLU": neurons stuck at 0 |
| **Leaky ReLU** | $\max(\alpha z,z)$ | ℝ | never fully dies | extra hyperparameter α |
| **ELU / SELU** | $z$ if $z>0$, else $\alpha(e^z-1)$ | (−α, ∞) | smooth, mean closer to 0; SELU self-normalises | slower to compute |
| **GELU** | $z\,\Phi(z)$ | ≈(−0.17, ∞) | smooth; default in BERT, GPT | more compute |
| **SiLU / Swish** | $z\,\sigma(z)$ | ≈(−0.28, ∞) | smooth; strong in CNNs and LLMs (SwiGLU) | more compute |
| **Softmax** | $\frac{e^{z_k}}{\sum_je^{z_j}}$ | probabilities | multiclass outputs | output layer only |

**Saturation** is the big problem with sigmoid and tanh: for large positive or negative inputs their slope is nearly zero, so gradients flowing back through many such layers shrink towards nothing (the **vanishing gradient problem**, Chapter 22). ReLU's derivative is exactly 1 for positive inputs, which is a big reason deep networks became trainable. Rules of thumb: **ReLU** for hidden layers in general; **GELU/SiLU** in transformers; sigmoid and softmax only in output layers (and in gates of LSTMs).

## How powerful are neural networks?

The **universal approximation theorem** (Cybenko 1989; Hornik 1991) states that a network with a **single hidden layer** and enough neurons can approximate any continuous function on a bounded region to any accuracy. The intuition with ReLUs is simple: each ReLU unit is a hinge, and a weighted sum of hinges placed at different points is a piecewise-linear curve that can follow any shape.

@fig f20_universal | Eight ReLU hinges add up to a piecewise-linear approximation of a wiggly function. More units, better fit.

The theorem says such a network *exists*, not that we can find it by training, nor that it's efficient. In practice **deep** networks are far more parameter-efficient than wide shallow ones: they reuse lower-level features to build higher-level ones, the way a program reuses functions. Some functions need exponentially many neurons in a shallow network but only polynomially many in a deep one.

@fig f20_width | Networks of increasing capacity on noisy half-moons. One hidden neuron draws a line; three can bend; larger networks fit intricate (eventually overfit) boundaries.

## Output layers and loss functions

Pick the output layer and loss from the task:

@fig f20_output_design | Output layer and loss by task type.

- **Regression:** one output neuron per target value, no activation (or ReLU/softplus if outputs must be positive). Loss: **MSE**; **MAE** or **Huber** if there are outliers. Huber is quadratic for small errors and linear for large ones:
$$L_\delta(e) = \begin{cases}\tfrac12e^2 & |e|\le\delta\\ \delta(|e|-\tfrac12\delta) & \text{otherwise.}\end{cases}$$
- **Binary classification:** one sigmoid neuron; **binary cross-entropy**.
- **Multilabel classification:** one sigmoid per label; binary cross-entropy summed over labels.
- **Multiclass classification:** $K$ neurons with **softmax**; **categorical cross-entropy** (use "sparse" variants when labels are class indices rather than one-hot vectors).

@fig f20_losses | Regression losses. Huber combines MSE's smoothness near zero with MAE's robustness to large errors.

## Building networks in Keras and PyTorch

### Keras

Keras (part of TensorFlow, and multi-backend since Keras 3) offers the most concise high-level API. The **Sequential API** stacks layers in order:

```python
import keras
from keras import layers

model = keras.Sequential([
    layers.Input(shape=(28, 28)),
    layers.Flatten(),                         # 28x28 image -> 784 vector
    layers.Dense(300, activation="relu"),
    layers.Dense(100, activation="relu"),
    layers.Dense(10, activation="softmax"),
])
model.summary()                                # 266,610 parameters
model.compile(loss="sparse_categorical_crossentropy",
              optimizer="sgd", metrics=["accuracy"])
history = model.fit(X_train, y_train, epochs=30, validation_data=(X_valid, y_valid))
model.evaluate(X_test, y_test)
model.predict(X_new).round(2)                  # class probabilities
```

On Fashion MNIST (70,000 28×28 images of clothing in 10 classes, a harder drop-in replacement for MNIST used by Géron), this simple MLP reaches about 88–89% test accuracy. For more complex topologies (multiple inputs or outputs, skip connections), use the **Functional API**, where you call layers on tensors like functions; for full flexibility, subclass `keras.Model`.

```python
inp = layers.Input(shape=(8,))
hidden1 = layers.Dense(30, activation="relu")(inp)
hidden2 = layers.Dense(30, activation="relu")(hidden1)
concat = layers.Concatenate()([inp, hidden2])          # "wide & deep": raw input skips ahead
out = layers.Dense(1)(concat)
wide_deep = keras.Model(inputs=[inp], outputs=[out])
```

Callbacks such as `ModelCheckpoint` (save the best model) and `EarlyStopping(patience=10, restore_best_weights=True)` handle saving and early stopping; TensorBoard visualises learning curves.

### PyTorch

PyTorch is the dominant framework in research and for LLMs. You define a module, then write the training loop yourself, which is more code but very transparent:

```python
import torch, torch.nn as nn

class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Flatten(), nn.Linear(784, 300), nn.ReLU(),
                                 nn.Linear(300, 100), nn.ReLU(), nn.Linear(100, 10))
    def forward(self, x):
        return self.net(x)                      # raw logits; softmax lives in the loss

model = MLP()
loss_fn = nn.CrossEntropyLoss()                 # = log_softmax + negative log-likelihood
opt = torch.optim.SGD(model.parameters(), lr=0.01)

for epoch in range(30):
    for xb, yb in train_loader:                 # mini-batches
        logits = model(xb)
        loss = loss_fn(logits, yb)
        opt.zero_grad()                         # clear old gradients
        loss.backward()                         # backpropagation (Chapter 21)
        opt.step()                              # gradient-descent update
```

Those last three lines, *zero the gradients, backpropagate, step*, are the heartbeat of all deep learning. The next chapter opens up `loss.backward()`.

### Hyperparameters of an MLP

- **Number of hidden layers:** start with 1–2 for simple problems; deeper for complex ones. Deeper nets reuse features and often generalise better for the same parameter count.
- **Neurons per layer:** a common modern practice is to use the same size for all hidden layers and rely on regularisation (Chapter 22). A popular heuristic is the "stretch pants" approach: pick a model a bit bigger than needed, then use early stopping and regularisation to prevent overfitting.
- **Learning rate:** the most important one. Try a range on a log scale.
- **Batch size, optimiser, activation, epochs:** covered in Chapter 22.

!!! intuition "A neural network is a feature learner plus a linear model"
    Everything up to the last hidden layer transforms the input into a new representation; the output layer is just linear/logistic/softmax regression on that representation. Training adjusts both at once so the representation makes the final regression easy. This view explains transfer learning: keep the learned representation, replace the last layer.

!!! summary
    - An artificial neuron computes $\varphi(\mathbf{w}^\top\mathbf{x}+b)$. A single layer draws linear boundaries and can't solve **XOR**.
    - **MLPs** stack fully connected layers; the forward pass is $\mathbf{a}^{(l)} = \varphi(\mathbf{W}^{(l)}\mathbf{a}^{(l-1)}+\mathbf{b}^{(l)})$, computed as matrix multiplications.
    - **Non-linear activations** are essential; **ReLU** is the default for hidden layers, **GELU/SiLU** in transformers; sigmoid/tanh saturate.
    - **Universal approximation:** one wide hidden layer can approximate any continuous function, but depth is more efficient; hidden layers learn hierarchical features.
    - Output/loss pairs: linear + MSE/Huber (regression), sigmoid + BCE (binary, multilabel), softmax + cross-entropy (multiclass).
    - Keras: Sequential/Functional APIs with `compile`/`fit`; PyTorch: modules + explicit loop (`zero_grad`, `backward`, `step`).

!!! check
    1. Why is a deep network with only linear activations no more powerful than linear regression? <span class="ans">Answer: composing linear maps gives another linear map.</span>
    2. How many parameters does a Dense layer with 100 inputs and 50 neurons have? <span class="ans">Answer: 100×50 weights + 50 biases = 5,050.</span>
    3. Which output layer and loss for predicting whether an image contains a cat, a dog, both or neither? <span class="ans">Answer: two sigmoid outputs with binary cross-entropy (multilabel).</span>
    4. Why did ReLU help train deeper networks? <span class="ans">Answer: its gradient is 1 for positive inputs, so it doesn't saturate the way sigmoid and tanh do.</span>
    5. In PyTorch, why do we call `opt.zero_grad()`? <span class="ans">Answer: gradients accumulate by default; without zeroing, each step would add the previous batches' gradients.</span>

!!! interview
    - *"Why do neural networks need non-linear activations?"* Otherwise they collapse to a linear model.
    - *"Compare sigmoid, tanh and ReLU."* Ranges, saturation, zero-centring, dying ReLU, computational cost.
    - *"What does the universal approximation theorem say, and what doesn't it say?"* Existence with one hidden layer; nothing about learnability, data needs or efficiency.

!!! source
    Based on Géron's published 2nd edition, Chapter 10 (from biological to artificial neurons, the perceptron, the MLP and backpropagation overview, regression and classification MLPs, Keras Sequential/Functional/Subclassing APIs, callbacks, hyperparameters); 3Blue1Brown *Deep Learning* chapters 1–2 (what a neural network is; the 784–16–16–10 digit network, layered features); CampusX *100 Days of Deep Learning* (perceptron, perceptron trick, loss functions, MLP notation and intuition, forward propagation, activation functions); and Stanford CS229 Lecture 11 (neural networks).
