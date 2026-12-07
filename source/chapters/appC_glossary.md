---
title: Glossary
short: Glossary
subtitle: Every term in one place, in plain words
quip: "When a word in this book confuses you, come here. When a word here confuses you, I'm so sorry. Try the chapter number in brackets."
learn: Look up any term from the book quickly | Find the chapter that explains it in depth
mood: happy
---

## A–C

Accuracy
: Fraction of predictions that are correct; misleading for imbalanced classes. [11]

Activation function
: Non-linear function applied to a neuron's weighted sum (ReLU, sigmoid, tanh, GELU). [20]

AdaBoost
: Boosting method that reweights misclassified instances so each new weak learner focuses on them. [16]

Adam / AdamW
: Optimiser combining momentum and per-parameter adaptive learning rates; AdamW decouples weight decay. [22]

Adapter
: Small trainable module inserted into a frozen network for parameter-efficient fine-tuning. [30]

Agent
: An LLM that chooses actions (tool calls) in a loop to reach a goal; in RL, the learner that acts in an environment. [28, 32]

Anomaly detection
: Finding instances that deviate strongly from normal data. [18]

Attention
: Mechanism that computes a weighted combination of values, with weights from query–key similarity. [25]

AUC (ROC)
: Area under the ROC curve; probability that a random positive is scored above a random negative. [11]

Autoencoder
: Network trained to reconstruct its input through a bottleneck, learning compressed codings. [31]

Autoregressive model
: Model that generates one element at a time, each conditioned on the previous ones. [27]

Backpropagation
: Efficient computation of all gradients of the loss by applying the chain rule backwards through the network. [21]

Bagging
: Training the same algorithm on bootstrap samples and aggregating predictions. [16]

Batch normalisation
: Normalising layer inputs per feature over a mini-batch, then scaling and shifting with learned parameters. [22]

Bayes' theorem
: $P(A\mid B) = P(B\mid A)P(A)/P(B)$; posterior ∝ likelihood × prior. [2]

Beam search
: Decoding that keeps the k most probable partial sequences at each step. [24]

BERT
: Encoder-only transformer pretrained with masked language modelling; produces contextual embeddings. [25, 30]

Bias (statistical)
: Error from wrong assumptions; the gap between the average model and the truth. [9]

Bias (neuron)
: The constant term added to a neuron's weighted sum. [20]

Bi-encoder
: Model that encodes query and document separately into comparable vectors. [29]

BM25
: Classic keyword-ranking function with saturating term frequency and IDF. [29]

Bootstrap
: Sampling with replacement from a dataset. [16]

BPE (byte-pair encoding)
: Subword tokenisation that repeatedly merges the most frequent adjacent pair. [26]

Calibration
: Agreement between predicted probabilities and observed frequencies. [11]

CART
: Greedy algorithm that grows binary decision trees by minimising weighted impurity. [15]

Categorical cross-entropy
: Loss $-\sum_ky_k\log\hat{p}_k$ for multiclass classification. [10]

Chain-of-thought
: Prompting a model to produce intermediate reasoning before its answer. [28]

Chunking
: Splitting long documents into smaller pieces for embedding and retrieval. [29]

Classification
: Predicting a category. [1]

CLIP
: Model trained contrastively to embed images and text in a shared space. [31]

Clustering
: Grouping similar unlabelled instances. [18]

CNN
: Convolutional neural network; uses learned filters slid over the input. [23]

Confusion matrix
: Table of counts of actual vs predicted classes. [11]

Context window
: Maximum number of tokens an LLM can process at once. [27]

Contrastive learning
: Learning representations by pulling positive pairs together and pushing negatives apart. [26, 30]

Convex function
: Bowl-shaped function with a single global minimum and no local traps. [2]

Cosine similarity
: Dot product of normalised vectors; compares direction. [2, 26]

Cross-encoder
: Model that reads query and document together to output a relevance score; used for reranking. [29]

Cross-validation
: Rotating train/validation splits to estimate performance reliably. [11]

Curse of dimensionality
: Problems (sparsity, meaningless distances) that arise in high-dimensional spaces. [13, 17]

## D–H

Data augmentation
: Creating extra training examples with label-preserving transformations. [22]

Data drift
: Change in the input distribution between training and production. [19]

Data leakage
: Information unavailable at prediction time leaking into training. [3, 5]

DBSCAN
: Density-based clustering that finds arbitrarily shaped clusters and labels noise. [18]

Decision boundary
: Surface separating regions assigned to different classes. [10]

Decision tree
: Model that predicts by a sequence of feature-threshold questions. [15]

Decoder (transformer)
: Stack using causal self-attention (and optionally cross-attention) to generate sequences. [25]

Diffusion model
: Generative model that learns to reverse a gradual noising process. [31]

Dimensionality reduction
: Representing data with fewer features while keeping important information. [17]

Discount factor (γ)
: Weight on future rewards in RL. [32]

DPO
: Direct Preference Optimisation; aligns an LLM directly on preference pairs without a reward model. [30]

Dropout
: Randomly zeroing units during training to prevent co-adaptation. [22]

Early stopping
: Stopping training when validation error stops improving. [9, 22]

Elastic net
: Regression with a mix of L1 and L2 penalties. [9]

ELBO
: Evidence lower bound, the objective maximised by EM and VAEs. [18, 31]

Embedding
: Dense learned vector representing a token, word, sentence, item or user. [26]

EM algorithm
: Alternating E-step (soft assignments) and M-step (parameter updates) to fit latent-variable models. [18]

Encoder (transformer)
: Stack of bidirectional self-attention blocks producing contextual representations. [25]

Ensemble
: Combination of several models' predictions. [16]

Entropy
: Average surprise of a distribution, $-\sum p\log p$. [2, 15]

Epoch
: One full pass over the training data. [8]

Exploding gradients
: Gradients growing exponentially through layers or time steps. [22, 24]

F1 score
: Harmonic mean of precision and recall. [11]

Feature
: Measurable input attribute of an instance. [1]

Feature engineering
: Creating, transforming, extracting and selecting features. [6]

Few-shot learning
: Learning from a handful of examples (in a prompt or with methods like SetFit). [28, 30]

Fine-tuning
: Continuing to train a pretrained model on a specific task or data. [23, 30]

FlashAttention
: Exact attention computed in GPU-memory-efficient tiles. [27]

GAN
: Generative adversarial network: a generator and discriminator trained against each other. [31]

GDA
: Gaussian discriminant analysis; models each class as a Gaussian. [12]

Generalisation error
: Expected error on new, unseen data. [1, 19]

GLM
: Generalised linear model: exponential-family response with a linear natural parameter. [10]

Gradient
: Vector of partial derivatives; points in the direction of steepest ascent. [2]

Gradient boosting
: Ensemble adding trees that fit the negative gradient of the loss. [16]

Gradient clipping
: Capping gradient norms or values to prevent explosions. [22]

Gradient descent
: Iteratively moving parameters against the gradient to minimise a loss. [8]

GRU
: Gated recurrent unit with update and reset gates. [24]

Hallucination
: Fluent but false or unsupported model output. [27, 29]

HDBSCAN
: Hierarchical density-based clustering that handles varying densities. [18, 28]

Hinge loss
: $\max(0, 1-t\,s)$, the SVM loss. [14]

Hyperparameter
: Setting chosen before training (learning rate, depth, C). [1]

## I–M

Imputation
: Filling in missing values. [5]

In-context learning
: Performing a task from instructions or examples in the prompt, with no weight updates. [27, 28]

Inertia
: Sum of squared distances to nearest centroids in K-means. [18]

Information gain
: Reduction in entropy from a split. [15]

Instance-based learning
: Predicting by comparing new instances with stored examples (k-NN). [1, 13]

IoU
: Intersection over union of two boxes. [23]

Isolation Forest
: Anomaly detector that isolates points with random splits; anomalies have short paths. [18]

Kernel trick
: Computing dot products in a high-dimensional feature space directly from original inputs. [14]

K-means
: Clustering by alternating nearest-centroid assignment and centroid updates. [18]

k-NN
: k-nearest neighbours: predict from the k closest training instances. [13]

KL divergence
: Measure of how one distribution differs from another. [2]

KV cache
: Stored keys and values of past tokens to speed up generation. [27]

L1 / L2 norm
: Sum of absolute values / Euclidean length. [2]

Label smoothing
: Softening one-hot targets to reduce over-confidence. [22]

Lasso
: Linear regression with an L1 penalty; produces sparse weights. [9]

Latent diffusion
: Diffusion performed in a compressed latent space (e.g. Stable Diffusion). [31]

Layer normalisation
: Normalising across features within each example. [22, 25]

Learning curve
: Training and validation error plotted against training-set size (or epochs). [9]

Learning rate
: Step size of gradient-based updates. [8]

Likelihood
: Probability (density) of the observed data given parameters. [2]

Linear regression
: Predicting a number as a weighted sum of features. [7]

LLM
: Large language model, usually a decoder-only transformer pretrained on vast text. [27]

Logistic regression
: Linear model with a sigmoid output for binary classification. [10]

Logit
: Raw score before a sigmoid or softmax; log-odds in the binary case. [10]

LoRA
: Low-rank adaptation: trainable low-rank updates to frozen weights. [30]

LSTM
: Long short-term memory cell with forget, input and output gates and a cell state. [24]

Manifold
: Lower-dimensional shape on which high-dimensional data lies. [17]

MAP estimation
: Maximum a posteriori estimate; MLE plus a prior (regularisation). [9]

Margin
: Distance from the decision boundary to the nearest instances (SVMs). [14]

Masked language modelling
: Predicting masked tokens from context (BERT pretraining). [30]

Mini-batch
: Small subset of data used for one gradient step. [8]

Mixture of experts
: Layer with many expert networks and a router that activates a few per token. [27]

MLE
: Maximum likelihood estimation. [2]

MLOps
: Practices for deploying, monitoring and maintaining ML systems. [3, 19]

MLP
: Multilayer perceptron; fully connected feedforward network. [20]

Momentum
: Optimiser that accumulates a velocity from past gradients. [22]

Multicollinearity
: Strong correlation among features, destabilising linear-model coefficients. [7]

Multi-head attention
: Several attention operations in parallel subspaces, concatenated. [25]

## N–R

Naive Bayes
: Generative classifier assuming features are conditionally independent given the class. [12]

NER
: Named-entity recognition; labelling tokens as people, places, organisations, etc. [30]

Non-max suppression
: Removing overlapping detections, keeping the most confident. [23]

Normal equation
: Closed-form least-squares solution $(\mathbf{X}^\top\mathbf{X})^{-1}\mathbf{X}^\top\mathbf{y}$. [7]

One-hot encoding
: Representing a category as a binary vector with one 1. [5]

Online learning
: Updating a model incrementally as data arrives. [1]

Overfitting
: Fitting noise in training data; poor generalisation. [1, 9]

Perceptron
: Single-layer linear classifier with a step activation. [10, 20]

Perplexity
: Exponential of average cross-entropy; a language model's effective branching factor. [2, 30]

Pipeline
: Chained preprocessing and model steps fitted together. [3]

Policy
: Mapping from states to actions in RL. [32]

Pooling
: Downsampling by taking maxima or averages over windows; also aggregating token vectors. [23, 26]

Positional encoding
: Information about token position added to transformer inputs. [25]

PPO
: Proximal Policy Optimisation; clipped policy-gradient method, used in RLHF. [30, 32]

Precision
: Fraction of predicted positives that are correct. [11]

Pretraining
: Large-scale self-supervised training before task-specific fine-tuning. [27]

Principal component
: Direction of maximal remaining variance found by PCA. [17]

Prompt engineering
: Designing inputs to steer a generative model's output. [28]

Q-learning
: Model-free RL updating action values towards TD targets. [32]

QLoRA
: LoRA fine-tuning on a 4-bit quantised frozen model. [30]

Quantisation
: Representing weights with fewer bits to save memory and compute. [30]

RAG
: Retrieval-augmented generation; answering using retrieved documents in the prompt. [29]

Random forest
: Bagged decision trees with random feature subsets at each split. [16]

Recall
: Fraction of actual positives that are found. [11]

Regression
: Predicting a number. [1]

Regularisation
: Constraining a model to reduce overfitting. [9, 22]

ReLU
: $\max(0, z)$; the default hidden-layer activation. [20]

Reranker
: Model that re-scores retrieved candidates (often a cross-encoder). [29]

Residual connection
: Adding a block's input to its output ($F(\mathbf{x})+\mathbf{x}$). [23, 25]

Reward model
: Model scoring responses by predicted human preference. [30]

RLHF
: Reinforcement learning from human feedback. [30]

RNN
: Recurrent neural network carrying a hidden state through a sequence. [24]

RoPE
: Rotary positional embeddings that rotate queries and keys by position. [27]

## S–Z

Scaling laws
: Power-law relations between model loss and parameters, data and compute. [27]

Self-attention
: Attention of a sequence over itself. [25]

Self-supervised learning
: Learning from labels generated from the data itself. [1, 27]

Semi-supervised learning
: Learning from a few labels plus many unlabelled examples. [1, 18]

SetFit
: Few-shot classification by contrastive fine-tuning of a sentence-transformer plus a simple head. [30]

SGD
: Stochastic gradient descent; one (or few) examples per update. [8]

SHAP
: Shapley-value-based attributions of a prediction to features. [6]

Sigmoid
: $1/(1+e^{-z})$; squashes to (0, 1). [10, 20]

Silhouette score
: Clustering quality measure comparing within- and between-cluster distances. [18]

SMOTE
: Synthetic oversampling of the minority class by interpolation. [5]

Softmax
: Converts scores to probabilities summing to 1. [10]

Stacking
: Ensemble where a meta-model combines base models' predictions. [16]

Standardisation
: Rescaling to mean 0 and standard deviation 1. [5]

Stratified sampling
: Sampling that preserves group proportions. [3]

Support vector
: Training instance on or inside the margin that defines an SVM boundary. [14]

SVD
: Singular value decomposition $\mathbf{U}\boldsymbol\Sigma\mathbf{V}^\top$. [2, 17]

SVM
: Support vector machine; maximum-margin classifier/regressor. [14]

Teacher forcing
: Feeding true previous outputs to a decoder during training. [24]

Temperature
: Scaling of logits before softmax controlling randomness of sampling. [24, 27]

Test set
: Data held out for a final, unbiased performance estimate. [1]

TF-IDF
: Term frequency × inverse document frequency weighting. [6]

Tokenizer
: Converts text into tokens and IDs. [26]

Top-k / top-p
: Sampling from the k most likely tokens / the smallest set with cumulative probability p. [27]

Transfer learning
: Reusing a model trained on one task for another. [23, 30]

Transformer
: Architecture built from attention and feed-forward blocks with residual connections. [25]

t-SNE
: Non-linear visualisation method preserving local neighbourhoods. [17]

UMAP
: Fast non-linear dimensionality reduction preserving local and some global structure. [17]

Underfitting
: Model too simple to capture the pattern; high training error. [1, 9]

Universal approximation theorem
: A wide enough one-hidden-layer network can approximate any continuous function. [20]

VAE
: Variational autoencoder; probabilistic encoder with KL-regularised latent space. [31]

Validation set
: Data used to choose models and hyperparameters. [1]

Value function
: Expected return from a state (or state–action pair) under a policy. [32]

Vanishing gradients
: Gradients shrinking towards zero through many layers or time steps. [22, 24]

Variance (model)
: Sensitivity of a model to the particular training sample. [9]

Vector database
: Storage and approximate-nearest-neighbour search for embeddings. [13, 29]

ViT
: Vision transformer; treats image patches as tokens. [31]

Weight decay
: Shrinking weights each step; L2-style regularisation. [22]

Word2vec
: Method learning word embeddings from local co-occurrence with negative sampling. [26]

XGBoost
: Regularised, second-order gradient-boosting library. [16]

Zero-shot
: Performing a task with no task-specific examples. [28, 31]

!!! source
    Terms collected from all chapters of this guide.
