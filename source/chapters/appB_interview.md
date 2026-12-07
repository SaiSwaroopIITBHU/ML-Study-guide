---
title: Interview Drill
short: Interview Drill
subtitle: 120 questions you should be able to answer in two minutes each
quip: "Interviewers don't want a lecture. They want the idea, an example, and a trade-off. Practise saying each answer out loud. Yes, out loud. Your roommate will understand."
learn: Answer common ML and data-science interview questions concisely | Connect each answer to the chapter that explains it in depth | Practise the "definition → intuition → example → trade-off" answer pattern
mood: smirk
---

## How to use this drill

Cover the answer, say yours out loud, then compare. A strong answer has four parts: a one-line **definition**, the **intuition**, a short **example**, and a **trade-off or pitfall**. The numbers in brackets point to the chapter with the full story.

## Fundamentals

**1. What is machine learning, and how does it differ from traditional programming?** Learning rules from data instead of hand-coding them; a program learns if its performance on a task improves with experience. [1]

**2. Supervised vs unsupervised vs self-supervised vs reinforcement learning?** Labels given; no labels (find structure); labels created from the data itself (next-word prediction); rewards from interaction. [1]

**3. What is overfitting? How do you detect and prevent it?** Fitting noise: low training error, high validation error. Detect with train/validation gaps and learning curves; prevent with more data, regularisation, simpler models, early stopping, augmentation, ensembles. [1, 9]

**4. Explain the bias–variance trade-off.** Error = bias² + variance + noise; simple models are biased, flexible ones high-variance; choose complexity that minimises validation error. [9]

**5. Why split data into training, validation and test sets?** Train on one, choose models/hyperparameters on another, estimate final performance once on untouched data to avoid optimistic bias. [1, 11]

**6. What is cross-validation and when would you use stratified, group or time-series splits?** Rotating validation folds for reliable estimates; stratified for imbalanced classes, group when rows share an entity, time-series when order matters. [11]

**7. What is data leakage? Give examples.** Information unavailable at prediction time entering training: scaling before splitting, target-derived features, future data in aggregates, duplicates across splits. [3, 5]

**8. Parameters vs hyperparameters?** Learned from data (weights) vs set before training (learning rate, depth, C). [1]

**9. What is the curse of dimensionality?** In high dimensions data is sparse and distances concentrate, so distance-based methods and density estimation degrade and more data is needed. [13, 17]

**10. What is the No Free Lunch theorem?** No algorithm is best for all problems; assumptions must match the data, so compare several models empirically. [1]

## Statistics and probability

**11. Explain Bayes' theorem with an example.** Posterior ∝ likelihood × prior; a 99%-sensitive test for a 1% disease with 5% false positives gives only ≈17% chance of disease after a positive result. [2]

**12. What is a p-value?** Probability of data at least as extreme as observed if the null hypothesis were true; not the probability the null is true. [2]

**13. Type I vs Type II errors?** False positive (reject a true null) vs false negative (miss a real effect). [2, 11]

**14. Central Limit Theorem?** Means of large samples are approximately normal with standard error σ/√n regardless of the population's shape. [2]

**15. Covariance vs correlation; correlation vs causation?** Correlation is normalised covariance in [−1, 1]; correlation can come from confounders, so causal claims need experiments. [2]

**16. What is maximum likelihood estimation?** Choose parameters that make the observed data most probable; gives MSE under Gaussian noise and cross-entropy for Bernoulli/categorical labels. [2, 7, 10]

**17. Mean vs median: when to use which?** Median for skewed data or outliers (incomes, prices); mean for symmetric data. [2, 4]

**18. How would you design an A/B test?** Randomise users, define one primary metric and guardrails, compute sample size from desired effect and power, run for a fixed duration, avoid peeking, test significance. [19]

## Data and features

**19. How do you handle missing data?** Understand MCAR/MAR/MNAR; drop if little and random; impute (median/mode/KNN/iterative) with missing indicators; or use models that handle NaN. [5]

**20. How do you detect and treat outliers?** z-scores, IQR, model-based (Isolation Forest); decide whether errors or signal; trim, cap, transform or use robust models. [5, 18]

**21. Standardisation vs normalisation; which models need scaling?** z-score vs min-max; distance-, gradient- and regularisation-based models need it; trees don't. [5]

**22. One-hot vs label/ordinal vs target encoding?** Nominal few categories → one-hot; ordered → ordinal; high cardinality → target (smoothed, out-of-fold), frequency, hashing or embeddings. [5]

**23. How do you deal with class imbalance?** Right metrics (PR-AUC, F1), class weights, resampling within training folds (SMOTE), threshold tuning, anomaly-detection framing. [5, 11]

**24. What is feature engineering? Give examples.** Ratios, interactions, date parts with cyclical encoding, aggregates per entity, text statistics; often the biggest win on tabular data. [6]

**25. Filter vs wrapper vs embedded feature selection?** Statistic per feature (fast) vs search with a model (accurate, slow) vs selection during training (Lasso, tree importances). [6]

**26. How do you explain a model's predictions?** Permutation importance, partial dependence, SHAP values; check with a random feature. [6]

## Classic algorithms

**27. Explain linear regression and its assumptions.** Weighted sum of features fitted by least squares; linearity, independent errors, constant variance, normal errors, no severe multicollinearity. [7]

**28. Derive the normal equation.** Minimise ‖Xθ − y‖²; gradient 2Xᵀ(Xθ − y) = 0 ⇒ θ = (XᵀX)⁻¹Xᵀy. [7]

**29. R² vs adjusted R²?** Fraction of variance explained; adjusted penalises useless predictors. [7]

**30. What is multicollinearity and how do you handle it?** Correlated features make coefficients unstable; detect with VIF; drop/combine features, use PCA or ridge. [7]

**31. Batch vs stochastic vs mini-batch gradient descent?** All data per step (smooth, slow) vs one example (noisy, fast, escapes minima) vs small batches (GPU-efficient default). [8]

**32. What happens if the learning rate is too high or too low?** Divergence/oscillation vs very slow progress. [8]

**33. L1 vs L2 regularisation?** L1 gives sparse weights (diamond corners, Laplace prior); L2 shrinks smoothly (Gaussian prior), handles correlated features. [9]

**34. Why is logistic regression called regression?** It regresses the log-odds linearly; outputs probabilities via the sigmoid. [10]

**35. Why use log loss instead of MSE for logistic regression?** Convex, matches the Bernoulli likelihood, strong gradients for confident mistakes. [10]

**36. Softmax vs several sigmoids?** Mutually exclusive classes vs multilabel problems. [10, 20]

**37. What are GLMs?** Exponential-family response, linear natural parameter, canonical link: linear, logistic, softmax, Poisson regression. [10]

**38. Generative vs discriminative classifiers?** Model p(x|y)p(y) (GDA, Naive Bayes) vs p(y|x) (logistic regression); data efficiency vs robustness. [12]

**39. What is "naive" in Naive Bayes, and why does it work?** Conditional independence of features; only the ranking of classes needs to be right. [12]

**40. How does k-NN work; how do you choose k?** Majority/average of nearest neighbours; CV; small k overfits, large k underfits; scale features. [13]

**41. Explain SVMs and the kernel trick.** Maximum-margin boundary defined by support vectors; kernels compute dot products in high-dimensional feature spaces without mapping. [14]

**42. What do C and γ control in an RBF SVM?** Violation penalty and the reach of each point; both large → overfit. [14]

**43. How does a decision tree choose splits?** Try features and thresholds; minimise weighted Gini/entropy (or MSE). [15]

**44. Why do trees overfit and how do you regularise them?** They grow until pure; limit depth/leaf size, prune (ccp_alpha), or ensemble. [15]

**45. Bagging vs boosting?** Parallel, variance reduction, deep trees vs sequential, bias reduction, shallow trees. [16]

**46. How does a random forest add randomness?** Bootstrap samples plus a random feature subset at each split. [16]

**47. What is out-of-bag error?** Validation on the ≈37% of rows each tree didn't see. [16]

**48. Explain gradient boosting.** Each tree fits the negative gradient (residuals) of the loss; add with a learning rate; early stopping. [16]

**49. What makes XGBoost/LightGBM/CatBoost special?** Regularised second-order objective and sparsity handling; histogram and leaf-wise growth; ordered target statistics for categoricals. [16]

**50. What is stacking?** A meta-model trained on base models' out-of-fold predictions. [16]

## Evaluation

**51. Precision vs recall with business examples.** Spam/false-alarm-sensitive tasks favour precision; disease or fraud detection favour recall. [11]

**52. Explain ROC-AUC intuitively. When is PR-AUC better?** Probability a positive outranks a negative; PR-AUC for rare positives. [11]

**53. How do you choose a classification threshold?** From costs or constraints (e.g. precision ≥ 90%) on validation data. [11]

**54. Macro vs micro vs weighted averages?** Equal weight per class vs pooled counts vs weighted by support. [11]

**55. What is calibration and how do you fix it?** Predicted probabilities matching observed frequencies; Platt scaling, isotonic regression, temperature scaling. [11]

**56. Grid vs random vs Bayesian hyperparameter search?** Exhaustive vs more distinct values per budget vs model-guided search. [11]

**57. What is nested cross-validation?** Inner loop tunes, outer loop estimates the tuned procedure's performance. [11]

## Unsupervised learning

**58. Explain PCA, mathematically and intuitively.** Orthogonal directions of maximum variance; eigenvectors of the covariance matrix (via SVD). [17]

**59. How many principal components should you keep?** Cumulative explained variance (e.g. 95%), elbow, or downstream validation. [17]

**60. PCA vs t-SNE vs UMAP?** Linear/global/invertible vs local visualisation only vs fast non-linear with more global structure and a transform. [17]

**61. How does K-means work and what are its limitations?** Alternate assignment and centroid updates; assumes spherical, similar clusters; local minima; needs k and scaling. [18]

**62. How do you choose k?** Elbow, silhouette, BIC for GMMs, domain needs. [18]

**63. K-means vs GMM vs DBSCAN?** Hard spherical vs soft ellipsoidal probabilistic vs density-based arbitrary shapes with noise. [18]

**64. Explain the EM algorithm.** E-step: soft assignments (responsibilities); M-step: weighted MLE; maximises a lower bound (ELBO). [18]

**65. How would you detect anomalies without labels?** Isolation Forest, LOF, GMM density, autoencoder reconstruction error, plus domain features. [18, 31]

## Practical ML and MLOps

**66. Your model is good offline but bad in production. Why?** Leakage, training–serving skew, drift, different data distribution, wrong metric, pipeline bugs. [19]

**67. How do you diagnose high bias vs high variance?** Compare human-level, training and validation error; learning curves. [19]

**68. What is error analysis?** Manually categorising ~100 errors to prioritise work. [19]

**69. What is data/concept drift and how do you monitor it?** Input distribution vs input–output relationship changes; PSI/KS tests, performance tracking, alerts, retraining. [19]

**70. How do you deploy a model?** Batch scoring, online API, or edge; package the full pipeline; versioning; shadow/canary releases; monitoring. [3, 19]

**71. How do you make a model fair?** Measure metrics across groups, choose a fairness criterion with stakeholders, fix data/thresholds/training, document. [19]

## Deep learning

**72. Why do neural networks need activation functions?** Without non-linearity, stacked layers collapse into one linear map. [20]

**73. Compare sigmoid, tanh, ReLU, GELU.** Saturation and zero-centring; ReLU fast and non-saturating (dying units); GELU smooth (transformers). [20]

**74. Explain backpropagation.** Chain rule over the computational graph; cache forward values; propagate δ backwards; ≈2–3× a forward pass. [21]

**75. What is the vanishing gradient problem? Fixes?** Gradients shrink through many layers; ReLU, He/Xavier init, normalisation, residual connections, LSTMs. [22]

**76. Batch norm vs layer norm?** Across batch per feature (running stats at inference) vs across features per example (transformers). [22]

**77. Explain Adam. Why AdamW?** Momentum + per-parameter RMS scaling + bias correction; decoupled weight decay. [22]

**78. How does dropout work?** Randomly zeroes units during training; prevents co-adaptation; implicit ensemble; inverted scaling. [22]

**79. How do you debug a network that won't train?** Check initial loss, overfit a tiny batch, inspect data, learning rate range test, gradient norms. [22]

**80. Why are CNNs suited to images?** Local connectivity, weight sharing, hierarchical features, translation equivariance, far fewer parameters. [23]

**81. Compute the output size and parameters of a conv layer.** ⌊(n + 2p − k)/s⌋ + 1; (k²·C_in + 1)·C_out. [23]

**82. What problem did ResNet solve?** Degradation in very deep nets; residual connections learn F(x) and pass gradients directly. [23]

**83. Explain transfer learning.** Reuse a pretrained network's features; freeze, train a new head, then fine-tune with a small learning rate. [23, 30]

**84. How does object detection work? What are IoU and NMS?** Predict boxes + classes; IoU measures overlap; NMS removes duplicates; one-stage (YOLO) vs two-stage (Faster R-CNN). [23]

**85. RNN vs LSTM vs GRU?** Plain recurrence forgets; LSTM gates + cell state; GRU merges gates and state. [24]

**86. What is teacher forcing? Beam search?** Feeding true previous tokens in training; keeping the top-k partial sequences at decoding. [24]

## Transformers and LLMs

**87. Explain self-attention.** Each token forms Q, K, V; softmax(QKᵀ/√d)V mixes values by relevance. [25]

**88. Why scale by √d_k?** Dot products grow with dimension and saturate the softmax. [25]

**89. Why multi-head attention?** Different heads capture different relations in different subspaces. [25]

**90. Why do transformers need positional encodings?** Attention is permutation-invariant. Sinusoidal, learned or RoPE. [25, 27]

**91. Encoder-only vs decoder-only vs encoder–decoder?** BERT (understanding, embeddings) vs GPT (generation) vs T5 (text-to-text). [25]

**92. Why did transformers replace RNNs?** Parallel training, direct long-range interactions, scalability. [25]

**93. What is the complexity of attention and how is it reduced?** O(n²); sparse/local attention, FlashAttention, GQA, linear-attention variants. [25, 27]

**94. Explain BPE tokenisation.** Start from bytes/characters, merge the most frequent pairs until the vocabulary size is reached. [26]

**95. How does word2vec work?** Skip-gram/CBOW with negative sampling learns vectors from co-occurrence; directions encode relationships. [26]

**96. Static vs contextual embeddings?** One vector per word vs one per occurrence depending on context. [26]

**97. How does an LLM generate text?** Tokenise, forward pass, last-position logits → softmax → decode, append, repeat (KV cache). [27]

**98. Temperature, top-k and top-p?** Sharpen/flatten the distribution; fixed-size candidate set; smallest set reaching probability p. [27]

**99. What is the KV cache?** Stored keys/values of previous tokens so each new step computes only the new token; costs memory. [27]

**100. What are scaling laws / Chinchilla?** Loss falls as a power law in parameters, data and compute; compute-optimal ≈ 20 tokens per parameter. [27]

**101. What are the stages of training a chat model?** Pretraining → supervised fine-tuning → preference tuning (RLHF/DPO). [27, 30]

**102. Why do LLMs hallucinate? How do you reduce it?** Trained for plausible continuations; use RAG with citations, grounding instructions, verification, lower temperature. [27, 29]

**103. What is in-context learning?** Learning a task from examples in the prompt without weight updates. [28]

**104. What is chain-of-thought prompting? Self-consistency?** Generate reasoning before answering; sample several chains and vote. [28]

**105. How would you classify text without labels?** Zero-shot embedding similarity or a prompted LLM; optionally label with an LLM and train a small model. [28]

**106. Explain BERTopic.** Embeddings → UMAP → HDBSCAN → c-TF-IDF topic words, refined by representation models. [28]

**107. What is an LLM agent? What are the risks?** LLM choosing tool calls in a loop (ReAct); loops, wrong actions, prompt injection; restrict permissions. [28]

**108. Explain RAG and design one.** Chunk, embed, index; hybrid retrieval + reranker; prompt with retrieved context and citations; evaluate retrieval and faithfulness. [29]

**109. Bi-encoder vs cross-encoder?** Separate embeddings (fast, precomputable) vs joint encoding (accurate, slow); retrieve then rerank. [29]

**110. BM25 vs dense retrieval?** Exact keyword matching vs semantic matching; combine with reciprocal rank fusion. [29]

**111. Retrieval metrics?** Precision/recall@k, MRR, MAP, nDCG. [29]

**112. How are embedding models trained?** Contrastive learning on positive/negative pairs; MNR loss with in-batch negatives. [30]

**113. Fine-tuning vs RAG vs prompting: how do you choose?** Prompting first; RAG for knowledge; fine-tuning for behaviour, format, latency or specialisation. [30]

**114. Explain LoRA and QLoRA.** Low-rank trainable updates on frozen weights; QLoRA adds a 4-bit NF4 base model. [30]

**115. RLHF vs DPO?** Reward model + PPO with KL penalty vs direct optimisation on preference pairs. [30]

**116. How do you evaluate an LLM application?** Task-specific test set, automatic metrics where valid, LLM-as-judge with rubrics, human review, online feedback. [30]

## Beyond

**117. How does CLIP enable zero-shot image classification?** Shared image–text embedding space; compare an image with class-description embeddings. [31]

**118. VAE vs GAN vs diffusion?** Smooth latent, blurry samples vs sharp but unstable vs best quality, slower sampling. [31]

**119. Explain the Bellman equation and Q-learning.** Value = reward + discounted next value; TD updates towards r + γ max Q(s′, a′). [32]

**120. Exploration vs exploitation?** Trying new actions to learn vs using the best known; ε-greedy, UCB, Thompson sampling. [32]

!!! fun "The universal interview answer"
    "It depends." Then, crucially, say *on what*, and pick one. Interviewers love the first half and hire for the second.

!!! source
    Questions compiled from the topics of every chapter of this guide and typical data-science and ML-engineering interview loops.
