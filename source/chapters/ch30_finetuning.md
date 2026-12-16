---
title: Fine-Tuning Language Models
short: Fine-Tuning
subtitle: Embeddings, classifiers, instruction tuning, LoRA and preference alignment
quip: "Pretraining gives a model general knowledge. Fine-tuning teaches it your job. Preference tuning teaches it manners. Some of my colleagues skipped step three."
learn: Train and fine-tune embedding models with contrastive learning, SBERT and the right loss (softmax, cosine, multiple-negatives ranking) | Use augmented SBERT and TSDAE when labels are scarce | Fine-tune BERT for classification (full vs frozen layers), few-shot with SetFit, continued pretraining with MLM, and NER | Fine-tune generative models with SFT, adapters, LoRA and QLoRA (quantisation) | Do the memory maths for full fine-tuning, LoRA and QLoRA, derive LoRA step by step and quantise a block by hand | Evaluate generative models with metrics, benchmarks, leaderboards, LLM judges and human evaluation | Align models with reward models, RLHF (PPO) and DPO
mood: smirk
---

## When to fine-tune

Prompting (Chapter 31) and retrieval (Chapter 33) solve many problems without touching a model's weights. Fine-tuning becomes worthwhile when:

- you need **higher accuracy** on a specific task and have labelled data;
- you need a particular **format, style or behaviour** consistently (and don't want a huge prompt every time);
- you want a **smaller, cheaper, faster** model to match a large one on your task;
- your domain has **specialised language** that general models handle poorly.

This chapter follows Part III of Alammar and Grootendorst: embedding models, representation models for classification, and generative models.

## Creating and fine-tuning embedding models

### Contrastive learning

How do you train a model to put similar texts close together? Show it pairs: **positive** pairs (similar meaning) should get similar embeddings, **negative** pairs dissimilar ones. This is **contrastive learning**; it's how word2vec worked (Chapter 27) and how CLIP connects images and text (Chapter 35). The model learns *what makes things similar* by contrasting them with what doesn't.

@fig f30_contrastive | Contrastive learning pulls an anchor towards its positive example and pushes it away from negatives.

### Sentence-BERT

Plain BERT can compare two sentences only by feeding both into the model together (a cross-encoder; Chapter 32), which is accurate but needs a forward pass per pair: finding the most similar pair among 10,000 sentences takes about 50 million inferences. **Sentence-BERT (SBERT)** (Reimers and Gurevych, 2019) uses a **siamese** (bi-encoder) setup: the same BERT encodes each sentence independently, mean pooling gives one vector per sentence, and the network is trained so that those vectors are directly comparable with cosine similarity. Now embeddings can be precomputed and compared in milliseconds.

@fig f30_sbert | SBERT: two copies of one encoder (shared weights) produce embeddings u and v, trained with a pairwise loss.

### Generating contrastive examples

Natural Language Inference (NLI) datasets such as MNLI label sentence pairs as **entailment**, **neutral** or **contradiction**. Entailment pairs make good positives; contradictions make hard negatives. Other sources of pairs: question–answer pairs, title–body pairs, duplicate questions, paraphrases, query–clicked-document pairs.

### Loss functions

The book trains the same model on the same data with different losses and evaluates on the STS-B semantic-similarity benchmark (Pearson correlation between cosine similarities and human scores):

- **Softmax loss** (the original SBERT): classify the NLI label from $[\mathbf{u};\mathbf{v};|\mathbf{u}-\mathbf{v}|]$. Indirect, and the weakest.
- **Cosine similarity loss:** regress the cosine similarity of $(\mathbf{u},\mathbf{v})$ onto a similarity label (1 for entailment, 0 for contradiction).
- **Multiple Negatives Ranking (MNR) loss** (also called InfoNCE): for a batch of (anchor, positive) pairs, treat **every other positive in the batch as a negative** for each anchor. Compute the matrix of similarities and apply a softmax cross-entropy so each anchor picks out its own positive. Larger batches give more negatives and usually better embeddings; adding **hard negatives** (similar-looking but wrong) helps more.

@fig f30_mnr | Left: the in-batch similarity matrix used by MNR loss. Right: STS-B results reported in the book for the three losses, and for fine-tuning an already-pretrained sentence-transformer.

```python
from sentence_transformers import SentenceTransformer, losses
from sentence_transformers.trainer import SentenceTransformerTrainer
from sentence_transformers.training_args import SentenceTransformerTrainingArguments
model = SentenceTransformer("bert-base-uncased")              # or start from an embedding model
loss = losses.MultipleNegativesRankingLoss(model)
args = SentenceTransformerTrainingArguments(output_dir="mnrloss_embedding", num_train_epochs=1,
                                            per_device_train_batch_size=32, warmup_steps=100, fp16=True)
SentenceTransformerTrainer(model=model, args=args, train_dataset=anchor_positive_negative_ds,
                           loss=loss, evaluator=sts_evaluator).train()
```

Evaluate on held-out pairs (STS-B) and, more broadly, on the **MTEB** benchmark covering retrieval, clustering, classification, reranking and more.

### Fine-tuning with little data

- **Supervised fine-tuning** of an existing embedding model on your pairs is usually best (0.85 on STS-B in the book's run).
- **Augmented SBERT:** when you have only a small labelled ("gold") set, train a **cross-encoder** on it, use the cross-encoder to label many new sentence pairs ("silver" data), then train the bi-encoder on gold + silver. The book reaches about 0.71 using only a fraction of the gold data.
- **TSDAE** (Transformer-based Sequential Denoising Auto-Encoder) needs **no labels**: corrupt sentences by deleting words, and train an encoder–decoder in which the decoder must reconstruct the original sentence from the encoder's single sentence embedding. That forces the embedding to capture the meaning. Useful for **domain adaptation**: pretrain with TSDAE on in-domain text, then fine-tune on whatever labels you have (about 0.70 in the book without any labels).

## Fine-tuning representation models for classification

### Full fine-tuning vs freezing layers

In Chapter 31 we used frozen models. **Fine-tuning** BERT end to end for classification (add a classification head on the `[CLS]` token and train everything with cross-entropy and a small learning rate, around 2e-5) usually does better. The book's sentiment example reaches F1 0.85, beating the task-specific model's 0.80.

You can trade accuracy for speed and memory by **freezing** layers: train only the head (0.63, poor, since the frozen BERT features weren't tuned for this task), or freeze the first 10 encoder blocks and train the last two plus the head (0.80, close to full fine-tuning at a fraction of the cost). Lower layers capture general language features; higher layers are more task-specific.

@fig f30_bert_ft | Freezing lower layers and training upper ones, with the F1 scores reported in the book.

```python
from transformers import AutoModelForSequenceClassification, AutoTokenizer, Trainer, TrainingArguments
model = AutoModelForSequenceClassification.from_pretrained("bert-base-cased", num_labels=2)
for name, p in model.named_parameters():
    if not (name.startswith("classifier") or "encoder.layer.10" in name or "encoder.layer.11" in name):
        p.requires_grad = False                                 # freeze all but top 2 blocks + head
args = TrainingArguments("model", learning_rate=2e-5, per_device_train_batch_size=16,
                         num_train_epochs=1, weight_decay=0.01)
Trainer(model=model, args=args, train_dataset=tok_train, eval_dataset=tok_test,
        tokenizer=tokenizer, compute_metrics=compute_metrics).train()
```

### Few-shot classification with SetFit

**SetFit** (Tunstall et al., 2022) achieves strong accuracy from a handful of labels per class:

1. Generate sentence pairs from the few labelled examples: same class = positive, different class = negative.
2. Contrastively fine-tune a sentence-transformer on these pairs.
3. Train a simple classifier (logistic regression) on the fine-tuned embeddings.

With only **32 labelled reviews**, the book's SetFit model reaches F1 **0.85**, matching full fine-tuning on thousands. SetFit is fast and needs no prompts.

@fig f30_setfit | SetFit's three steps.

### Continued pretraining with masked language modelling

If your domain's language differs from the pretraining data (legal contracts, clinical notes, financial filings, movie reviews), first **continue pretraining** the model on unlabelled in-domain text with its original objective, **masked language modelling (MLM)**: randomly mask about 15% of tokens and train the model to predict them. Then fine-tune on your labelled task. This three-step recipe (pretrain → continue pretraining → fine-tune) often gives a notable boost; domain models such as BioBERT and FinBERT are built this way.

@fig f30_mlm | Masked language modelling: predict the hidden tokens from both sides of the context.

### Named-entity recognition

**NER** is **token classification**: label each token as part of a person, organisation, location, etc., typically with **BIO** tags (B-beginning, I-inside, O-outside). Two practical details: a word may be split into several subword tokens, so word-level labels must be **aligned** to tokens (label the first subword and ignore the rest with label −100, or propagate the label); and evaluation is done at the entity level (with `seqeval`), not token level.

@fig f30_ner | NER as token classification with BIO tags.

## Fine-tuning generative models

### The three training steps, again

Recall Chapter 30: **pretraining** (next-token prediction on huge corpora) produces a base model; **supervised fine-tuning (SFT)** on instruction–response data makes it follow instructions; **preference tuning** aligns it with what people prefer. Here we perform the last two.

### Supervised fine-tuning

**Fine-tuning** continues gradient training of a pretrained model's parameters on a smaller, task-specific dataset, usually with a much smaller learning rate than pretraining:

$$\theta' = \theta - \eta\sum_{(x,y)\in\mathcal{D}_{\text{task}}}\nabla_\theta\mathcal{L}_{\text{CE}}(x,y;\theta).$$

Unlike prompting (Chapter 31), the change persists: it applies to every future input without the examples having to sit in the prompt.

**Instruction tuning** is supervised fine-tuning (SFT) where the data are (instruction, desired response) pairs covering many different tasks. The loss is the ordinary next-token cross-entropy, but computed **only on the response tokens**; the prompt tokens are masked out of the loss:

$$\mathcal{L}_{\text{SFT}} = -\sum_{t\,\in\,\text{response}}\log p_\theta(x_t\mid x_{<t}).$$

The goal isn't one task but the general habit of "follow whatever instruction appears, however it's phrased", which is what turns a base model's raw autocomplete into an assistant. It's usually the first post-training stage, followed by preference tuning (below).

### Full fine-tuning and its memory bill

**Full fine-tuning** updates every parameter. With Adam, the standard LLM optimiser, every parameter also carries a first-moment estimate $m$ and a second-moment estimate $v$, plus (in mixed precision) an fp32 master copy. For $N$ parameters in the usual recipe (bf16 forward and backward, fp32 optimiser state), the memory before activations is

$$\underbrace{2N}_{\text{bf16 weights}} + \underbrace{2N}_{\text{bf16 gradients}} + \underbrace{4N}_{\text{fp32 master}} + \underbrace{4N}_{\text{Adam } m} + \underbrace{4N}_{\text{Adam } v} = \boxed{16N\ \text{bytes}}.$$

For a 7B model that's $16\times7\times10^9 = 112$ GB, more than one 80 GB A100 or H100 holds, before a single activation is stored. For 65B it's about 1,040 GB.

@fig fpeft_memory | Where full fine-tuning's 16 bytes per parameter go (left) and the total for a 65B model under full fine-tuning, LoRA and QLoRA (right).

### Why parameter-efficient fine-tuning?

**Parameter-efficient fine-tuning (PEFT)** trains only a small number $n\ll N$ of parameters (often under 1%), either a subset of the model or a few new ones, and **freezes** everything else (`requires_grad = False`: no gradient, no optimiser state, weights unchanged). The 12 bytes per parameter of master weights and Adam moments are then needed only for the $n$ trainable ones. Other wins:

- **Storage:** a full fine-tuned 7B copy is about 14 GB per task; a LoRA adapter is tens of megabytes, so one frozen base can serve many swappable adapters.
- **Less catastrophic forgetting:** frozen weights literally can't be overwritten by a small fine-tuning set, so the base model's general abilities are protected.
- **Faster iteration:** fewer gradients to compute and communicate.

PEFT methods differ in *where* the trainable parameters $\phi$ go:

- **Adapter layers** (Houlsby et al., 2019) insert small bottleneck networks *in series* after sub-layers, $\mathbf{h}\mapsto\mathbf{h} + \mathbf{W}_{\text{up}}\,\sigma(\mathbf{W}_{\text{down}}\mathbf{h})$. They add a little latency forever, because they're extra serial computation.
- **Prompt / prefix tuning** learns "virtual token" embeddings prepended to the input or to each layer's keys and values; the network itself is untouched.
- **LoRA** adds a low-rank update *in parallel* with an existing weight matrix, and can be merged back in after training: zero extra latency. That's a big reason it became the default.

@fig f30_peft | Full fine-tuning versus parameter-efficient methods.

### LoRA, step by step

**Low-rank matrices.** A matrix $\Delta\mathbf{W}\in\mathbb{R}^{d\times k}$ of rank $r$ can be written exactly as a product $\mathbf{B}\mathbf{A}$ with $\mathbf{B}\in\mathbb{R}^{d\times r}$ and $\mathbf{A}\in\mathbb{R}^{r\times k}$. That needs $r(d+k)$ numbers instead of $dk$. For $d = k = 4{,}096$ and $r = 8$: $65{,}536$ instead of about 16.8 million, a 256× saving.

@fig fpeft_lowrank | A rank-r update as the product of a tall, thin B and a short, wide A: r(d + k) numbers instead of d·k.

**The hypothesis.** Hu et al. (2021) argued that the change needed to adapt a pretrained model, $\Delta\mathbf{W} = \mathbf{W}_{\text{fine-tuned}} - \mathbf{W}_{\text{pretrained}}$, has a low **intrinsic rank**: although formally a full $d\times k$ matrix, it lives in or near a low-dimensional subspace. If so, we can learn it in factored form from the start.

**The LoRA equation.** For a frozen weight $\mathbf{W}_0\in\mathbb{R}^{d\times k}$, replace $\mathbf{h} = \mathbf{W}_0\mathbf{x}$ by

$$\boxed{\;\mathbf{h} = \mathbf{W}_0\mathbf{x} + \frac{\alpha}{r}\,\mathbf{B}\mathbf{A}\mathbf{x}\;}$$

Only $\mathbf{A}$ and $\mathbf{B}$ are trained. Two paths run in parallel and are added, which is what later lets them be merged.

@fig f30_lora | LoRA: a frozen weight matrix plus a trainable low-rank update.

- **Rank $r$** is the bottleneck width and the main hyperparameter: it sets the trainable count $r(d+k)$ and caps the rank (expressiveness) of the update. Surprisingly small values (4–64) recover most of full fine-tuning's quality on many tasks, which is the best evidence for the low-rank hypothesis.
- **Initialisation:** $\mathbf{A}$ gets small random values, $\mathbf{B} = \mathbf{0}$. So $\Delta\mathbf{W} = \frac{\alpha}{r}\mathbf{B}\mathbf{A} = \mathbf{0}$ at the start and training begins **exactly** at the pretrained model, with the adapter switched off until gradient steps move $\mathbf{B}$. (If both were random, the model would start from a randomly perturbed version of itself.)
- **Scaling $\alpha/r$:** $\mathbf{B}\mathbf{A}$ is a sum of $r$ rank-one terms, so its typical size tends to grow with $r$; dividing by $r$ roughly cancels that, so a learning rate tuned at one rank transfers to another. A common convention fixes the ratio (e.g. $\alpha = 2r$) and only sweeps $r$.
- **Gradients:** with $s = \alpha/r$ and $\mathbf{g} = \partial\mathcal{L}/\partial\mathbf{h}$,
$$\frac{\partial\mathcal{L}}{\partial\mathbf{B}} = s\,\mathbf{g}\,(\mathbf{A}\mathbf{x})^\top\in\mathbb{R}^{d\times r},\qquad \frac{\partial\mathcal{L}}{\partial\mathbf{A}} = s\,\mathbf{B}^\top\mathbf{g}\,\mathbf{x}^\top\in\mathbb{R}^{r\times k}.$$
Both are small, so Adam needs moment buffers of size $r(d+k)$, not $dk$.
- **Merging:** after training compute $\mathbf{W}_{\text{merged}} = \mathbf{W}_0 + \frac{\alpha}{r}\mathbf{B}\mathbf{A}$ once. Inference is one ordinary matrix multiply: exactly the original model's cost.

!!! example "A complete LoRA forward pass by hand"
    Frozen $\mathbf{W}_0\in\mathbb{R}^{4\times4}$ with rows (1, 0, 0.5, 0), (0, 1, 0, 0.5), (0.5, 0, 1, 0), (0, 0.5, 0, 1). Rank $r = 1$, $\alpha = 2$, so $s = 2$. After some training: $\mathbf{A} = (0.10, -0.20, 0.05, 0.30)$ (one row) and $\mathbf{B} = (0.40, 0.10, -0.30, 0.20)^\top$ (one column).

    1. $\mathbf{B}\mathbf{A}$ is an outer product; its first row is $0.40\times\mathbf{A} = (0.040, -0.080, 0.020, 0.120)$, and so on.
    2. $\Delta\mathbf{W} = 2\,\mathbf{B}\mathbf{A}$.
    3. For $\mathbf{x} = (1, 0, 1, 0)^\top$: $\mathbf{W}_0\mathbf{x} = (1.5, 0, 1.5, 0)$ and $\Delta\mathbf{W}\mathbf{x} = (0.120, 0.030, -0.090, 0.060)$, so $\mathbf{h} = (1.620, 0.030, 1.410, 0.060)$.

    Trainable parameters: $4 + 4 = 8$ against the frozen 16. The saving looks small at this size; it grows with $d$ and $k$ because $r(d+k)$ grows linearly while $dk$ grows quadratically.

!!! example "LoRA on a 7B model"
    A Llama-style 7B model: 32 layers, $d_{\text{model}} = 4{,}096$. Put rank-8 adapters on the four attention projections ($\mathbf{W}_Q,\mathbf{W}_K,\mathbf{W}_V,\mathbf{W}_O$, each $4{,}096\times4{,}096$):

    - per matrix $8\times(4{,}096+4{,}096) = 65{,}536$; per layer $\times4 = 262{,}144$; whole model $\times32 = 8{,}388{,}608$;
    - that's $8.39\text{M}/7\text{B} \approx$ **0.12%** of the model;
    - optimiser state at 12 bytes each is about **100 MB**, next to the 14 GB needed just to hold the frozen bf16 base.

    The lesson: LoRA makes *training* cheap but doesn't shrink the cost of *holding* the base model. That's QLoRA's job.

### QLoRA, step by step

QLoRA (Dettmers et al., 2023) keeps the LoRA equation exactly as it is and additionally stores the frozen $\mathbf{W}_0$ in **4 bits**. The base weights never receive a gradient, so they don't need full precision; only $\mathbf{A}$, $\mathbf{B}$ and the activations flowing through them stay in 16 bits.

**4-bit quantisation.** Quantisation maps high-precision numbers onto a few discrete levels, plus a little metadata to map them back. The simplest scheme, **absmax**, scales a block of values $\mathbf{X}$ by its largest magnitude:

$$c = \frac{2^{b-1}-1}{\max_i|x_i|},\qquad \mathbf{X}_{\text{quant}} = \operatorname{round}(c\,\mathbf{X}),\qquad \mathbf{X}_{\text{dequant}} = \mathbf{X}_{\text{quant}}/c.$$

With $b = 4$ bits there are only 16 levels, versus 65,536 for fp16: about 4× smaller than fp16 and 8× smaller than fp32.

!!! example "Absmax on one block"
    $\mathbf{X} = (0.9, -0.3, 0.05, -0.8, 0.2)$, $b = 4$: $\max|x_i| = 0.9$ and $2^{3}-1 = 7$, so $c = 7/0.9 = 7.778$.

    - $c\mathbf{X} = (7.0, -2.33, 0.39, -6.22, 1.56)$ rounds to $(7, -2, 0, -6, 2)$;
    - dequantised: $(0.900, -0.257, 0.000, -0.771, 0.257)$.

    The largest value survives exactly (it set the scale), but **0.05 collapses to 0**, and −0.3 becomes −0.257, a 14% error. Small values are where most weights live, so this is exactly the wrong place to be sloppy.

@fig fpeft_absmax | Absmax quantisation of the block above: each value snaps to the nearest of the evenly spaced 4-bit levels. Small values suffer most.

**NF4 (4-bit NormalFloat).** Pretrained weights are roughly zero-centred and Gaussian. Evenly spaced levels waste resolution on the nearly empty tails and under-resolve the crowded middle. NF4 instead puts its 16 levels at **quantiles of the standard normal distribution**, roughly $q_i = Q_{\mathcal{N}(0,1)}(i/16)$, so every bin holds an equal share of the probability mass: dense near zero, sparse in the tails. For truly Gaussian data that's the information-theoretically sensible choice. (The real NF4 builds the negative and positive halves separately so that 0 is represented exactly.)

@fig fpeft_nf4 | NF4's 16 levels (red) bunch up near zero where most weights are; uniform 4-bit levels (blue) are evenly spaced and waste resolution in the tails.

**Why blocks, not one scale for everything.** Absmax's scale is set by the single largest value in whatever set it's computed over. One outlier anywhere in a tensor would crush every other value towards zero. Quantising in small **blocks** (64 values in QLoRA, each with its own scale) confines an outlier's damage to its own block.

@fig fpeft_blockwise | One outlier, two strategies. With a single scale for the whole tensor, the outlier squashes everything else onto a few levels; with one scale per block, only its own block suffers.

**Double quantisation.** Per-block scales aren't free: one 32-bit constant per 64 values is $32/64 = 0.5$ bits per parameter. QLoRA **quantises the constants too**, to 8 bits with a second-level scale per 256 constants:

$$\frac{8}{64} + \frac{32}{64\times256} \approx 0.125 + 0.002 = 0.127\ \text{bits per parameter},$$

saving about 0.373 bits per parameter. For a 65B model that's $65\times10^9\times0.373 \approx 2.4\times10^{10}$ bits $\approx$ **3 GB**, just by compressing bookkeeping.

**Paged optimisers.** Even with all that, training has rare memory spikes (gradient checkpointing's recomputation, an unusually long sequence). Paged optimisers use NVIDIA unified memory to move optimiser state to CPU RAM automatically when the GPU runs out, the way an operating system pages memory to disk: a brief slowdown instead of an out-of-memory crash.

**The full QLoRA forward pass:**

$$\mathbf{h} = \operatorname{dequant}_{\text{NF4}}\big(\mathbf{W}_0^{\text{4-bit}}\big)\,\mathbf{x} + \frac{\alpha}{r}\mathbf{B}\mathbf{A}\mathbf{x},$$

where $\mathbf{W}_0$ is stored in NF4 with doubly quantised block constants and dequantised to bf16 **on the fly, one layer at a time**, just for the matrix multiply; it's never held in bf16 for the whole model at once.

@fig f30_quant | Left: 4-bit quantisation snaps each weight to one of 16 levels. Right: memory for a 7B-parameter model's weights at different precisions.

### Full fine-tuning vs LoRA vs QLoRA

The three methods differ along two **independent** axes: how many parameters are trainable ($N$ or $n$), and how the frozen ones are stored (bf16 or 4-bit). The memory formulas (ignoring activations) show both:

$$\text{Full FT: } 16N,\qquad \text{LoRA: } 2N + 16n,\qquad \text{QLoRA: } \approx 0.55N + 16n,$$

where $16n$ covers the trainable parameters' weights, gradients and Adam state, and 0.55 bytes per frozen parameter is 4 bits plus quantisation overhead.

!!! example "A 65B model, three ways"
    $N = 65\times10^9$; adapters with $r = 64$ on attention and MLP projections give roughly $n\approx0.5\times10^9$ trainable parameters (0.77%), as in the QLoRA paper.

    | Method | Trainable | Memory | vs full FT |
    |---|---|---|---|
    | Full fine-tuning | 65 B (100%) | $16N \approx$ **1,040 GB** | 1× |
    | LoRA (bf16 base) | 0.5 B (0.77%) | $130 + 8 \approx$ **138 GB** | 7.5× smaller |
    | QLoRA (NF4 base) | 0.5 B (0.77%) | $35.75 + 8 \approx$ **44 GB** | 23.7× smaller |

    That's the arithmetic behind the QLoRA paper's headline: fine-tuning a 65B model on a single 48 GB GPU. The two savings **compound**: LoRA shrinks the optimiser term by about two orders of magnitude, and 4-bit storage shrinks the frozen-weight term by about 4× on top.

| | LoRA | QLoRA |
|---|---|---|
| Frozen base $\mathbf{W}_0$ | bf16 / fp16 | 4-bit NF4, doubly quantised |
| Trainable $\mathbf{A},\mathbf{B}$ | bf16 | bf16 (identical) |
| Forward pass | $\mathbf{W}_0\mathbf{x}+\frac{\alpha}{r}\mathbf{B}\mathbf{A}\mathbf{x}$ | same, with an on-the-fly dequantise per layer |
| Extra compute | none | dequantisation overhead |
| Base-model memory | ~2 bytes/param | ~0.5–0.6 bytes/param |
| Use when | the base fits in GPU memory in 16 bits | it doesn't |

QLoRA is not a different adaptation method: it's **LoRA plus a compression scheme for the frozen weights**. Everything about rank, scaling, initialisation and gradients is the same.

### Instruction tuning in practice

1. **Template the data** with the model's chat format, so the fine-tuned model learns where user and assistant turns begin and end. The loss is often computed only on the assistant's tokens.
2. **Load the model quantised** (`BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=torch.bfloat16)`).
3. **Configure LoRA:** rank `r` (e.g. 64), `lora_alpha` (scaling, often 2r or 32), dropout, and **target modules** (all attention and MLP projections usually work best).
4. **Train** with a small learning rate (around 2e-4 for LoRA), cosine schedule with warm-up, paged 8-bit AdamW, gradient accumulation, and a handful of epochs at most.
5. **Merge** the adapter into the base weights for deployment (or keep adapters separate to serve many tasks from one base).

@fig f30_template | An instruction example formatted with a chat template.

```python
from peft import LoraConfig, prepare_model_for_kbit_training, get_peft_model
from trl import SFTTrainer, SFTConfig
peft_config = LoraConfig(r=64, lora_alpha=32, lora_dropout=0.1, bias="none", task_type="CAUSAL_LM",
                         target_modules=["k_proj", "gate_proj", "v_proj", "up_proj",
                                         "q_proj", "o_proj", "down_proj"])
model = get_peft_model(prepare_model_for_kbit_training(model), peft_config)
trainer = SFTTrainer(model=model, train_dataset=chat_formatted_ds, peft_config=peft_config,
                     args=SFTConfig(output_dir="./results", per_device_train_batch_size=2,
                                    gradient_accumulation_steps=4, optim="paged_adamw_32bit",
                                    learning_rate=2e-4, lr_scheduler_type="cosine",
                                    num_train_epochs=1, fp16=True, gradient_checkpointing=True))
trainer.train()
merged = trainer.model.merge_and_unload()
```

## Evaluating generative models

Evaluating open-ended text is hard: there are many good answers. A toolbox, from cheap to expensive:

- **Word-level metrics:** **perplexity** (how surprised the model is by reference text; lower is better; measures fluency, not usefulness); **BLEU** and **ROUGE** (n-gram overlap with reference outputs, common in translation and summarisation); **BERTScore** (similarity of contextual embeddings). They correlate weakly with human judgements for open-ended tasks.
- **Benchmarks:** standardised tests such as **MMLU** (multitask knowledge), **GSM8k** (grade-school maths), **HumanEval** (code), **HellaSwag** (commonsense), **TruthfulQA** (resisting common misconceptions), **GLUE/SuperGLUE** (language understanding). Beware **data contamination** (benchmark questions leaking into training data) and overfitting to benchmarks.
- **Leaderboards** aggregate many benchmarks (e.g. the Open LLM Leaderboard).
- **Automated evaluation with LLM-as-a-judge:** a strong model grades outputs against a rubric or chooses the better of two answers. Scalable; judges have biases (position, length, self-preference), so randomise order and validate against humans.
- **Human evaluation:** the gold standard. The **Chatbot Arena** collects pairwise votes from users on anonymous models and computes **Elo** ratings. Ultimately, evaluate on *your* use case with *your* users ("Goodhart's law": when a measure becomes a target, it ceases to be a good measure).

@fig f30_eval | Approaches to evaluating generative models.

## Preference tuning and alignment

SFT teaches a model *what* answers look like; **preference tuning** teaches it *which* answers people prefer: more helpful, more honest, safer, better formatted.

### Reward models

Collect **preference data**: for a prompt, generate two (or more) answers and have humans (or a strong LLM) pick the better one. Train a **reward model**, usually a copy of the LLM with a scalar output head, to score answers so that preferred answers score higher. The standard **Bradley–Terry** loss is

$$\mathcal{L} = -\log\sigma\left(r(x, y_{\text{chosen}}) - r(x, y_{\text{rejected}})\right).$$

Some systems train separate reward models for helpfulness and safety (Llama 2 did this).

### RLHF with PPO

**Reinforcement Learning from Human Feedback** then fine-tunes the LLM (the **policy**) to generate answers that the reward model scores highly, using the **PPO** (Proximal Policy Optimisation) algorithm from reinforcement learning (Chapter 36). A **KL-divergence penalty** keeps the policy close to the SFT model, so it doesn't drift into gibberish that happens to fool the reward model (**reward hacking**). RLHF was central to InstructGPT and ChatGPT. It's powerful but complex: four models in memory (policy, reference, reward, value), sensitive hyperparameters, unstable training.

@fig f30_rlhf | The RLHF pipeline.

### Direct Preference Optimisation (DPO)

**DPO** (Rafailov et al., 2023) shows that the RLHF objective can be optimised **directly on the preference pairs**, with no separate reward model and no RL loop. The policy is trained so that, relative to a frozen reference model, it increases the log-probability of chosen answers and decreases that of rejected ones:

$$\mathcal{L}_{\text{DPO}} = -\log\sigma\!\left(\beta\left[\log\frac{\pi_\theta(y_c\mid x)}{\pi_{\text{ref}}(y_c\mid x)} - \log\frac{\pi_\theta(y_r\mid x)}{\pi_{\text{ref}}(y_r\mid x)}\right]\right).$$

It's simple, stable and cheap, and with LoRA/QLoRA it runs on a single GPU; the book DPO-tunes its SFT TinyLlama this way using the `trl` library's `DPOTrainer`. Variants such as **ORPO** merge SFT and preference tuning in one step, and **KTO** needs only thumbs-up/down labels instead of pairs.

@fig f30_dpo | DPO trains directly on preference pairs.

```python
from trl import DPOConfig, DPOTrainer
dpo_trainer = DPOTrainer(model=sft_model_with_lora, ref_model=None, args=DPOConfig(
                             output_dir="./dpo", beta=0.1, learning_rate=1e-5,
                             per_device_train_batch_size=2, gradient_accumulation_steps=4,
                             max_steps=200, warmup_ratio=0.1),
                         train_dataset=prompt_chosen_rejected_ds, tokenizer=tokenizer,
                         peft_config=peft_config)
dpo_trainer.train()
```

!!! intuition "A decision guide"
    Try prompting first, then RAG for knowledge, then fine-tuning for behaviour and format. For classification with some labels: SetFit or embeddings + classifier; with lots of labels: full fine-tuning of an encoder. For generation: QLoRA SFT on high-quality instruction data (a few thousand excellent examples beat a million noisy ones), then DPO if you have preference data.

!!! fun "Fine-tuning gone wrong"
    A team fine-tuned their support bot on old customer-service transcripts. It learned to answer every question perfectly, and then to end every reply with "Please hold" and play no music. Data quality *is* model behaviour.

!!! summary
    - **Embedding models** learn with **contrastive** pairs; **SBERT** bi-encoders make embeddings comparable; **MNR loss** with in-batch (and hard) negatives works best; **Augmented SBERT** and **TSDAE** help with little or no labelled data.
    - **Classification:** full fine-tuning of BERT; freezing lower layers trades a little accuracy for speed; **SetFit** gives strong few-shot results; **continued MLM pretraining** adapts to a domain; **NER** is token classification with BIO tags and label alignment.
    - **Generative SFT:** loss only on response tokens. Full fine-tuning with Adam costs **16N bytes** (112 GB for 7B). **PEFT** freezes the base and trains $n\ll N$ parameters: adapters (serial), prefix tuning, or **LoRA**: $\mathbf{h} = \mathbf{W}_0\mathbf{x}+\frac{\alpha}{r}\mathbf{B}\mathbf{A}\mathbf{x}$, $r(d+k)$ parameters, $\mathbf{B}=\mathbf{0}$ at start, $\alpha/r$ keeps scale stable across ranks, mergeable into $\mathbf{W}_0$ for zero-latency inference.
    - **QLoRA** = LoRA + a 4-bit frozen base: **NF4** levels at normal quantiles, **block-wise** scales against outliers, **double quantisation** of the scales (0.5 → 0.127 bits/param), **paged optimisers**. Memory: full $16N$, LoRA $2N+16n$, QLoRA $\approx0.55N+16n$ (65B: 1,040 → 138 → 44 GB).
    - **Evaluation:** perplexity, BLEU/ROUGE/BERTScore, benchmarks (MMLU, GSM8k, HumanEval…), leaderboards, **LLM-as-a-judge**, human evaluation (Chatbot Arena, Elo).
    - **Alignment:** reward models (Bradley–Terry), **RLHF with PPO** and a KL penalty, or **DPO** directly on preference pairs.

!!! check
    1. Why does MNR loss benefit from larger batch sizes? <span class="ans">Answer: every other example in the batch serves as a negative, so larger batches give more (and harder) negatives.</span>
    2. How many trainable parameters does LoRA with r = 16 add to one 4096×4096 matrix? <span class="ans">Answer: 2 × 4096 × 16 = 131,072.</span>
    3. What makes QLoRA memory-efficient? <span class="ans">Answer: the frozen base model is stored in 4-bit NF4, only small LoRA adapters are trained, plus double quantisation and paged optimisers.</span>
    4. Why does LoRA initialise B to zero rather than making both A and B random? <span class="ans">Answer: so ΔW = (α/r)BA = 0 at the start and training begins exactly at the pretrained model's behaviour.</span>
    5. Quantise (0.6, −0.15, 0.3) with 4-bit absmax. What comes back after dequantising? <span class="ans">Answer: c = 7/0.6 = 11.67; round(7, −1.75, 3.5) = (7, −2, 4) (3.5 rounds to 4); dequantised (0.6, −0.171, 0.343).</span>
    6. Estimate the training memory for a 13B model with full fine-tuning and with QLoRA (n = 0.1B). <span class="ans">Answer: full 16 × 13 = 208 GB; QLoRA ≈ 0.55 × 13 + 16 × 0.1 = 7.15 + 1.6 ≈ 8.8 GB (plus activations).</span>
    7. Why does RLHF include a KL penalty? <span class="ans">Answer: to keep the policy close to the SFT model and prevent reward hacking / degenerate text.</span>
    8. What does DPO remove from the RLHF pipeline? <span class="ans">Answer: the separate reward model and the reinforcement-learning (PPO) loop.</span>

!!! interview
    - *"Explain LoRA."* Low-rank decomposition of weight updates ($\Delta\mathbf{W}=\mathbf{B}\mathbf{A}$, rank $r$); $r(d+k)$ trainable parameters; B = 0 initialisation; α/r scaling; frozen base; mergeable, so no inference latency.
    - *"Walk me through the memory of fine-tuning a 7B model."* 16N for full FT (weights 2, grads 2, master 4, Adam m 4, v 4) = 112 GB; LoRA keeps the 14 GB bf16 base plus ~100 MB of adapter state; QLoRA stores the base in NF4 (~4 GB) plus adapters.
    - *"What do NF4, double quantisation and paged optimisers each solve?"* Level placement matched to Gaussian weights; the overhead of per-block scales; transient memory spikes.
    - *"When would you fine-tune vs use RAG?"* RAG for knowledge that changes or must be cited; fine-tuning for behaviour, format, style, specialised tasks or smaller models; often both.
    - *"How are chat models aligned?"* SFT on demonstrations, then RLHF (reward model + PPO) or DPO on preference data.
    - *"How do you evaluate an LLM for your use case?"* Task-specific test set, automatic metrics where valid, LLM-as-judge with rubrics, human review, online A/B tests.

!!! source
    Based on Alammar & Grootendorst Chapter 10 (embedding models, contrastive learning, SBERT, generating contrastive examples from NLI, training and evaluating embedding models, loss functions, supervised fine-tuning, Augmented SBERT, TSDAE and domain adaptation), Chapter 11 (fine-tuning BERT, freezing layers, SetFit few-shot classification, continued pretraining with MLM, named-entity recognition) and Chapter 12 (the three training steps, full fine-tuning, PEFT with adapters and LoRA, model quantisation and QLoRA, instruction tuning with templated data, evaluating generative models, preference tuning with reward models, RLHF and DPO); and Géron's published 2nd edition, Chapter 11 (reusing pretrained layers). The detailed treatment of fine-tuning memory, PEFT, LoRA (equation, rank, initialisation, scaling, gradients, merging, the worked examples) and QLoRA (absmax, NF4, block-wise and double quantisation, paged optimisers, the 65B comparison) follows the author's typed notes on LoRA and QLoRA, which build on Hu et al. (2021) and Dettmers et al. (2023).
