---
title: Fine-Tuning Language Models
short: Fine-Tuning
subtitle: Embeddings, classifiers, instruction tuning, LoRA and preference alignment
quip: "Pretraining gives a model general knowledge. Fine-tuning teaches it your job. Preference tuning teaches it manners. Some of my colleagues skipped step three."
learn: Train and fine-tune embedding models with contrastive learning, SBERT and the right loss (softmax, cosine, multiple-negatives ranking) | Use augmented SBERT and TSDAE when labels are scarce | Fine-tune BERT for classification (full vs frozen layers), few-shot with SetFit, continued pretraining with MLM, and NER | Fine-tune generative models with SFT, adapters, LoRA and QLoRA (quantisation) | Evaluate generative models with metrics, benchmarks, leaderboards, LLM judges and human evaluation | Align models with reward models, RLHF (PPO) and DPO
mood: smirk
---

## When to fine-tune

Prompting (Chapter 28) and retrieval (Chapter 29) solve many problems without touching a model's weights. Fine-tuning becomes worthwhile when:

- you need **higher accuracy** on a specific task and have labelled data;
- you need a particular **format, style or behaviour** consistently (and don't want a huge prompt every time);
- you want a **smaller, cheaper, faster** model to match a large one on your task;
- your domain has **specialised language** that general models handle poorly.

This chapter follows Part III of Alammar and Grootendorst: embedding models, representation models for classification, and generative models.

## Creating and fine-tuning embedding models

### Contrastive learning

How do you train a model to put similar texts close together? Show it pairs: **positive** pairs (similar meaning) should get similar embeddings, **negative** pairs dissimilar ones. This is **contrastive learning**; it's how word2vec worked (Chapter 26) and how CLIP connects images and text (Chapter 31). The model learns *what makes things similar* by contrasting them with what doesn't.

@fig f30_contrastive | Contrastive learning pulls an anchor towards its positive example and pushes it away from negatives.

### Sentence-BERT

Plain BERT can compare two sentences only by feeding both into the model together (a cross-encoder; Chapter 29), which is accurate but needs a forward pass per pair: finding the most similar pair among 10,000 sentences takes about 50 million inferences. **Sentence-BERT (SBERT)** (Reimers and Gurevych, 2019) uses a **siamese** (bi-encoder) setup: the same BERT encodes each sentence independently, mean pooling gives one vector per sentence, and the network is trained so that those vectors are directly comparable with cosine similarity. Now embeddings can be precomputed and compared in milliseconds.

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

In Chapter 28 we used frozen models. **Fine-tuning** BERT end to end for classification (add a classification head on the `[CLS]` token and train everything with cross-entropy and a small learning rate, around 2e-5) usually does better. The book's sentiment example reaches F1 0.85, beating the task-specific model's 0.80.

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

Recall Chapter 27: **pretraining** (next-token prediction on huge corpora) produces a base model; **supervised fine-tuning (SFT)** on instruction–response data makes it follow instructions; **preference tuning** aligns it with what people prefer. Here we perform the last two.

### Supervised fine-tuning

**Full fine-tuning** updates every parameter, like pretraining but on a small, curated, labelled dataset. It's the most expressive option but very expensive: with Adam you need memory for weights, gradients and two optimiser moments, roughly 16 bytes per parameter in mixed precision, so well over 100 GB for a 7B model, plus activations.

**Parameter-efficient fine-tuning (PEFT)** updates only a small number of (new) parameters while the original weights stay frozen:

- **Adapters** (Houlsby et al., 2019) insert small bottleneck modules inside each transformer block; only they are trained. Different adapters can be swapped in for different tasks.
- **LoRA** (Low-Rank Adaptation, Hu et al., 2021) is the most popular. Fine-tuning updates $\Delta\mathbf{W}$ to a large weight matrix tend to have low "intrinsic rank", so LoRA represents the update as the product of two thin matrices, $\Delta\mathbf{W} = \mathbf{B}\mathbf{A}$, with $\mathbf{B}\in\mathbb{R}^{d\times r}$, $\mathbf{A}\in\mathbb{R}^{r\times d}$ and rank $r$ of 8–64. The layer computes $\mathbf{W}\mathbf{x} + \frac{\alpha}{r}\mathbf{B}\mathbf{A}\mathbf{x}$. $\mathbf{B}$ starts at zero so training begins from the original model. For a 4096×4096 matrix and $r=8$ that's 65,536 trainable parameters instead of 16.8 million. After training, the update can be **merged** into $\mathbf{W}$, so inference costs nothing extra.

@fig f30_peft | Full fine-tuning versus parameter-efficient methods.

@fig f30_lora | LoRA: a frozen weight matrix plus a trainable low-rank update.

### Quantisation and QLoRA

**Quantisation** stores weights with fewer bits. A float32 weight takes 4 bytes; bfloat16 takes 2; int8 one; 4-bit half a byte. Fewer bits mean fewer representable values, so you map the original values to the nearest available level. Since neural-network weights are roughly normally distributed, **4-bit NormalFloat (NF4)** places its 16 levels at the quantiles of a normal distribution, wasting fewer levels on the rare extreme values. Blockwise scaling (one scale per block of 64 weights) limits the damage from outliers.

@fig f30_quant | Left: 4-bit quantisation snaps each weight to one of 16 levels. Right: memory for a 7B-parameter model's weights at different precisions.

**QLoRA** (Dettmers et al., 2023) combines the two: load the base model in **4-bit NF4** (frozen), add LoRA adapters in 16-bit, and backpropagate through the quantised model into the adapters. With **double quantisation** (quantising the quantisation constants) and **paged optimisers** (spilling optimiser state to CPU memory on spikes), a 7B model can be fine-tuned on a single consumer GPU, and the book does exactly this on a free Colab T4 with TinyLlama.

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

**Reinforcement Learning from Human Feedback** then fine-tunes the LLM (the **policy**) to generate answers that the reward model scores highly, using the **PPO** (Proximal Policy Optimisation) algorithm from reinforcement learning (Chapter 32). A **KL-divergence penalty** keeps the policy close to the SFT model, so it doesn't drift into gibberish that happens to fool the reward model (**reward hacking**). RLHF was central to InstructGPT and ChatGPT. It's powerful but complex: four models in memory (policy, reference, reward, value), sensitive hyperparameters, unstable training.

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
    - **Generative SFT:** full fine-tuning is costly; **PEFT** with adapters or **LoRA** (low-rank updates, mergeable); **quantisation** (INT8, **NF4**) and **QLoRA** fit training on one GPU; use chat templates.
    - **Evaluation:** perplexity, BLEU/ROUGE/BERTScore, benchmarks (MMLU, GSM8k, HumanEval…), leaderboards, **LLM-as-a-judge**, human evaluation (Chatbot Arena, Elo).
    - **Alignment:** reward models (Bradley–Terry), **RLHF with PPO** and a KL penalty, or **DPO** directly on preference pairs.

!!! check
    1. Why does MNR loss benefit from larger batch sizes? <span class="ans">Answer: every other example in the batch serves as a negative, so larger batches give more (and harder) negatives.</span>
    2. How many trainable parameters does LoRA with r = 16 add to one 4096×4096 matrix? <span class="ans">Answer: 2 × 4096 × 16 = 131,072.</span>
    3. What makes QLoRA memory-efficient? <span class="ans">Answer: the frozen base model is stored in 4-bit NF4, only small LoRA adapters are trained, plus double quantisation and paged optimisers.</span>
    4. Why does RLHF include a KL penalty? <span class="ans">Answer: to keep the policy close to the SFT model and prevent reward hacking / degenerate text.</span>
    5. What does DPO remove from the RLHF pipeline? <span class="ans">Answer: the separate reward model and the reinforcement-learning (PPO) loop.</span>

!!! interview
    - *"Explain LoRA."* Low-rank decomposition of weight updates; few trainable parameters; frozen base; mergeable.
    - *"When would you fine-tune vs use RAG?"* RAG for knowledge that changes or must be cited; fine-tuning for behaviour, format, style, specialised tasks or smaller models; often both.
    - *"How are chat models aligned?"* SFT on demonstrations, then RLHF (reward model + PPO) or DPO on preference data.
    - *"How do you evaluate an LLM for your use case?"* Task-specific test set, automatic metrics where valid, LLM-as-judge with rubrics, human review, online A/B tests.

!!! source
    Based on Alammar & Grootendorst Chapter 10 (embedding models, contrastive learning, SBERT, generating contrastive examples from NLI, training and evaluating embedding models, loss functions, supervised fine-tuning, Augmented SBERT, TSDAE and domain adaptation), Chapter 11 (fine-tuning BERT, freezing layers, SetFit few-shot classification, continued pretraining with MLM, named-entity recognition) and Chapter 12 (the three training steps, full fine-tuning, PEFT with adapters and LoRA, model quantisation and QLoRA, instruction tuning with templated data, evaluating generative models, preference tuning with reward models, RLHF and DPO); and Géron's published 2nd edition, Chapter 11 (reusing pretrained layers).
