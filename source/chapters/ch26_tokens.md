---
title: Tokens and Embeddings
short: Tokens and Embeddings
subtitle: How text becomes numbers that mean something
quip: "Before a language model can read 'unbelievable', it chops it into 'un', 'believ' and 'able'. It's not being rude; it's being efficient."
learn: Explain why models need tokenisation and compare word, subword, character and byte tokens | Describe BPE, WordPiece and SentencePiece and how tokenizers differ in practice | Explain token embeddings and the embedding matrix of an LLM | Train and use word2vec (skip-gram, CBOW, negative sampling) and understand analogies | Contrast static and contextual embeddings and build sentence embeddings | Use embeddings for similarity search and recommendation
mood: smirk
---

## From text to numbers

Every model in this book eats numbers. Text has to be converted, and *how* we do it shapes everything a language model can learn. This chapter covers the two steps that every language model starts with: **tokenisation** (splitting text into units and giving each an ID) and **embedding** (mapping each ID to a vector that captures meaning).

### The bag-of-words baseline

The simplest representation (Chapter 6) counts words: each document becomes a vector with one entry per vocabulary word. It's fast and surprisingly strong for spam filtering and topic classification, but it ignores word order ("dog bites man" = "man bites dog"), treats every word as unrelated to every other ("cat" is as far from "kitten" as from "carburettor"), and produces huge sparse vectors. Language AI progressed by fixing these flaws: dense **embeddings** capture similarity, and **attention** captures context and order.

## Tokenisation

A **tokenizer** splits text into **tokens** and maps each to an integer ID from a fixed **vocabulary**. A language model reads and writes token IDs, never raw characters.

```python
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("gpt2")
ids = tok("Have the bards who preceded me left any theme unsung?").input_ids
[tok.decode(i) for i in ids]   # ['Have', ' the', ' b', 'ards', ' who', ' preced', 'ed', ' me', ...]
```

### Choosing the unit

@fig f26_tokenizers | One sentence, four tokenisation schemes.

- **Word tokens:** natural, but the vocabulary must be enormous, and any word not in it (a new name, a typo, "chatbots") becomes an unknown `[UNK]` token. "apology", "apologise" and "apologetic" share nothing.
- **Character tokens:** tiny vocabulary, never unknown, but sequences become very long, and the model must learn spelling before meaning.
- **Subword tokens:** the standard compromise. Common words are single tokens; rare words are split into meaningful pieces ("un" + "believ" + "able"). Any word can be represented, and pieces are shared across related words.
- **Byte tokens:** break text into the raw UTF-8 bytes (256 possible values), so *anything*, including emoji and every script, is representable. Modern tokenizers such as GPT-2's are *byte-level BPE*: subwords built on top of bytes, so there's never an unknown token.

### How subword vocabularies are learned

**Byte-Pair Encoding (BPE)**, used by GPT models, starts from characters (or bytes) and repeatedly **merges the most frequent adjacent pair** in the training corpus into a new token, until the vocabulary reaches its target size. Frequent words end up as single tokens; rare words stay split.

@fig f26_bpe | BPE learns merges from frequency: l+o → lo, lo+w → low, e+r → er, …

- **WordPiece** (BERT) is similar but chooses merges that most increase the likelihood of the training data; word-internal pieces are marked with `##`.
- **SentencePiece** (T5, Llama 1–2, many multilingual models) treats the input as a raw stream, including spaces (shown as `▁`), so it works for languages without spaces between words; it supports BPE and the **Unigram** method, which starts from a large vocabulary and prunes the tokens whose removal hurts likelihood least.

### What makes tokenizers differ

Alammar and Grootendorst compare tokenizers from BERT (2018) to GPT-4 and StarCoder on a test string containing capitalisation, emoji, Chinese, Python code with tabs, and arithmetic. Their observations:

- **Case:** BERT-uncased lowercases everything; newer tokenizers keep case (and may need separate tokens for "CAPITAL", "CAP" + "ITAL"…).
- **Unknown characters:** older word-piece tokenizers produce `[UNK]` for emoji and some scripts; byte-level tokenizers never do.
- **Whitespace and code:** code models need tokens for runs of spaces and tabs (indentation is meaningful in Python) and common keywords. GPT-2 used one token per space; GPT-4's tokenizer has tokens for long whitespace runs, which makes code far cheaper to process.
- **Numbers:** some tokenizers split digits individually (helping arithmetic); others merge them arbitrarily ("600" might be one token, "601" two), which partly explains why LLMs historically struggled with arithmetic.
- **Special tokens:** `[CLS]`, `[SEP]`, `[MASK]`, `[PAD]` in BERT; `<|endoftext|>` in GPT; chat models add tokens for roles (`<|user|>`, `<|assistant|>`), tool calls and fill-in-the-middle.
- **Vocabulary size:** about 30,000 for BERT, 50,257 for GPT-2, about 100,000 for GPT-4, 128,000+ for Llama 3, 250,000 for some multilingual models.

@fig f26_vocab_tradeoff | Bigger vocabularies make sequences shorter (cheaper attention, longer effective context) but the embedding matrix larger.

Three factors determine a tokenizer's behaviour: the **method** (BPE, WordPiece, Unigram), its **parameters** (vocabulary size, special tokens, normalisation, how digits and whitespace are handled), and the **training data** it was fitted on. A tokenizer trained mostly on English text splits other languages into many more tokens, so the same content costs more, fills the context window sooner, and may be modelled worse.

@fig f26_lang_tokens | Token "fertility" (tokens per word) differs by language and tokenizer (illustrative values).

!!! pitfall "Token counts are not word counts"
    API prices, context-window limits and generation speeds are all in tokens. A rule of thumb for English is about 4 characters or 0.75 words per token, but Indian languages, code and numbers can be very different. Always count with the model's own tokenizer.

## Token embeddings

After tokenisation, each token ID is mapped to a dense vector by an **embedding layer**: a matrix with one row per vocabulary entry and $d$ columns (768 for BERT-base, 4,096 for Llama-2-7B, 12,288 for GPT-3). Looking up row $i$ is mathematically the same as multiplying a one-hot vector by the matrix. The rows start random and are learned during training, so tokens used in similar ways get similar vectors.

@fig f26_embedding_matrix | An embedding layer is a learned lookup table.

```python
import torch.nn as nn
emb = nn.Embedding(num_embeddings=50257, embedding_dim=768)
vectors = emb(torch.tensor([[464, 3797, 3332]]))   # (1, 3, 768)
```

These are the *input* embeddings: static per token. As the vectors pass through a transformer's layers, attention mixes in context, producing **contextualised embeddings**: the output vector for "bank" differs in "river bank" and "bank loan".

## Word embeddings before LLMs: word2vec

Before transformers, the breakthrough in dense representations was **word2vec** (Mikolov et al., 2013), which learns embeddings with a simple self-supervised task based on the **distributional hypothesis**: *words that appear in similar contexts have similar meanings* ("You shall know a word by the company it keeps", J.R. Firth).

### Skip-gram and CBOW

Slide a window over a large corpus. For each centre word:

- **Skip-gram:** predict the surrounding context words from the centre word.
- **CBOW** (continuous bag of words): predict the centre word from its context.

### Negative sampling and contrastive training

Predicting the exact neighbour among 100,000+ words requires a huge softmax. **Negative sampling** turns the task into binary classification: given a pair (centre word, other word), is it a real neighbour pair from the text (label 1) or a randomly sampled pair (label 0)? The model scores pairs with the dot product of the two words' vectors passed through a sigmoid. Training pulls real pairs' vectors together and pushes random pairs apart. This idea of learning by contrasting **positive** and **negative** examples, **contrastive learning**, reappears in sentence embeddings, CLIP and retrieval (Chapters 30–32).

@fig f26_skipgram | Skip-gram with negative sampling: real neighbours are positive examples; random words are negatives.

### What the vectors capture

Trained word2vec (and the similar **GloVe**, built from global co-occurrence counts, and **fastText**, which adds character n-grams so it can embed unseen words) produce vectors where:

- similar words are close (cosine similarity): "king" near "queen", "monarch", "prince";
- **directions encode relationships**: the vector from "man" to "woman" is roughly parallel to "king" → "queen"; "Paris − France + Italy" lands near "Rome".

@fig f26_analogy | Consistent directions for gender and capital-of relationships.

```python
import gensim.downloader as api
model = api.load("glove-wiki-gigaword-50")
model.most_similar("king")
model.most_similar(positive=["woman", "king"], negative=["man"], topn=1)   # [('queen', 0.85)]
```

!!! pitfall "Embeddings learn our biases too"
    Embeddings trained on web text absorb its stereotypes: early studies found "man is to computer programmer as woman is to homemaker". Such associations propagate into downstream systems (search, hiring tools). Measure and mitigate bias, and be careful with sensitive applications.

### Static vs contextual

word2vec gives each word **one** vector regardless of context. "Bank" gets a blend of its river and money meanings. Transformer models produce **contextual** embeddings: a different vector for each occurrence, shaped by the surrounding words.

@fig f26_static_vs_context | Static embeddings give "bank" one vector; contextual embeddings separate its meanings.

## Text embeddings for whole sentences and documents

Many applications need one vector per **sentence or document**: semantic search, clustering, classification, deduplication, recommendations. Options:

- Average the token embeddings from a model's last layer (**mean pooling**), or take the special `[CLS]` token's vector.
- Better: use a model **trained specifically** to produce sentence embeddings, such as **Sentence-BERT** (SBERT) and its successors (all-MiniLM, all-mpnet, BGE, E5, GTE…), trained contrastively so that paraphrases are close and unrelated sentences far apart (Chapter 31 shows how).

@fig f26_pooling | Pooling per-token vectors into a single sentence embedding.

```python
from sentence_transformers import SentenceTransformer, util
model = SentenceTransformer("sentence-transformers/all-mpnet-base-v2")
emb = model.encode(["The cat sits on the mat", "A kitten rests on a rug", "Markets dropped today"])
util.cos_sim(emb, emb)          # high for the first two, low for the third
```

@fig f26_cosine_heatmap | Sentence embeddings place paraphrases close together, whatever words they use.

Compare embeddings with **cosine similarity** (or the dot product of normalised vectors). Sentence-embedding leaderboards such as MTEB compare models across retrieval, clustering, classification and similarity tasks; pick a model matched to your language, domain, speed and dimension budget.

## Embeddings for recommendation

The word2vec trick works for anything that comes in sequences. Alammar and Grootendorst train a song recommender by treating **playlists as sentences and songs as words**. Songs that tend to appear in the same playlists get nearby vectors, so "recommend similar songs" becomes "find the nearest neighbours of this song's vector". The same idea powers product-to-product recommendations (sessions as sentences), Airbnb listing embeddings and many more.

@fig f26_songs | Word2vec on playlists produces song embeddings for recommendation.

```python
from gensim.models import Word2Vec
model = Word2Vec(playlists, vector_size=32, window=20, negative=50, min_count=1, workers=4)
model.wv.most_similar(positive=str(song_id))
```

More generally, collaborative-filtering models learn a vector per user and per item such that their dot product predicts the rating (**matrix factorisation**), and two-tower neural recommenders do the same with deep encoders.

!!! fun "A token walks into a bar"
    The bartender says, "We don't serve your kind here." The token replies, "That's fine, I'll come back as three tokens: 'un', 'serv', 'ed'." The bartender serves all three, and charges per token.

!!! summary
    - **Tokenisation** splits text into tokens with IDs. Word-level (unknown words), character-level (long sequences), **subword** (standard), byte-level (never unknown).
    - **BPE** merges frequent pairs; **WordPiece** maximises likelihood (`##` pieces); **SentencePiece/Unigram** works on raw streams. Tokenizers differ in case handling, whitespace/code, digits, special tokens, vocabulary size and training data; languages are tokenised unequally.
    - An **embedding layer** maps token IDs to learned dense vectors; transformer layers turn them into **contextual** embeddings.
    - **word2vec** (skip-gram/CBOW with **negative sampling**, a contrastive objective) learns static word vectors whose directions encode relationships; GloVe and fastText are relatives. Embeddings can encode social biases.
    - **Sentence embeddings** (pooling, SBERT-style models) enable semantic similarity, search and clustering via **cosine similarity**.
    - The same embedding ideas power **recommendation** (songs, products, users).

!!! check
    1. Why do most LLMs use subword tokenisation? <span class="ans">Answer: it balances vocabulary size and sequence length and can represent any word, including rare and new ones.</span>
    2. What does BPE merge at each step? <span class="ans">Answer: the most frequent adjacent pair of tokens in the training corpus.</span>
    3. What is negative sampling? <span class="ans">Answer: training to distinguish real (word, context) pairs from randomly sampled pairs, avoiding a full softmax over the vocabulary.</span>
    4. Why is "bank" a problem for word2vec but not for BERT? <span class="ans">Answer: word2vec has one static vector per word; BERT produces context-dependent vectors.</span>
    5. Why might the same document cost more tokens in Telugu than in English? <span class="ans">Answer: the tokenizer's vocabulary was mostly trained on English, so other scripts are split into more, smaller pieces.</span>

!!! interview
    - *"Explain BPE tokenisation."* Start from characters/bytes; iteratively merge frequent pairs; vocabulary size trade-off.
    - *"How does word2vec work?"* Skip-gram/CBOW, sliding windows, negative sampling, dot-product similarity, distributional hypothesis.
    - *"How would you build semantic search?"* Embed documents with a sentence-embedding model, store vectors in an ANN index, embed queries, retrieve nearest neighbours (Chapter 30).

!!! source
    Based on Alammar & Grootendorst Chapter 1 (bag-of-words, dense embeddings, types of embeddings) and Chapter 2 (LLM tokenisation, word vs subword vs character vs byte tokens, comparing trained tokenizers from BERT to GPT-4 and StarCoder, tokenizer properties, token embeddings, contextualised embeddings, text embeddings, word2vec and contrastive training, recommending songs by embeddings); Géron's published 2nd edition, Chapter 16 (tokenisation, embeddings, pretrained embeddings); and CampusX *100 Days of Deep Learning* (word embeddings and word2vec).
