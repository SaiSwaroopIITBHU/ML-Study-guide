---
title: RAG Systems, Agents and Evaluation
short: RAG
subtitle: Give the model the right page before it answers, and check that it read it
quip: "An LLM without retrieval is a brilliant student taking a closed-book exam on a book they skimmed two years ago. RAG lets them bring the book. Agentic RAG lets them go back to the library when the book doesn't have it."
learn: Write RAG as conditioning on retrieved documents and say which two problems it solves | Design both pipelines: offline ingestion (parsing, chunking, size and overlap, embedding, indexing) and online querying (top-k, context construction, generation) | Separate retrieval failures from generation failures and know which fix goes with which | Apply advanced RAG patterns: query rewriting, multi-query, multi-hop, routing and HyDE | Build agentic RAG with LangGraph: state, nodes, edges, conditional edges, retrieval and evidence loops, bounded execution, tool calling and failure handling | Evaluate a RAG system end to end: context relevance and precision, faithfulness, answer correctness, citation correctness and hallucination rate
mood: happy
---

## What RAG is

**Retrieval-augmented generation** (RAG; Lewis et al., 2020) conditions a language model's answer not only on the user's query $q$ but also on documents retrieved for it at inference time from an external corpus $\mathcal{C}$. Instead of sampling from $p_\theta(y\mid q)$, the system samples from

$$p_\theta\big(y\mid q,\ \operatorname{retrieve}(q,\mathcal{C})\big),\qquad \operatorname{retrieve}(q,\mathcal{C}) = \{d_1,\dots,d_k\}\subset\mathcal{C}.$$

It exists to fix two things a model can't fix by itself:

1. **Frozen knowledge.** A model knows nothing after its training cut-off, and nothing private, unless it's retrained.
2. **Lossy memory.** Parameters are a compressed summary of the training text, so even facts the model saw can be misremembered (Chapter 30's hallucination).

RAG puts the actual relevant text in the context window, so the model's job changes from "recall this from your weights" to the much easier "read this passage and answer from it". The weights $\theta$ don't change: RAG is a **prompting-time** technique, not a training-time one. Updating knowledge means updating the index, not the model. It's the most common architecture for enterprise chatbots, document Q&A and support assistants.

@fig f29_rag | A RAG pipeline.

## Two pipelines

A RAG system is really two pipelines on very different schedules:

- **Offline ingestion** runs once (or whenever the corpus changes) and can be batched and parallelised: parse → chunk → embed → index.
- **Online querying** runs for every user request and must be fast: embed the query → retrieve top-k → build the context → generate.

@fig frag_two_pipelines | The offline ingestion pipeline (top) prepares the index once; the online query pipeline (bottom) runs for every question and reads from the same index.

### Ingestion: the unglamorous, failure-prone part

**Document ingestion** turns raw sources (PDFs, HTML, Markdown, database rows) into clean text plus metadata (source, page, section, timestamp). It's the least exciting stage and the one most likely to quietly break: PDF extraction scrambles multi-column layouts and drops table structure, HTML boilerplate (menus, footers, cookie banners) pollutes the corpus, and OCR errors on scans propagate into every later step. Everything downstream treats ingested text as ground truth, so an ingestion error is far costlier, and far harder to diagnose, than an error introduced later. Look at your parsed text before you tune anything else.

### Chunking

**Chunking** splits each document into passages $c_1,\dots,c_m$ that are embedded and indexed separately. It's needed because embedding models have input limits (often 512 tokens), and because retrieval granularity matters: retrieving a 50-page document when one paragraph is relevant wastes context and dilutes the signal.

Strategies, from least to most structure-aware:

- **Fixed-size:** every $N$ tokens. Simplest; happily cuts sentences and arguments in half.
- **Sentence-based:** split at sentence boundaries, then group sentences up to a size budget.
- **Recursive / hierarchical:** split at paragraphs first, falling back to sentences, then words, only where a piece is still too long.
- **Semantic:** embed consecutive sentences and cut where similarity drops sharply, i.e. where the topic actually changes.

The principle: **a good chunk boundary is a semantic boundary**, but the embedding model's and the context window's length limits cap how far you can follow it. Adding context to each chunk (the document title, section heading or a one-line summary) often helps a lot.

@fig f29_chunking | Chunking strategies. Chunk size and overlap are hyperparameters worth tuning.

**Chunk size is a trade-off.** Small chunks (100–200 tokens) give sharp, focused embeddings that match precisely, but lose context: a chunk saying "this method" may be useless without the chunk that says which method. Large chunks (1,000+ tokens) keep context together but produce averaged, blurrier embeddings and use more of the context window per chunk, so fewer fit. There's no universal answer: tune it against your retrieval and answer metrics (below).

@fig frag_chunk_size | Chunk size trades retrieval precision against context. Small chunks embed sharply but lose their neighbours; big chunks keep context but blur the vector and crowd the prompt.

**Chunk overlap** repeats a few tokens across each boundary so that an idea straddling it appears whole in at least one chunk: with 500-token chunks and a 50-token overlap, the last 50 tokens of $c_i$ are also the first 50 of $c_{i+1}$. The cost is redundancy (more vectors, a little more retrieval noise), so overlap is usually a modest 10–20% of the chunk size.

### Embedding and indexing

Each chunk is embedded once, $\mathbf{d}_i = f_\phi(c_i)$, and added to an index; each query is embedded at query time, $\mathbf{q} = f_\phi(q)$. Chapter 32 covers the similarity measures, the FAISS index types and vector databases. One practical note: the embedding model is what makes *semantic* retrieval possible at all, and a general-purpose one may need fine-tuning for a specialised domain (Chapter 34).

### Retrieval: hybrid, top-k and reranking

In production, retrieval is usually **hybrid** (dense + BM25, fused with reciprocal rank fusion) followed by a **cross-encoder reranker**, exactly as in Chapter 32. The one RAG-specific knob is **top-k**, the number of chunks passed on:

- larger $k$ raises the chance the right chunk is included (**recall**);
- but adds more irrelevant text (lower **precision**), costs more tokens and latency, and can dilute the model's attention: information buried in the middle of a long context is used less reliably (**"lost in the middle"**).

Typical values: a few dozen candidates from the first stage, narrowed by the reranker to a single-digit $k$ for the prompt.

### Context construction

**Context construction** assembles the retrieved chunks, the question and the instructions into the final prompt: ordering, formatting, de-duplicating near-identical chunks, and truncating if it's too long. Two details matter more than they look:

- **Ordering.** Because models attend most reliably to the beginning and end of a long context, some systems put the most relevant chunk **last**, right before the question, rather than in raw rank order.
- **Citation labels.** Numbering chunks `[1]`, `[2]`, … is what makes citations possible at all: the model can only cite chunk 3 if chunk 3 has a stable, referable name in the prompt. It's also what makes citation correctness measurable.

### Generation

The model then generates from $p_\theta(y\mid q, c_1,\dots,c_k)$. Good RAG prompts instruct it to (a) answer **only** from the provided context, (b) **say so** if the context doesn't contain the answer instead of falling back on memory, and (c) **cite** the chunk(s) supporting each claim. All three exist to reduce exactly the failures measured later in this chapter.

```python
context = "\n\n".join(f"[{i+1}] {c}" for i, c in enumerate(best))
prompt = f"""Answer the question using ONLY the sources below. Cite sources like [1].
If the answer is not in the sources, say you don't know.

Sources:
{context}

Question: {query}
Answer:"""
answer = llm.invoke(prompt)
```

Alammar and Grootendorst show RAG both with an LLM API that supports grounded generation natively (pass documents with the message, get citations back) and fully locally: a quantised Phi-3 via llama.cpp, a local embedding model, a FAISS store and a LangChain chain.

```python
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain.chains import RetrievalQA
db = FAISS.from_texts(chunks, HuggingFaceEmbeddings(model_name="thenlper/gte-small"))
rag = RetrievalQA.from_chain_type(llm=llm, chain_type="stuff",
                                  retriever=db.as_retriever(search_kwargs={"k": 3}),
                                  chain_type_kwargs={"prompt": rag_prompt})
rag.invoke("Income generated")
```

## When RAG goes wrong

### Hallucination doesn't go away

A common misconception is that retrieval eliminates hallucination. It **reduces** it, by giving the model grounding text, but the model keeps its freedom to generate fluent, ungrounded text (Chapter 30). It can ignore the context in favour of what it "remembers", over-extrapolate from a passage, or stitch several chunks into a claim none of them supports. That's why **faithfulness**, whether the answer is actually entailed by the retrieved context, is measured separately from whether the context was relevant.

### Retrieval failure vs generation failure

- A **retrieval failure**: the chunks needed to answer weren't in the top $k$, whatever the generator did next. No generator, however good, can produce a grounded answer from information it was never given. Causes: vocabulary mismatch between query and documents, a chunk boundary splitting the answer, an embedding model unsuited to the domain, $k$ too small.
- A **generation failure**: the right context **was** retrieved, but the answer is still wrong, incomplete, unfaithful or badly cited.

Telling them apart is **the single most important step when debugging a RAG system**, because the fixes don't overlap. Retrieval failures are fixed with better parsing, chunking, embeddings, hybrid weighting, top-k or reranking. Generation failures are fixed with better prompts, a better generator or better citation behaviour. Tuning the retriever when the generator was unfaithful changes nothing.

@fig frag_diagnose | Debugging a wrong RAG answer. First check whether the needed evidence was retrieved: if not, it's a retrieval problem; if it was, it's a generation problem. The fixes are completely different.

!!! pitfall "RAG doesn't fix everything"
    Garbage in, garbage out: if the right chunk isn't retrieved, or the documents are outdated or contradictory, the LLM will confidently answer from what it has. Most RAG quality problems are **retrieval** problems; measure retrieval first.

## Advanced RAG patterns

Naive RAG fails in predictable ways: vague or conversational queries retrieve poorly, comparisons need several searches, and some questions need reasoning across documents.

@fig f29_advanced | Advanced RAG patterns.

- **Query rewriting:** an LLM turns a chatty or context-dependent message ("what about the sequel?") into a standalone search query.
- **Multi-query RAG:** generate several queries (e.g. one per entity or time period in a comparison) and retrieve for each.
- **Multi-hop RAG:** retrieve, read, then issue follow-up searches based on what was learned ("Who founded the company that makes X? Where did that person study?").
- **Query routing:** send questions to the right source (HR wiki vs CRM vs SQL database).
- **HyDE (hypothetical document embeddings):** have the LLM write a hypothetical answer and search with *its* embedding, which looks more like the target passages than a short question does.
- **Better indexing:** parent–child chunks (retrieve small chunks, give the LLM their parent section), metadata filters, per-document summaries, knowledge graphs (GraphRAG).
- **Agentic RAG:** let the model decide when to search, what to search for and when it has enough. That deserves its own section.

## Agentic RAG with LangGraph

### Chains vs agents

A **chain** is a fixed sequence of steps run the same way every time: embed → retrieve → build context → generate, once, with no runtime branching. The developer decides the whole execution path in advance; the LLM only fills in content within each step.

An **agent** is a system where the **LLM's own output decides the control flow at runtime**: which step comes next, whether to retry, which tool to call, when to stop. "The evidence looks insufficient; let me rewrite the query and search again" is a decision the model makes as it runs. **Agentic RAG** applies this to retrieval: retrieving, judging the evidence and answering become steps the agent can sequence, repeat or skip.

### The building blocks of a graph

**LangGraph** expresses such workflows as graphs:

- **State:** a typed, shared object (a `TypedDict` or Pydantic model) passed to and updated by every node: the question, the documents found so far, the number of attempts, intermediate notes, the answer. Formally each node is a function $f: S\to S$ returning a partial update that's merged into the state. Because the state persists, a later node can see that "this is attempt 2", and evidence from several rounds can be combined instead of starting from scratch.
- **Nodes:** units of work, usually Python functions (which may call an LLM, a retriever or a tool): "retrieve", "grade evidence", "generate".
- **Edges:** "after node A, go to node B", always.
- **Conditional edges:** a routing function $r: S\to\{\text{node}_1,\text{node}_2,\dots\}$ picks the next node from the current state, e.g. "generate" if the evidence is sufficient, "rewrite query" if not.

A graph with only ordinary edges is just a chain. **Conditional edges are what make it an agent**, and a conditional edge that points back to an earlier node creates a **cycle**: the workflow can loop, which a linear chain can't express. That's exactly what retrieval needs, because the first search often misses.

@fig frag_agent_graph | A minimal agentic RAG graph with a bounded retrieval loop. The two diamonds are conditional edges: is the evidence sufficient, and have we hit the retry limit?

### The loops

- **Query rewriting:** before retrying, the LLM reformulates the query given *why* the last attempt failed: more specific, different terminology, or several sub-queries. It attacks the vocabulary-mismatch failure directly. But beware **query drift**: a rewrite that absorbs vocabulary from irrelevant evidence it has already seen can wander away from the original question and retrieve confidently wrong, topically adjacent material.
- **Retrieval loop:** the cycle retrieve → evaluate → (rewrite) → retrieve. Plain RAG treats retrieval as one function call, so a miss on attempt one is final; a retrieval loop turns it into an iterative search that can adapt.
- **Evidence loop:** the evaluation step inside that loop. A separate **evidence grader** (often an LLM call) judges whether the accumulated evidence is enough to answer, and what's missing. It's a narrower, more reliably gradable job than open-ended answering, and splitting it out is what lets the conditional edge make a principled decision instead of always generating from whatever came back.

### Keeping it safe and finite

- **Bounded execution:** a hard cap (say `MAX_ATTEMPTS = 2`) tracked in the state and checked by a conditional edge. Cycles give the graph the ability to loop forever: if the corpus simply doesn't contain the answer, the grader will never be satisfied, and an unbounded loop burns latency and API money on a query that was never going to succeed. Once the cap is hit, the graph takes a **fallback** path.
- **Tool calling:** given tool signatures (name, description, parameter schema), the LLM outputs a structured call such as `search_docs(query="…")`; the system runs it and feeds the result back. Retrieval becomes one tool among several (vector search, keyword search, web search, SQL, a calculator), and the model chooses which to use.
- **Failure handling:** explicit paths for the things that go wrong: a tool raises an exception, an LLM output doesn't parse into the expected schema, retrieval returns nothing, or the attempt cap is reached. Each needs a defined behaviour (retry with back-off, route elsewhere, or answer "I couldn't find enough to answer that"). Good failure handling turns "gave up after two tries" into graceful degradation, and makes "admit insufficient evidence" a first-class outcome rather than an accident.

#### Code: a bounded agentic RAG graph in LangGraph

```python
from typing import TypedDict
from langgraph.graph import StateGraph, START, END

MAX_ATTEMPTS = 2

class State(TypedDict):
    question: str
    query: str
    docs: list[str]
    attempts: int
    verdict: str
    answer: str

def rewrite(s):    # first pass keeps the question; later passes reformulate it
    q = s["question"] if s["attempts"] == 0 else llm_rewrite(s["question"], s["docs"])
    return {"query": q}

def retrieve(s):
    return {"docs": s["docs"] + hybrid_search(s["query"], k=5),
            "attempts": s["attempts"] + 1}

def grade(s):      # a narrow LLM judgement: is this enough to answer?
    return {"verdict": llm_grade(s["question"], s["docs"])}   # "enough" / "not_enough"

def route(s):      # the conditional edge
    if s["verdict"] == "enough":
        return "generate"
    return "rewrite" if s["attempts"] < MAX_ATTEMPTS else "fallback"

def generate(s):
    return {"answer": llm_answer_with_citations(s["question"], s["docs"])}

def fallback(s):
    return {"answer": "I couldn't find enough in the documents to answer that."}

g = StateGraph(State)
for name, fn in [("rewrite", rewrite), ("retrieve", retrieve), ("grade", grade),
                 ("generate", generate), ("fallback", fallback)]:
    g.add_node(name, fn)
g.add_edge(START, "rewrite"); g.add_edge("rewrite", "retrieve"); g.add_edge("retrieve", "grade")
g.add_conditional_edges("grade", route, ["generate", "rewrite", "fallback"])
g.add_edge("generate", END); g.add_edge("fallback", END)
app = g.compile()
app.invoke({"question": "What did the 2023 report say about churn?",
            "query": "", "docs": [], "attempts": 0, "verdict": "", "answer": ""})
```

(`llm_rewrite`, `hybrid_search`, `llm_grade` and `llm_answer_with_citations` stand for your own LLM and retriever calls.)

### Evaluating an agent

**Agent evaluation** judges the **trajectory**, not just the final answer: did it retrieve successfully within a reasonable number of attempts, call the right tools with the right arguments, stop at the right time (neither looping needlessly nor giving up early), and were its sufficiency judgments correct? It's harder than evaluating a fixed chain, because different queries legitimately need different trajectories, so there's no single reference path. In practice you judge final outcomes first (recall achieved, answer correctness) and treat trajectory efficiency (loop count, tool-call correctness) as a secondary diagnostic, or label acceptable trajectory patterns per query.

## Evaluating a RAG system

Because RAG has (at least) two stages that fail independently, a single accuracy number can't tell you where a failure happened. Measure each stage, and the whole.

@fig f29_rag_eval | The RAG evaluation triangle.

**Retrieval stage** (Chapter 32): recall@k, precision@k, MRR, NDCG against labelled relevant documents. **Recall@k is a ceiling** on the whole system.

**Context relevance:** what fraction of the retrieved context is actually pertinent to the question, usually judged per chunk or per sentence by an LLM-as-judge. It's like precision@k but finer-grained, and works without pre-labelled relevance, at the cost of trusting the judge.

**Context precision** (as in the Ragas framework) also rewards **order**: relevant chunks ranked earlier score higher, computed like average precision over the retrieved list with a relevant/irrelevant judgment per chunk. Order matters because context construction and the model's attention are both position-sensitive.

**Faithfulness:** are the answer's claims **entailed by the retrieved context**? Break the answer into atomic claims and have a judge check each:

$$\text{Faithfulness} = \frac{\#\{\text{claims supported by the context}\}}{\#\{\text{claims in the answer}\}}.$$

Note "entailed by the context", not "true". An answer can be unfaithful yet happen to be correct (the model fell back on its own memory), or faithful to a context that is itself wrong. Faithfulness isolates one question: **is the generator using its evidence properly?** Low faithfulness with good retrieval points squarely at generation.

**Answer correctness:** does the answer agree with a reference answer? Usually an LLM judge comparing facts, sometimes with embedding similarity, and often split into precision (no extra unsupported claims) and recall (no missing claims). It's what users care about, but because it sits downstream of everything, a low score alone doesn't say which stage failed.

**Citation correctness:** does each citation point to a chunk that actually supports **that** claim? It's stricter than faithfulness, which only asks whether *some* retrieved chunk supports the claim. A faithful claim can still cite the wrong chunk; a claim supported by several chunks may cite only one (not wrong, but incomplete).

**Hallucination rate:** the share of claims supported by **no** retrieved context and not flagged as uncertain, i.e. $1 - \text{faithfulness}$ at the claim level, or a per-answer flag "contains at least one unsupported claim", since a single ungrounded claim in an otherwise solid answer can badly mislead a reader who can't tell which parts are grounded.

**End-to-end success:** the fraction of test questions the whole system (including any retries and tool calls) answers acceptably. It's the top-line number to track over time, but it's reported **alongside** the stage metrics, never instead of them: a drop is the signal to investigate, and the stage metrics tell you where.

@fig frag_faithfulness | Scoring one answer. Four of its five claims are supported by the retrieved chunks (faithfulness 0.8, hallucination rate 0.2), and one supported claim cites the wrong chunk, which only citation correctness catches.

!!! example "Faithful but mis-cited"
    Context: [1] "The plant opened in 2019." [2] "It employs 1,200 people." Answer: "The plant opened in 2019 [2] and employs 1,200 people [2]." Both claims are supported by the context (faithfulness 1.0), but the first cites [2] instead of [1] (citation correctness 0.5). Faithfulness alone would have scored this answer as perfect.

Human evaluation is the gold standard; **LLM-as-a-judge** (a strong model grading against a rubric) scales it, though judges have biases (preferring longer answers or their own style) and should be spot-checked against humans.

!!! fun "The open-book exam"
    Without RAG: "Who won the 2031 cricket world cup?" LLM: "India, by 12 runs, with a spectacular century from…" (it's 2026 and it's making things up). With RAG and no relevant documents: "I couldn't find that in the provided sources." With agentic RAG: it searches twice, rewrites the query once, and *then* says it couldn't find it. Less exciting. Much better. Slightly more expensive.

!!! summary
    - **RAG** samples from $p_\theta(y\mid q,\operatorname{retrieve}(q,\mathcal{C}))$: fixes frozen and lossy knowledge at prompting time; updating knowledge = updating the index.
    - **Offline:** ingestion (the most failure-prone stage), **chunking** (fixed, sentence, recursive, semantic; boundaries should be semantic), **chunk size** (precision vs context), **overlap** (10–20%), embedding and indexing. **Online:** hybrid retrieval + reranking, **top-k** (recall vs precision vs "lost in the middle"), **context construction** (ordering, `[n]` labels, de-duplication), grounded generation with "only from context / say you don't know / cite".
    - Retrieval doesn't eliminate hallucination. **Diagnose first:** retrieval failure (evidence missing) vs generation failure (evidence ignored or misused): different fixes.
    - **Advanced:** query rewriting, multi-query, multi-hop, routing, HyDE, parent–child chunks, GraphRAG.
    - **Agentic RAG (LangGraph):** shared **state**, **nodes**, **edges**, **conditional edges** (the agent-making feature; back-edges create cycles), **retrieval and evidence loops** with a grader, **bounded execution** with a fallback, **tool calling**, **failure handling**; evaluate trajectories as well as answers.
    - **Evaluation:** retrieval metrics (recall@k as ceiling), **context relevance/precision**, **faithfulness** (supported claims / claims), **answer correctness**, **citation correctness**, **hallucination rate** ≈ 1 − faithfulness, and end-to-end success alongside them.

!!! check
    1. Why is RAG called a prompting-time technique? <span class="ans">Answer: it changes what the model conditions on (the context), not its weights θ.</span>
    2. You use 500-token chunks with 15% overlap. How many tokens do consecutive chunks share? <span class="ans">Answer: 75.</span>
    3. A RAG system answers wrongly, and the needed passage is in the top-5 retrieved chunks. Is this a retrieval or a generation failure, and what would you try? <span class="ans">Answer: generation: tighten the prompt (answer only from context, cite), reorder or trim context, try a stronger generator.</span>
    4. What turns a LangGraph chain into an agent, and why does that make bounded execution necessary? <span class="ans">Answer: conditional edges (runtime routing); edges back to earlier nodes create cycles that could loop forever, so a state-tracked attempt cap with a fallback guarantees termination.</span>
    5. An answer makes 8 claims; 6 are supported by the retrieved context. What are its faithfulness and claim-level hallucination rate? <span class="ans">Answer: 0.75 and 0.25.</span>
    6. Give an example where faithfulness is high but answer correctness is low. <span class="ans">Answer: the retrieved document is outdated or wrong and the model faithfully repeats it.</span>
    7. Why separate the evidence grader from the answer generator? <span class="ans">Answer: judging sufficiency is a narrower, more reliable task, and its verdict drives the routing decision instead of always generating from whatever was retrieved.</span>

!!! interview
    - *"Design a chatbot over our company's internal documents."* Ingestion and chunking, embedding model choice, vector DB with metadata and access control, hybrid retrieval + reranker, context construction with citations, grounded prompt, evaluation set with retrieval and generation metrics, monitoring.
    - *"Your RAG bot gives a wrong answer. How do you debug it?"* Check whether the needed chunk was retrieved (recall@k): if not, fix parsing, chunking, embeddings, hybrid search, k or reranking; if yes, check faithfulness and fix the prompt or generator.
    - *"How do you choose chunk size and overlap?"* Precision vs context trade-off; semantic boundaries; 10–20% overlap; tune on retrieval and answer metrics.
    - *"What is agentic RAG?"* LLM-driven control flow over retrieval: state, conditional edges, rewrite–retrieve–grade loops, bounded execution, tool calling, fallbacks.
    - *"How do you reduce hallucinations in RAG?"* Better retrieval, grounding instructions, citations, explicit abstention, evidence grading before generation, faithfulness monitoring.
    - *"Faithfulness vs answer correctness vs citation correctness?"* Supported by context vs matches the reference vs cites the right chunk for each claim.

!!! source
    Based on the author's typed notes on RAG (RAG as conditioning on retrieved documents, the two pipelines, document ingestion, chunking, chunk size and overlap, embeddings and vector databases, hybrid retrieval, top-k, context construction, generation, hallucination in RAG, retrieval vs generation failure; agentic RAG with LangGraph: agent vs chain, state, nodes, edges, conditional edges, graph workflows, query rewriting and drift, retrieval and evidence loops, bounded execution, tool calling, failure handling, agent evaluation; RAG evaluation: context relevance and precision, faithfulness, answer correctness, end-to-end evaluation, citation correctness and hallucination evaluation); Alammar & Grootendorst Chapter 8 (RAG overview, grounded generation with an LLM API, RAG with local models, advanced RAG techniques, RAG evaluation); Lewis et al. (2020) on retrieval-augmented generation; Liu et al. (2023), *Lost in the Middle*; Gao et al. (2022) on HyDE; Es et al. (2023) on Ragas; and the LangGraph documentation.
