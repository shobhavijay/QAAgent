# QAAgent — Multi-Agent RAG Question Answering System

A locally-running, multi-agent question answering system built with **LangGraph**, **ChromaDB**, and **Ollama**. It ingests a personal knowledge base of research papers and video transcripts, and answers questions about them with citations — maintaining full multi-turn conversation memory across sessions.

---

## Why This Use Case Matters

Most production AI assistants are stateless: every question is treated as if it were the first. This project explores the harder, more realistic case — building an agent that can hold a coherent conversation over multiple turns, understand follow-up questions, and accurately retrieve information from a private document collection without hallucinating.

This use case matters for several reasons:

- **Private knowledge bases are everywhere.** Enterprises, researchers, and individuals have documents that no public LLM was trained on. RAG is the practical bridge between those documents and natural language questions.
- **Follow-up questions are how people actually think.** Users don't issue perfectly self-contained queries. They ask "what is X?", then "what are its limitations?", then "how does it compare to Y?". A system that cannot handle this forces an unnatural interaction model.
- **Local inference removes the data privacy barrier.** Running everything through Ollama means sensitive documents never leave the machine — a hard requirement in legal, medical, and enterprise settings.
- **Agentic retrieval is more robust than naive RAG.** A single vector search often fails on complex or ambiguous queries. This system routes, retries, escalates to human review, and re-plans — demonstrating how agentic patterns make retrieval more reliable.

---

## What You Learn Building This

| Area | Insight |
|---|---|
| **LangGraph state machines** | How to model conditional, looping agent workflows as typed graphs with persistent checkpoints |
| **Two-stage retrieval** | Why MMR alone is insufficient and how cross-encoder reranking dramatically improves precision |
| **Coreference resolution** | Why follow-up questions break naive RAG and how a query rewriter node fixes this without changing retrieval logic |
| **Prompt design for synthesis** | Why the same LLM prompt works for factual Q&A but silently fails for comparison tasks — and how to route to strategy-specific prompts |
| **Human-in-the-loop (HITL)** | How to interrupt an async graph, collect user input, and resume cleanly using LangGraph's `Command(resume=...)` |
| **Performance tradeoffs** | When an LLM call is worth making vs. when a regex heuristic is faster and equally correct (e.g., reference-word detection before rewriting) |
| **Local LLM constraints** | The reality of running 7B models locally: slow synthesis, timeout management, and prompt length discipline |

---

## Architecture

```
                        ┌─────────────────────────────────────────────────────┐
                        │                   QAAgent Graph                      │
                        │                                                       │
  User query ──────────►│  ┌──────────────────┐                                │
  + thread_id           │  │  query_rewriter   │  LLM call only if:            │
  + chat_history        │  │                  │  • history exists AND           │
                        │  │  "What are its   │  • query has pronoun/reference  │
                        │  │   limitations?"  │                                │
                        │  │       ↓           │  Otherwise: free passthrough   │
                        │  │  "What are the   │                                │
                        │  │   limitations    │                                │
                        │  │   of RAG?"       │                                │
                        │  └────────┬─────────┘                                │
                        │           │                                           │
                        │           ▼                                           │
                        │  ┌──────────────────┐   OUT_OF_SCOPE                 │
                        │  │     planner      │──────────────────────┐         │
                        │  │  (pure Python)   │                      │         │
                        │  │                  │   RAG_ANSWER /       │         │
                        │  │ • domain check   │   COMPARATIVE        │         │
                        │  │ • query expand   │──────────┐           │         │
                        │  │ • entity split   │          │           │         │
                        │  └──────────────────┘          │           │         │
                        │                                ▼           │         │
                        │                    ┌──────────────────┐    │         │
                        │                    │     executor     │    │         │
                        │                    │                  │    │         │
                        │                    │ ChromaDB MMR +   │    │         │
                        │                    │ CrossEncoder     │    │         │
                        │                    │ reranking        │    │         │
                        │                    └────────┬─────────┘    │         │
                        │                             │              │         │
                        │                             ▼              │         │
                        │                    ┌──────────────────┐    │         │
                        │                    │     reasoner     │    │         │
                        │                    │  (pure Python)   │    │         │
                        │                    │                  │    │         │
                        │           sufficient│ • top_score      │    │         │
                        │        ┌───────────│ • coverage       │    │         │
                        │        │           │ • hop_count      │    │         │
                        │   retry│           └──────────────────┘    │         │
                        │        │           needs_human│            │         │
                        │        ▼                      ▼            ▼         │
                        │  ┌──────────┐    ┌──────────────────┐  ┌──────────────────┐
                        │  │  replan  │    │  human_review    │  │   synthesizer    │
                        │  │          │    │  (HITL interrupt)│  │                  │
                        │  │ clears   │    │                  │  │ COMPARATIVE or   │
                        │  │ state,   │    │ user refines     │  │ RAG_ANSWER       │
                        │  │ retries  │    │ query or skips   │  │ prompt + Ollama  │
                        │  └────┬─────┘    └────────┬─────────┘  │ LLM call        │
                        │       │                   │            └────────┬─────────┘
                        │       └──► planner ◄──────┘                     │
                        │                                                  ▼
                        │                                              END / answer
                        └─────────────────────────────────────────────────────┘

Persistence layer:
  SQLite (LangGraph checkpoints) ──► full state per node, per thread_id
  ChromaDB (vectorstore/)         ──► persistent embeddings across restarts
```

### Component Summary

| Component | File | Role |
|---|---|---|
| **Query Rewriter** | `agents/query_rewriter.py` | Resolves pronouns and references against chat history before retrieval |
| **Planner** | `agents/planner.py` | Pure Python: classifies query, expands terms, splits comparative entities |
| **Executor** | `agents/executor.py` | Async MMR retrieval from ChromaDB; parallel for comparative queries |
| **Retriever** | `retriever.py` | Two-stage: MMR → CrossEncoder rerank |
| **Reasoner** | `agents/reasoner.py` | Pure Python: scores chunks, decides sufficient / retry / human |
| **Replan** | `agents/replan.py` | Clears runtime state and routes back to planner (max 1 hop) |
| **Human Review** | `agents/human_review.py` | Interrupts graph for HITL input; enforces a hard floor on score |
| **Synthesizer** | `agents/synthesizer.py` | Single Ollama LLM call; uses strategy-specific prompt |

### Key Configuration (`config.py`)

| Parameter | Default | Effect |
|---|---|---|
| `LLM_MODEL` | `mistral:7b-instruct-q4_K_M` | Local Ollama model for synthesis and rewriting |
| `EMBED_MODEL` | `nomic-embed-text` | Local embedding model |
| `TOP_K` | 10 | Chunks retrieved from ChromaDB |
| `SUFFICIENCY_THRESHOLD` | 0.65 | Min CrossEncoder score to answer directly |
| `MIN_COVERAGE` | 0.40 | Min fraction of chunks scoring > 0.5 |
| `HUMAN_THRESHOLD` | 0.40 | Score below which human review triggers |
| `MAX_HOPS` | 1 | Max retry attempts before escalating |

---

## Conversation Memory

Each session is identified by a `--thread-id`. LangGraph persists the full agent state (including `chat_history`) to a SQLite checkpoint database after every node execution. On the next invocation with the same thread ID, the prior Q&A turns are loaded and passed into the graph.

```bash
python main.py --query "What is RAG?"           --thread-id my-session
python main.py --query "What are its limitations?" --thread-id my-session   # rewriter resolves "its" → RAG
python main.py --query "How does it compare to RAPTOR?" --thread-id my-session
```

The chat history window used for rewriting and synthesis is capped at the last **2 turns** to keep prompt size and LLM latency controlled. The full history is stored in SQLite regardless.

---

## Bugs Found in Testing — Follow-Up Query Flow

Building the multi-turn conversation feature exposed three bugs discovered through live testing. Each required a different fix in a different layer of the system.

---

### Test Case 1 — Pronoun in follow-up marked as out-of-scope

**Session:**
```bash
python main.py --query "What is RAG?" --thread-id test-session
python main.py --query "What are its limitations?" --thread-id test-session
```

**Symptom:**

The second query was returned as `OUT_OF_SCOPE` — the agent responded that the query was outside its knowledge base about ML/AI research.

**Root cause:**

The planner performs a domain keyword check on the raw query string. `"What are its limitations?"` contains the tokens `{what, are, its, limitations}` — none of which appear in the domain keyword set. The planner had no access to chat history and no way to know "its" referred to RAG.

**Fix — `agents/query_rewriter.py` (new file):**

A new `query_rewriter` node was added as the graph entry point before the planner. It calls the LLM with the chat history to rewrite the query into a self-contained form:

```
"What are its limitations?"  →  "What are the limitations of RAG?"
```

The planner then sees a query containing "RAG" — a domain keyword — and routes correctly to retrieval.

As a performance optimization, the LLM call is skipped entirely if the query contains no reference words (`it`, `its`, `they`, `that`, `this`, etc.), avoiding unnecessary latency on clearly self-contained queries.

---

### Test Case 2 — Comparative query produced a single broken search string

**Session:**
```bash
python main.py --query "What is RAG?" --thread-id test-session
python main.py --query "What are its limitations?" --thread-id test-session
python main.py --query "How does it compare to RAPTOR?" --thread-id test-session
```

**Symptom:**
```
INFO  qaagent.query_rewriter — Rewritten: 'How does it compare to RAPTOR?' → 'How does RAPTOR compare to RAG?'
INFO  qaagent.planner — Strategy: COMPARATIVE — queries=['How does RAPTOR compare to RAG?']
INFO  qaagent.reasoner — Reasoner: top_score=-4.657  coverage=0.00
HUMAN REVIEW NEEDED — Max hops reached. Best score=-4.657
```

The rewriter correctly resolved the pronoun. Retrieval failed completely.

**Root cause — `agents/planner.py`:**

The planner's `_split_comparative` function is responsible for extracting the two entities from a comparative query so they can be searched separately. It used two regex tools:

- `_COMPARE_STRIP`: strips leading verbs like `"compare"`, `"difference between"` — only matches at the **start** of the string
- `_SPLIT_CONNECTORS`: splits on `"vs"`, `"versus"`, `"compared to"` — only matched the **past tense** form `"compared to"`, not `"compare to"`

The rewriter produced `"How does RAPTOR compare to RAG?"` — a grammatically correct English question. Neither tool could parse it:

- `_COMPARE_STRIP` didn't match because the string starts with `"How"`, not a verb
- `_SPLIT_CONNECTORS` didn't match `"compare to"` (present tense)

So `_split_comparative` returned the entire sentence as one entity. The CrossEncoder scored the full conversational sentence against document chunks and returned `-4.657` — effectively no match.

**Fix — `agents/planner.py`:**

A new regex `_QUESTION_COMPARE` was added that specifically handles the question form and captures the two entities as named groups:

```python
_QUESTION_COMPARE = re.compile(
    r"^how\s+(?:does|do|did|would|can|should)\s+(.+?)\s+"
    r"(?:compare[sd]?\s+to|differ\s+from|stack\s+up\s+(?:against|to))\s+(.+?)[\?.]?$",
    re.IGNORECASE,
)
```

Applied to `"How does RAPTOR compare to RAG?"`:
- Group 1 → `"RAPTOR"` → expanded to `"raptor recursive abstractive processing tree retrieval"`
- Group 2 → `"RAG"` → expanded to `"rag retrieval augmented generation"`

Two focused search queries are sent to ChromaDB in parallel. The score improved from `-4.657` to `8.998` with `100%` chunk coverage.

`_SPLIT_CONNECTORS` was also updated to match `compare to` (present tense) in addition to `compared to`.

---

### Test Case 3 — Retrieval succeeded but synthesizer refused to answer

**Session:** Same as Test Case 2 after the planner fix.

**Symptom:**
```
INFO  qaagent.reasoner — Reasoner: top_score=8.998  coverage=1.00
INFO  qaagent.synthesizer — Synthesized in 277.62s (5 chunks)

── ANSWER ──────────────────────────────────────────────────
The knowledge base does not contain sufficient information to answer this question.
```

Retrieval was now perfect, but the LLM returned the fallback phrase.

**Root cause — `agents/prompts.py`:**

The `SYNTHESIZER_PROMPT` instructs the LLM:

> *"If the context does not contain enough information to answer, say explicitly: 'The knowledge base does not contain sufficient information...'"*

For a comparison query, the retrieved chunks contain information *about RAG* and information *about RAPTOR* — but no single chunk that directly compares them side by side. The LLM followed instructions literally: it could not find a direct answer in any individual chunk, so it returned the fallback.

The prompt was designed for factual Q&A, not for synthesis across multiple sources about different topics.

**Fix — `agents/prompts.py` and `agents/synthesizer.py`:**

A `COMPARATIVE_PROMPT` was added that explicitly tells the LLM to synthesize across chunks:

> *"The user wants a comparison. Synthesize information from multiple chunks — each chunk may only cover one of the two topics. Structure your answer as a comparison: similarities, differences, and when to use each."*

The synthesizer selects the prompt based on strategy:

```python
template = COMPARATIVE_PROMPT if state.get("strategy") == "COMPARATIVE" else SYNTHESIZER_PROMPT
```

---

## Installation

### Prerequisites

- Python 3.10+
- [Ollama](https://ollama.com) running locally

Pull the required models before running:

```bash
ollama pull mistral:7b-instruct-q4_K_M   # synthesis + query rewriting
ollama pull nomic-embed-text              # embeddings
```

### Option 1 — Install as a package (recommended)

The vectorstore (pre-built ChromaDB index) is bundled inside the package and installed automatically.

```bash
# Create and activate a virtual environment
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

# Install the package
pip install .

# Verify
qaagent --help
```

This registers two CLI commands:

| Command | Purpose |
|---|---|
| `qaagent` | Ask questions |
| `qaagent-ingest` | Rebuild the vectorstore from your own documents |

### Option 2 — Editable install (development)

```bash
pip install -e .
```

Changes to source files take effect immediately without reinstalling.

### Option 3 — Install from a wheel (distribution)

```bash
pip install build
python -m build          # produces dist/qaagent-1.0.0-py3-none-any.whl
pip install dist/qaagent-1.0.0-py3-none-any.whl
```

### Environment variables

Copy `.env.example` to `.env` and edit as needed:

```bash
cp .env.example .env
```

| Variable | Default | Description |
|---|---|---|
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server URL |
| `LLM_MODEL` | `mistral:7b-instruct-q4_K_M` | Model for synthesis and query rewriting |
| `EMBED_MODEL` | `nomic-embed-text` | Embedding model |
| `QAAGENT_DATA_DIR` | `./data` | Folder with `papers/` and `transcripts/` for ingestion |
| `QAAGENT_MEMORY_DIR` | `./memory` | Where conversation checkpoints are saved |

---

## Running the Agent

```bash
# Single query
qaagent --query "What is RAG?"

# Multi-turn conversation (reuse --thread-id to maintain history)
qaagent --query "What is RAG?"                       --thread-id my-session
qaagent --query "What are its limitations?"          --thread-id my-session
qaagent --query "How does it compare to RAPTOR?"     --thread-id my-session

# Debug mode — prints agent state after every node
qaagent --query "Compare self-RAG vs RAPTOR" --debug

# Override retrieval thresholds
qaagent --query "..." --sufficiency-threshold 0.8 --top-k 15
```

You can also invoke directly without installing:

```bash
python -m qaagent --query "What is RAG?"
```

### Rebuilding the vectorstore from your own documents

Place PDFs in `data/papers/` and VTT transcripts in `data/transcripts/`, then run:

```bash
qaagent-ingest                      # uses QAAGENT_DATA_DIR or ./data
qaagent-ingest --clean              # wipe existing index first
qaagent-ingest --data-dir /my/docs  # explicit path
```

---


