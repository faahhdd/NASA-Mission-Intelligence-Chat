# 🚀 NASA Mission Intelligence Chat

An end-to-end **Retrieval-Augmented Generation (RAG)** chatbot that answers natural-language questions about three historic NASA missions — **Apollo 11**, **Apollo 13**, and **Challenger STS-51L** — using NASA's own primary-source archives (mission transcripts, technical reports, audio transcriptions, flight plans).

Ask *"What problems did Apollo 13 encounter?"* and the system retrieves the most relevant passages from the actual mission documents, generates a grounded answer with cited sources, and scores its own quality in real time.

---

## ✨ Features

- 🔎 **Semantic search** over NASA mission documents using OpenAI embeddings + ChromaDB
- 🧠 **Grounded LLM answers** — the model is constrained to use only retrieved context and cite sources
- 📊 **Real-time evaluation** with the RAGAS framework (Faithfulness, Response Relevancy, BLEU, ROUGE)
- 🛰️ **Mission-level filtering** — restrict retrieval to a single mission via metadata
- 💬 **Conversation memory** — multi-turn chat with rolling history window
- 🖥️ **Streamlit UI** with live evaluation metrics in the sidebar
- 🔌 **OpenAI-compatible** — works with the official OpenAI API or proxies like Vocareum via `OPENAI_BASE_URL`

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────┐
│              NASA Documents (Apollo 11/13, Challenger)       │
└──────────────────────────┬──────────────────────────────────┘
                           ▼
        ┌────────────────────────────────────┐
        │  embedding_pipeline.py             │
        │  • Sentence-aware chunking         │
        │  • OpenAI text-embedding-3-small   │
        │  • Persist to ChromaDB             │
        └──────────────────┬─────────────────┘
                           ▼
                  ┌────────────────┐
                  │   ChromaDB     │  (persistent vector store)
                  └────────┬───────┘
                           │
   user question ──────────┴───────────────────────┐
                           ▼                        │
        ┌────────────────────────────────────┐      │
        │  rag_client.py                     │      │
        │  • Embed query                     │      │
        │  • Top-k similarity search         │      │
        │  • Mission filter (optional)       │      │
        │  • Format clean context            │      │
        └──────────────────┬─────────────────┘      │
                           ▼ context + question     │
        ┌────────────────────────────────────┐      │
        │  llm_client.py                     │      │
        │  • NASA-expert system prompt       │      │
        │  • Conversation history            │      │
        │  • OpenAI Chat Completions         │      │
        └──────────────────┬─────────────────┘      │
                           ▼ answer                 │
        ┌────────────────────────────────────┐      │
        │  ragas_evaluator.py                │      │
        │  • Faithfulness                    │      │
        │  • Response Relevancy              │      │
        │  • BLEU + ROUGE                    │      │
        └──────────────────┬─────────────────┘      │
                           ▼ scores                 │
        ┌────────────────────────────────────┐      │
        │  chat.py  (Streamlit UI)           │ ◄────┘
        └────────────────────────────────────┘
```

---

## 📁 Project Structure

```
.
├── chat.py                  # Streamlit chat interface (entry point)
├── llm_client.py            # OpenAI Chat Completions wrapper + system prompt
├── rag_client.py            # ChromaDB retrieval + context formatting
├── embedding_pipeline.py    # Document chunking + embedding + indexing CLI
├── ragas_evaluator.py       # RAGAS metrics (Faithfulness, Relevancy, BLEU, ROUGE)
├── evaluation_dataset.txt   # 7 mission-relevant test questions across 7 categories
├── requirements.txt         # Python dependencies
├── data_text/               # Source NASA documents
│   ├── apollo11/            # 6 files: transcripts (PAO/TEC/CM), flight plan, NTRS reports
│   ├── apollo13/            # 3 files: PAO, TEC, CM transcripts
│   └── challenger/          # 3 files: STS-51L mission audio transcripts
└── chroma_db_openai/        # Pre-built vector index (no need to re-embed)
```

---

## ⚙️ Setup

### Prerequisites
- Python 3.10+
- An OpenAI API key (or a Vocareum-style `voc-*` key with custom base URL)

### Install
```bash
pip install -r requirements.txt
```

### Configure your API key

**Standard OpenAI:**
```bash
export OPENAI_API_KEY="sk-..."
```

**Vocareum (educational sandbox) or other OpenAI-compatible proxy:**
```bash
export OPENAI_API_KEY="voc-..."
export OPENAI_BASE_URL="https://openai.vocareum.com/v1"
```

> The OpenAI SDK natively reads `OPENAI_BASE_URL`, so the entire stack — chat, embeddings, and RAGAS evaluator — automatically routes through the proxy.

---

## 🚀 Running the App

The repo ships with a **pre-built ChromaDB index** in `chroma_db_openai/`, so you can launch the chat immediately:

```bash
streamlit run chat.py
```

A browser opens at `http://localhost:8501`. In the sidebar:
1. Pick the collection from the **ChromaDB Backend** dropdown
2. Paste your API key
3. Choose a model (`gpt-3.5-turbo`, `gpt-4`, or `gpt-4-turbo-preview`)
4. Tick **Enable RAGAS Evaluation**
5. Ask a question

### Example questions to try
- *"Who were the crew members of Apollo 11 and what were their roles?"*
- *"What problems did Apollo 13 encounter and how did the crew respond?"*
- *"How did the Apollo 13 crew use the Lunar Module as a lifeboat?"*
- *"What happened to the Space Shuttle Challenger during STS-51L?"*

See [`evaluation_dataset.txt`](evaluation_dataset.txt) for the full test set.

---

## 🔧 Rebuilding the Vector Index

If you want to re-process the documents (e.g. to change chunk size, add new files, or use a different embedding model):

```bash
python embedding_pipeline.py \
    --openai-key "$OPENAI_API_KEY" \
    --data-path ./data_text \
    --chroma-dir ./chroma_db_openai \
    --collection-name nasa_space_missions_text \
    --chunk-size 500 \
    --chunk-overlap 100 \
    --update-mode skip
```

### CLI options
| Flag | Description | Default |
|---|---|---|
| `--data-path` | Directory containing mission folders | `.` |
| `--chroma-dir` | Where to persist the vector DB | `./chroma_db_openai` |
| `--collection-name` | ChromaDB collection name | `nasa_space_missions_text` |
| `--embedding-model` | OpenAI embedding model | `text-embedding-3-small` |
| `--chunk-size` | Max characters per chunk | `500` |
| `--chunk-overlap` | Overlap between chunks | `100` |
| `--batch-size` | Documents per batch insert | `50` |
| `--update-mode` | `skip` / `update` / `replace` for existing docs | `skip` |
| `--stats-only` | Print collection stats and exit | — |
| `--test-query` | Run a sample query after indexing | — |
| `--delete-source` | Delete all docs matching a source pattern | — |

### Inspect the index
```bash
python embedding_pipeline.py --openai-key "$OPENAI_API_KEY" --stats-only
```

---

## 🧠 Technical Highlights

### Document chunking
- **Sliding window** with configurable size and overlap.
- **Sentence-aware breakpoints** (`. `, `? `, `! `, `\n\n`) — the chunker prefers to split at the end of a sentence within the back half of each window, keeping chunks semantically coherent.

### Stable document IDs
- Format: `{mission}_{md5(source)[:10]}_chunk_{NNNN}`
- Lets the pipeline support `--update-mode skip / update / replace` cleanly without duplicating data on re-runs.

### Metadata-rich storage
Every chunk carries `mission`, `source`, `file_path`, `data_type`, `document_category`, and chunk position info — enabling per-mission filtering and debugging.

### Grounded generation
The system prompt explicitly instructs the model to:
- Use **only** the retrieved context
- Cite which mission / document each fact comes from
- Say *"I don't have enough information"* when context is insufficient

### Evaluation resilience
Each RAGAS metric is wrapped in its own `try/except` — if one metric (e.g. ROUGE missing a dependency) fails, the others still report.

### Embedding-function symmetry
The same `OpenAIEmbeddingFunction` is attached to the Chroma collection at **both** ingest and query time, so query text is embedded with the same model used during indexing.

---

## 📊 RAGAS Metrics

| Metric | What it measures | Target |
|---|---|---|
| **Faithfulness** | Does the answer stay true to the retrieved context? | High = no hallucination |
| **Response Relevancy** | Does the answer actually address the question? | High = on-topic |
| **BLEU** | N-gram overlap with the reference text | Higher = closer wording |
| **ROUGE** | Recall-oriented overlap with the reference text | Higher = more coverage |

Scores appear live in the Streamlit sidebar after each answer.

---

## 🧪 Evaluation Dataset

[`evaluation_dataset.txt`](evaluation_dataset.txt) contains **7 mission-relevant questions** spanning the rubric categories:

- Overview · Emergency · Disaster Analysis · Crew · Technical · Timeline · Communications

You can run them as a batch using `ragas_evaluator.batch_evaluate()`.

---

## 🛠️ Tech Stack

| Layer | Choice |
|---|---|
| Embeddings | OpenAI `text-embedding-3-small` |
| Vector DB | ChromaDB (PersistentClient) |
| LLM | OpenAI GPT-3.5-turbo / GPT-4 |
| Evaluation | RAGAS (with LangChain LLM/embedding wrappers) |
| UI | Streamlit |
| Language | Python 3.10+ |

---

## 📜 License

This project uses public NASA archival materials. Code is provided for educational use.

---

🚀 *Built as a complete portfolio-grade RAG system — from raw document ingestion to live-evaluated, source-cited answers.*
