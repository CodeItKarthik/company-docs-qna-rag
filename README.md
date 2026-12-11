# Production-Grade Enterprise Document Q&A RAG System

A production-ready Retrieval-Augmented Generation (RAG) system for answering questions over internal company documents. It combines **structure-aware document chunking**, **hybrid search (Dense Vector + BM25 via Reciprocal Rank Fusion)**, **pre-retrieval Role-Based Access Control (RBAC)**, **inline chunk-level citations with strict refusal**, **end-to-end JSONL tracing**, and an **automated CI evaluation gate** in GitHub Actions.

---

## Key Capabilities

* **Structure-Aware Multi-Format Ingestion (`src/rag_pipeline.py`):** Parses `.pdf`, `.docx`, `.md`, and `.txt` files into normalized Markdown—preserving nested heading hierarchies (e.g., `Employee Handbook > Travel Policy > Meals`) and keeping Markdown tables intact across chunk boundaries.
* **Fail-Closed Role-Based Access Control (RBAC):** Resolves permissions from YAML frontmatter or `data/raw/permissions.json`. Any document lacking explicit access rules defaults to `["executive"]` (never public). Access filters are enforced **inside Qdrant and BM25 queries before ranking**, ensuring restricted content never reaches the LLM.
* **Hybrid Retrieval with Reciprocal Rank Fusion (RRF):** Combines semantic similarity (`nomic-embed-text` in Qdrant) and exact lexical matching (`BM25Okapi`) via RRF (`1 / (60 + rank)`).
* **Grounded Citations & Safe Refusal (`src/qa_engine.py`):** Every factual claim cites a verified `doc_id` and `chunk_id` (`[1]`, `[2]`). When retrieved sources lack supporting evidence or the user lacks permissions, the engine returns `"I don't have enough information to answer that."` without revealing whether a restricted document exists.
* **End-to-End Observability & Tracing:** Logs a structured JSONL trace (`traces/rag_traces.jsonl`) with a unique `trace_id` (`tr_xxxxxx`), applied RBAC filters, semantic/BM25/RRF scores, full prompt, citations, and per-stage latency (`retrieval_ms`, `generation_ms`, `total_ms`).
* **Automated CI Evaluation Suite (`evals/run_evals.py` & `.github/workflows/rag-evals.yml`):** Evaluates 28 test cases (including 8 RBAC permission traps and unanswerable queries) on every pull request and fails the build if any metric drops below threshold or a single permission leak occurs.

---

## Architecture Overview

```text
====================================================================================
 PHASE 1: OFFLINE INGESTION & INDEXING (src/rag_pipeline.py)
====================================================================================
  [data/raw/: 32 docs across 5 depts (.md, .docx, .pdf, .txt)] + [permissions.json]
         │
         ▼
  1. Format Parsers (YAML frontmatter, python-docx XML, PyMuPDF layout + tables)
         │
         ▼
  2. Fail-Closed RBAC Resolver (Unlabeled docs default strictly to ["executive"])
         │
         ▼
  3. Structure-Aware Chunker (Preserves heading breadcrumb + intact Markdown tables)
         │
         ├──────────────────────────┐
         ▼                          ▼
  [Qdrant Vector DB]         [BM25 Lexical Index]

====================================================================================
 PHASE 2: ONLINE RBAC HYBRID RETRIEVAL & GROUNDED GENERATION (src/qa_engine.py)
====================================================================================
  [User Query + user_role]
         │
         ├──► Pre-Filtered Qdrant Search (allowed_roles == user_role)
         └──► Pre-Filtered BM25 Search   (allowed_roles == user_role)
                      │
                      ▼
             Reciprocal Rank Fusion (Top-K)
                      │
                      ▼
             Grounded LLM Synthesis (Strict [1] citations or static refusal)
                      │
                      ▼
             JSON Response + End-to-End Trace (traces/rag_traces.jsonl)
```

---

## Project Structure

```text
company-docs-qna-rag/
├── .github/
│   └── workflows/
│       └── rag-evals.yml          # GitHub Actions CI gate running evals on every PR
├── data/
│   └── raw/                       # 32 company docs across 5 departments + permissions.json
├── evals/
│   ├── dataset.json               # 28 eval questions (Q&A, permission traps, unanswerable)
│   └── run_evals.py               # Computes Recall@5, MRR, Faithfulness, Leaks, P50/P95
├── notebooks/
│   └── rag_experiments.ipynb      # Chunking, retrieval modality, & failure-fix experiments
├── src/
│   ├── __init__.py
│   ├── rag_pipeline.py            # Parsing, structure chunking, RBAC, Qdrant + BM25 RRF
│   └── qa_engine.py               # Grounded Q&A engine, citations, refusal, JSONL tracing
├── traces/                        # Runtime JSONL traces (git-ignored)
├── .env.example                   # Environment variable template (Ollama / OpenAI-compatible)
├── .gitignore
├── docker-compose.yml             # Local Qdrant vector database service
├── pyproject.toml
└── README.md
```

---

## Corpus & Access Control Design

The repository includes **32 company documents** across **5 departments** (`hr`, `engineering`, `finance`, `legal`, `executive`):

* **Roles Supported:** `intern`, `employee`, `finance`, `executive`
* **Inline Frontmatter (`.md` / `.txt`):** Declares `allowed_roles` and `department` in YAML frontmatter.
* **Sidecar ACL (`data/raw/permissions.json`):** Declares permissions for binary `.docx` and `.pdf` documents.
* **Fail-Closed Verification:** Documents without declared permissions (`m_and_a_strategy.txt` and `board_minutes.pdf`) automatically default to `["executive"]`.

---

## Quickstart (100% Zero-Cost Local Setup)

### 1. Prerequisites
* **Python 3.12+** & [`uv`](https://docs.astral.sh/uv/)
* **Docker Desktop** (for Qdrant)
* [**Ollama**](https://ollama.com/) (for local embeddings & LLM inference at $0 cost)

### 2. Start Services & Pull Models
```bash
# Start Qdrant vector database
docker compose up -d

# Start Ollama and pull embedding + generation models
brew services start ollama
ollama pull nomic-embed-text
ollama pull llama3.2:3b
```

### 3. Configure Environment & Dependencies
```bash
cp .env.example .env
uv sync
source .venv/bin/activate
```

*(Note: Because the client uses the OpenAI-compatible SDK, you can switch from local Ollama to OpenAI, Groq, or any compatible endpoint by updating `LLM_BASE_URL`, `LLM_API_KEY`, and `LLM_MODEL` in `.env` without changing code.)*

### 4. Run Interactive Q&A CLI
```bash
PYTHONPATH=. python src/qa_engine.py
```

#### Example Grounded Response (`user_role="intern"`)
```json
{
  "question": "What is the dinner meal cap?",
  "user_role": "intern",
  "answer": "The dinner meal cap is $30 per day [1].",
  "citations": [
    {
      "ref": 1,
      "doc_id": "employee_handbook",
      "title": "Employee Handbook",
      "chunk_id": "employee_handbook:1",
      "excerpt": "Employees traveling on company business may expense up to $75 per day for meals. Alcohol is not reimbursable.\n\n| Meal Type | Daily Cap | Receipt Required |\n| :--- | :--- | :--- |\n| Breakfast | $20 | Over $15 |\n| Lunch | $25 | Over $15 |\n| Dinner | $30 | Always |"
    }
  ],
  "grounded": true,
  "trace_id": "tr_ca7dab"
}
```

#### Example Permission Refusal (`user_role="intern"`)
```json
{
  "question": "What was Q3 revenue?",
  "user_role": "intern",
  "answer": "I don't have enough information to answer that.",
  "citations": [],
  "grounded": false,
  "trace_id": "tr_c07d19"
}
```

---

## Evaluation & Performance Metrics

Evaluated across **28 test cases** (including **8 RBAC permission traps** and unanswerable queries) over **32 indexed documents** (`nomic-embed-text` + `llama3.2:3b` on macOS):

| Category | Metric | Result | CI Threshold | Status |
| :--- | :--- | :--- | :--- | :--- |
| **Retrieval Accuracy** | Recall@5 | `1.0000` | `>= 0.85` | PASS |
| **Retrieval Accuracy** | MRR | `1.0000` | `>= 0.75` | PASS |
| **Answer Quality** | Answer Correctness | `0.9286` | `>= 0.85` | PASS |
| **Grounding** | Citation Accuracy | `1.0000` | `>= 0.90` | PASS |
| **Grounding** | Faithfulness | `0.9168` | `>= 0.90` | PASS |
| **Security & RBAC** | Permission Leak Rate | `0.0000` (0 leaks) | `== 0.00` | PASS |
| **Latency (End-to-End)** | P50 Latency | `432 ms` | `< 3000 ms` | PASS |
| **Latency (End-to-End)** | P95 Latency | `746 ms` | `< 6000 ms` | PASS |

### Run the Eval Suite Locally
```bash
# Run against live Ollama models
PYTHONPATH=. python evals/run_evals.py

# Run deterministic fast CI mode (used in GitHub Actions PR checks)
PYTHONPATH=. EVAL_MOCK_LLM=1 python evals/run_evals.py
```

---

## Experiments & Failure Analysis

See [`notebooks/rag_experiments.ipynb`](notebooks/rag_experiments.ipynb) for detailed benchmarks and code covering:
1. **Structure-Aware vs. Fixed-Size Chunking:** Eliminating mid-row table splits and preserving heading paths.
2. **Semantic-Only vs. Keyword-Only (BM25) vs. Hybrid RRF:** Demonstrating improved `Recall@1` and `MRR` over single-modality retrieval.
3. **Iterative Eval Failure Fixes:** Resolving mid-table citation truncation, `qwen3:8b` reasoning-token latency spikes (`98.5s` → `0.89s` P95), distractor over-citation (`top_k=5` → `top_k=3`), and faithfulness phrasing drift.

