# RAGScope — System Architecture

> **MSc Data Science Dissertation · Leeds Beckett University · 2026**  
> Design Science Research artefact

---

## Table of Contents

- [Overview](#overview)
- [Technology Stack](#technology-stack)
- [Repository Layout](#repository-layout)
- [High-Level Architecture](#high-level-architecture)
- [Service Layer (Docker)](#service-layer-docker)
- [Module Dependency Map](#module-dependency-map)
- [Pipeline Stages](#pipeline-stages)
  - [Stage 0 — Configuration](#stage-0--configuration)
  - [Stage 1 — Data Ingestion](#stage-1--data-ingestion)
  - [Stage 2 — Query Execution](#stage-2--query-execution)
  - [Stage 3 — Telemetry](#stage-3--telemetry)
  - [Stage 4 — Evaluation](#stage-4--evaluation)
  - [Stage 5 — Dashboard](#stage-5--dashboard)
  - [Stage 6 — Experiments](#stage-6--experiments)
- [Data Flow Diagrams](#data-flow-diagrams)
  - [Ingestion Data Flow](#ingestion-data-flow)
  - [Query Execution Data Flow](#query-execution-data-flow)
- [Component Reference](#component-reference)
  - [config/settings.py](#configsettingspy)
  - [config/hardware.py](#confighardwarepy)
  - [pipeline/embeddings.py](#pipelineembeddingspy)
  - [pipeline/vectorstore.py](#pipelinevectorstorepy)
  - [graph/build_graph.py (offline graph builder)](#graphbuild_graphpy-offline-graph-builder)
  - [pipeline/maintenance.py and scripts/reset_data.py](#pipelinemaintenancepy-and-scriptsreset_datapy)
  - [pipeline/retrieval/dense.py](#pipelineretrievaldensepy)
  - [pipeline/retrieval/hybrid.py](#pipelineretrievalhybridpy)
  - [pipeline/retrieval/graph.py](#pipelineretrievalgraphpy)
  - [pipeline/generation/llm\_client.py](#pipelinegenerationllm_clientpy)
  - [pipeline/generation/llama3.py and mistral.py](#pipelinegenerationllama3py-and-mistralpy)
  - [pipeline/ingestion.py](#pipelineingestionpy)
  - [pipeline/rag.py](#pipelineragpy)
  - [telemetry/timer.py](#telemetrytimerpy)
  - [telemetry/token\_counter.py](#telemetrytoken_counterpy)
  - [telemetry/logger.py](#telemetryloggerpy)
  - [evaluation/ragas\_runner.py](#evaluationragas_runnerpy)
  - [evaluation/hallucination\_score.py](#evaluationhallucination_scorepy)
  - [evaluation/metrics.py](#evaluationmetricspy)
  - [evaluation/benchmark.py](#evaluationbenchmarkpy)
  - [dashboard/app.py and pages/](#dashboardapppy-and-pages)
  - [experiments/run\_2x2\_factorial.py](#experimentsrun_2x2_factorialpy)
  - [experiments/analyse\_results.py](#experimentsanalyse_resultspy)
- [Design Principles](#design-principles)
- [Experimental Conditions](#experimental-conditions)
- [Configuration Reference](#configuration-reference)
- [Key References](#key-references)

---

## Overview

RAGScope is a modular, framework-agnostic observability and evaluation platform for Retrieval-Augmented Generation (RAG) systems. The platform was designed and implemented following the **Design Science Research Methodology** (Peffers et al., 2007) as the primary research artefact for an MSc Data Science dissertation investigating RQ1–RQ3.

The system integrates five concerns into a single cohesive platform:

1. **Data preparation** — the BioASQ corpus, and optionally your own documents, loaded, cleaned, chunked, embedded and indexed
2. **RAG query execution** — any Ollama model with dense, hybrid or graph retrieval, fully instrumented (the experiment crossed two LLMs with dense and hybrid retrieval)
3. **Real-time telemetry** — per-stage latency, token counts, and cost at every query
4. **Automated evaluation** — RAGAS metrics and composite hallucination risk scoring
5. **Observability interface** — interactive Streamlit dashboard and experiment analysis tooling

---

## Technology Stack

| Layer | Technology | Purpose |
|---|---|---|
| Language | Python 3.12 | Core pipeline and evaluation |
| Package Manager | [uv](https://docs.astral.sh/uv) | Dependency management, venv, lockfile (`uv.lock`) |
| Containerisation | [Docker](https://docker.com) + [Compose](https://docs.docker.com/compose/) | Reproducible, isolated service orchestration |
| LLM Inference | [Ollama](https://ollama.com) | Local model serving: Llama 3 8B and Mistral 7B in the research configuration, 3B models in the CPU default. Runs on the **host** machine, not as a Compose service (containers reach it via `host.docker.internal`) |
| Embeddings | `sentence-transformers` (`all-MiniLM-L6-v2`) | Dense vector generation |
| Vector DB | [ChromaDB](https://trychroma.com) | Embedding storage & similarity search: embedded in the app by default, or a separate server (the Compose service) |
| Sparse Retrieval | `rank_bm25` | BM25 scoring for hybrid retrieval |
| Hybrid Fusion | Custom RRF implementation | Reciprocal Rank Fusion |
| Evaluation | [RAGAS](https://docs.ragas.io) | Context relevance, faithfulness, correctness (judge: Qwen2.5 7B in the research configuration, `qwen2.5:1.5b` by default) |
| Telemetry | Custom JSON logger | Query-level instrumentation store |
| Dashboard | [Streamlit](https://streamlit.io) | Interactive real-time visualisation |
| Data Processing | `pandas`, `numpy` | Benchmark loading and analysis |
| Visualisation | `plotly` | Dashboard charts, heatmaps, and Sankey process-flow diagrams |
| Statistics | `statsmodels` | OLS trendlines on dashboard scatter plots |
| Knowledge graph | `networkx`; [docling-graph](https://github.com/docling-project/docling-graph) (optional, build only) | Graph retrieval; offline entity and relation extraction |
| Documents | `pypdf` | Text extraction from your own PDFs |

---

## Repository Layout

```
ragscope/
│
├── README.md
├── CITATION.cff                   # Citation metadata ("Cite this repository" on GitHub)
├── pyproject.toml                 # Project metadata & dependencies (uv); optional extra: graph
├── uv.lock                        # Pinned lockfile — commit this for reproducibility
├── .env.example                   # Default configuration: small models, CPU-only, embedded ChromaDB
├── .env.research.example          # The dissertation configuration (Llama 3, Mistral, Qwen2.5 7B judge)
├── .dockerignore
├── .gitignore
├── LICENSE
│
├── docker-compose.yml             # The two services, ragscope (app) and chromadb, plus watch mode for development (Ollama runs on the host)
│
├── docker/                        # Per-service Dockerfiles
│   ├── app/
│   │   └── Dockerfile             # RAGScope app image (Python 3.12, uv-installed deps)
│   └── scripts/
│       └── entrypoint.sh          # Container startup: waits for host Ollama + ChromaDB to be reachable
│
├── config/
│   ├── settings.py                # All settings, read from .env (defaults: CPU profile)
│   └── hardware.py                # GPU detection: says which settings would use a GPU
│
├── scripts/
│   ├── fetch_index.py             # Download the prebuilt index instead of running ingestion
│   ├── package_index.py           # Maintainer tool: build the index archive for a release
│   ├── fetch_example_documents.py # Five CC BY papers from PubMed Central, to try document ingestion
│   └── reset_data.py              # Clear your documents or the knowledge graph, to rebuild them
│
├── data/                          # Dataset loading and preprocessing
│   ├── loaders/
│   │   ├── bioasq.py              # BioASQ corpus + 3-role query loader
│   │   └── documents.py           # Your own PDF / .txt / .md files
│   ├── preprocessing/
│   │   ├── chunker.py             # Text chunking strategies
│   │   └── cleaner.py             # Text normalisation utilities
│   ├── documents/                 # Your own files for --corpus documents (git-ignored)
│   ├── graph/                     # Knowledge graphs used by graph retrieval (git-ignored)
│   └── raw/                       # Downloaded datasets (git-ignored)
│
├── pipeline/                      # Core RAG pipeline
│   ├── ingestion.py               # Document ingestion orchestrator
│   ├── knowledge_base.py          # BioASQ benchmark vs. your documents: collection, BM25 file, graph
│   ├── maintenance.py             # Clearing your documents' index and the knowledge graph
│   ├── graph_jobs.py              # Background graph builds started from the dashboard
│   ├── embeddings.py              # Embedding generation wrapper
│   ├── vectorstore.py             # ChromaDB interface (embedded or server)
│   ├── retrieval/
│   │   ├── dense.py               # Dense retrieval (vector similarity)
│   │   ├── hybrid.py              # Hybrid retrieval (BM25 + RRF)
│   │   └── graph.py               # Graph retrieval (entity seeding + Personalized PageRank)
│   ├── generation/
│   │   ├── __init__.py            # build_llm_client(): picks the client for a model tag
│   │   ├── llm_client.py          # Ollama API wrapper and the generic RAG prompt
│   │   ├── llama3.py              # Llama 3 (8B) prompt template
│   │   └── mistral.py             # Mistral 7B prompt template
│   └── rag.py                     # End-to-end query pipeline orchestrator
│
├── graph/                         # Offline knowledge-graph builder (uv sync --extra graph)
│   ├── build_graph.py             # Extract entities and relations; resumable; sample, --all or --kb documents
│   ├── builder_config.py          # Extraction settings, paths and the 300-chunk sample
│   ├── biomed_template.py         # Biomedical entity and relation schema
│   ├── lightrag_compare.py        # LightRAG comparison
│   └── lightrag_results.md        # Its results
│
├── telemetry/                     # Instrumentation layer
│   ├── logger.py                  # Structured JSON telemetry logger
│   ├── timer.py                   # Stage-level latency profiling
│   ├── token_counter.py           # Token usage and cost estimation
│   └── store/                     # Telemetry output (git-ignored)
│
├── evaluation/                    # Evaluation framework
│   ├── ragas_runner.py            # RAGAS metric computation wrapper
│   ├── metrics.py                 # Metric aggregation and scoring
│   ├── hallucination_score.py     # Composite hallucination risk scorer
│   └── benchmark.py               # 200-query benchmark runner
│
├── dashboard/                     # Streamlit observability dashboard
│   ├── app.py                     # Main Streamlit application entry point
│   ├── pages/
│   │   ├── 01_live_monitor.py     # Ask a question; answer, scores, pipeline flow Sankey, graph path
│   │   ├── 02_query_explorer.py   # Per-query drill-down view + pipeline flow Sankey
│   │   ├── 03_benchmark_results.py # Benchmark results: the four conditions compared
│   │   └── 04_knowledge_base.py   # Upload your documents; browse the collections and graphs
│   └── components/
│       ├── theme.py               # Shared icons (Material Symbols / inline SVG) + CSS theme
│       ├── formatting.py          # Shared number formatting (durations in s or ms)
│       ├── metric_cards.py        # Metric display components
│       ├── passages.py            # Retrieved passages: numbered as cited, with sources
│       ├── latency_chart.py       # Latency visualisation
│       └── graph_view.py          # Interactive graphs: retrieval path and entity explorer
│
├── experiments/                   # Experimental scripts
│   ├── run_2x2_factorial.py       # Full 2×2 factorial experiment runner
│   ├── analyse_results.py         # Statistical analysis (Cohen's d, etc.)
│   ├── cpu_model_selection/       # How the CPU profile's models were chosen: scripts and results
│   └── results/                   # Experiment output CSVs (git-ignored)
│
├── tests/                         # Unit and integration tests (uv run pytest)
│
└── docs/                          # Extended documentation (see the README's Documentation table)
    ├── architecture.md            # This document
    ├── installation.md            # Docker and local installation, Docker reference
    ├── configuration.md           # Settings, CPU performance, changing models
    ├── usage.md                   # Dashboard, benchmark runs, your own documents
    ├── knowledge_graph.md         # Building the graph and graph retrieval
    ├── lightrag_comparison.md     # Running the LightRAG comparison
    ├── datasets.md                # Dataset selection, sampling, and provenance
    ├── evaluation_metrics.md      # RAGAS + hallucination risk metric definitions
    └── images/
        └── ragscope_system_architecture.svg  # System architecture diagram
```

---

## High-Level Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                            RAGScope Platform                                 │
│                                                                             │
│  ┌──────────────────┐   ┌──────────────────┐   ┌───────────────────────┐  │
│  │  Data Ingestion  │   │  Query Pipeline  │   │  Evaluation Layer     │  │
│  │                  │   │                  │   │                       │  │
│  │  BioASQ          │   │  Query           │   │  RAGAS Runner         │  │
│  │  (PubMed         │──▶│  ├─ Dense Ret.   │──▶│  ├─ Context Rel.     │  │
│  │  abstracts)      │   │  ├─ Hybrid Ret.  │   │  ├─ Faithfulness     │  │
│  │  + own documents │   │  └─ Graph Ret.   │   │  ├─ Correctness       │  │
│  │  Clean → Chunk   │   │  LLM Generation  │   │  └─ Hallucin. Risk   │  │
│  │  Embed → Upsert  │   │  ├─ Llama 3      │   │                       │  │
│  └──────────────────┘   │  └─ Mistral 7B   │   └───────────┬───────────┘  │
│                         └────────┬─────────┘               │              │
│                                  │                          │              │
│  ┌───────────────────────────────▼──────────────────────────▼──────────┐  │
│  │                       Telemetry Layer                                │  │
│  │   Timer │ TokenCounter │ TelemetryLogger → JSON Store               │  │
│  └──────────────────────────────────┬───────────────────────────────── ┘  │
│                                     │                                      │
│  ┌──────────────────────────────────▼───────────────────────────────────┐  │
│  │              Streamlit Observability Dashboard                        │  │
│  │  Live Monitor │ Query Explorer │ Benchmark Results │ Knowledge Base   │  │
│  └──────────────────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────────────────┘
```

The generators shown are the two the experiment used; any model that Ollama serves can generate (see [configuration.md](configuration.md#changing-models)). Graph retrieval and your own documents were added after the experiment ([knowledge_graph.md](knowledge_graph.md), [usage.md](usage.md#asking-questions-about-your-own-documents)).

---

## Service Layer (Docker)

The platform is composed of two Docker services, both defined in `docker-compose.yml`. The `ragscope` service mounts `./data` from the host, so the BM25 corpus, knowledge graph and user documents survive container rebuilds. Its `develop.watch` section serves development: `docker compose up --watch` syncs code edits into the container and rebuilds the image when `pyproject.toml` or `uv.lock` change:

| Service | Image | Port | Responsibility |
|---|---|:---:|---|
| `chromadb` | `chromadb/chroma:1.5.9` | 8000 | Persistent vector store (embedding storage and ANN search) |
| `ragscope` | `docker/app/Dockerfile` (target `app`) | 8501 | Main application (pipeline + evaluation + dashboard) |

`docker/app/Dockerfile` is a two-stage build: a `builder` stage installs the locked dependencies with uv (without optional extras), and the slim `app` stage copies the resulting virtual environment and runs the dashboard. The CPU-only PyTorch build is selected for Linux in `pyproject.toml`, so the image carries no CUDA libraries.

Ollama is deliberately **not** a Docker service. It runs on the host machine — the operator pulls the models named in `.env` there once (for example `llama3.2:3b` and `qwen2.5:1.5b` for the CPU profile, or `llama3`, `mistral` and `qwen2.5:7b` for the research configuration) before starting the stack — and the `ragscope` container reaches it at `http://host.docker.internal:11434` via the `extra_hosts: host.docker.internal:host-gateway` entry in the compose file. This keeps LLM inference on host compute without an extra virtualisation layer, at the cost of the host needing Ollama installed and running independently of `docker compose up`.

Services communicate over an internal bridge network (`ragscope_net`). The `ragscope` service depends on `chromadb` reaching a healthy state before starting, enforced by a Docker Compose `condition: service_healthy` dependency declaration. It does **not** wait on an Ollama container (there isn't one) — instead, `docker/scripts/entrypoint.sh` polls the host's Ollama HTTP API directly and fails fast with a diagnostic message if no model is available there.

**Startup order:**

```
chromadb (healthy) ──▶ ragscope entrypoint polls host Ollama for a pulled model ──▶ ragscope (starts dashboard)
```

---

## Module Dependency Map

```
config/settings.py
    │
    ├── data/preprocessing/cleaner.py
    ├── data/preprocessing/chunker.py
    │       │
    │       ├── data/loaders/bioasq.py
    │       └── data/loaders/documents.py
    │
    ├── pipeline/embeddings.py
    ├── pipeline/vectorstore.py
    │
    ├── pipeline/retrieval/dense.py ──────┐
    ├── pipeline/retrieval/hybrid.py ─────┤
    ├── pipeline/retrieval/graph.py ──────┤
    │                                     │
    ├── pipeline/generation/llm_client.py │
    ├── pipeline/generation/llama3.py ────┤
    ├── pipeline/generation/mistral.py ───┤
    │                                     │
    ├── pipeline/ingestion.py             │
    ├── pipeline/knowledge_base.py        │
    │                                     │
    ├── telemetry/timer.py                │
    ├── telemetry/token_counter.py        │
    ├── telemetry/logger.py               │
    │                                     │
    ├── evaluation/ragas_runner.py        │
    ├── evaluation/hallucination_score.py │
    ├── evaluation/metrics.py             │
    ├── evaluation/benchmark.py           │
    │                                     │
    └── pipeline/rag.py ◀─────────────────┘  (central orchestrator)
            │
            ├── dashboard/app.py
            │   ├── dashboard/pages/01_live_monitor.py
            │   ├── dashboard/pages/02_query_explorer.py
            │   ├── dashboard/pages/03_benchmark_results.py
            │   └── dashboard/pages/04_knowledge_base.py
            │
            └── experiments/run_2x2_factorial.py
                    └── experiments/analyse_results.py
```

---

## Pipeline Stages

### Stage 0 — Configuration

**Module:** `config/settings.py`

All runtime configuration is centralised in a single Pydantic `Settings` class loaded from the `.env` file. No module reads `os.environ` directly — all configuration flows through the `settings` singleton.

```python
from config.settings import settings

print(settings.ollama_base_url)    # http://host.docker.internal:11434
print(settings.top_k)              # 5
print(settings.retrieval_strategy) # "hybrid"
```

The settings class validates types and raises clear errors at startup on misconfiguration, preventing silent failures deep in the pipeline.

---

### Stage 1 — Data Ingestion

**Entry point:** `pipeline/ingestion.py` → `ingest_corpus()`  
**CLI:** `uv run python pipeline/ingestion.py --corpus all`

Ingestion is a streaming pipeline that processes documents in mini-batches to keep peak RAM consumption bounded regardless of corpus size.

**Substeps:**

| Step | Module | Description |
|---|---|---|
| Load | `data/loaders/bioasq.py`, `data/loaders/documents.py` | Download BioASQ passages from Hugging Face Datasets, or read your own PDF, text and Markdown files |
| Deduplicate | `pipeline/ingestion.py` | Track seen passage IDs in a set and skip repeats (a defensive guard) |
| Clean | `data/preprocessing/cleaner.py` | Strip HTML, normalise unicode, collapse whitespace |
| Chunk | `data/preprocessing/chunker.py` | Token-bounded overlapping chunks via tiktoken |
| Embed | `pipeline/embeddings.py` | Dense vectors using `all-MiniLM-L6-v2` (384d, L2-normalised) |
| Upsert | `pipeline/vectorstore.py` | ChromaDB upsert, embedded or over HTTP (idempotent; cosine distance collection) |
| BM25 index | `pipeline/ingestion.py` | JSONL corpus persisted to `data/bm25_corpus.jsonl` |
| Manifest | `pipeline/ingestion.py` | `data/ingestion_manifest.json`, with the run's statistics |

**Memory profile:** peak ≈ `embed_batch_size × avg_chunk_bytes + embed_batch_size × 384 × 4 bytes`. Default `embed_batch_size=256` ≈ 2.4 MB — safe on any consumer machine.

---

### Stage 2 — Query Execution

**Entry point:** `pipeline/rag.py` → `RAGPipeline.query()`

The `RAGPipeline` class is the single entry point for all query execution — used by the dashboard and the experiment runner.

**Execution sequence:**

```
user query
    │
    ▼
[1] Retrieve top-k chunks
    ├── dense:  embed query → ChromaDB ANN search
    ├── hybrid: dense + BM25 → Reciprocal Rank Fusion
    └── graph:  entity seeds → Personalized PageRank → chunks
                (fused with dense by Reciprocal Rank Fusion by default)
    │
    ▼
[2] Build prompt
    └── query + retrieved chunk texts injected via model-specific template
    │
    ▼
[3] LLM generation (Ollama local inference)
    ├── llama3   — Llama 3 chat template (<|begin_of_text|> … <|eot_id|>)
    ├── mistral  — [INST] / [/INST] chat template
    └── any other Ollama tag — generic prompt
    │
    ▼
[4] Token counting + cost estimation
    │
    ▼
[5] RAGAS evaluation
    ├── context_relevance
    ├── answer_faithfulness
    └── answer_correctness (if ground truth supplied)
    │
    ▼
[6] Hallucination risk scoring
    └── 1 − (0.6 × faithfulness + 0.4 × context_relevance)
    │
    ▼
[7] Telemetry record built and written to JSON store
    │
    ▼
RAGResult returned to caller
```

---

### Stage 3 — Telemetry

**Modules:** `telemetry/timer.py`, `telemetry/token_counter.py`, `telemetry/logger.py`

Every query execution is fully instrumented. Telemetry is collected **inline** with query execution — not in a separate thread or process — so timing measurements are accurate and there is no asynchronous complexity.

**`Timer`** is a context manager that records wall-clock elapsed time in milliseconds:

```python
with Timer("retrieval") as t:
    chunks = retriever.retrieve(query)
# t.elapsed_ms is now populated
```

**`TokenCounter`** uses tiktoken (`cl100k_base`) to count prompt and completion tokens and computes cost estimates from the configurable per-token rate table.

**`TelemetryLogger`** serialises a complete flat record dict to an individual `.json` file in `telemetry/store/`. The flat schema is designed for direct ingestion into `pandas.DataFrame` during analysis.

**Telemetry record schema** (selected fields):

| Field | Type | Description |
|---|---|---|
| `record_id` | str | UUID4 stable identifier |
| `timestamp_utc` | str | ISO-8601 UTC timestamp |
| `query` | str | Raw query text |
| `dataset` | str | Source benchmark dataset |
| `llm_model` | str | The Ollama model tag, e.g. `llama3` or `mistral` |
| `retrieval_strategy` | str | `dense`, `hybrid` or `graph` |
| `embed_query_ms` | float | Query embedding time |
| `vector_search_ms` | float | ChromaDB ANN search time (dense retrieval only; 0 for hybrid) |
| `dense_search_ms` | float | Dense candidate search time (hybrid retrieval only; 0 for dense) |
| `bm25_search_ms` | float | BM25 scoring time (hybrid retrieval only; 0 for dense) |
| `rrf_fusion_ms` | float | Reciprocal Rank Fusion merge time (hybrid retrieval only; 0 for dense) |
| `retrieval_ms` | float | Total retrieval wall-clock time (sum of the applicable sub-stages above) |
| `generation_ms` | float | LLM generation wall-clock time |
| `evaluation_ms` | float | RAGAS evaluation wall-clock time (0 if evaluation was skipped) |
| `e2e_ms` | float | End-to-end pipeline latency — retrieval + generation + evaluation, taken directly from the `Timer` wrapping the whole of `RAGPipeline.query()`, not recomputed from the other fields |
| `prompt_tokens` | int | Tokens in the full prompt |
| `completion_tokens` | int | Tokens in the generated response |
| `estimated_cost_usd` | float | Cost estimate in USD |
| `context_relevance` | float | RAGAS context relevance score |
| `answer_faithfulness` | float | RAGAS answer faithfulness score |
| `answer_correctness` | float | RAGAS answer correctness score |
| `hallucination_risk` | float | Composite risk score [0, 1] |
| `retrieved_chunks` | list | Top-k chunk IDs, texts (truncated), and scores |

Graph retrieval adds its own timings (`graph_seed_ms`, `graph_traverse_ms`, `graph_score_ms`, `graph_path_ms`) and diagnostics, among them `graph_seeds_found`, `graph_subgraph_nodes` and `graph_chunks_from_graph_leg`, the number of returned chunks that only the graph found.

> **Note:** `e2e_ms` includes RAGAS evaluation time, which can dominate total latency (the judge LLM call(s) routinely take several seconds to tens of seconds — often longer than retrieval and generation combined). Records written before this was corrected only sum `retrieval_ms + generation_ms` and will understate `e2e_ms` for queries that ran evaluation; the dashboard's Query Explorer flags this for older records where it's detectable.

---

### Stage 4 — Evaluation

**Modules:** `evaluation/ragas_runner.py`, `evaluation/hallucination_score.py`, `evaluation/metrics.py`

**RAGAS metrics** are computed using the `RAGASRunner`, which wraps the RAGAS ≥ 0.2 `EvaluationDataset` API. The auxiliary LLM judge (`settings.ragas_judge_model`: `qwen2.5:7b` in the research configuration, `qwen2.5:1.5b` by default) is held constant across all four experimental conditions to ensure metric comparability — this is a key methodological control. An evaluation makes seven judge calls: two for context relevance, two for faithfulness and three for answer correctness. `RAGAS_RELEVANCE_JUDGE_MODEL` can give context relevance its own judge, and `RAGAS_MAX_WORKERS` limits how many calls run at once; the CPU profile uses both ([configuration.md](configuration.md#settings)).

The judge LLM is routed through local Ollama via `langchain_ollama.ChatOllama`, rebuilt fresh on every `evaluate()` call rather than cached on the runner. `ChatOllama` opens its async HTTP client once at construction, but `ragas.evaluate()` runs each call inside its own `asyncio.run(...)` (a new event loop every time); a cached client's connections stay bound to whichever loop first used them, so a shared instance across calls fails with `RuntimeError: Event loop is closed` on the second and every subsequent call. Building a new `ChatOllama` per call keeps it bound to the loop that will actually use it.

Embeddings for `AnswerCorrectness` (semantic similarity to the ground truth) reuse the pipeline's own `all-MiniLM-L6-v2` `EmbeddingGenerator` (`pipeline/embeddings.py`) via a small LangChain `Embeddings` adapter, rather than `langchain_ollama.OllamaEmbeddings` against the judge model — the judge is a chat model (`qwen2.5:7b`), and Ollama's embeddings endpoint rejects a model that wasn't loaded in embedding-serving mode. This adapter is synchronous and holds no event-loop-bound resources, so unlike the judge LLM it's safe to build once and reuse across calls. No external API calls are made anywhere in the evaluation path.

**Statistical analysis** (`evaluation/metrics.py`) is implemented in pure Python (no numpy dependency) to keep the module testable without the full ML stack:

- Descriptive statistics using linear-interpolation percentiles
- Cohen's d with pooled standard deviation
- Pearson r with pairwise missing-value exclusion

---

### Stage 5 — Dashboard

**Entry point:** `dashboard/app.py`  
**URL:** `http://localhost:8501`

The dashboard is a four-page Streamlit application providing real-time and retrospective views over the telemetry store and the ChromaDB collection.

| Page | File | Purpose |
|---|---|---|
| Live Monitor | `01_live_monitor.py` | Submit queries interactively; results persist across reruns (e.g. expanding a chunk) instead of gating on button state; the answer appears before evaluation finishes; per-query pipeline flow Sankey |
| Query Explorer | `02_query_explorer.py` | Per-query drill-down: chunks, scores, latency decomposition, pipeline flow Sankey, raw JSON |
| Benchmark Results | `03_benchmark_results.py` | Compares the four conditions from the benchmark CSVs: grouped bar of mean RAGAS scores, box plots, hallucination risk band distribution, Cohen's d effect-size chart, latency/token breakdown, Pearson correlation heatmap, per-dataset breakdown |
| Knowledge Base | `04_knowledge_base.py` | A picker over every ChromaDB collection, then three tabs: **Chunks** (one table that browses, or ranks by semantic search when a query is typed, with a row-selected detail panel); **Upload documents**; **Knowledge graph** (an entity explorer drawn as a left-to-right DAG that re-centres on click, and a retrieval trace for a question using graph retrieval alone) |

Shared visualisation components live in `dashboard/components/`:

| Component | Description |
|---|---|
| `metric_cards.py` | Modern colour-graded RAGAS scorecard tiles (icon, value, meter bar, quality badge); `similarity_meter_html()` for chunk similarity bars; 6-column telemetry row (adds Evaluation Latency) |
| `passages.py` | `render_passages()` — the retrieved passages, numbered exactly as the generation prompt numbers them ("Passage 1…"), with the passages the answer cites marked, each source named (a linked PubMed abstract, or a file and page), and scores on their true scale (cosine similarity on a meter; rank-fusion results by rank). `answer_html()` escapes the answer and tags its "Passage N" citations. Used by Live Monitor and Query Explorer |
| `formatting.py` | `format_duration()` — shows a millisecond duration in seconds from one second up ("48.01 s") and milliseconds below ("217 ms"); used by every page that displays latency |
| `latency_chart.py` | `pipeline_flow_figure()` / `pipeline_flow_sankey()` — a theme-aware Sankey of where one query's time went: end to end → retrieval, generation, evaluation, other → retrieval's steps. Fixed node positions keep labels apart; tiny stages are drawn at a minimum width with exact figures on their labels (Plotly) |
| `graph_view.py` | Interactive DAGs in one visual language. `render_retrieval_graph()`: the path graph retrieval took for a query (query, seed entities, hops, chunks reached), on Live Monitor, Query Explorer and the Knowledge Base trace view. `entity_neighbourhood()` + `render_entity_graph()`: one entity, its related entities and their source chunks, for the Knowledge Base entity explorer |

**Colour conventions used throughout the dashboard:**
- Experimental conditions (Llama3/Mistral × Dense/Hybrid) use a fixed categorical colour per condition, never reassigned by row order.
- Continuous scores (chunk similarity, RAGAS scorecard tiles) use a red→amber→green gradient — green high / red low, inverted for Hallucination Risk where lower is better. Colour lives only on marks (bars, badges) and never on plain text, since a data colour used as text colour can be illegible depending on value and theme.
- Hallucination risk bands (LOW/MEDIUM/HIGH) use the fixed banding from `evaluation/hallucination_score.py` everywhere they appear, rather than a second, differently-thresholded scheme.
- The pipeline flow Sankey colours nodes by *phase*, not per-stage: every retrieval sub-stage (embedding, dense/BM25 search, RRF fusion) is a shade of blue, LLM generation is amber, RAGAS evaluation is red — so retrieval and generation are unmistakable at a glance rather than an arbitrary per-stage rainbow. Each node's label also carries a small RETRIEVAL/GENERATION/EVALUATION caption, and a colour-swatch legend renders below the chart.

---

### Stage 6 — Experiments

**Entry point:** `experiments/run_2x2_factorial.py`

The experiment runner executes all four conditions of the 2×2 factorial design against the 200-query benchmark. Each condition is processed sequentially. Results are written to a timestamped CSV in `experiments/results/`.

**Checkpoint/resume:** after each query, the completed query ID is appended to a checkpoint JSON file. If the run is interrupted, `--resume` re-reads the checkpoint and skips completed queries.

**Analysis:** `experiments/analyse_results.py` loads the benchmark CSV and generates a structured Markdown report with descriptive stats tables, pairwise Cohen's d, and Pearson correlations. The report is the primary quantitative output for dissertation Chapter 4.

---

## Data Flow Diagrams

### Ingestion Data Flow

```
HuggingFace Hub / Local Cache
          │
          ▼
  data/loaders/*.py          ← download + load raw passages
          │
          ▼
  data/preprocessing/
    cleaner.py               ← HTML strip, unicode normalise, whitespace collapse
    chunker.py               ← token-bounded overlapping chunks (tiktoken cl100k)
          │
          ├────────────────────────────────────────────────┐
          ▼                                                ▼
  pipeline/embeddings.py                      data/bm25_corpus.jsonl
  (SentenceTransformer                        (written incrementally
   all-MiniLM-L6-v2, 384d)                    via orjson JSONL)
          │
          ▼
  pipeline/vectorstore.py
  ChromaDB upsert (embedded or server)
  (cosine distance, HNSW index)
          │
          ▼
  data/ingestion_manifest.json
  (run statistics)
```

### Query Execution Data Flow

```
User Query (str)
      │
      ├─────────────────────────────────────┐
      │  Dense path                         │  Hybrid path
      ▼                                     ▼
pipeline/embeddings.py          pipeline/embeddings.py
  embed_query() → [384d]          embed_query() → [384d]
      │                                     │
      ▼                                     ├──▶ ChromaDB ANN search (top-50)
pipeline/vectorstore.py                     │
  query() → RetrievedChunk[]               ├──▶ BM25Okapi.get_scores() (top-50)
                                            │
                                            ▼
                                       Reciprocal Rank Fusion
                                       rrf(r) = 1/(60 + rank)
                                       → merged RetrievedChunk[]
      │                                     │
      └─────────────────────────────────────┘
                       │
                       ▼
           pipeline/generation/{llama3,mistral}.py
           prompt template + Ollama /api/generate
                       │
                       ▼
           GenerationResponse
           {text, prompt_tokens, completion_tokens, generation_ms}
                       │
              ┌────────┴─────────┐
              ▼                  ▼
    telemetry/              evaluation/
    token_counter.py        ragas_runner.py
    timer.py                hallucination_score.py
              │                  │
              └────────┬─────────┘
                       ▼
           telemetry/logger.py
           build_record() → {record_id}.json
                       │
                       ▼
               RAGResult returned
```

Graph retrieval (`pipeline/retrieval/graph.py`) is a third path: it matches the query to entities in the knowledge graph, runs Personalized PageRank around them and scores the chunks those entities came from, then fuses that ranking with the dense one by default ([knowledge_graph.md](knowledge_graph.md#how-graph-retrieval-works)). Generation goes through `pipeline/generation/llama3.py` or `mistral.py` for those two tags, and through the generic `OllamaClient` for any other.

---

## Component Reference

### `config/settings.py`

| Symbol | Type | Description |
|---|---|---|
| `Settings` | `BaseSettings` | Pydantic settings class; reads from `.env` |
| `settings` | `Settings` | Module-level singleton; import this everywhere |
| `settings.ensure_dirs()` | method | Creates `telemetry_store_dir` and cache dirs if absent |
| `settings.chroma_url` | property | Derived `http://{host}:{port}` string |

---

### `config/hardware.py`

Detects a GPU and says which settings would use it. It never changes a setting.

| Symbol | Type | Description |
|---|---|---|
| `detect_gpu()` | function | Apple silicon, or NVIDIA via `nvidia-smi` or CUDA in PyTorch → `GpuInfo(name, embedding_device)`, else `None`. Cached |
| `setup_advice(cfg, gpu)` | function | Lines of advice: research configuration and `EMBEDDING_DEVICE` when a GPU is idle, `OLLAMA_NUM_GPU=0` left on, or research models on a CPU |
| `judge_comparability_warning(cfg)` | function | Warning when either judge is not `qwen2.5:7b`, the published judge |
| `current_advice()` / `log_setup_advice()` | function | Advice for this machine and `settings`; empty inside Docker. Shown on the dashboard home page and logged by the benchmark runner and ingestion |

`uv run python -m config.hardware` prints the advice.

---

### `pipeline/embeddings.py`

| Symbol | Type | Description |
|---|---|---|
| `EmbeddingGenerator` | class | SentenceTransformer wrapper |
| `.embed(text)` | method | Embed one string → `list[float]` (384d, L2-normalised) |
| `.embed_batch(texts)` | method | Vectorised batch embedding with progress bar for >500 inputs |
| `.embed_query(query)` | method | Alias for `embed()` — semantic distinction for clarity |
| `get_embedding_generator()` | function | Returns module-level singleton; initialises on first call |

**Model:** `all-MiniLM-L6-v2` — 384-dimensional, compatible with ChromaDB cosine distance, fast on CPU.

---

### `pipeline/vectorstore.py`

| Symbol | Type | Description |
|---|---|---|
| `VectorStore` | class | ChromaDB client wrapper: in-process (`PersistentClient`, `CHROMA_MODE=embedded`) or a server (`HttpClient`, `CHROMA_MODE=http`) |
| `.add_chunks(chunks, embeddings)` | method | Batch upsert; idempotent by chunk_id |
| `.query(query_embedding, top_k)` | method | Cosine ANN search; returns `list[RetrievedChunk]` |
| `.count()` | method | Total chunks in the collection |
| `.count_where(where)` | method | Count chunks matching a metadata filter, without transferring documents/embeddings |
| `.get_chunks(where, limit, offset)` | method | Plain metadata-filtered browse (not similarity-ranked) — powers the Knowledge Base chunk browser; returned `RetrievedChunk.score` is always 0.0 |
| `.metadata_values(key)` | method | Chunk count per distinct value of a metadata field (e.g. `source`, `dataset`), for the Knowledge Base filter |
| `.list_collections()` | method | Every collection on the ChromaDB instance, with chunk count and distance metric |
| `.embedding_dimension()` | method | Dimensionality of a stored embedding, read directly from the collection (`None` if empty) |
| `.reset()` | method | Delete and recreate collection (destructive) |
| `RetrievedChunk` | dataclass | `chunk_id`, `text`, `score` (cosine sim [0,1], or an RRF value for hybrid and graph), `score_kind`, `metadata` |
| `get_vector_store()` | function | Module-level singleton |

**Distance conversion:** ChromaDB returns cosine distance ∈ [0, 2]. The wrapper converts to similarity via `max(0, 1 − distance/2)` so scores are always in [0, 1].

**Stale-collection recovery:** every method above is wrapped by a `_reconnect_on_stale_collection` decorator. `get_or_create_collection` caches a handle bound to the collection's UUID at connect time; if another process deletes and recreates the collection under the same name (e.g. `ingestion.py --reset`, or `VectorStore.reset()` from a different session) while this instance is alive, the server assigns a new UUID and the cached handle starts raising `NotFoundError` on every call even though a collection with that name exists again. The decorator catches this, re-fetches the collection by name, and retries once — transparent to the caller.

> A previous `list_documents()` method (a full-collection scan via a dummy zero-vector similarity query, reading a `metadata["source"]` field that nothing in the ingestion pipeline ever sets) has been removed — it was dead code backing a non-functional "browse documents" UI that has since been replaced by the Knowledge Base page's real, metadata-filtered browser above.

---

### `graph/build_graph.py` (offline graph builder)

Extracts entities and relations per chunk with docling-graph (`uv sync --extra graph`) and composes them into the graph that `pipeline/retrieval/graph.py` reads.

| Option | Meaning |
|---|---|
| *(none)* | Build over the 300-chunk sample, selected from `data/bm25_corpus.jsonl` by `builder_config.select_sample()` (about 1 h on an Apple M5 GPU) |
| `--sample N` | A sample of N chunks instead of 300 |
| `--all` | Build over every chunk in `data/bm25_corpus.jsonl` (30,850 chunks, about 100 h) |
| `--kb documents` | Build your documents' graph, from `data/bm25_documents.jsonl` into `data/graph/documents/` |
| `--limit N` | Extract at most N new chunks this run |
| `--retry-failed` | Retry chunks whose extraction failed earlier |
| `--publish-every N` | Re-publish the graph every N chunks (default 500) |
| `--publish-only` | Rebuild the graph files from saved extractions, without the model |
| `--concurrency N` | Concurrent Ollama requests (default 4) |

Each chunk's result is saved to the graph folder's `extractions/` as it completes, so builds resume after interruption. `publish()` composes the saved extractions into `graph.json`, `node_to_chunks.json` and `manifest.json`, written atomically. A build still in progress never replaces a larger live graph, and no publish replaces a graph with an empty one. A `build.pid` file stops two builds of the same graph running at once.

Each `KnowledgeBase` (`pipeline/knowledge_base.py`) names its graph files (`graph_path`, `node_chunks_path`), and `RAGPipeline` passes them to `build_retriever(..., graph_paths=...)`, so graph retrieval works for any knowledge base whose graph has been built (`KnowledgeBase.has_graph`). `pipeline/graph_jobs.py` starts, monitors and stops builds as background processes for the dashboard; **Save and index** uses it to build your documents' graph.

### `pipeline/maintenance.py` and `scripts/reset_data.py`

| Symbol | Description |
|---|---|
| `clear_documents(delete_files=False)` | Empty the `ragscope_documents` collection and remove its BM25 file, manifest and knowledge graph (stopping a build in progress); optionally delete the uploaded files |
| `clear_graph(delete_extractions=False)` | Remove the BioASQ graph files; optionally the saved extractions (forcing re-extraction) |

`scripts/reset_data.py --documents / --graph` is the command-line front end (with confirmation); the Knowledge Base page offers the same with a confirmation checkbox. Neither touches the BioASQ index.

### `pipeline/retrieval/dense.py`

| Symbol | Type | Description |
|---|---|---|
| `DenseRetriever` | class | Pure vector similarity retrieval |
| `.retrieve(query, top_k)` | method | Embeds query; queries ChromaDB; returns `(chunks, telemetry_dict)` |

**Telemetry keys returned:** `strategy`, `top_k`, `embed_query_ms`, `vector_search_ms`, `retrieval_ms`, `chunks_retrieved`, `top_score`, `mean_score`.

---

### `pipeline/retrieval/hybrid.py`

| Symbol | Type | Description |
|---|---|---|
| `HybridRetriever` | class | BM25 + Dense + RRF fusion |
| `.build_bm25_index(ids, texts)` | method | Builds in-memory `BM25Okapi` index; call after loading BM25 corpus |
| `.retrieve(query, top_k)` | method | Full hybrid retrieval; returns `(chunks, telemetry_dict)` |
| `RRF_K` | constant | `60` — Cormack et al. (2009) smoothing constant |
| `_tokenise(text)` | function | Whitespace lowercased tokeniser for BM25 |

**RRF formula:**
```
rrf_score(chunk) = dense_weight × 1/(60 + dense_rank)
                 + bm25_weight  × 1/(60 + bm25_rank)
```

**Telemetry keys:** all dense keys plus `dense_search_ms`, `bm25_search_ms`, `rrf_fusion_ms`, `dense_candidates`, `bm25_candidates`, `dense_weight`, `bm25_weight`.

---

### `pipeline/retrieval/graph.py`

| Symbol | Type | Description |
|---|---|---|
| `GraphRetriever` | class | Entity seeding, Personalized PageRank and chunk scoring, optionally fused with dense retrieval |
| `.retrieve(query, top_k)` | method | Returns `(chunks, telemetry_dict)`; the telemetry includes the path the walk took, for the dashboard |

**Telemetry keys:** `strategy`, `fuse_dense`, `embed_query_ms`, `dense_search_ms`, `graph_seed_ms`, `graph_traverse_ms`, `graph_score_ms`, `rrf_fusion_ms`, `retrieval_ms`, `graph_seeds_found`, `graph_subgraph_nodes`, `graph_subgraph_edges`, `graph_candidate_chunks`, `graph_chunks_from_graph_leg` and `graph_path`, among others. How it works and its settings are in [knowledge_graph.md](knowledge_graph.md).

---

### `pipeline/generation/llm_client.py`

| Symbol | Type | Description |
|---|---|---|
| `BaseLLMClient` | ABC | Abstract base for all LLM clients |
| `.generate(query, context_chunks)` | method | POST to Ollama `/api/generate`; returns `GenerationResponse` |
| `GenerationResponse` | dataclass | `text`, `model`, `prompt_tokens`, `completion_tokens`, `generation_ms`, `raw` |
| `GenerationResponse.estimated_cost` | property | USD cost from configurable token rates |

**Retry policy:** 3 attempts with exponential backoff (2–10 s) via `tenacity`, on timeouts, connection errors and Ollama 5xx responses (for example when its model process runs out of memory). 4xx errors are not retried.

**System prompt:** instructs the model to answer only from retrieved context, discard prior knowledge, and express uncertainty if the context is insufficient.

---

### `pipeline/generation/llama3.py` and `mistral.py`

Each concrete client overrides `model_name` and `_build_prompt()` to apply the model's native chat template:

| Client | `model_name` | Chat template |
|---|---|---|
| `Llama3Client` | `llama3` | `<\|begin_of_text\|>...<\|eot_id\|>` |
| `MistralClient` | `mistral` | `<s>[INST] ... [/INST]` |

Applying the correct template is essential — supplying a completion-style prompt to an instruct-tuned model degrades faithfulness and can produce refusals.

`pipeline.generation.build_llm_client(model_tag)` returns one of these two for `llama3` and `mistral`, and an `OllamaClient` using the generic `BaseLLMClient` prompt for any other Ollama tag (for example the CPU default `llama3.2:3b`). The offered tags come from `GENERATOR_MODELS`.

---

### `pipeline/ingestion.py`

| Symbol | Type | Description |
|---|---|---|
| `ingest_corpus(corpus, ..., source)` | function | Full ingestion pipeline; returns `IngestionSummary` |
| `load_bm25_corpus(path)` | function | Streaming JSONL read → `(ids, texts)` for `HybridRetriever`; defaults to the BioASQ corpus |
| `IngestionSummary` | dataclass | Run statistics written to `data/ingestion_manifest.json` |
| `DatasetStats` | dataclass | Per-dataset counters (passages loaded, skipped, chunks created) |
| `BM25_CORPUS_PATH` | `Path` | `data/bm25_corpus.jsonl` |
| `MANIFEST_PATH` | `Path` | `data/ingestion_manifest.json` |

**CLI flags:**

| Flag | Default | Description |
|---|---|---|
| `--corpus` | `bioasq` | `bioasq` \| `all` (alias for the same single corpus) \| `documents` (your own files, own collection) |
| `--source` | `data/documents` | Folder read by `--corpus documents` |
| `--chunk-size` | `512` | Max tokens per chunk |
| `--chunk-overlap` | `64` | Token overlap between consecutive chunks |
| `--embed-batch-size` | `256` | Chunks per embedding forward pass (RAM control) |
| `--upsert-batch-size` | `500` | Chunks per ChromaDB upsert call |
| `--reset` | `False` | Wipe ChromaDB collection before ingesting |
| `--dry-run` | `False` | Estimate chunk counts without writing anything |

---

### `pipeline/rag.py`

| Symbol | Type | Description |
|---|---|---|
| `RAGPipeline` | class | End-to-end query orchestrator |
| `RAGPipeline.__init__(llm_model, retrieval_strategy, ...)` | method | Initialises retriever, LLM client, RAGAS runner |
| `RAGPipeline.query(query_text, ground_truth, ...)` | method | Full pipeline execution; returns `RAGResult`. Same as `evaluate(answer(...))` |
| `RAGPipeline.answer(query_text)` | method | Retrieval and generation only; returns a `DraftAnswer` |
| `RAGPipeline.evaluate(draft, ground_truth, ...)` | method | RAGAS scoring, telemetry record; returns `RAGResult` |
| `RAGResult` | dataclass | Complete query result including all scores and telemetry, incl. `evaluation_ms` |

**`RAGPipeline` constructor behaviour:** the BM25 index (hybrid) and the loaded graph with its label embeddings (graph) are built once per process and shared by every later pipeline, keyed on the file and rebuilt only when the file changes. Before this, the dashboard rebuilt them for every query (about 0.8 s and 0.65 s).

**Timing scope:** `answer()` times retrieval, generation and token counting; `evaluate()` times the RAGAS call as `evaluation_ms`. `e2e_ms` is the sum of the two, so time a caller spends between them (the dashboard rendering the answer) is not counted as pipeline latency. RAGAS evaluation is included in `e2e_ms` because it can dominate total latency.

---

### `telemetry/timer.py`

```python
class Timer:
    """Context manager. Sets elapsed_ms on __exit__."""
    name: str
    elapsed_ms: float  # set to 0.0 until __exit__ is called
```

---

### `telemetry/token_counter.py`

| Symbol | Type | Description |
|---|---|---|
| `TokenCounter` | class | tiktoken-based counter (cl100k_base encoding) |
| `.build_usage(prompt_tokens, completion_tokens)` | method | Creates `TokenUsage` with cost estimate |
| `.from_generation_response(response)` | method | Builds `TokenUsage` from Ollama's reported token counts |
| `TokenUsage` | dataclass | `prompt_tokens`, `completion_tokens`, `total_tokens`, `estimated_cost_usd` |

> The live pipeline only ever counts tokens via `.from_generation_response()` — Ollama reports both prompt and completion token counts directly in its response, so nothing in `RAGPipeline.query()` re-tokenises text itself. `TokenCounter` previously also exposed `.count_tokens()`/`.count_prompt()` for re-tokenising raw text directly; those were removed as dead code (no caller in the live pipeline) — they existed only to support the one-off tiktoken cross-validation described in Chapter 3 §3.6.5, which can be re-run ad hoc against `tiktoken` directly if needed again.

---

### `telemetry/logger.py`

| Symbol | Type | Description |
|---|---|---|
| `build_record(...)` | function | Assembles a complete flat telemetry dict from all pipeline outputs |
| `TelemetryLogger` | class | Reads and writes individual JSON files in `telemetry/store/` |
| `.log(record)` | method | Serialises record via orjson; returns written `Path` |
| `.load_all(limit)` | method | Returns records sorted by mtime descending; used by dashboard |
| `.count()` | method | Number of JSON files in the store |
| `get_telemetry_logger()` | function | Module-level singleton |

**`build_record()` signature:** takes the *whole* `retrieval_telemetry` dict returned by `DenseRetriever`/`HybridRetriever.retrieve()` (not two cherry-picked fields), so every per-stage sub-timing it carries — `embed_query_ms`, and whichever of `vector_search_ms` or `dense_search_ms`/`bm25_search_ms`/`rrf_fusion_ms` applies — is persisted to the JSON record. It also takes `e2e_ms` and `evaluation_ms` directly from the caller's own timers rather than recomputing `e2e_ms` from `retrieval_ms + generation_ms` — the original implementation did this recomputation, which silently dropped RAGAS evaluation time from every persisted record (evaluation can be the dominant share of `e2e_ms`).

---

### `evaluation/ragas_runner.py`

| Symbol | Type | Description |
|---|---|---|
| `RAGASRunner` | class | RAGAS evaluation wrapper backed by local Ollama |
| `.evaluate(query, answer, contexts, ground_truth)` | method | Returns `dict` with three RAGAS metric scores |
| `get_ragas_runner()` | function | Module-level singleton |

**Judge model:** `settings.ragas_judge_model` (`qwen2.5:7b` in the research configuration, `qwen2.5:1.5b` by default); `settings.ragas_relevance_judge_model`, when it names a different model, scores context relevance only (`llama3.2:3b` by default). Held constant across all four experimental conditions as a methodological control. RAGAS uses `langchain_ollama.ChatOllama` for LLM calls, rebuilt fresh per `evaluate()` call (see Stage 4 above for why — a cached client's async connections break across `ragas.evaluate()`'s per-call event loops). Embeddings for answer correctness use the pipeline's own `all-MiniLM-L6-v2` model via a small `Embeddings` adapter (`_SentenceTransformerEmbeddings`), not `OllamaEmbeddings` against the judge model — `qwen2.5:7b` is a chat model and Ollama's embeddings endpoint rejects it.

---

### `evaluation/hallucination_score.py`

| Symbol | Type | Description |
|---|---|---|
| `compute_hallucination_risk(faithfulness, context_relevance)` | function | Returns composite risk score or `None` if either input is `None` |
| `risk_band(score)` | function | `"LOW"` / `"MEDIUM"` / `"HIGH"` / `"UNKNOWN"` |
| `risk_colour(score)` | function | Hex colour for the risk band (`#2ecc71` / `#f39c12` / `#e74c3c` / `#95a5a6`) |
| `FAITHFULNESS_WEIGHT` | constant | `0.6` |
| `CONTEXT_RELEVANCE_WEIGHT` | constant | `0.4` |
| `LOW_THRESHOLD` | constant | `0.35` |
| `MEDIUM_THRESHOLD` | constant | `0.65` |

---

### `evaluation/metrics.py`

| Symbol | Type | Description |
|---|---|---|
| `descriptive_stats(values, metric)` | function | Returns `DescriptiveStats` (mean, std, median, IQR, min, max) |
| `cohens_d(group_a, group_b, ...)` | function | Returns `CohensD` with pooled SD and magnitude label |
| `pearson_r(x, y)` | function | Pearson correlation coefficient; `None` if < 3 paired values |
| `EVAL_METRICS` | constant | List of metric names used in analysis |

---

### `evaluation/benchmark.py`

| Symbol | Type | Description |
|---|---|---|
| `load_benchmark(seed)` | function | Returns shuffled 200-query list (60 BioASQ Phase A + 40 factoid + 100 summary) |
| `run_benchmark(pipeline, queries, ...)` | function | Executes all queries; supports checkpoint/resume; returns `list[dict]` |

---

### `dashboard/app.py` and `pages/`

The Streamlit app uses multi-page routing via the `dashboard/pages/` directory. Pages are numbered to control sidebar order.

| Page | Route | Key imports |
|---|---|---|
| Home | `/` | `config/settings`, `telemetry/logger` |
| Live Monitor | `01_live_monitor` | `pipeline/rag.RAGPipeline`, all component modules incl. `latency_chart.pipeline_flow_sankey` |
| Query Explorer | `02_query_explorer` | `telemetry/logger`, `evaluation/hallucination_score`, all component modules incl. `latency_chart.pipeline_flow_sankey` |
| Benchmark Results | `03_benchmark_results` | `pandas`, `plotly.express`, `evaluation/metrics` |
| Knowledge Base | `04_knowledge_base` | `pipeline/vectorstore.get_vector_store`, `pipeline/embeddings.get_embedding_generator`, `pipeline/ingestion`, `pipeline/retrieval/graph.GraphRetriever`, `dashboard/components/graph_view` |

---

### `experiments/run_2x2_factorial.py`

Typer CLI application. Resolves the conditions to run, loads the benchmark once, then iterates over conditions calling `RAGPipeline` + `run_benchmark` for each. Writes a timestamped CSV to `experiments/results/`.

**Conditions:**

| Condition | LLM | Retrieval |
|:---:|---|---|
| A | Llama 3 (8B) | Dense |
| B | Llama 3 (8B) | Hybrid |
| C | Mistral 7B | Dense |
| D | Mistral 7B | Hybrid |

---

### `experiments/analyse_results.py`

Typer CLI application. Reads a benchmark CSV and writes a Markdown report with four sections: descriptive statistics, pairwise Cohen's d, Pearson correlations, and per-dataset breakdown.

---

## Design Principles

**Single entry point per concern.** Every aspect of the system has one canonical entry point: `RAGPipeline.query()` for query execution, `ingest_corpus()` for data preparation, `TelemetryLogger.log()` for persistence. This makes the system easy to test and reason about.

**Singletons for expensive resources.** The embedding model, vector store client, RAGAS runner, and telemetry logger are all lazily initialised singletons (`get_*()` functions). This prevents redundant model loading and database connections across the pipeline. The one deliberate exception is `RAGASRunner`'s judge LLM: the `RAGASRunner` object itself is a singleton, but its `ChatOllama` client is rebuilt on every `evaluate()` call rather than cached, because RAGAS runs each call in its own asyncio event loop and a cached async client's connections don't survive across loops (see Stage 4 in the pipeline stages section).

**Flat telemetry schema.** Every telemetry record uses a flat dict rather than nested objects, simplifying `pandas.read_json()` ingestion and downstream analysis without transformation steps.

**Pure-Python statistics.** `evaluation/metrics.py` has no numpy or scipy dependency. Cohen's d and Pearson r are implemented from first principles using only the standard library. This makes the module testable without the full ML stack and documents the statistical formulae explicitly.

**Modularity over convenience.** Dense, hybrid and graph retrievers, the generator clients, and the BioASQ and document loaders are independent modules that share a consistent interface. Swapping a component requires changing one constructor argument, not rewriting pipeline logic.

---

## Experimental Conditions

The 2×2 factorial design crosses two independent variables:

```
                     ┌─────────────────┬─────────────────┐
                     │   Dense Ret.    │   Hybrid Ret.   │
        ┌────────────┼─────────────────┼─────────────────┤
        │ Llama 3    │  Condition A    │  Condition B    │
        ├────────────┼─────────────────┼─────────────────┤
        │ Mistral 7B │  Condition C    │  Condition D    │
        └────────────┴─────────────────┴─────────────────┘
```

Each condition is evaluated against all 200 benchmark queries, producing 800 total telemetry records. Statistical comparisons use Cohen's d to quantify practical significance beyond p-values, and Pearson r to characterise the latency–faithfulness trade-off.

---

## Configuration Reference

All settings live in `.env`. The code defaults are the CPU profile (`.env.example`), so RAGScope runs on any laptop without a `.env` file. `.env.research.example` sets every value the dissertation setup changes, listed in the Research column (blank where it keeps the default). On a machine with a GPU, `python -m config.hardware` says which settings would use it ([details](configuration.md#configuration-profiles)). Key values:

| Variable | Default (CPU) | Research | Used by |
|---|---|---|---|
| `OLLAMA_BASE_URL` | `http://localhost:11434` | | All LLM clients, RAGAS runner (Docker Compose sets `http://host.docker.internal:11434`) |
| `OLLAMA_TIMEOUT_SECONDS` | `300` | `120` | Each generation request |
| `OLLAMA_NUM_GPU` | unset (Ollama decides) | | Generator clients and the RAGAS judge; `0` keeps both on the CPU |
| `GENERATOR_MODELS` | `llama3.2:3b,qwen2.5:1.5b` | `llama3,mistral` | Generator tags offered in the dashboard |
| `DEFAULT_LLM` | `llama3.2:3b` | `llama3` | `RAGPipeline` default; must be in `GENERATOR_MODELS` |
| `RETRIEVAL_STRATEGY` | `hybrid` | | `RAGPipeline` default |
| `TOP_K` | `5` | | Both retrievers |
| `HYBRID_DENSE_WEIGHT` | `0.6` | | `HybridRetriever` RRF |
| `GRAPH_FUSE_DENSE` | `true` | | `GraphRetriever`: fuse with dense retrieval, or graph only |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | | `EmbeddingGenerator`; also backs `RAGASRunner`'s answer-correctness embeddings |
| `EMBEDDING_DEVICE` | `cpu` | | `EmbeddingGenerator`: `cpu`, `mps` or `cuda` |
| `CHROMA_MODE` | `embedded` | `http` | `VectorStore`: `embedded` (in-process, `CHROMA_PATH`) or `http` (server) |
| `CHROMA_HOST` | `localhost` | | `VectorStore` (http mode; Docker Compose sets `chromadb`) |
| `CHROMA_COLLECTION` | `ragscope_corpus` | | `VectorStore`: the BioASQ collection |
| `DOCUMENTS_COLLECTION` | `ragscope_documents` | | Your own documents (`--corpus documents`) |
| `RAGAS_JUDGE_MODEL` | `qwen2.5:1.5b` | `qwen2.5:7b` | `RAGASRunner` |
| `RAGAS_RELEVANCE_JUDGE_MODEL` | `llama3.2:3b` | `qwen2.5:7b` | `RAGASRunner`, context relevance only; empty means `RAGAS_JUDGE_MODEL` |
| `RAGAS_MAX_WORKERS` | `1` | `16` | `RAGASRunner`: judge calls at once (16 is RAGAS's own default) |
| `RAGAS_TIMEOUT_SECONDS` | `600` | `180` | `RAGASRunner`, per metric (its 2–3 judge calls, plus queueing) |
| `TELEMETRY_STORE_DIR` | `./telemetry/store` | | `TelemetryLogger` |
| `EXPERIMENT_RANDOM_SEED` | `42` | | Dataset loaders, sampling |

---

## Key References

- Barnett et al. (2024) — Seven failure points when engineering a RAG system
- Cormack, G.V., Clarke, C.L.A. and Buettcher, S. (2009) — Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods, *SIGIR 2009*
- Es et al. (2024) — RAGAS: Automated Evaluation of Retrieval Augmented Generation, *EACL 2024: System Demonstrations*
- Hevner et al. (2004) — Design Science in Information Systems Research, *MIS Quarterly* 28(1)
- Karpukhin et al. (2020) — Dense Passage Retrieval for Open-Domain Question Answering, *EMNLP 2020*
- Lewis et al. (2020) — Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks, *NeurIPS 2020*
- Peffers et al. (2007) — A Design Science Research Methodology for Information Systems Research, *JMIS* 24(3)
- Robertson and Zaragoza (2009) — The Probabilistic Relevance Framework: BM25 and Beyond