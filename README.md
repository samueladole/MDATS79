<div align="center">

# 🔭 RAGScope
### Real-Time Observability & Evaluation Platform for Retrieval-Augmented Generation Systems

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![uv](https://img.shields.io/badge/uv-package_manager-DE5FE9?style=flat-square&logo=astral&logoColor=white)](https://docs.astral.sh/uv)
[![Docker](https://img.shields.io/badge/Docker-compose-2496ED?style=flat-square&logo=docker&logoColor=white)](https://docker.com)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.55-FF4B4B?style=flat-square&logo=streamlit&logoColor=white)](https://streamlit.io)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-1.5-orange?style=flat-square)](https://trychroma.com)
[![Ollama](https://img.shields.io/badge/Ollama-Local_Inference-black?style=flat-square)](https://ollama.com)
[![RAGAS](https://img.shields.io/badge/RAGAS-Evaluation_Framework-6c63ff?style=flat-square)](https://docs.ragas.io)
[![Licence: MIT](https://img.shields.io/badge/Licence-MIT-green?style=flat-square)](LICENSE)
[![MSc Dissertation](https://img.shields.io/badge/MSc-Data_Science-522D80?style=flat-square)](https://www.leedsbeckett.ac.uk)

---

*MSc Data Science Dissertation Project — School of Built Environment, Engineering and Computing*
*Leeds Beckett University · March 2026 – September 2026*

</div>

---

## Table of Contents

- [Overview](#overview)
- [Research Context](#research-context)
- [System Architecture](#system-architecture)
- [Features](#features)
- [Datasets](#datasets)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
  - [Quick Start (CPU-only Laptop)](#quick-start-cpu-only-laptop)
  - [Prerequisites](#prerequisites)
  - [Option A - Docker](#option-a--docker)
  - [Option B - Local with uv](#option-b--local-with-uv)
  - [Configuration](#configuration)
- [Usage](#usage)
  - [Launching the Dashboard](#launching-the-dashboard)
  - [Running the Benchmark Evaluation](#running-the-benchmark-evaluation)
  - [Asking Questions About Your Own Documents](#asking-questions-about-your-own-documents)
  - [Building the Knowledge Graph (Graph Retrieval)](#building-the-knowledge-graph-graph-retrieval)
  - [Comparing Graph Retrieval with LightRAG](#comparing-graph-retrieval-with-lightrag)
- [Docker Reference](#docker-reference)
- [Evaluation Metrics](#evaluation-metrics)
- [Experimental Design](#experimental-design)
- [Results](#results)
- [Limitations](#limitations)
- [Research Outputs](#research-outputs)
- [Citation](#citation)
- [Licence](#licence)
- [Acknowledgements](#acknowledgements)

---

## Overview

**RAGScope** is an open-source, research-grade observability and evaluation platform for Retrieval-Augmented Generation (RAG) systems. It provides real-time telemetry collection, multi-dimensional quality evaluation using the RAGAS framework, and an interactive diagnostic dashboard — all in a single, framework-agnostic Python toolkit.

RAG systems are powerful but opaque. When a response is wrong, it is rarely obvious *where* the pipeline failed: was it a poor query embedding, a retrieval miss, an irrelevant chunk surfaced to the top, or the language model hallucinating despite a good context? RAGScope instruments every stage of the pipeline to answer exactly that question, in real time.

This research is structured around three questions:

- **RQ1 — Metric Calibration:** To what extent does a real-time composite hallucination risk score predict actual answer correctness within RAG systems?
- **RQ2 — Fault Localisation:** How effectively can real-time observability metrics isolate the root cause of a RAG failure to either the retrieval or generation stage?
- **RQ3 — Configuration Trade-offs:** How do dense and hybrid retrieval strategies, when paired with different open-weight LLMs (Llama 3 8B and Mistral 7B), balance output quality against system efficiency?

---

## Research Context

This platform was developed as the primary artefact for an MSc Data Science dissertation at Leeds Beckett University. The research follows the **Design Science Research Methodology** (Peffers et al., 2007), in which the construction and rigorous empirical evaluation of a novel software artefact constitutes a legitimate and substantive contribution to knowledge.

### The Problem

Despite the maturity of evaluation frameworks like RAGAS (Es et al., 2024), a critical gap remains:

| Tool | Offline Batch Eval | Real-Time Telemetry | Open Source | Framework-Agnostic | Research-Grade Metrics |
|---|:---:|:---:|:---:|:---:|:---:|
| **RAGAS** | ✅ | ❌ | ✅ | ✅ | ✅ |
| **LangSmith** | ✅ | ✅ | ❌ | ❌ | Partial |
| **TruLens** | ✅ | Partial | ✅ | Partial | Partial |
| **Arize Phoenix** | ✅ | ✅ | ✅ | Partial | ❌ |
| **RAGScope** *(this work)* | ✅ | ✅ | ✅ | ✅ | ✅ |

RAGScope fills the integration gap: it combines the evaluative richness of RAGAS with production-style real-time telemetry and interactive visualisation, without locking the user into a specific orchestration framework or commercial platform.

---

## System Architecture

The platform is organised into six stages, each mapped to a specific research question or SMART objective — see `docs/images/ragscope_system_architecture.svg` for the full diagram (and `docs/architecture.md` for the detailed prose description of every module).

![RagScope System Architecture](docs/ragscope_architecture_simplified.png)

---

## Features

### 🔬 Real-Time Evaluation
- Per-query RAGAS metrics: context relevance, answer faithfulness and answer correctness
- A composite hallucination risk score, built from the faithfulness and relevance signals, with LOW / MEDIUM / HIGH bands
- Evaluation runs with every query, with no separate batch job. The answer appears as soon as it is generated, and the scores follow

### 📡 Telemetry Collection
- Stage-level latency for every query: embedding, retrieval and its sub-stages, generation and RAGAS evaluation
- Token usage per query (prompt, completion, total), with a cost estimate from configurable per-token rates ($0 for local models)
- A structured JSON telemetry store, for reproducibility and offline analysis

### 🔍 Retrieval Strategies
- **Dense:** vector search in ChromaDB with `all-MiniLM-L6-v2` embeddings
- **Hybrid:** BM25 keyword search fused with dense results by Reciprocal Rank Fusion
- **Graph:** retrieval in three steps, with no language model at query time, so it takes milliseconds:
  - matches the question to entities in a knowledge graph;
  - walks their neighbourhood with Personalized PageRank;
  - ranks the chunks those entities came from, either fused with dense retrieval or on their own.
- Indexes and graphs load once and are reused across queries

### 🕸️ Knowledge Graph
- **What it holds:** diseases, genes and proteins, and chemicals and drugs, plus *inhibits* and *treats* relations. [docling-graph](https://github.com/IBM/docling-graph) extracts them offline with `llama3.2`, and every entity traces back to the chunks it came from
- **One graph per knowledge base:** the BioASQ graph (the 300-chunk sample ships with the prebuilt index), and a graph of your own documents, built in the background when you index them
- **Resumable builds:** each chunk is saved as soon as it is extracted, so an interrupted build continues where it stopped. The graph is republished as it grows, so graph retrieval works throughout
- **Clear and rebuild:** from the dashboard or with `scripts/reset_data.py`

### 🔁 Comparative Experimentation
- Any Ollama model can be the generator, set with `GENERATOR_MODELS`; the experiment used **Llama 3 (8B)** and **Mistral 7B**. Everything runs locally, with no API key
- A 2 × 2 factorial experiment runner (two LLMs × dense or hybrid retrieval) with automated result logging, which resumes from a checkpoint if interrupted
- **LightRAG comparison:** times [LightRAG](https://github.com/HKUDS/LightRAG) against this platform's graph retriever on the same chunks and models (build cost, latency, what each returns), on the BioASQ sample or your own documents
  - **Hit rate:** on your documents, it scores how often each system returns the file and page you name for each question
  - **Single question:** `query` runs one question through both systems

### 📊 Interactive Dashboard
- **Live Monitor:** ask a question with the knowledge base, model and retrieval strategy of your choice, and get:
  - the answer, then its RAGAS scores;
  - the retrieved passages, numbered as the answer cites them and linked to their PubMed abstract or your file and page;
  - a Sankey diagram of every stage's duration;
  - for graph retrieval, the path the graph walk took.
- **Query Explorer:** open any logged query with the same views
- **Benchmark Results:** the four experimental conditions compared (summary statistics, effect sizes, risk profile, latency and token breakdown, metric correlations), with CSV export
- **Knowledge Base:**
  - **Chunks:** browse or search any ChromaDB collection in one table
  - **Upload documents:** add files and index them
  - **Knowledge graph:** explore either graph as interactive left-to-right diagrams, showing an entity's neighbourhood or the path graph retrieval takes for a question, and follow a build's progress

### 🗂️ Benchmark Pipeline
- Pre-built BioASQ loaders covering three evaluation roles (Phase A retrieval, factoid, summary)
- Stratified query sampling utilities
- Ground-truth answer alignment for RAGAS answer correctness computation

### 📄 Your Own Documents
- Ingest PDF, plain-text and Markdown files into a knowledge base with its own collection, BM25 index and knowledge graph, kept apart from the benchmark
- PDFs are read page by page, so every retrieved chunk cites its file and page
- Ask about them with dense, hybrid or graph retrieval, and clear them to start over

### 💻 Runs on an Ordinary Laptop
- **CPU-only profile:** the default for a fresh install, with small models chosen by measurement (`llama3.2:3b` answers; `qwen2.5:1.5b` judges). An answer takes about 16 s and a fully scored result about a minute, with no GPU
- **Lean install:** CPU-only PyTorch on Linux (no CUDA download), and ChromaDB embedded in the app, with no database server
- **Prebuilt index:** download it (260 MB, checked by SHA-256) instead of ingesting the corpus and building the graph
- **Docker:** one Compose file, with a watch mode that syncs code changes into the running container

---

## Datasets

A single benchmark dataset, **BioASQ**, is used for evaluation — accessed via `rag-datasets/rag-mini-bioasq`, a freely downloadable HuggingFace mirror derived from the official BioASQ Task 11b training release (CC BY 2.5). The official release requires registration at bioasq.org and includes a ~23M-abstract PubMed corpus; this mirror provides a bounded, dissertation-scale derivative (40,221 passages, 4,719 QA pairs) instead. See [`docs/datasets.md`](docs/datasets.md) for the full methodology, including how the three evaluation roles are reconstructed from BioASQ's answer shapes (this mirror carries no native question-type label).

### BioASQ
- **Source:** [huggingface.co/datasets/rag-datasets/rag-mini-bioasq](https://huggingface.co/datasets/rag-datasets/rag-mini-bioasq)
- **Licence:** CC BY 2.5
- **Usage in this project:** 27,972 PubMed-abstract passages (cleaned from a raw 40,221) indexed as the retrieval corpus; 200 queries split across three roles:
  - **Phase A** (60 queries, 30 single-relevant + 30 multi-relevant) — passage retrieval over the PubMed corpus
  - **Factoid** (40 queries, short exact answers) — precise entity/phrase-level question answering
  - **Summary** (100 queries, 50 yes/no + 50 long-form) — multi-passage synthesis
- **Why:** A single, domain-realistic corpus — biomedical questions authored by domain experts against PubMed abstracts — spanning three complementary evaluation conditions (retrieval / factual QA / synthesis), matching BioASQ's own Phase A / Phase B task structure

| Role | Query Type | Corpus Source | Queries Used |
|---|---|---|:---:|
| Phase A | Passage retrieval | PubMed abstracts | 60 |
| Factoid | Short exact-answer QA | PubMed abstracts | 40 |
| Summary | Multi-passage synthesis | PubMed abstracts | 100 |
| **Total** | | | **200** |

---

## Tech Stack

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

## Project Structure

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
│   └── settings.py                # All settings, read from .env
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
└── docs/                          # Extended documentation
    ├── architecture.md            # Full module-by-module architecture reference
    ├── datasets.md                # Dataset selection, sampling, and provenance
    ├── evaluation_metrics.md      # RAGAS + hallucination risk metric definitions
    └── images/
        └── ragscope_system_architecture.svg  # System architecture diagram
```

---

## Getting Started

### Quick Start (CPU-only Laptop)

The shortest path to a working dashboard. It needs no GPU, no Docker and no database server: small (3B) models, ChromaDB embedded in the app, and a prebuilt index instead of the ingestion step.

```bash
# 1. Tools: uv (https://docs.astral.sh/uv) and Ollama (https://ollama.com)
curl -LsSf https://astral.sh/uv/install.sh | sh

# 2. Code and Python environment
git clone https://github.com/samueladole/MDATS79.git ragscope
cd ragscope
uv sync                                    # CPU-only PyTorch on Linux; no CUDA download

# 3. Models (about 3 GB in total)
ollama pull llama3.2:3b                    # generator
ollama pull qwen2.5:1.5b                   # RAGAS judge

# 4. Configuration and data
cp .env.example .env                       # CPU defaults
uv run python scripts/fetch_index.py       # prebuilt index (~260 MB), checked against its SHA-256
                                           # (or build it: uv run python pipeline/ingestion.py --corpus all, ~3 min)

# 5. Dashboard
uv run streamlit run dashboard/app.py      # http://localhost:8501
```

Open **Live Monitor**, ask a biomedical question such as *Which protein does empagliflozin inhibit?*, and press **Run Query**.

> ⏱️ **What to expect on CPU only.** Measured over 20 benchmark queries with Ollama in a CPU-only container (10 cores of an Apple M5, 8 GB memory) and the `.env.example` defaults:
>
> - The answer appears after about **16 s** (median 16 s, range 7–26 s).
> - The RAGAS scores follow about **50 s** later (median 48 s, 90% within 80 s). The judges make seven model calls per query: two for context relevance, two for faithfulness and three for answer correctness. Without a reference answer, as for your own questions, answer correctness is skipped and they make four.
> - End to end, a query takes about **a minute** (median 64 s), against about 2 minutes with the previous 3B defaults.
>
> Switch off **Run RAGAS Evaluation** in the sidebar for quick exploration. Older or slower laptops will take longer.
>
> **Memory.** With 16 GB (the same 20 queries on the M5 itself, every model on the CPU), all 60 scores arrived and no model was stopped; a query took a median of 69 s. With 8 GB, the generator and both judges only just fit: in 20 queries the system stopped a model three times for lack of memory. RAGScope retries, so every answer still arrived, but 2 of the 60 scores (both context relevance) were lost. Close other memory-heavy applications. For the lightest setup, leave `RAGAS_RELEVANCE_JUDGE_MODEL` empty so one 1.5B judge scores everything: a query then takes about 47 s and nothing was lost in testing, but that judge rates almost every passage as relevant, so context relevance and hallucination risk stop being informative.

To reproduce the dissertation configuration (Llama 3 8B and Mistral 7B, Qwen2.5 7B judge) use `cp .env.research.example .env` instead, and pull `llama3`, `mistral` and `qwen2.5:7b`. Those models need about 14 GB of disk and are practical only with a GPU or Apple silicon. The published results were produced on an Apple M5 MacBook Pro (16 GB) with Ollama running the models on its integrated GPU.

### Prerequisites

| Requirement | Version | Install |
|---|---|---|
| [Docker](https://docs.docker.com/get-docker/) | ≥ 26.0 | Optional: only for the Docker path (Option A) |
| [Docker Compose](https://docs.docker.com/compose/) | ≥ 2.27 | Optional: bundled with Docker Desktop |
| [uv](https://docs.astral.sh/uv/getting-started/installation/) | ≥ 0.4 | Required for the quick start and the local path (Option B) |
| [Ollama](https://ollama.com) | Latest | **Required for every path** — Ollama always runs on the host, never inside a container. Install it and pull the models first (see below). |
| RAM | ≥ 8 GB (CPU defaults) | 16 GB for the research configuration; 32 GB recommended for running both 7–8B models |
| Disk | ≥ 6 GB free (CPU defaults) | Research configuration: ≥ 25 GB (models ~14 GB + corpus + embeddings + images) |

> **macOS / Linux — install uv in one line:**
> ```bash
> curl -LsSf https://astral.sh/uv/install.sh | sh
> ```
> **Windows:**
> ```powershell
> powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
> ```

---

### Option A — Docker

Docker Compose orchestrates two services automatically: the RAGScope app and ChromaDB (vector store). No manual setup of Python or ChromaDB is required — but **Ollama is not containerised**: it always runs on the host machine (reached via `host.docker.internal`), so it must be installed and have its models pulled *before* starting the stack, for both this path and Option B.

**1. Clone the repository**

```bash
git clone https://github.com/samueladole/MDATS79.git ragscope
cd ragscope
```

**2. Install Ollama and pull the required models (on the host)**

```bash
# Install from https://ollama.com, then:
ollama serve &                # Start the Ollama daemon in the background, if not already running

# CPU defaults (.env.example)
ollama pull llama3.2:3b        # ~2.0 GB
ollama pull qwen2.5:1.5b       # ~1.0 GB (RAGAS judge model)

# Research configuration (.env.research.example)
ollama pull llama3             # ~4.7 GB
ollama pull mistral            # ~4.4 GB
ollama pull qwen2.5:7b         # ~4.7 GB (RAGAS judge model)
```

The container entrypoint polls this host Ollama instance on startup and fails fast with a diagnostic message if no model is available — it does **not** pull models itself.

**3. Configure environment variables**

```bash
cp .env.example .env              # CPU defaults, or: cp .env.research.example .env
# Edit .env if you need to change defaults (see Configuration below)
```

Inside Docker the app always talks to the `chromadb` service, whatever `CHROMA_MODE` says in `.env`.

**4. Build and start the services**

```bash
docker compose up --build        # add --watch to develop inside Docker (see Development Mode)
```

The dashboard will be available at **http://localhost:8501** once both services are healthy.

```
[+] Running 2/2
 ✔ chromadb     Started   → http://localhost:8000
 ✔ ragscope     Started   → http://localhost:8501
```

**5. Ingest the benchmark dataset**

Run this once to download and embed the BioASQ passages into ChromaDB:

```bash
docker compose exec ragscope python pipeline/ingestion.py \
  --corpus all \
  --chunk-size 512 \
  --chunk-overlap 64
```

> This embeds the 30,850 BioASQ chunks with `all-MiniLM-L6-v2`. The build behind the published index took **159 s** on an Apple M5 laptop, embedding on its CPU at about 180 chunks per second; chunking and writing to ChromaDB take seconds. The first run also downloads the BioASQ dataset and the embedding model. In Docker on macOS, expect it to take longer: the container gets only part of the CPU and cannot use the Apple GPU. Progress is displayed in the terminal. The vectors go to the `chroma_data` volume, and the BM25 corpus to `data/` on your machine, which Compose mounts into the container.

**6. Stop all services**

```bash
docker compose down          # Stops containers, preserves volumes
docker compose down -v       # Stops and removes all volumes (full reset)
```

---

### Option B — Local with uv

Use this path for active development, or to run without Docker.

**1. Clone and enter the repository**

```bash
git clone https://github.com/samueladole/MDATS79.git ragscope
cd ragscope
```

**2. Install dependencies with uv**

uv reads `pyproject.toml` and creates an isolated virtual environment automatically. There is no separate `venv` activation step required.

```bash
uv sync                      # Installs all dependencies from uv.lock
uv sync --extra graph        # Also installs docling-graph, needed only to BUILD the knowledge graph
```

On Linux, PyTorch comes from PyTorch's CPU-only package index, so no CUDA libraries are downloaded. macOS and Windows use the standard wheels.

To add or update a dependency:

```bash
uv add <package>             # Add a new package (updates pyproject.toml + uv.lock)
uv add --dev pytest          # Add a dev-only dependency
uv lock --upgrade            # Upgrade all packages to latest compatible versions
```

**3. Install and start Ollama**

Install Ollama from [ollama.com](https://ollama.com), then:

```bash
ollama serve &               # Start the Ollama daemon in the background

ollama pull llama3.2:3b      # CPU defaults: generator
ollama pull qwen2.5:1.5b     # CPU defaults: RAGAS judge
# Research configuration instead: llama3, mistral, qwen2.5:7b
```

**4. Configure**

```bash
cp .env.example .env         # embedded ChromaDB: no database server to start
```

With `CHROMA_MODE=http` (as in `.env.research.example`), start a ChromaDB server first:

```bash
uv run chroma run --path ./data/chroma_store --port 8000
```

**5. Get the index: download it, or build it from source**

```bash
uv run python scripts/fetch_index.py                       # prebuilt, ~260 MB
# or
uv run python pipeline/ingestion.py --corpus all --chunk-size 512 --chunk-overlap 64   # ~3 min on an Apple M5 CPU
```

**6. Run tests to verify setup**

```bash
uv run pytest tests/ -v
```

---

### Configuration

All configuration is read from a single `.env` file, by both Docker Compose and the local uv runner. Two starting points ship with the repository:

| File | For | Generators | RAGAS judge | ChromaDB |
|---|---|---|---|---|
| `.env.example` | Any laptop, CPU only (the default) | `llama3.2:3b`, `qwen2.5:1.5b` | `qwen2.5:1.5b` (context relevance: `llama3.2:3b`) | embedded |
| `.env.research.example` | Reproducing the dissertation | `llama3`, `mistral` | `qwen2.5:7b` | server |

The settings most often changed:

| Setting | Meaning |
|---|---|
| `GENERATOR_MODELS` | Comma-separated Ollama model tags offered in the dashboard. `llama3` and `mistral` use their own chat templates, as in the experiments; any other tag uses a generic prompt. |
| `OLLAMA_NUM_GPU` | Unset by default, so Ollama decides where models run. `0` keeps the generator and the judge on the CPU, to measure CPU-only speed on a machine that has a GPU. |
| `DEFAULT_LLM` | The generator selected by default. Must be one of `GENERATOR_MODELS`. |
| `RAGAS_JUDGE_MODEL` | The model that scores each answer. |
| `RAGAS_RELEVANCE_JUDGE_MODEL` | A different model for context relevance only, which compares the question with the passages and never sees the answer. Unset, `RAGAS_JUDGE_MODEL` scores everything, as in the research configuration. The CPU profile sets `llama3.2:3b`, because the 1.5B judge rates almost every passage as relevant. |
| `CHROMA_MODE` | `embedded` keeps the index in `CHROMA_PATH` inside the app; `http` connects to a server at `CHROMA_HOST:CHROMA_PORT`. Docker always uses `http`. |
| `RAGAS_TIMEOUT_SECONDS` | Time allowed for each metric, covering its two or three judge calls and any time queued behind the other metrics. 180 by default; 600 in the CPU profile. |
| `RAGAS_MAX_WORKERS` | Judge calls RAGAS may run at once. Unset keeps RAGAS's default (16). The CPU profile sets 1, because two judge models running at once on a CPU were slower and used more memory. |
| `OLLAMA_BASE_URL` | `http://localhost:11434` locally; Docker sets `host.docker.internal` itself. |
| `RETRIEVAL_STRATEGY`, `TOP_K` | Default retrieval strategy (`dense`, `hybrid`, `graph`) and passages per query. |
| `EMBEDDING_DEVICE` | `cpu` (default), `mps` (Apple GPU) or `cuda` (NVIDIA GPU). See the note below. |

> **Embedding on a GPU.** `EMBEDDING_DEVICE=mps` embeds about twice as fast as the CPU on an Apple M5 (the full corpus in 1.4 instead of 2.8 minutes). GPU arithmetic can change vectors in their last digits, though, so the prebuilt index and the published results use `cpu`, and queries are embedded on the same device as the index. Use a GPU when you rebuild for your own purposes or index your own documents. Keep `cpu` when reproducing the published numbers.

See the comments in either file for the rest.

#### Changing models

Any model that Ollama serves works, with no code changes. Pull it, name it in `.env` and restart the dashboard:

```bash
ollama pull qwen2.5:3b       # or any newer model
```

- **To answer questions**, add its tag to `GENERATOR_MODELS`. `llama3` and `mistral` keep their own chat templates, as in the experiments; any other tag uses a generic prompt.
- **To score answers**, set it as `RAGAS_JUDGE_MODEL`, or as `RAGAS_RELEVANCE_JUDGE_MODEL` for context relevance only.
- **Keep the answering model and `RAGAS_JUDGE_MODEL` different.** A judge that scores its own answers may favour them. Context relevance never sees the answer, so its judge may be the answering model.
- **Before changing a default**, compare the candidate on the same questions with the scripts in [`experiments/cpu_model_selection/`](experiments/cpu_model_selection/).

#### How the CPU models were chosen

Each candidate was measured on the CPU over 20 benchmark questions, with the same retrieved passages, and compared with the research configuration (December 2026, Apple M5). The scripts and every result are in [`experiments/cpu_model_selection/`](experiments/cpu_model_selection/).

**Answering.** The research judge (`qwen2.5:7b`) scored each model's answers. For 12 questions the passages contain the answer; for the other 8 the right response is to decline.

| Model | Median per answer | Correctness (12) | Faithfulness (12) | Answered anyway (of 8) |
|---|---:|---:|---:|---:|
| `llama3` 8B (research, GPU) | — | 0.537 | 0.904 | 1 |
| **`llama3.2:3b`** (default) | 14.0 s | 0.462 | 0.600 | 2 |
| `qwen2.5:3b` | 12.8 s | 0.491 | 0.722 | 1 |
| `qwen2.5:1.5b` (offered) | 6.3 s | 0.488 | 0.705 | 1 |
| `llama3.2:1b` | 4.2 s | 0.544 | 0.676 | 5 |

`qwen2.5:1.5b` answers best for its speed, but it is also the judge, so `llama3.2:3b` answers by default and `qwen2.5:1.5b` is offered as the faster choice. `llama3.2:1b` was rejected: for 5 of the 8 questions with no answer in the passages, it answered anyway.

**Judging.** Each judge's scores were compared with the research judge's on the same answers. The gap is the mean difference on a 0–1 scale.

| Judge (CPU) | Median per query | Gap: relevance / faithfulness / correctness | Relevance when the passages are relevant / not |
|---|---:|---|---|
| `qwen2.5:3b` (previous default) | 86.5 s | 0.329 / 0.335 / 0.309 | 0.52 / 0.00 |
| **`qwen2.5:1.5b`** (default) | 35.5 s | 0.368 / 0.209 / 0.097 | 1.00 / 1.00 |
| **`llama3.2:3b`**, relevance only (default) | 26.5 s (2 calls) | 0.211 / — / — | 0.95 / 0.57 |

`qwen2.5:1.5b` agrees best on faithfulness and correctness at less than half the time, but rates every passage as relevant, so `llama3.2:3b` scores context relevance. These are 20 questions with one run each: differences of a few hundredths are within noise. The small judges' scores are not comparable with the research judge's, so use the research configuration for any results you report.

> **Docker vs. local hostnames:** `CHROMA_HOST` differs by path — the real Compose service name (`chromadb`) inside Docker, `localhost` when running locally. `OLLAMA_BASE_URL` differs the other way: `host.docker.internal` inside Docker (Ollama is never a Compose service — it's always on the host), `localhost` when running locally, since there's no container boundary to cross. Compose sets both for the containers.

---

## Usage

Commands below are shown in two variants: **Docker** and **local uv**. They are functionally identical. Inside the container, run `python` directly: the app image carries the project's environment but not `uv`.

### Launching the Dashboard

```bash
# Docker — already running; visit:
open http://localhost:8501

# Local
uv run streamlit run dashboard/app.py
```

The dashboard provides four views at `http://localhost:8501`:

- **Live Monitor** — submit a query interactively and watch the full pipeline execute: generated answer, RAGAS scores, the retrieved passages, and a Sankey diagram of every instrumented stage's wall-clock duration. The answer is shown as soon as it is generated, while the RAGAS scores are still being computed. Passages are numbered as the model saw them, so "Passage 3" in the answer is passage 3 in the list; cited passages are marked, and each links to its PubMed abstract (or names your file and page). Choose the **Knowledge base** (BioASQ benchmark or your own documents) in the sidebar
- **Query Explorer** — click any logged query to inspect retrieved chunks, similarity scores, faithfulness breakdowns, latency decomposition, and the same per-query pipeline flow Sankey
- **Benchmark Results** — the four experimental conditions compared over the 200-query benchmark: summary statistics, hallucination risk profile, Cohen's *d* effect sizes, latency and token breakdown, metric correlations, and performance by query role
- **Knowledge Base** — three tabs over a picker that lists every ChromaDB collection (the BioASQ benchmark, your documents, and any other):
  - **Chunks:** browse a collection, or type a query to rank its chunks by meaning; select a row to read the chunk and its metadata
  - **Upload documents:** add PDF and text files (see below)
  - **Knowledge graph:** for the BioASQ benchmark or your documents, *Explore an entity* draws it, its related entities and their source chunks left to right, and clicking any entity re-centres on it; *Trace a question* runs graph retrieval (no LLM, milliseconds) and draws the path it took, as on the Live Monitor

> With hybrid and graph retrieval, passage scores are Reciprocal Rank Fusion values (around 0.016) that only order the passages, so the dashboard shows each passage's rank rather than a similarity. Answer correctness needs a reference answer, so it shows N/A for an ad-hoc question unless you enter one in the sidebar.

### Running the Benchmark Evaluation

The full 2 × 2 factorial benchmark (200 queries × 4 conditions = 800 records):

```bash
# Docker
docker compose exec ragscope python experiments/run_2x2_factorial.py \
  --dataset all \
  --conditions all \
  --output experiments/results/benchmark_20260801.csv

# Local
uv run python experiments/run_2x2_factorial.py \
  --dataset all \
  --conditions all \
  --output experiments/results/benchmark_20260801.csv

# Single condition only (either runner)
uv run python experiments/run_2x2_factorial.py \
  --dataset bioasq_summary \
  --llm mistral \
  --retrieval dense \
  --output experiments/results/bioasq_summary_mistral_dense.csv
```

> ⚠️ **Expected runtime:** The full 800-query experiment averaged about 57 s per query, around 13 hours in total, on an Apple M5 MacBook Pro with Ollama on its integrated GPU. On a CPU alone it takes several times longer. RAGAS judge latency dominates per-query time. Run it as a background or overnight job; `--resume` continues from a checkpoint if the run is interrupted.

After the experiment completes, run the statistical analysis:

```bash
# Docker
docker compose exec ragscope python experiments/analyse_results.py \
  --input experiments/results/benchmark_20260801.csv \
  --output experiments/results/analysis_report.md

# Local
uv run python experiments/analyse_results.py \
  --input experiments/results/benchmark_20260801.csv \
  --output experiments/results/analysis_report.md
```

This produces a Markdown report including descriptive statistics, Cohen's d effect sizes for all pairwise metric comparisons, and Pearson correlation coefficients between latency and RAGAS scores.

### Asking Questions About Your Own Documents

RAGScope can ingest your own PDF, plain-text and Markdown files and answer questions about them, with the same retrieval, generation, telemetry and RAGAS scoring as the benchmark.

They go into a separate ChromaDB collection (`ragscope_documents`) and a separate BM25 file, so ingesting them never changes the BioASQ index or the published results.

**In the dashboard:** open **Knowledge Base → Upload documents**, add files, and press **Save and index**. Then in **Live Monitor**, choose **Knowledge base → My documents**.

**From the command line:**

```bash
# Optional: five open-access (CC BY) papers on SGLT2 inhibitors from PubMed Central
uv run python scripts/fetch_example_documents.py

# Index everything in data/documents/ (or pass --source path/to/folder)
uv run python pipeline/ingestion.py --corpus documents
```

- PDFs are split into one passage per page, and each retrieved chunk shows its file and page.
- Only the PDF's text layer is read, so scanned PDFs are skipped with a warning.
- The collection is rebuilt from the folder on every run: to remove a file, delete it and ingest again.
- Answer correctness needs a reference answer, so it shows N/A for your own questions.
- A knowledge graph is built over your documents in the background after **Save and index**, so graph retrieval works for them too (see [Building the Knowledge Graph](#building-the-knowledge-graph-graph-retrieval)). It needs `uv sync --extra graph` and `ollama pull llama3.2`; without them, dense and hybrid retrieval still work. Its progress shows on **Knowledge Base → Knowledge graph → My documents**.

**To start over:** open **Knowledge Base → Upload documents → Clear my documents**, or run:

```bash
uv run python scripts/reset_data.py --documents                           # keeps your files
uv run python scripts/reset_data.py --documents --delete-document-files   # removes them too
```

This empties the `ragscope_documents` collection (its chunks), its BM25 file and its manifest, and deletes your documents' knowledge graph (entities, relations and chunks covered, in `data/graph/documents/`). The BioASQ benchmark and its graph are never touched. Press **Save and index** (or rerun the ingestion command, then `graph/build_graph.py --kb documents`) to rebuild.

### Building the Knowledge Graph (Graph Retrieval)

The `graph` retrieval strategy reads a knowledge graph of biomedical entities (diseases, genes and proteins, chemicals and drugs) and their relations, extracted offline by [docling-graph](https://github.com/IBM/docling-graph) with `llama3.2`. Dense and hybrid retrieval do not need it.

Each knowledge base has its own graph: the BioASQ graph in `data/graph/`, the one behind the published results, and your documents' graph in `data/graph/documents/`. Both use the same extractor and schema. The prebuilt index from `scripts/fetch_index.py` includes the 300-chunk BioASQ sample graph.

**How graph retrieval works**

1. **Seed.** The query is matched against entity names by embedding similarity (cosine ≥ 0.55) and by near-exact token matching, which catches gene symbols and acronyms. No language model is called, so retrieval stays in milliseconds.
2. **Traverse.** It takes the 2-hop neighbourhood around the matched entities, skipping hub entities with more than 100 connections, and runs Personalized PageRank over it.
3. **Score and fuse.** Each chunk is scored by the PageRank of the entities extracted from it, using `node_to_chunks.json`. With `GRAPH_FUSE_DENSE=true` (the default), that ranking is fused with dense retrieval by Reciprocal Rank Fusion (weights 0.6 dense, 0.4 graph, k = 60). With `false`, the results come from the graph alone.

The Live Monitor and Query Explorer draw the path the walk took, and **Knowledge Base → Knowledge graph** lets you explore entities and trace a question.

| Setting | Default | Meaning |
|---|---|---|
| `GRAPH_PATH` | `data/graph/graph.json` | The graph (NetworkX node-link JSON) |
| `GRAPH_NODE_CHUNKS_PATH` | `data/graph/node_to_chunks.json` | Which chunks each entity was extracted from |
| `GRAPH_FUSE_DENSE` | `true` | Fuse with dense retrieval, or return graph-only results |

**Graph sizes and build times**

| | BioASQ sample | BioASQ whole corpus | Your documents |
|---|---|---|---|
| Chunks | 300, picked at an even stride with no reference to the benchmark queries | All 30,850 | All of them |
| Corpus coverage | about 1% | 100% | 100% |
| Apple M5 (Ollama on the GPU) | about 1 hour | **about 100 hours (roughly 4 days)** | 12–20 s per chunk |
| CPU only | several hours | weeks; not practical | several times slower |
| Command | `graph/build_graph.py` | `graph/build_graph.py --all` | `graph/build_graph.py --kb documents`, or automatic |

The times come from the sample build's sustained rate of 11.8 s per chunk (`llama3.2`, 3B); a later 24-chunk test ran at 19–20 s per chunk. Individual chunks vary widely. The CPU figures are rough guides, not measurements.

**Before you start**

```bash
uv sync --extra graph       # docling-graph: needed to build the graph, not to query it
ollama pull llama3.2        # the extractor model, ~2 GB
```

`data/bm25_corpus.jsonl` must exist: ingestion or `scripts/fetch_index.py` writes it. The builder uses `OLLAMA_BASE_URL` from `.env`, like the rest of the pipeline. The commands run from the repository root on the host.

**Build the sample (about 1 hour)**

```bash
uv run python graph/build_graph.py          # extracts the 300-chunk sample and publishes the graph
```

The builder picks the sample from `data/bm25_corpus.jsonl` itself: every 64th chunk, keeping those of 200–2,000 characters, until it has 300. These are the same 300 chunks as the shipped graph, and the build reproduces it: extraction runs at temperature 0 with a fixed seed. `--sample N` builds a different size.

**Build the whole corpus (about 100 hours, resumable)**

```bash
uv run python graph/build_graph.py --all
```

- **Resumable.** Every chunk is saved to `data/graph/extractions/` the moment it is extracted. Stop with Ctrl-C (the chunks already in flight finish), or lose power, and run the same command again: it carries on where it stopped.
- **Usable while it runs.** The graph is published every 500 chunks and at the end of every run, so coverage on the Knowledge Base page grows and graph retrieval works throughout. A run in progress never replaces a larger graph that is already live: for example, the 300-chunk sample stays in place until the full build has extracted more than 298 chunks.
- **In batches.** `--limit 2000` stops after 2,000 new chunks (about 6.5 hours), so you can build overnight and resume the next night.
- **Progress.** The log prints chunks done, chunks per second and the time left every 25 chunks.
- **Failures.** A chunk that fails extraction (malformed model output) is recorded and skipped; 2 of 300 failed in the sample build. `--retry-failed` tries them again.
- **Keep the machine awake.** On macOS, `caffeinate -i uv run python graph/build_graph.py --all` stops the laptop sleeping during the build.
- **One at a time.** A second build of the same graph refuses to start while one is running.

Other options: `--concurrency N` (chunks in flight at once, default 4), `--publish-every N` (default 500) and `--publish-only`, which rebuilds the graph files from the saved extractions in seconds without calling the model. It never replaces a graph with an empty one.

<a id="why-not-parallel-serving"></a>
**Why not parallel serving?**

Ollama runs one model call at a time by default, and graph building keeps that default. Allowing parallel calls looks like an easy speed-up, so it was measured: the same 24 chunks, extracted three times through docling-graph with `--concurrency 4`.

| Ollama serving | Seconds per chunk | Entities extracted |
|---|---:|---:|
| Default (one call at a time) | 19.5 | 155 |
| Parallel (`OLLAMA_NUM_PARALLEL=4`, `OLLAMA_FLASH_ATTENTION=1`) | **41.0** | 169 |
| Default, repeated | 20.2 | 155 |

Parallel serving was twice as slow on the Apple M5. It also changed the output on 4 of the 24 chunks: some entities came back duplicated or reworded. The two default runs were identical, chunk for chunk. So keep the default, both for speed and so a rebuild reproduces the published graph. `--concurrency` still helps a little (about 1.4 times), because docling-graph's own processing overlaps the model calls.

A faster path to full coverage would need a lighter extractor than docling-graph. A direct structured-output call to the same model ran at 2.6 s per chunk in a 12-chunk test, about four times faster. Its graph would be comparable but not identical, though, and the published results were produced with docling-graph, so the platform keeps docling-graph.

**Your documents' graph**

**Save and index** on **Knowledge Base → Upload documents** starts a build in the background. Only chunks not yet extracted are sent to the model, so adding one file costs only that file's chunks. **Knowledge Base → Knowledge graph → My documents** shows the progress, with a button to stop it, and the graph appears there and in the Live Monitor (*Retrieval Strategy → graph*) as soon as it is published. From the command line:

```bash
uv run python pipeline/ingestion.py --corpus documents     # index the files
uv run python graph/build_graph.py --kb documents          # build their graph
```

The Docker image does not include docling-graph, so in Docker the documents are indexed but their graph is not built. Run the second command on the host instead: `./data` is shared with the container.

**Output**

| File | Contents |
|---|---|
| `data/graph/graph.json` | The graph, as NetworkX node-link JSON |
| `data/graph/node_to_chunks.json` | For each entity, the chunk IDs it was extracted from |
| `data/graph/manifest.json` | Build statistics: scope, chunks extracted and still to do, failures, coverage, entity and relation counts, time per extraction |
| `data/graph/extractions/` | One saved result per extracted chunk; what makes builds resumable |
| `data/graph/documents/` | The same files for your documents' graph, plus `build.log` from the last background build |

Files are replaced atomically, so the retriever never reads a half-written graph. To build somewhere else, set `GRAPH_PATH` and `GRAPH_NODE_CHUNKS_PATH`; the builder and the retriever both read them.

**Use it**

In the Live Monitor sidebar, choose **graph** under *Retrieval Strategy*. The retriever reloads the graph when its files change, and Docker sees new graph files immediately because Compose mounts `./data`.

> **Coverage is not the only limit.** In fused mode, a chunk found only by the graph cannot enter the top 5. Its best fused score is 0.4 / 61 = 0.0066, below the fifth dense result's 0.6 / 65 = 0.0092. So fusion lets the graph re-rank what dense retrieval found, but not add new chunks, **whatever the coverage**. Set `GRAPH_FUSE_DENSE=false` to see graph-only results. Lowering `HYBRID_DENSE_WEIGHT` below about 0.44 would also let graph-only chunks in, but that setting also changes hybrid retrieval, away from the configuration behind the published results.

**Clear and rebuild**

```bash
uv run python scripts/reset_data.py --graph                         # keep saved extractions
uv run python scripts/reset_data.py --graph --delete-extractions    # start from nothing
```

The first form removes the graph files (entities, relations and chunks covered) but keeps `data/graph/extractions/`, so `graph/build_graph.py --publish-only` restores the graph in seconds. The second also deletes the saved extractions, so the next build re-extracts every chunk. The same controls are under **Knowledge Base → Knowledge graph → Manage the graph**. Neither touches the BioASQ index.

### Comparing Graph Retrieval with LightRAG

[LightRAG](https://github.com/HKUDS/LightRAG) is an established GraphRAG system. `graph/lightrag_compare.py` runs it against this platform's graph retriever, with the same chunks and models. The full analysis of the 27 October 2026 run is in [graph/lightrag_results.md](graph/lightrag_results.md).

**What it measures**

| | |
|---|---|
| Build cost | Seconds per chunk, failed chunks, entities and relations |
| Retrieval latency | Median and 95th percentile over the 200 benchmark queries. LightRAG runs in its `naive`, `local` and `mix` modes, both as shipped (an LLM call per query extracts keywords) and with the keywords supplied, which isolates the graph lookup. This platform's retriever runs graph-only. |
| Behaviour | How often each returns anything, and the overlap of their top 5 chunks |
| Hit rate | On your own documents, when your questions name the file (and page) holding the answer: how often each system returns it in its top 5 |

**Why the comparison is fair.** Both systems get the same input and models:

- **Same chunks:** the first 50 of the 300-chunk sample that this platform's builder extracted successfully.
- **Same extractor:** `llama3.2` at temperature 0 with seed 42, with one extraction call per chunk; LightRAG's second "gleaning" pass is off.
- **Same embedder:** `all-MiniLM-L6-v2`.
- **Same graph scope:** this platform's graph is cut down to those 50 chunks, so both search the same material.

It runs on the BioASQ sample behind the published results (below), or [on your own documents](#lightrag-on-your-documents).

**Before you run it (BioASQ)**

1. **The sample graph is the live BioASQ graph.** The comparison reads `data/graph/graph.json`. It ships with the prebuilt index (`scripts/fetch_index.py`), or `graph/build_graph.py` builds it. If you have since built the whole corpus, the selected chunks are the same, but the cut-down graph may differ slightly. Restore the sample graph for an exact rerun.
2. **Ollama is running, with `llama3.2` pulled** and its default one-call-at-a-time serving (`OLLAMA_NUM_PARALLEL` unset). The published timings were measured that way. The script sends LightRAG two requests at a time; more only turned waiting into timeouts.
3. **No install is needed.** LightRAG is not a project dependency: `uv run --with` adds it for the one command. The OpenTelemetry pin keeps the version ChromaDB needs.

**Run it**

```bash
# 1. Build LightRAG over the 50 chunks (~30 minutes on an Apple M5)
uv run --with lightrag-hku==1.5.7 --with opentelemetry-api==1.40.0 \
    python graph/lightrag_compare.py build

# 2. Time both retrievers on the 200 benchmark queries (~10 minutes)
uv run --with lightrag-hku==1.5.7 --with opentelemetry-api==1.40.0 \
    python graph/lightrag_compare.py compare

# 3. Print the results as Markdown tables, and save them to share
uv run python graph/lightrag_compare.py report --out lightrag_report.md

# Or run one question through both systems and see what each returns
uv run --with lightrag-hku==1.5.7 --with opentelemetry-api==1.40.0 \
    python graph/lightrag_compare.py query "What causes Pendred's syndrome?"
```

The `query` command prints each system's time and top chunks, and marks the chunks both returned. Only the 50 compared chunks are searchable, so ask about a topic they cover; [graph/lightrag_results.md](graph/lightrag_results.md#try-a-single-question) lists some and shows example output.

- `build --n 100` uses more chunks.
- `build` starts from an empty LightRAG store each time, so its build time is always a full build.

**Outputs**

| File | Contents |
|---|---|
| `data/graph/lightrag/build_stats.json` | LightRAG's build: chunk IDs, time, failures, entities, relations |
| `data/graph/lightrag/compare_results.json` | Every latency and overlap figure |
| `data/graph/lightrag/ours_graph.json` | This platform's graph cut down to the same chunks |
| The `report` output | The results as tables, ready to paste or send |
| `data/graph/lightrag/documents/` | The same files for a run on your own documents |

<a id="lightrag-on-your-documents"></a>
**On your own documents**

The same comparison runs on files you upload, even a single one, with no BioASQ data or example papers needed.

1. **Index a file.** Use **Knowledge Base → Upload documents → Save and index**, or `uv run python pipeline/ingestion.py --corpus documents --source path/to/folder`. PDF, `.txt` and `.md` all work.
2. **Write your questions** in a text file, one per line. To score hits, add the file (and optionally the page) that holds the answer after a `|`:

   ```text
   # my_questions.txt
   Which enzyme does metformin activate? | metformin_notes.md
   What dose did the trial use? | trial.pdf, page 3
   What does the paper conclude?
   ```

3. **Run it:**

   ```bash
   # Build RAGScope's graph (docling-graph) and LightRAG over the same chunks
   uv run --with lightrag-hku==1.5.7 --with opentelemetry-api==1.40.0 \
       python graph/lightrag_compare.py build --kb documents

   # Time and score both on your questions
   uv run --with lightrag-hku==1.5.7 --with opentelemetry-api==1.40.0 \
       python graph/lightrag_compare.py compare --kb documents --questions my_questions.txt

   # Tables to share, including the hit rate and a row per question
   uv run python graph/lightrag_compare.py report --kb documents --out my_report.md

   # Or one question, with each chunk's file and page
   uv run --with lightrag-hku==1.5.7 --with opentelemetry-api==1.40.0 \
       python graph/lightrag_compare.py query --kb documents "Which enzyme does metformin activate?"
   ```

Notes on the documents run:

- **One command builds both sides.** `build --kb documents` first brings RAGScope's graph over your documents up to date. That needs `uv sync --extra graph`, and chunks already extracted are skipped. It then builds LightRAG over every chunk docling-graph extracted. A one-file test took 7.9 s per chunk for RAGScope and 18.1 s for LightRAG.
- **Hit rate.** A question scores a hit when its expected file (and page, if given) is among a system's top 5 chunks. Questions without a `|` count towards latency and return rates only.
- **Separate results.** They go to `data/graph/lightrag/documents/`, so the BioASQ results stay as published. After adding or removing files, run `build --kb documents` again. **Clear my documents** removes these results along with the documents.
- **Small corpora.** With only a few chunks, every system tends to find the answer, so a small run shows speed and behaviour more than quality. For a quality comparison, use several documents and questions whose answers sit on specific pages.

**Published result, BioASQ** (Apple M5, Ollama on the GPU):

| | Median per query |
|---|---:|
| This platform's graph retriever | **5.8 ms** |
| LightRAG `local` / `mix`, as shipped | 823 / 828 ms |
| LightRAG `local` / `mix`, keywords supplied | 15 / 24 ms |

The build took 11.8 s per chunk here, against 35.4 s for LightRAG. LightRAG is slower because it calls the language model on every query, and even its graph lookup alone is 3–4 times slower. Its default settings also failed with a 3B extractor; [graph/lightrag_results.md](graph/lightrag_results.md) explains the settings that made it work.

> **Read the "returns anything" rates as behaviour, not quality.** The 50 chunks are 0.16% of the corpus, so almost no benchmark query has its answer among them. This retriever returns nothing unless the query names an entity in the graph. LightRAG nearly always returns its nearest neighbours, relevant or not. Comparing answer quality needs both graphs built over the chunks that hold the gold passages for a fixed set of queries.

---

## Docker Reference

### Service Overview

The `docker-compose.yml` defines two services:

| Service | Image | Port | Role |
|---|---|:---:|---|
| `ragscope` | `./docker/app/Dockerfile` | 8501 | Main application (pipeline + dashboard) |
| `chromadb` | `chromadb/chroma:1.5.9` | 8000 | Persistent vector store |

Where data lives:

| Storage | Holds | Removed by `docker compose down -v` |
|---|---|:---:|
| `chroma_data` (named volume) | The BioASQ and documents collections | Yes |
| `telemetry_data` (named volume) | Query telemetry records | Yes |
| `./data` (host folder) | BM25 corpus, knowledge graph, your documents | No |
| `./experiments/results` (host folder) | Benchmark CSVs and reports | No |

### Common Commands

```bash
# Start all services (detached)
docker compose up -d

# View logs for a specific service
docker compose logs -f ragscope

# Open a shell in the app container
docker compose exec ragscope bash

# Run a one-off Python command inside the container
docker compose exec ragscope python -c "from config.settings import settings; print(settings.ollama_base_url)"

# Rebuild and restart after code or dependency changes (watch mode does this
# for you; see below)
docker compose up -d --build

# Hard reset — removes all containers, networks, and volumes
docker compose down -v --remove-orphans
```

### Development Mode (Watch)

`docker-compose.yml` has a [Compose Watch](https://docs.docker.com/compose/how-tos/file-watch/) section. Start the stack with `--watch` to develop inside Docker without rebuilding by hand:

```bash
docker compose up --build --watch
```

- **Code edits** are copied into the running container within a couple of seconds, and Streamlit reloads the dashboard.
- **Changes to `pyproject.toml` or `uv.lock`** rebuild the image and restart the container, so new packages are always installed.

Without `--watch`, the container runs the code baked into its image.

The test suite runs on the host (`uv run pytest`), since the image is built without development dependencies.

### Dockerfile Summary

`docker/app/Dockerfile` (used by the `ragscope` service) is a two-stage build:

```dockerfile
# Stage 1 — builder: uv-managed dependency install (cached unless pyproject.toml / uv.lock change)
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim AS builder
RUN apt-get install -y build-essential gcc g++ zlib1g-dev   # native deps for some packages
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-install-project --no-dev           # deps only, no optional extras
COPY . .
RUN uv sync --frozen --no-dev                                 # then install the project itself

# Stage 2 — runtime: slim Python image, no uv/build tools carried over
FROM python:3.12-slim-bookworm AS app
COPY --from=builder /app /app
COPY docker/scripts/entrypoint.sh /entrypoint.sh
ENV PATH="/app/.venv/bin:$PATH"
EXPOSE 8501
HEALTHCHECK CMD curl --fail http://localhost:8501/_stcore/health || exit 1
ENTRYPOINT ["/entrypoint.sh"]   # waits for chromadb + host Ollama, then starts Streamlit
```

> The `--frozen` flag ensures Docker builds are fully reproducible: the exact versions pinned in `uv.lock` are installed, and the build will fail if the lockfile is out of sync with `pyproject.toml`. The image does not install the optional `graph` extra (docling-graph), which is needed only to build the knowledge graph, not to query it.

---

## Evaluation Metrics

RAGScope computes the following metrics per query using the RAGAS framework (Es et al., 2024):

| Metric | Range | Description |
|---|:---:|---|
| **Context Relevance** | 0–1 | Proportion of retrieved context that is pertinent to the query. Low scores indicate retrieval noise. |
| **Answer Faithfulness** | 0–1 | Degree to which every claim in the generated answer is grounded in the retrieved context. Low scores indicate hallucination. |
| **Answer Correctness** | 0–1 | Semantic alignment of the generated answer with the ground-truth reference answer. |
| **Hallucination Risk Score** | 0–1 | Composite score derived from faithfulness and context relevance. Higher = greater risk. Computed as `1 - (0.6 × faithfulness + 0.4 × context_relevance)`. |

Telemetry metrics collected alongside evaluation:

| Metric | Unit | Description |
|---|---|---|
| **Retrieval Latency** | ms | Time from query submission to final retrieved chunk |
| **Generation Latency** | ms | Time from context injection to final token |
| **Evaluation Latency** | ms | Time spent computing RAGAS metrics (0 if evaluation is disabled) — often the *dominant* term, since it requires one or more auxiliary judge-LLM calls |
| **End-to-End Latency** | ms | Total pipeline wall-clock time — retrieval + generation + evaluation |
| **Prompt Tokens** | count | Tokens in the full prompt (query + retrieved context) |
| **Completion Tokens** | count | Tokens in the generated response |
| **Estimated Cost** | USD | Projected cost based on configurable token rate table |

---

## Experimental Design

The core experiment follows a **2 × 2 fully factorial design**:

|  | **Dense Retrieval** | **Hybrid Retrieval** |
|---|:---:|:---:|
| **Llama 3 (8B)** | Condition A | Condition B |
| **Mistral 7B** | Condition C | Condition D |

- **200 queries** per condition (60 BioASQ Phase A + 40 factoid + 100 summary)
- **800 total query-result records** with full telemetry and RAGAS annotation
- **Statistical analysis:** Descriptive statistics, Cohen's d effect sizes, Pearson correlations
- **Auxiliary LLM for RAGAS:** Qwen2.5 (7B) — deliberately a third model, distinct from both generator LLMs under evaluation, and held constant across all four conditions

---

## Results

The 2 × 2 benchmark produced 800 query-result records (200 queries × 4 conditions). 797 of them (99.6%) received complete RAGAS scores; the other three failed evaluation and were kept for the latency analysis only.

| Research question | Finding |
|---|---|
| **RQ1 — Metric calibration** | The hallucination risk score works as a coarse safe/unsafe filter but does not estimate correctness finely. LOW-risk answers scored a mean correctness of 0.516, nearly double the MEDIUM (0.270) and HIGH (0.290) bands, but the score did not separate MEDIUM from HIGH. |
| **RQ2 — Fault localisation** | Stage-level telemetry exposed the main bottleneck: RAGAS evaluation took **85.7%** of end-to-end latency, against 14.1% for generation and 0.2% for retrieval. It also showed that Llama 3 generated faster than Mistral, although its end-to-end latency was slightly higher. |
| **RQ3 — Configuration trade-offs** | Hybrid retrieval gave no meaningful gain over dense: every pooled effect was negligible (context relevance *d* = +0.036, faithfulness *d* = −0.063). The LLM mattered more: Llama 3 was more faithful than Mistral (*d* = +0.190) with lower hallucination risk (*d* = −0.131), with no advantage in answer correctness (*d* = −0.046). No configuration won on every dimension. |

Cohen's *d* thresholds: |*d*| < 0.20 negligible, 0.20–0.49 small, 0.50–0.79 medium, ≥ 0.80 large.

**Graph retrieval (proof of concept).** Graph retrieval was added after the benchmark, as a platform extension, and is not one of the four experimental conditions; no quality comparison has been run. Over a 298-chunk graph, it found starting entities for 74 of the 200 benchmark queries, and graph-only retrieval took a median of 19.9 ms. See [Building the Knowledge Graph](#building-the-knowledge-graph-graph-retrieval).

**Since submission.** Evaluating the platform further, in response to supervisory review, found the following:

- **Where the time goes:** ChromaDB accounts for under 0.1% of query time; the RAGAS judge and generation account for nearly all of it.
- **CPU-only use:** on a processor alone, the 3B models answer in about 25 s and finish evaluation in about 2 minutes.
- **LightRAG:** compared with this retriever, its graph modes are about 140 times slower per query, because they call the LLM on every query ([graph/lightrag_results.md](graph/lightrag_results.md)).

Full results and analysis:

- Chapter 4 of the dissertation (submitted September 2026)
- `experiments/results/`: the benchmark CSV, the analysis report and the figures. This folder is git-ignored; [Running the Benchmark Evaluation](#running-the-benchmark-evaluation) regenerates it.

---

## Limitations

The following limitations are acknowledged and discussed in full in the dissertation:

- **Domain specificity:** The evaluation corpus is BioASQ (biomedical abstracts); findings may not generalise to other domains (e.g., legal, general web text).
- **RAGAS judge bias:** RAGAS metrics are computed using an LLM judge, which may share biases with the evaluated model - particularly when the same model serves both roles. Mitigation: the judge model (Qwen 2.5) is held constant and separated from the evaluated LLM configurations where possible. The CPU profile offers `qwen2.5:1.5b` both as a generator and as the judge; its default generator, `llama3.2:3b`, keeps the two apart, and scores only context relevance, which never sees the answer.
- **Hardware constraints:** The experiment ran on a single laptop (an Apple M5 MacBook Pro, 16 GB, with Ollama on its integrated GPU), which does not replicate production-scale latency profiles. Reported latency figures should be interpreted comparatively within experimental conditions, not as absolute production benchmarks.
- **Timeline constraints:** The 5.5-month dissertation window limits the scale of experimentation; a larger query benchmark would strengthen statistical conclusions.

Found since submission:

- **Approximate vector search:** ChromaDB's HNSW index is approximate, and the last 117 of the 30,850 vectors sit in ChromaDB's write-ahead log, which is re-inserted with several threads each time the store is opened. Which neighbours that produces is not fixed, so re-running retrieval reproduces the published top-5 passages for 199 or 200 of the 200 benchmark queries, depending on the run. This was observed by reopening the embedded store; the server replays the same log each time it restarts.

---

## Research Outputs

| Output | Status | Location |
|---|---|---|
| MSc Research Proposal | ✅ Complete | Submitted separately — not tracked in this repository |
| Literature Review | ✅ Complete | Submitted separately — not tracked in this repository |
| System Architecture | ✅ Complete | `docs/architecture.md`, `docs/images/ragscope_system_architecture.svg` |
| Platform Implementation | ✅ Complete | `pipeline/`, `evaluation/`, `dashboard/` |
| Benchmark Experiment | ✅ Complete | `experiments/results/` |
| LightRAG Comparison | ✅ Complete | `graph/lightrag_results.md` |
| Dissertation | ✅ Complete | — |
| Publication | 🔄 In progress | — |

---

## Citation

If you use RAGScope in your own research, please cite it as below, or use GitHub's **Cite this repository** button, which reads [`CITATION.cff`](CITATION.cff):

```bibtex
@mastersthesis{ragscope2026,
  author  = {Samuel Adole},
  title   = {Real-Time Observability and Evaluation Platform for Retrieval-Augmented Generation Systems},
  school  = {Leeds Beckett University},
  year    = {2026},
  month   = {September},
  type    = {{MSc} Dissertation},
  note    = {School of Built Environment, Engineering and Computing}
}
```

### Key References

- Barnett et al. (2024) — Seven failure points in RAG engineering
- Es et al. (2024) — RAGAS: Automated evaluation of RAG
- Guo et al. (2024) — LightRAG: Simple and fast retrieval-augmented generation
- Hevner et al. (2004) — Design Science in information systems research
- Lewis et al. (2020) — Retrieval-augmented generation for knowledge-intensive NLP
- Peffers et al. (2007) — Design Science Research Methodology

Full bibliography available in the dissertation.

---

## Licence

This project is licensed under the **MIT Licence**. See [LICENSE](LICENSE) for details.

The dataset used in this research is subject to its own licence:
- BioASQ (via `rag-datasets/rag-mini-bioasq`): CC BY 2.5

---

## Acknowledgements

This project was developed as part of an MSc Data Science dissertation at **Leeds Beckett University**, School of Built Environment, Engineering and Computing.

Thanks to the open-source communities behind [RAGAS](https://github.com/explodinggradients/ragas), [ChromaDB](https://github.com/chroma-core/chroma), [Ollama](https://github.com/ollama/ollama), [Streamlit](https://github.com/streamlit/streamlit), [docling-graph](https://github.com/docling-project/docling-graph), [uv / Astral](https://github.com/astral-sh/uv), and [Docker](https://github.com/docker), whose tools make research like this tractable.

---

<div align="center">

*Built for MSc Data Science · Leeds Beckett University · 2026*

</div>