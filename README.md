# RAGScope

**A real-time observability and evaluation platform for retrieval-augmented generation (RAG) systems**

[![CI](https://img.shields.io/github/actions/workflow/status/samueladole/MDATS79/ci.yml?branch=main&style=flat-square&logo=githubactions&logoColor=white&label=CI)](https://github.com/samueladole/MDATS79/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![uv](https://img.shields.io/badge/uv-package_manager-DE5FE9?style=flat-square&logo=astral&logoColor=white)](https://docs.astral.sh/uv)
[![Docker](https://img.shields.io/badge/Docker-compose-2496ED?style=flat-square&logo=docker&logoColor=white)](https://docker.com)
[![Licence: MIT](https://img.shields.io/badge/Licence-MIT-green?style=flat-square)](LICENSE)

Samuel Adole · MSc Data Science, School of Built Environment, Engineering and Computing, Leeds Beckett University · 2026

## Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Requirements](#requirements)
- [Quick start](#quick-start)
- [Reproducing the published results](#reproducing-the-published-results)
- [Using RAGScope](#using-ragscope)
- [Data and evaluation](#data-and-evaluation)
- [Results](#results)
- [Limitations](#limitations)
- [Tests](#tests)
- [Documentation](#documentation)
- [Citation](#citation)
- [Licence](#licence)

## Overview

RAGScope instruments every stage of a RAG pipeline and scores every answer as it is produced. For each query it records stage-level latency (embedding, retrieval, generation and evaluation) and token counts, computes three RAGAS metrics (context relevance, answer faithfulness and answer correctness), and combines them into a hallucination risk score. A Streamlit dashboard shows the results live and for any past query. Everything runs locally through [Ollama](https://ollama.com), with no API keys, and a CPU-only profile runs on an ordinary laptop.

The platform is the research artefact of an MSc dissertation that follows the Design Science Research Methodology (Peffers et al., 2007). It addresses three research questions:

- **RQ1, metric calibration:** to what extent does a real-time composite hallucination risk score predict actual answer correctness?
- **RQ2, fault localisation:** how effectively can real-time observability metrics isolate the root cause of a RAG failure to the retrieval or the generation stage?
- **RQ3, configuration trade-offs:** how do dense and hybrid retrieval, paired with two open-weight LLMs (Llama 3 8B and Mistral 7B), balance output quality against efficiency?

## Architecture

![RAGScope system architecture](docs/ragscope_architecture_simplified.png)

The pipeline has six stages: data ingestion, query execution (dense, hybrid or graph retrieval, then generation), telemetry, evaluation, the dashboard and the experiment runners. [docs/architecture.md](docs/architecture.md) describes every module and lists the technology stack and the full repository layout.

| Folder | Contents |
|---|---|
| `pipeline/` | Ingestion, retrieval (dense, hybrid, graph), generation and the end-to-end query pipeline |
| `evaluation/` | RAGAS scoring, the hallucination risk score and the benchmark runner |
| `telemetry/` | Stage timers, token counting and the JSON telemetry store |
| `dashboard/` | The Streamlit dashboard |
| `experiments/` | The 2 × 2 experiment runner, the statistical analysis and the CPU model selection |
| `graph/` | The offline knowledge-graph builder and the LightRAG comparison |
| `data/`, `config/`, `scripts/` | Dataset loaders, settings, and utilities such as the prebuilt-index download |
| `tests/`, `docs/` | Unit tests and the extended documentation |

## Requirements

| Requirement | Notes |
|---|---|
| [uv](https://docs.astral.sh/uv) ≥ 0.4 | Installs Python 3.12 and all dependencies from `uv.lock` |
| [Ollama](https://ollama.com) | Serves the models; always runs on the host |
| Memory | 8 GB for the CPU profile; 16 GB for the research configuration |
| Disk | 6 GB for the CPU profile; 25 GB for the research configuration |
| GPU | Not required. The research configuration's 7–8B models are practical only with a GPU or Apple silicon |
| [Docker](https://docs.docker.com/get-docker/) | Optional; see [docs/installation.md](docs/installation.md) |

## Quick start

This path needs no GPU, no Docker and no database server. It uses small models, ChromaDB embedded in the app and a prebuilt index.

```bash
# 1. Install uv (https://docs.astral.sh/uv) and Ollama (https://ollama.com)
curl -LsSf https://astral.sh/uv/install.sh | sh

# 2. Code and Python environment
git clone https://github.com/samueladole/MDATS79.git ragscope
cd ragscope
uv sync

# 3. Models (about 3 GB in total)
ollama pull llama3.2:3b                    # answers questions
ollama pull qwen2.5:1.5b                   # scores answers (RAGAS judge)

# 4. Configuration and index
cp .env.example .env                       # CPU-only defaults
uv run python scripts/fetch_index.py       # prebuilt index (~260 MB), checked against its SHA-256

# 5. Dashboard
uv run streamlit run dashboard/app.py      # http://localhost:8501
```

Open **Live Monitor**, ask a biomedical question such as *Which protein does empagliflozin inhibit?*, and press **Run Query**.

**What to expect on a CPU.** On 10 CPU cores with 8 GB of memory, an answer appears after about 16 s and its scores about 50 s later, so a fully scored query takes about a minute. With 8 GB, the models only just fit; 16 GB is comfortable. Switch off **Run RAGAS Evaluation** in the sidebar for quicker exploration. [docs/configuration.md](docs/configuration.md#performance-on-a-cpu) gives the measurements in full.

**On a machine with a GPU.** RAGScope still starts with these CPU settings. Run `uv run python -m config.hardware` to see which settings would use the GPU; the dashboard home page shows the same advice.

To run with Docker instead, or to build the index from the dataset rather than download it, see [docs/installation.md](docs/installation.md).

## Reproducing the published results

The published results use the research configuration: Llama 3 8B and Mistral 7B as generators, and Qwen2.5 7B as the RAGAS judge, held constant across conditions and kept separate from both generators. They were produced on an Apple M5 MacBook Pro (16 GB) with Ollama running the models on its integrated GPU.

```bash
# 1. Research configuration and models (~14 GB)
cp .env.research.example .env
ollama pull llama3
ollama pull mistral
ollama pull qwen2.5:7b

# 2. The index (download it, or rebuild it from the dataset in ~3 minutes)
uv run python scripts/fetch_index.py
# uv run python pipeline/ingestion.py --corpus all --chunk-size 512 --chunk-overlap 64

# 3. ChromaDB server over that index (the research configuration uses CHROMA_MODE=http);
#    leave it running and continue in a second terminal
uv run chroma run --path ./data/chroma_store --port 8000

# 4. The 2 × 2 benchmark: 200 queries × 4 conditions (about 13 hours; --resume continues after an interruption)
uv run python experiments/run_2x2_factorial.py --dataset all --conditions all \
  --output experiments/results/benchmark.csv

# 5. Statistical analysis: descriptive statistics, Cohen's d, Pearson correlations
uv run python experiments/analyse_results.py --input experiments/results/benchmark.csv \
  --output experiments/results/analysis_report.md
```

Generation uses temperature 0 and seed 42, the judge uses temperature 0, and queries are sampled and ordered with seed 42. The embedding device does not matter: CPU and GPU query embeddings retrieve the same top-5 passages, in the same order, for all 200 queries. Two sources of variation remain: LLM judges can score the same input differently across runs, and approximate vector search reproduces the published top-5 passages for 199 or 200 of the 200 queries (see [Limitations](#limitations)). The results folder is git-ignored; the commands above regenerate it.

## Using RAGScope

| Task | Guide |
|---|---|
| The four dashboard views: Live Monitor, Query Explorer, Benchmark Results, Knowledge Base | [docs/usage.md](docs/usage.md#the-dashboard) |
| Asking questions about your own PDF, text or Markdown files | [docs/usage.md](docs/usage.md#asking-questions-about-your-own-documents) |
| Changing the generator or judge models | [docs/configuration.md](docs/configuration.md#changing-models) |
| Building the knowledge graph and using graph retrieval | [docs/knowledge_graph.md](docs/knowledge_graph.md) |
| Comparing graph retrieval with LightRAG | [docs/lightrag_comparison.md](docs/lightrag_comparison.md) |

## Data and evaluation

**Dataset.** The benchmark uses BioASQ Task 11b through [`rag-datasets/rag-mini-bioasq`](https://huggingface.co/datasets/rag-datasets/rag-mini-bioasq) (CC BY 2.5): 40,221 PubMed passages, cleaned to 27,972, and 4,719 question–answer pairs. The 200 benchmark queries cover three roles, reconstructed from the answers' form because the mirror carries no question-type labels ([docs/datasets.md](docs/datasets.md)).

| Role | Task | Queries |
|---|---|:---:|
| Phase A | Passage retrieval (30 with one relevant passage, 30 with several) | 60 |
| Factoid | Short exact answers | 40 |
| Summary | Multi-passage synthesis (50 yes/no, 50 free text) | 100 |

**Metrics.** Each query is scored with three RAGAS metrics (Es et al., 2024) and one composite ([docs/evaluation_metrics.md](docs/evaluation_metrics.md)):

| Metric | Measures |
|---|---|
| Context relevance | The share of the retrieved context that is pertinent to the query |
| Answer faithfulness | How far the answer's claims are supported by the retrieved context |
| Answer correctness | Agreement of the answer with the reference answer |
| Hallucination risk | `1 − (0.6 × faithfulness + 0.4 × context relevance)`, banded LOW / MEDIUM / HIGH |

**Experimental design.** A 2 × 2 factorial design crosses the generator (Llama 3 8B or Mistral 7B) with retrieval (dense or hybrid), giving 800 query records. Effects are reported as Cohen's *d* and associations as Pearson correlations.

## Results

Of the 800 records, 797 (99.6%) received complete RAGAS scores; the other three were kept for the latency analysis only.

| Research question | Finding |
|---|---|
| **RQ1, metric calibration** | The risk score works as a coarse safe/unsafe filter but does not estimate correctness finely. LOW-risk answers had a mean correctness of 0.516, nearly double the MEDIUM (0.270) and HIGH (0.290) bands, but the score did not separate MEDIUM from HIGH. |
| **RQ2, fault localisation** | Stage-level telemetry exposed the main bottleneck: RAGAS evaluation took **85.7%** of end-to-end latency, against 14.1% for generation and 0.2% for retrieval. It also showed that Llama 3 generated faster than Mistral, although its end-to-end latency was slightly higher. |
| **RQ3, configuration trade-offs** | Hybrid retrieval gave no meaningful gain over dense: every pooled effect was negligible (context relevance *d* = +0.036, faithfulness *d* = −0.063). Llama 3 was more faithful than Mistral (*d* = +0.190), with lower hallucination risk (*d* = −0.131) and no advantage in correctness (*d* = −0.046). |

Cohen's *d* thresholds: |*d*| < 0.20 negligible, 0.20–0.49 small, 0.50–0.79 medium, ≥ 0.80 large.

**Since submission.** These were added after the benchmark, in response to supervisory review, and are not part of the four experimental conditions:

- **Where the time goes.** ChromaDB accounts for under 0.1% of query time; the RAGAS judge and generation account for nearly all of it.
- **Graph retrieval** (proof of concept). Over a 298-chunk graph, it found starting entities for 74 of the 200 benchmark queries, and graph-only retrieval took a median of 19.9 ms. No quality comparison has been run.
- **LightRAG.** Its graph modes were about 140 times slower per query than RAGScope's graph retriever, because they call the LLM on every query ([graph/lightrag_results.md](graph/lightrag_results.md)).
- **CPU-only profile.** With models chosen by measurement, a fully scored query takes about a minute on a CPU ([docs/configuration.md](docs/configuration.md#how-the-cpu-models-were-chosen)).

## Limitations

- **One domain.** The corpus is biomedical (BioASQ), so the findings may not generalise to other domains.
- **LLM judge.** The metrics come from an LLM judge, which can be biased and inconsistent across runs. The judge is a third model, held constant and kept separate from both generators. The CPU profile's small judges agree less closely with the research judge, so use the research configuration for any results you report.
- **One machine.** The experiment ran on a single laptop, so latencies should be compared across conditions, not read as production benchmarks.
- **Scale.** The 5.5-month dissertation window limited the benchmark to 200 queries.
- **Approximate vector search.** ChromaDB's HNSW index is approximate, and re-inserting its write-ahead log on start-up is multithreaded. Re-running retrieval therefore reproduces the published top-5 passages for 199 or 200 of the 200 queries, depending on the run.

## Tests

```bash
uv run pytest
```

The tests replace the models and the vector store with mocks and stubs, so they run in seconds with no Ollama or ChromaDB server.

## Documentation

| Document | Contents |
|---|---|
| [docs/installation.md](docs/installation.md) | Docker and local installation, and the Docker reference |
| [docs/deployment_azure.md](docs/deployment_azure.md) | Deploying to an Azure VM behind HTTPS, a login and a rate limit, with Terraform or the Azure CLI |
| [docs/configuration.md](docs/configuration.md) | Settings, CPU performance, changing models, and how the CPU models were chosen |
| [docs/usage.md](docs/usage.md) | The dashboard, benchmark runs, and your own documents |
| [docs/architecture.md](docs/architecture.md) | Modules, data flow, technology stack and repository layout |
| [docs/datasets.md](docs/datasets.md) | Dataset selection, sampling and provenance |
| [docs/evaluation_metrics.md](docs/evaluation_metrics.md) | Metric definitions and statistical methods |
| [docs/knowledge_graph.md](docs/knowledge_graph.md) | Building the knowledge graph and graph retrieval |
| [docs/lightrag_comparison.md](docs/lightrag_comparison.md) | Running the LightRAG comparison |
| [graph/lightrag_results.md](graph/lightrag_results.md) | The LightRAG comparison's results |
| [experiments/cpu_model_selection/](experiments/cpu_model_selection/) | The CPU model selection: scripts and results |

## Citation

If you use RAGScope in your research, please cite it as below, or use GitHub's **Cite this repository** button, which reads [`CITATION.cff`](CITATION.cff):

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

## Licence

The code is released under the [MIT Licence](LICENSE). The BioASQ data, used through `rag-datasets/rag-mini-bioasq`, is licensed under CC BY 2.5.

## Acknowledgements

This project was developed for an MSc Data Science dissertation at Leeds Beckett University. It builds on the open-source work behind [RAGAS](https://github.com/explodinggradients/ragas), [ChromaDB](https://github.com/chroma-core/chroma), [Ollama](https://github.com/ollama/ollama), [Streamlit](https://github.com/streamlit/streamlit), [docling-graph](https://github.com/docling-project/docling-graph) and [uv](https://github.com/astral-sh/uv).
