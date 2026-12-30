# RAGScope — Comparing Graph Retrieval with LightRAG

[LightRAG](https://github.com/HKUDS/LightRAG) is an established GraphRAG system. `graph/lightrag_compare.py` runs it against RAGScope's graph retriever ([knowledge_graph.md](knowledge_graph.md)), with the same chunks and models. This document explains how to run the comparison. The full analysis of the 27 October 2026 run is in [graph/lightrag_results.md](../graph/lightrag_results.md).

## Contents

- [What it measures](#what-it-measures)
- [Why the comparison is fair](#why-the-comparison-is-fair)
- [Running it on the BioASQ sample](#running-it-on-the-bioasq-sample)
- [Running it on your own documents](#running-it-on-your-own-documents)
- [Published result](#published-result)

## What it measures

| Measure | Details |
|---|---|
| Build cost | Seconds per chunk, failed chunks, entities and relations |
| Retrieval latency | Median and 95th percentile over the 200 benchmark queries. LightRAG runs in its `naive`, `local` and `mix` modes, both as shipped (an LLM call per query extracts keywords) and with the keywords supplied, which isolates the graph lookup. RAGScope's retriever runs graph-only. |
| Behaviour | How often each returns anything, and the overlap of their top 5 chunks |
| Hit rate | On your own documents, when your questions name the file (and page) holding the answer: how often each system returns it in its top 5 |

## Why the comparison is fair

Both systems get the same input and models:

- **Same chunks:** the first 50 of the 300-chunk sample that RAGScope's builder extracted successfully.
- **Same extractor:** `llama3.2` at temperature 0 with seed 42, with one extraction call per chunk; LightRAG's second "gleaning" pass is off.
- **Same embedder:** `all-MiniLM-L6-v2`.
- **Same graph scope:** RAGScope's graph is cut down to those 50 chunks, so both search the same material.

## Running it on the BioASQ sample

**Before you run it**

1. **The sample graph is the live BioASQ graph.** The comparison reads `data/graph/graph.json`. It ships with the prebuilt index (`scripts/fetch_index.py`), or `graph/build_graph.py` builds it. If you have since built the whole corpus, the selected chunks are the same, but the cut-down graph may differ slightly. Restore the sample graph for an exact rerun.
2. **Ollama is running, with `llama3.2` pulled** and its default one-call-at-a-time serving (`OLLAMA_NUM_PARALLEL` unset). The published timings were measured that way. The script sends LightRAG two requests at a time; more only turned waiting into timeouts.
3. **No install is needed.** LightRAG is not a project dependency: `uv run --with` adds it for the one command. The OpenTelemetry pin keeps the version ChromaDB needs.
4. **The queries come from the dataset.** `compare` rebuilds the 200 benchmark queries with the experiment seed, in the order the published run used, so it needs no results file. The first run downloads the dataset's question–answer pairs from Hugging Face if they are not cached.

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

The `query` command prints each system's time and top chunks, and marks the chunks both returned. Only the 50 compared chunks are searchable, so ask about a topic they cover; [graph/lightrag_results.md](../graph/lightrag_results.md#try-a-single-question) lists some and shows example output.

- `build --n 100` uses more chunks.
- `build` starts from an empty LightRAG store each time, so its build time is always a full build.

**Outputs**

| File | Contents |
|---|---|
| `data/graph/lightrag/build_stats.json` | LightRAG's build: chunk IDs, time, failures, entities, relations |
| `data/graph/lightrag/compare_results.json` | Every latency and overlap figure |
| `data/graph/lightrag/ours_graph.json` | RAGScope's graph cut down to the same chunks |
| The `report` output | The results as tables, ready to paste or send |
| `data/graph/lightrag/documents/` | The same files for a run on your own documents |

## Running it on your own documents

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

## Published result

BioASQ sample, Apple M5, Ollama on the GPU:

| Retriever | Median per query |
|---|---:|
| RAGScope's graph retriever | **5.8 ms** |
| LightRAG `local` / `mix`, as shipped | 823 / 828 ms |
| LightRAG `local` / `mix`, keywords supplied | 15 / 24 ms |

The build took 11.8 s per chunk for RAGScope, against 35.4 s for LightRAG. LightRAG is slower because it calls the language model on every query, and even its graph lookup alone is 3–4 times slower. Its default settings also failed with a 3B extractor; [graph/lightrag_results.md](../graph/lightrag_results.md) explains the settings that made it work.

**Read the "returns anything" rates as behaviour, not quality.** The 50 chunks are 0.16% of the corpus, so almost no benchmark query has its answer among them. RAGScope's retriever returns nothing unless the query names an entity in the graph. LightRAG nearly always returns its nearest neighbours, relevant or not. Comparing answer quality needs both graphs built over the chunks that hold the gold passages for a fixed set of queries.
