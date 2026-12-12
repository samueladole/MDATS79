# RAGScope — Usage

Commands are shown for the local uv install. In Docker, replace `uv run python` with `docker compose exec ragscope python`: the app image carries the project's environment but not `uv`.

## Contents

- [The dashboard](#the-dashboard)
- [Running the benchmark](#running-the-benchmark)
- [Asking questions about your own documents](#asking-questions-about-your-own-documents)

For graph retrieval and the LightRAG comparison, see [knowledge_graph.md](knowledge_graph.md) and [lightrag_comparison.md](lightrag_comparison.md).

## The dashboard

```bash
uv run streamlit run dashboard/app.py      # Docker: already running
```

The dashboard provides four views at `http://localhost:8501`:

- **Live Monitor**: submit a query and watch the full pipeline execute: generated answer, RAGAS scores, the retrieved passages, and a Sankey diagram of every instrumented stage's wall-clock duration. The answer is shown as soon as it is generated, while the RAGAS scores are still being computed. Passages are numbered as the model saw them, so "Passage 3" in the answer is passage 3 in the list; cited passages are marked, and each links to its PubMed abstract (or names your file and page). Choose the **Knowledge base** (BioASQ benchmark or your own documents) in the sidebar. For graph retrieval, it also draws the path the graph walk took.
- **Query Explorer**: open any logged query to inspect retrieved chunks, similarity scores, faithfulness breakdowns, latency decomposition and the same pipeline Sankey.
- **Benchmark Results**: the four experimental conditions compared over the 200-query benchmark: summary statistics, hallucination risk profile, Cohen's *d* effect sizes, latency and token breakdown, metric correlations and performance by query role, with CSV export.
- **Knowledge Base**: three tabs over a picker that lists every ChromaDB collection (the BioASQ benchmark, your documents, and any other):
  - **Chunks:** browse a collection, or type a query to rank its chunks by meaning; select a row to read the chunk and its metadata.
  - **Upload documents:** add PDF and text files (see [below](#asking-questions-about-your-own-documents)).
  - **Knowledge graph:** for the BioASQ benchmark or your documents, *Explore an entity* draws it, its related entities and their source chunks left to right, and clicking any entity re-centres on it; *Trace a question* runs graph retrieval (no LLM, milliseconds) and draws the path it took.

With hybrid and graph retrieval, passage scores are Reciprocal Rank Fusion values (around 0.016) that only order the passages, so the dashboard shows each passage's rank rather than a similarity. Answer correctness needs a reference answer, so it shows N/A for an ad-hoc question unless you enter one in the sidebar.

## Running the benchmark

The full 2 × 2 factorial benchmark (200 queries × 4 conditions = 800 records) needs the research configuration (`cp .env.research.example .env`):

```bash
uv run python experiments/run_2x2_factorial.py \
  --dataset all \
  --conditions all \
  --output experiments/results/benchmark_20260801.csv

# Single condition only
uv run python experiments/run_2x2_factorial.py \
  --dataset bioasq_summary \
  --llm mistral \
  --retrieval dense \
  --output experiments/results/bioasq_summary_mistral_dense.csv
```

**Expected runtime.** The full 800-query experiment averaged about 57 s per query, around 13 hours in total, on an Apple M5 MacBook Pro with Ollama on its integrated GPU. On a CPU alone it takes several times longer. RAGAS judge latency dominates per-query time. Run it as a background or overnight job; `--resume` continues from a checkpoint if the run is interrupted.

After the experiment completes, run the statistical analysis:

```bash
uv run python experiments/analyse_results.py \
  --input experiments/results/benchmark_20260801.csv \
  --output experiments/results/analysis_report.md
```

This produces a Markdown report with descriptive statistics, Cohen's *d* effect sizes for all pairwise metric comparisons, and Pearson correlation coefficients between latency and RAGAS scores. The metrics and statistics are defined in [evaluation_metrics.md](evaluation_metrics.md).

## Asking questions about your own documents

RAGScope can ingest your own PDF, plain-text and Markdown files and answer questions about them, with the same retrieval, generation, telemetry and RAGAS scoring as the benchmark. They go into a separate ChromaDB collection (`ragscope_documents`) and a separate BM25 file, so ingesting them never changes the BioASQ index or the published results.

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
- A knowledge graph is built over your documents in the background after **Save and index**, so graph retrieval works for them too (see [knowledge_graph.md](knowledge_graph.md#your-documents-graph)). It needs `uv sync --extra graph` and `ollama pull llama3.2`; without them, dense and hybrid retrieval still work. Its progress shows on **Knowledge Base → Knowledge graph → My documents**.

**To start over:** open **Knowledge Base → Upload documents → Clear my documents**, or run:

```bash
uv run python scripts/reset_data.py --documents                           # keeps your files
uv run python scripts/reset_data.py --documents --delete-document-files   # removes them too
```

This empties the `ragscope_documents` collection (its chunks), its BM25 file and its manifest, and deletes your documents' knowledge graph (entities, relations and chunks covered, in `data/graph/documents/`). The BioASQ benchmark and its graph are never touched. Press **Save and index** (or rerun the ingestion command, then `graph/build_graph.py --kb documents`) to rebuild.
