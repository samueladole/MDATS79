# RAGScope — Knowledge Graph and Graph Retrieval

The `graph` retrieval strategy reads a knowledge graph of biomedical entities (diseases, genes and proteins, chemicals and drugs) and their relations (a compound *inhibits* a gene or protein, or *treats* a disease), plus links from each passage to the entities it mentions. The graph is extracted offline by [docling-graph](https://github.com/docling-project/docling-graph) with `llama3.2`. Dense and hybrid retrieval do not need it. Graph retrieval was added after the benchmark as a platform extension and is not one of the four experimental conditions.

Each knowledge base has its own graph: the BioASQ graph in `data/graph/`, the one behind the published results, and your documents' graph in `data/graph/documents/`. Both use the same extractor and schema. The prebuilt index from `scripts/fetch_index.py` includes the 300-chunk BioASQ sample graph.

## Contents

- [How graph retrieval works](#how-graph-retrieval-works)
- [Settings](#settings)
- [Graph sizes and build times](#graph-sizes-and-build-times)
- [Building the graph](#building-the-graph)
- [Why not parallel serving?](#why-not-parallel-serving)
- [Your documents' graph](#your-documents-graph)
- [Output files](#output-files)
- [Using it](#using-it)
- [Clearing and rebuilding](#clearing-and-rebuilding)

## How graph retrieval works

1. **Seed.** The query is matched against entity names by embedding similarity (cosine ≥ 0.55) and by near-exact token matching, which catches gene symbols and acronyms. No language model is called, so retrieval stays in milliseconds.
2. **Traverse.** It takes the 2-hop neighbourhood around the matched entities, skipping hub entities with more than 100 connections, and runs Personalized PageRank over it.
3. **Score and fuse.** Each chunk is scored by the PageRank of the entities extracted from it, using `node_to_chunks.json`. With `GRAPH_FUSE_DENSE=true` (the default), that ranking is fused with dense retrieval by Reciprocal Rank Fusion (weights 0.6 dense, 0.4 graph, k = 60). With `false`, the results come from the graph alone.

The Live Monitor and Query Explorer draw the path the walk took, and **Knowledge Base → Knowledge graph** lets you explore entities and trace a question.

## Settings

| Setting | Default | Meaning |
|---|---|---|
| `GRAPH_PATH` | `data/graph/graph.json` | The graph (NetworkX node-link JSON) |
| `GRAPH_NODE_CHUNKS_PATH` | `data/graph/node_to_chunks.json` | Which chunks each entity was extracted from |
| `GRAPH_FUSE_DENSE` | `true` | Fuse with dense retrieval, or return graph-only results |

## Graph sizes and build times

| | BioASQ sample | BioASQ whole corpus | Your documents |
|---|---|---|---|
| Chunks | 300, picked at an even stride with no reference to the benchmark queries | All 30,850 | All of them |
| Corpus coverage | about 1% | 100% | 100% |
| Apple M5 (Ollama on the GPU) | about 1 hour | **about 100 hours (roughly 4 days)** | 12–20 s per chunk |
| CPU only | several hours | weeks; not practical | several times slower |
| Command | `graph/build_graph.py` | `graph/build_graph.py --all` | `graph/build_graph.py --kb documents`, or automatic |

The times come from the sample build's sustained rate of 11.8 s per chunk (`llama3.2`, 3B); a later 24-chunk test ran at 19–20 s per chunk. Individual chunks vary widely. The CPU figures are rough guides, not measurements.

## Building the graph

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

## Why not parallel serving?

Ollama runs one model call at a time by default, and graph building keeps that default. Allowing parallel calls looks like an easy speed-up, so it was measured: the same 24 chunks, extracted three times through docling-graph with `--concurrency 4`.

| Ollama serving | Seconds per chunk | Entities extracted |
|---|---:|---:|
| Default (one call at a time) | 19.5 | 155 |
| Parallel (`OLLAMA_NUM_PARALLEL=4`, `OLLAMA_FLASH_ATTENTION=1`) | **41.0** | 169 |
| Default, repeated | 20.2 | 155 |

Parallel serving was twice as slow on the Apple M5. It also changed the output on 4 of the 24 chunks: some entities came back duplicated or reworded. The two default runs were identical, chunk for chunk. So keep the default, both for speed and so a rebuild reproduces the published graph. `--concurrency` still helps a little (about 1.4 times), because docling-graph's own processing overlaps the model calls.

A faster path to full coverage would need a lighter extractor than docling-graph. A direct structured-output call to the same model ran at 2.6 s per chunk in a 12-chunk test, about four times faster. Its graph would be comparable but not identical, though, and the published results were produced with docling-graph, so the platform keeps docling-graph.

## Your documents' graph

**Save and index** on **Knowledge Base → Upload documents** starts a build in the background. Only chunks not yet extracted are sent to the model, so adding one file costs only that file's chunks. **Knowledge Base → Knowledge graph → My documents** shows the progress, with a button to stop it, and the graph appears there and in the Live Monitor (*Retrieval Strategy → graph*) as soon as it is published. From the command line:

```bash
uv run python pipeline/ingestion.py --corpus documents     # index the files
uv run python graph/build_graph.py --kb documents          # build their graph
```

The Docker image does not include docling-graph, so in Docker the documents are indexed but their graph is not built. Run the second command on the host instead: `./data` is shared with the container.

## Output files

| File | Contents |
|---|---|
| `data/graph/graph.json` | The graph, as NetworkX node-link JSON |
| `data/graph/node_to_chunks.json` | For each entity, the chunk IDs it was extracted from |
| `data/graph/manifest.json` | Build statistics: scope, chunks extracted and still to do, failures, coverage, entity and relation counts, time per extraction |
| `data/graph/extractions/` | One saved result per extracted chunk; what makes builds resumable |
| `data/graph/documents/` | The same files for your documents' graph, plus `build.log` from the last background build |

Files are replaced atomically, so the retriever never reads a half-written graph. To build somewhere else, set `GRAPH_PATH` and `GRAPH_NODE_CHUNKS_PATH`; the builder and the retriever both read them.

## Using it

In the Live Monitor sidebar, choose **graph** under *Retrieval Strategy*. The retriever reloads the graph when its files change, and Docker sees new graph files immediately because Compose mounts `./data`.

**Coverage is not the only limit.** In fused mode, a chunk found only by the graph cannot enter the top 5. Its best fused score is 0.4 / 61 = 0.0066, below the fifth dense result's 0.6 / 65 = 0.0092. So fusion lets the graph re-rank what dense retrieval found, but not add new chunks, **whatever the coverage**. Set `GRAPH_FUSE_DENSE=false` to see graph-only results. Lowering `HYBRID_DENSE_WEIGHT` below about 0.44 would also let graph-only chunks in, but that setting also changes hybrid retrieval, away from the configuration behind the published results.

## Clearing and rebuilding

```bash
uv run python scripts/reset_data.py --graph                         # keep saved extractions
uv run python scripts/reset_data.py --graph --delete-extractions    # start from nothing
```

The first form removes the graph files (entities, relations and chunks covered) but keeps `data/graph/extractions/`, so `graph/build_graph.py --publish-only` restores the graph in seconds. The second also deletes the saved extractions, so the next build re-extracts every chunk. The same controls are under **Knowledge Base → Knowledge graph → Manage the graph**. Neither touches the BioASQ index.
