# RAGScope — Configuration and Models

All configuration is read from a single `.env` file, by both Docker Compose and the local uv runner. This document lists the settings, what to expect on a CPU, how to change models, and how the CPU profile's models were chosen.

## Contents

- [Configuration profiles](#configuration-profiles)
- [Settings](#settings)
- [Performance on a CPU](#performance-on-a-cpu)
- [Changing models](#changing-models)
- [How the CPU models were chosen](#how-the-cpu-models-were-chosen)

## Configuration profiles

Two starting points ship with the repository:

| File | For | Generators | RAGAS judge | ChromaDB |
|---|---|---|---|---|
| `.env.example` | Any laptop, CPU only (the default) | `llama3.2:3b`, `qwen2.5:1.5b` | `qwen2.5:1.5b` (context relevance: `llama3.2:3b`) | embedded |
| `.env.research.example` | Reproducing the published results | `llama3`, `mistral` | `qwen2.5:7b` | server |

The research configuration's models need about 14 GB of disk and are practical only with a GPU or Apple silicon. The published results were produced on an Apple M5 MacBook Pro (16 GB) with Ollama running the models on its integrated GPU.

RAGScope's built-in defaults are the `.env.example` values, so it runs the CPU profile even without a `.env` file. `.env.research.example` sets every value the research configuration depends on, so keep those lines when you edit it.

**GPU detection.** On a machine with a GPU, run `uv run python -m config.hardware` to see which settings would use it. The dashboard home page, the benchmark runner and ingestion show the same advice when they start. It detects Apple silicon, and NVIDIA GPUs through `nvidia-smi`, and it never changes a setting. Inside Docker it stays silent, because it would see the container rather than the host. The benchmark runner also warns when the judge is not `qwen2.5:7b`, because scores from another judge are not directly comparable with the published results.

## Settings

The settings most often changed:

| Setting | Meaning |
|---|---|
| `GENERATOR_MODELS` | Comma-separated Ollama model tags offered in the dashboard. `llama3` and `mistral` use their own chat templates, as in the experiments; any other tag uses a generic prompt. |
| `DEFAULT_LLM` | The generator selected by default. Must be one of `GENERATOR_MODELS`. |
| `RAGAS_JUDGE_MODEL` | The model that scores each answer. |
| `RAGAS_RELEVANCE_JUDGE_MODEL` | A different model for context relevance only, which compares the question with the passages and never sees the answer. Empty, or the same model as `RAGAS_JUDGE_MODEL`, means one judge scores everything, as in the research configuration. The default is `llama3.2:3b`, because the 1.5B judge rates almost every passage as relevant. |
| `RAGAS_TIMEOUT_SECONDS` | Time allowed for each metric, covering its two or three judge calls and any time queued behind the other metrics. 600 by default (the CPU profile); the research configuration sets 180, RAGAS's own default. |
| `RAGAS_MAX_WORKERS` | Judge calls RAGAS may run at once. 1 by default (the CPU profile), because two judge models running at once on a CPU were slower and used more memory. The research configuration sets 16, RAGAS's own default. |
| `OLLAMA_NUM_GPU` | Unset by default, so Ollama decides where models run. `0` keeps the generator and the judge on the CPU, to measure CPU-only speed on a machine that has a GPU. |
| `OLLAMA_BASE_URL` | `http://localhost:11434` locally; Docker sets `host.docker.internal` itself. |
| `CHROMA_MODE` | `embedded` keeps the index in `CHROMA_PATH` inside the app; `http` connects to a server at `CHROMA_HOST:CHROMA_PORT`. Docker always uses `http`. |
| `RETRIEVAL_STRATEGY`, `TOP_K` | Default retrieval strategy (`dense`, `hybrid`, `graph`) and passages per query. |
| `EMBEDDING_DEVICE` | `cpu` (default), `mps` (Apple GPU) or `cuda` (NVIDIA GPU). See below. |

The knowledge-graph settings (`GRAPH_PATH`, `GRAPH_NODE_CHUNKS_PATH`, `GRAPH_FUSE_DENSE`) are described in [knowledge_graph.md](knowledge_graph.md#settings). See the comments in either `.env` file for the rest.

**Embedding on a GPU.** `EMBEDDING_DEVICE=mps` or `cuda` embeds on the GPU, which speeds up ingestion. A device PyTorch cannot use falls back to the CPU, with a warning. GPU arithmetic changes vectors only in their last digits: CPU and Apple GPU query embeddings differ by at most 2.2 × 10⁻⁷, and they retrieve the same five passages, in the same order, for all 200 published and all 200 oncology benchmark questions.

Until December 2026, RAGScope ignored this setting on Apple silicon and always embedded on the GPU there. The published index was built and the published benchmark run on an Apple M5, so both were most likely embedded on its GPU. By the measurement above, this makes no difference to retrieval.

**Docker and local hostnames.** `CHROMA_HOST` is the Compose service name (`chromadb`) inside Docker and `localhost` when running locally. `OLLAMA_BASE_URL` differs the other way: `host.docker.internal` inside Docker, because Ollama always runs on the host, and `localhost` locally. Compose sets both for the containers.

## Performance on a CPU

Measured over 20 benchmark queries with Ollama in a CPU-only container (10 cores of an Apple M5, 8 GB memory) and the `.env.example` defaults:

- The answer appears after about **16 s** (median 16 s, range 7–26 s).
- The RAGAS scores follow about **50 s** later (median 48 s, 90% within 80 s). The judges make seven model calls per query: two for context relevance, two for faithfulness and three for answer correctness. Without a reference answer, as for your own questions, answer correctness is skipped and they make four.
- End to end, a query takes about **a minute** (median 64 s), against about 2 minutes with the previous 3B defaults.

Switch off **Run RAGAS Evaluation** in the dashboard sidebar for quick exploration. Older or slower laptops will take longer.

**Memory.** With 16 GB (the same 20 queries on the M5 itself, every model on the CPU), all 60 scores arrived and no model was stopped; a query took a median of 69 s. With 8 GB, the generator and both judges only just fit: in 20 queries the system stopped a model three times for lack of memory. RAGScope retries, so every answer still arrived, but 2 of the 60 scores (both context relevance) were lost. Close other memory-heavy applications. For the lightest setup, set `RAGAS_RELEVANCE_JUDGE_MODEL=` with nothing after it, so one 1.5B judge scores everything: a query then takes about 47 s and nothing was lost in testing, but that judge rates almost every passage as relevant, so context relevance and hallucination risk stop being informative.

## Changing models

Any model that Ollama serves works, with no code changes. Pull it, name it in `.env` and restart the dashboard:

```bash
ollama pull qwen2.5:3b       # or any newer model
```

- **To answer questions**, add its tag to `GENERATOR_MODELS`. `llama3` and `mistral` keep their own chat templates, as in the experiments; any other tag uses a generic prompt.
- **To score answers**, set it as `RAGAS_JUDGE_MODEL`, or as `RAGAS_RELEVANCE_JUDGE_MODEL` for context relevance only.
- **Keep the answering model and `RAGAS_JUDGE_MODEL` different.** A judge that scores its own answers may favour them. Context relevance never sees the answer, so its judge may be the answering model.
- **Before changing a default**, compare the candidate on the same questions with the scripts in [`experiments/cpu_model_selection/`](../experiments/cpu_model_selection/).

## How the CPU models were chosen

Each candidate was measured on the CPU over 20 benchmark questions, with the same retrieved passages, and compared with the research configuration (December 2026, Apple M5). The scripts and every result are in [`experiments/cpu_model_selection/`](../experiments/cpu_model_selection/).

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
