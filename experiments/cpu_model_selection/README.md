# How the CPU profile's models were chosen

These scripts chose the models in `.env.example`, the CPU-only profile, in December 2026. The main README's [How the CPU models were chosen](../../README.md#how-the-cpu-models-were-chosen) summarises the results.

All measurements use the same 20 benchmark questions. They are taken at an even stride across the 200, each with its five dense-retrieval passages. The research configuration's judge (`qwen2.5:7b`, on the GPU) is the yardstick.

## Files

| File | Contents |
|---|---|
| `inputs.json` | The 20 questions, reference answers, passages and `llama3` answers |
| `eval_reference_7b_gpu.json` | The research judge's scores for the `llama3` answers |
| `gen_<model>.json` | Each small model's answers on the CPU, with timings |
| `genscore_<model>.json` | The research judge's scores for those answers |
| `eval_cpu_judge_<model>.json` | Each small judge's scores for the `llama3` answers, on the CPU, with timings and call counts |
| `relevance_llama3_2_3b.json` | `llama3.2:3b` scoring context relevance only, on the CPU |
| `cpu_only_check_<run>.json` | End-to-end runs through `RAGPipeline`, as the dashboard runs a query (see below) |

### End-to-end runs

Each runs the 20 questions with hybrid retrieval, answering and scoring, and every model on the CPU.

| Run | Where | Judges |
|---|---|---|
| `docker_cpu_8gb_serial` | CPU-only container, 10 cores, 8 GB | **Final defaults:** `qwen2.5:1.5b`, with `llama3.2:3b` for context relevance, one call at a time |
| `host_num_gpu0` | Apple M5 host, 16 GB, `OLLAMA_NUM_GPU=0` | Final defaults |
| `docker_cpu_8gb` | Container | Both judges, calls at once (RAGAS's default): slower |
| `docker_cpu_8gb_single_judge` | Container | `qwen2.5:1.5b` for everything |
| `host_num_gpu0_single_judge` | Host | `qwen2.5:1.5b` for everything |

`docker_cpu_8gb_serial` ran before `RAGAS_MAX_WORKERS` existed. It got the same effect, one judge call at a time, by patching RAGAS's run configuration inside the check script.

## Rerunning

Run everything from the repository root. The models must be pulled first (`ollama pull <model>`).

```bash
# Answering models: four small models on the CPU, scored by qwen2.5:7b (about 1.5 h)
experiments/cpu_model_selection/run_gen.sh

# Judges: score the llama3 answers with a small judge on the CPU (about 15-30 min each)
uv run python experiments/cpu_model_selection/cpu_eval.py eval --label cpu_judge_qwen2_5_1_5b --judge qwen2.5:1.5b --cpu

# Context relevance only (about 10 min)
uv run python experiments/cpu_model_selection/relevance_judge.py --judge llama3.2:3b

# End to end with the CPU defaults, every model on the CPU (about 20-25 min)
CHECK_LABEL=host_num_gpu0 experiments/cpu_model_selection/run_cpu_only.sh
```

Notes:

- **Inputs.** `run_gen.sh` rebuilds `inputs.json` with `cpu_eval.py prepare`. That step needs `experiments/results/benchmark_20260813_033105.csv`, which is not in the repository. The other commands use the committed `inputs.json`.
- **Indexes.** `run_gen.sh` and `run_cpu_only.sh` read the index from `data/chroma_store`; `CHROMA_PATH` points them elsewhere.
- **The 8 GB container.** These runs used Ollama in Docker, whose virtual machine had 10 cores and 8 GB:

  ```bash
  docker run -d --name ragscope_ollama_cpu -p 11435:11434 -v ragscope_ollama_cpu:/root/.ollama ollama/ollama:0.40.11
  docker exec ragscope_ollama_cpu ollama pull llama3.2:3b
  docker exec ragscope_ollama_cpu ollama pull qwen2.5:1.5b
  OLLAMA_BASE_URL=http://localhost:11435 CHECK_LABEL=docker_cpu_8gb_serial experiments/cpu_model_selection/run_cpu_only.sh
  ```

- **Timings** depend on the hardware and on what else the machine is doing. The comparisons between models are what these results rest on.
