#!/usr/bin/env bash
# CPU-only end-to-end check with the .env.example defaults (option A).
cd "$(dirname "$0")/../.."
S=${SCRATCH:-/tmp}
export OLLAMA_BASE_URL=${OLLAMA_BASE_URL:-http://localhost:11434} CHECK_LABEL=${CHECK_LABEL:-host_num_gpu0}
export GENERATOR_MODELS=llama3.2:3b,qwen2.5:1.5b DEFAULT_LLM=llama3.2:3b RAGAS_JUDGE_MODEL=qwen2.5:1.5b RAGAS_RELEVANCE_JUDGE_MODEL=${RAGAS_RELEVANCE_JUDGE_MODEL-llama3.2:3b} \
       OLLAMA_NUM_GPU=0 RETRIEVAL_STRATEGY=hybrid EMBEDDING_DEVICE=cpu \
       CHROMA_MODE=embedded CHROMA_PATH=${CHROMA_PATH:-data/chroma_store} \
       RAGAS_TIMEOUT_SECONDS=600 RAGAS_MAX_WORKERS=${RAGAS_MAX_WORKERS-1} OLLAMA_TIMEOUT_SECONDS=300 TELEMETRY_STORE_DIR=$S/telemetry_cpu_check_$CHECK_LABEL
for m in $(curl -s $OLLAMA_BASE_URL/api/ps | python3 -c "import json,sys;print(' '.join(m['name'] for m in json.load(sys.stdin)['models']))"); do
  curl -s $OLLAMA_BASE_URL/api/generate -d "{\"model\":\"$m\",\"keep_alive\":0}" >/dev/null
done
uv run python experiments/cpu_model_selection/cpu_only_check.py
