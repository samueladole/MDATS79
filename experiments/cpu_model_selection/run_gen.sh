#!/usr/bin/env bash
# Which small model should answer on a CPU? Rebuilds the 20 questions, scores the
# research answers with the 7B judge, has each small model answer on the CPU,
# then scores those answers with the same 7B judge. About 1.5 h on an Apple M5.
# Needs: ollama pull llama3 qwen2.5:7b llama3.2:3b qwen2.5:3b qwen2.5:1.5b llama3.2:1b
cd "$(dirname "$0")/../.."
D=experiments/cpu_model_selection
export CHROMA_MODE=embedded CHROMA_PATH=${CHROMA_PATH:-data/chroma_store}
echo "== prepare $(date +%T)"; uv run python $D/cpu_eval.py prepare || exit 1
echo "== reference $(date +%T)"; uv run python $D/cpu_eval.py eval --label reference_7b_gpu --judge qwen2.5:7b || exit 1
for m in llama3 qwen2.5:7b; do curl -s localhost:11434/api/generate -d "{\"model\":\"$m\",\"keep_alive\":0}" >/dev/null; done
MODELS=(llama3.2:3b qwen2.5:3b qwen2.5:1.5b llama3.2:1b)
for m in "${MODELS[@]}"; do echo "== generate $m $(date +%T)"; uv run python $D/gen_eval.py generate --model "$m" || echo "FAILED generate $m"; done
for m in "${MODELS[@]}"; do echo "== score $m $(date +%T)"; uv run python $D/gen_eval.py score --model "$m" || echo "FAILED score $m"; done
echo "== done $(date +%T)"
uv run python $D/gen_eval.py summary
