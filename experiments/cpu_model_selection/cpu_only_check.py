"""
CPU-only end-to-end check of the default (CPU) configuration.

Runs the 20 questions in inputs.json through RAGPipeline exactly as the
dashboard does (answer, then evaluate), with hybrid retrieval, the CPU
defaults from .env.example and OLLAMA_NUM_GPU=0 so no model touches a GPU.
Run from the repository root with the CPU settings exported (see run_cpu_only.sh).
"""

from __future__ import annotations

import json
import os
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(Path.cwd()))


def main() -> None:
    from config.settings import settings
    from pipeline.rag import RAGPipeline

    assert settings.ollama_num_gpu == 0, "export OLLAMA_NUM_GPU=0"
    print(
        f"generator={settings.default_llm} judge={settings.ragas_judge_model} "
        f"relevance judge={settings.ragas_relevance_judge_model} "
        f"max_workers={settings.ragas_max_workers} "
        f"strategy={settings.retrieval_strategy} chroma={settings.chroma_mode}",
        flush=True,
    )
    items = json.loads((HERE / "inputs.json").read_text())

    t0 = time.perf_counter()
    pipeline = RAGPipeline(retrieval_strategy="hybrid", dataset="cpu_only_check")
    startup_s = time.perf_counter() - t0

    out = []
    for n, item in enumerate(items):
        t = time.perf_counter()
        draft = pipeline.answer(item["query"], ground_truth=item["ground_truth"])
        answer_s = time.perf_counter() - t
        result = pipeline.evaluate(
            draft, ground_truth=item["ground_truth"], query_id=item["query_id"]
        )
        total_s = time.perf_counter() - t
        rec = {
            "query_id": item["query_id"],
            "answer_s": round(answer_s, 1),
            "retrieval_ms": round(result.retrieval_telemetry.get("retrieval_ms", 0), 1),
            "generation_s": round(result.generation_response.generation_ms / 1000, 1),
            "evaluation_s": round(result.evaluation_ms / 1000, 1),
            "total_s": round(total_s, 1),
            "context_relevance": result.context_relevance,
            "answer_faithfulness": result.answer_faithfulness,
            "answer_correctness": result.answer_correctness,
            "hallucination_risk": result.hallucination_risk,
            "answer": result.answer,
        }
        if n == 0:
            import httpx

            rec["ollama_ps"] = httpx.get(f"{settings.ollama_base_url}/api/ps").json()
            print(
                {m["name"]: (m["size"], m.get("size_vram")) for m in rec["ollama_ps"]["models"]},
                flush=True,
            )
        out.append(rec)
        print(
            f"{item['query_id']}: answer {answer_s:.1f} s, scoring {rec['evaluation_s']} s, "
            f"scores {rec['context_relevance']} / {rec['answer_faithfulness']} / "
            f"{rec['answer_correctness']}",
            flush=True,
        )

    (HERE / f"cpu_only_check_{os.environ.get('CHECK_LABEL', 'host_num_gpu0')}.json").write_text(
        json.dumps({"startup_s": round(startup_s, 1), "records": out}, indent=1)
    )
    keys = ("context_relevance", "answer_faithfulness", "answer_correctness")
    missing = sum(1 for r in out for k in keys if r[k] is None)
    print(f"\nstartup {startup_s:.1f} s")
    for k in ("answer_s", "evaluation_s", "total_s"):
        v = [r[k] for r in out]
        print(
            f"{k:13s} median {statistics.median(v):6.1f}  max {max(v):6.1f}  total {sum(v) / 60:5.1f} min"
        )
    print(f"missing scores: {missing} of {len(out) * 3}")


if __name__ == "__main__":
    main()
