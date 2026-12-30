"""
Which small model can score context relevance on a CPU?

    python relevance_judge.py --judge llama3.2:3b

Scores only RAGAS context relevance (two judge calls per question) for the 20
questions in inputs.json, on the CPU, and compares it with the 7B judge in
eval_reference_7b_gpu.json. Run from the repository root.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(Path.cwd()))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", required=True)
    a = ap.parse_args()

    from langchain_ollama import ChatOllama
    from ragas import evaluate as ragas_evaluate
    from ragas.dataset_schema import EvaluationDataset, SingleTurnSample
    from ragas.llms.base import LangchainLLMWrapper
    from ragas.metrics import ContextRelevance
    from ragas.run_config import RunConfig

    from config.settings import settings

    def score(item):
        llm = LangchainLLMWrapper(
            ChatOllama(
                model=a.judge,
                base_url=settings.ollama_base_url,
                temperature=0.0,
                num_predict=settings.ragas_max_tokens,
                num_gpu=0,
            )
        )
        sample = SingleTurnSample(user_input=item["query"], retrieved_contexts=item["contexts"])
        df = ragas_evaluate(
            dataset=EvaluationDataset(samples=[sample]),
            metrics=[ContextRelevance(llm=llm)],
            llm=llm,
            raise_exceptions=False,
            run_config=RunConfig(timeout=600),
            show_progress=False,
        ).to_pandas()
        v = float(df.iloc[0]["nv_context_relevance"])
        return None if v != v else round(v, 4)

    inputs = json.loads((HERE / "inputs.json").read_text())
    ref = {
        r["query_id"]: r["context_relevance"]
        for r in json.loads((HERE / "eval_reference_7b_gpu.json").read_text())
    }
    score(inputs[0])  # warm-up
    out = []
    for item in inputs:
        t0 = time.perf_counter()
        v = score(item)
        out.append(
            {
                "query_id": item["query_id"],
                "seconds": round(time.perf_counter() - t0, 1),
                "context_relevance": v,
                "reference_7b": ref[item["query_id"]],
            }
        )
        print(out[-1], flush=True)
    name = a.judge.replace(":", "_").replace(".", "_")
    (HERE / f"relevance_{name}.json").write_text(json.dumps(out, indent=1))

    pairs = [
        (r["context_relevance"], r["reference_7b"])
        for r in out
        if r["context_relevance"] is not None and r["reference_7b"] is not None
    ]
    hi = [s for s, r in pairs if r >= 0.75]
    lo = [s for s, r in pairs if r <= 0.25]
    print(
        f"\n{a.judge}: median {statistics.median(r['seconds'] for r in out):.1f} s, "
        f"missing {sum(r['context_relevance'] is None for r in out)}, "
        f"mean |diff| vs 7B {statistics.mean(abs(s - r) for s, r in pairs):.3f}, "
        f"mean where 7B relevant {statistics.mean(hi):.2f} (n={len(hi)}), "
        f"where 7B not relevant {statistics.mean(lo):.2f} (n={len(lo)})"
    )


if __name__ == "__main__":
    main()
