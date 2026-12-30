"""
CPU evaluation speed test for RAGScope's RAGAS judge.

    python cpu_eval.py prepare                      # 20 questions, passages, llama3 answers (GPU)
    python cpu_eval.py eval --label NAME --judge MODEL [--cpu]

Run from the RAGScope repository root, so the project's own code is used.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(Path.cwd()))
N = 20
CSV = Path("experiments/results/benchmark_20260813_033105.csv")
KEYS = ("context_relevance", "answer_faithfulness", "answer_correctness")


def prepare() -> None:
    from pipeline.embeddings import get_embedding_generator
    from pipeline.generation.llama3 import Llama3Client
    from pipeline.retrieval.dense import DenseRetriever
    from pipeline.vectorstore import get_vector_store

    seen, rows = set(), []
    with CSV.open() as fh:
        for r in csv.DictReader(fh):
            if r["query"] not in seen:
                seen.add(r["query"])
                rows.append(r)
    picked = rows[:: len(rows) // N][:N]
    retriever = DenseRetriever(
        vector_store=get_vector_store(), embedding_generator=get_embedding_generator(), top_k=5
    )
    client = Llama3Client()
    out = []
    for r in picked:
        chunks, _ = retriever.retrieve(r["query"], top_k=5)
        contexts = [c.text for c in chunks]
        answer = client.generate(r["query"], contexts, max_tokens=512, temperature=0.0).text
        out.append(
            {
                "query_id": r["query_id"],
                "query": r["query"],
                "ground_truth": r["ground_truth"],
                "contexts": contexts,
                "answer": answer,
            }
        )
        print(f"prepared {r['query_id']}", flush=True)
    (HERE / "inputs.json").write_text(json.dumps(out, indent=1))


def evaluate(label: str, judge: str, cpu: bool) -> None:
    from langchain_ollama import ChatOllama
    from ragas import evaluate as ragas_evaluate
    from ragas.dataset_schema import EvaluationDataset, SingleTurnSample
    from ragas.llms.base import LangchainLLMWrapper
    from ragas.metrics import AnswerCorrectness, ContextRelevance, Faithfulness
    from ragas.run_config import RunConfig

    from config.settings import settings
    from evaluation.ragas_runner import RAGASRunner

    calls = {"n": 0}
    original = LangchainLLMWrapper.agenerate_text

    async def counted(self, *a, **k):
        calls["n"] += 1
        return await original(self, *a, **k)

    LangchainLLMWrapper.agenerate_text = counted  # type: ignore[method-assign]
    embeddings = RAGASRunner._build_embeddings(None)  # type: ignore[arg-type]

    def one(item):
        extra = {"num_gpu": 0} if cpu else {}
        llm = LangchainLLMWrapper(
            ChatOllama(
                model=judge,
                base_url=settings.ollama_base_url,
                temperature=settings.ragas_judge_temperature,
                num_predict=settings.ragas_max_tokens,
                **extra,
            )
        )
        metrics = [
            ContextRelevance(llm=llm),
            Faithfulness(llm=llm),
            AnswerCorrectness(llm=llm, embeddings=embeddings),
        ]
        sample = SingleTurnSample(
            user_input=item["query"],
            response=item["answer"],
            retrieved_contexts=item["contexts"],
            reference=item["ground_truth"],
        )
        df = ragas_evaluate(
            dataset=EvaluationDataset(samples=[sample]),
            metrics=metrics,
            llm=llm,
            embeddings=embeddings,
            raise_exceptions=False,
            run_config=RunConfig(timeout=600),
            show_progress=False,
        ).to_pandas()
        row = df.iloc[0].to_dict()
        return {
            "context_relevance": row.get("nv_context_relevance"),
            "answer_faithfulness": row.get("faithfulness"),
            "answer_correctness": row.get("answer_correctness"),
        }

    def clean(v):
        try:
            f = float(v)
            return None if f != f else round(f, 4)
        except (TypeError, ValueError):
            return None

    inputs = json.loads((HERE / "inputs.json").read_text())
    one(inputs[0])  # warm-up, untimed
    out = []
    for item in inputs:
        calls["n"] = 0
        t0 = time.perf_counter()
        r = one(item)
        s = time.perf_counter() - t0
        rec = {
            "query_id": item["query_id"],
            "seconds": round(s, 1),
            "calls": calls["n"],
            **{k: clean(r[k]) for k in KEYS},
        }
        out.append(rec)
        print(f"{label} {item['query_id']}: {s:.1f} s, {calls['n']} calls, {rec}", flush=True)
    (HERE / f"eval_{label}.json").write_text(json.dumps(out, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prepare", "eval"])
    ap.add_argument("--label")
    ap.add_argument("--judge")
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args()
    if a.cmd == "prepare":
        prepare()
    else:
        evaluate(a.label, a.judge, a.cpu)


if __name__ == "__main__":
    main()
