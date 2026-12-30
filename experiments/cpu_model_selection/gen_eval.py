"""
CPU generator comparison: which small model should answer questions on a CPU?

    python gen_eval.py generate --model llama3.2:1b     # answers on the CPU, timed
    python gen_eval.py score --model llama3.2:1b        # scored by the 7B judge on the GPU
    python gen_eval.py summary

Uses the 20 questions and passages in inputs.json (from cpu_eval.py prepare), so
only the answering model changes. Run from the RAGScope repository root.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import httpx

HERE = Path(__file__).parent
sys.path.insert(0, str(Path.cwd()))
KEYS = ("answer_faithfulness", "answer_correctness", "answer_relevance_proxy")


def slug(model: str) -> str:
    return model.replace(":", "_").replace(".", "_")


def generate(model: str) -> None:
    from config.settings import settings
    from pipeline.generation import OllamaClient

    client = OllamaClient(model)
    inputs = json.loads((HERE / "inputs.json").read_text())

    def ask(item):
        payload = {
            "model": model,
            "prompt": client._build_prompt(item["query"], item["contexts"]),
            "stream": False,
            "options": {
                "num_predict": 512,
                "temperature": 0.0,
                "seed": settings.experiment_random_seed,
                "num_gpu": 0,
            },
        }
        t0 = time.perf_counter()
        r = httpx.post(f"{settings.ollama_base_url}/api/generate", json=payload, timeout=900).json()
        return r, time.perf_counter() - t0

    ask(inputs[0])  # warm-up: loads the model on the CPU
    out = []
    for item in inputs:
        r, s = ask(item)
        out.append(
            {
                "query_id": item["query_id"],
                "seconds": round(s, 2),
                "prompt_tokens": r.get("prompt_eval_count", 0),
                "completion_tokens": r.get("eval_count", 0),
                "prompt_s": round(r.get("prompt_eval_duration", 0) / 1e9, 2),
                "decode_s": round(r.get("eval_duration", 0) / 1e9, 2),
                "answer": r.get("response", "").strip(),
            }
        )
        print(
            f"gen {model} {item['query_id']}: {s:.1f} s, {r.get('eval_count')} tokens", flush=True
        )
    (HERE / f"gen_{slug(model)}.json").write_text(json.dumps(out, indent=1))
    httpx.post(f"{settings.ollama_base_url}/api/generate", json={"model": model, "keep_alive": 0})


def score(model: str) -> None:
    from ragas import evaluate as ragas_evaluate
    from ragas.dataset_schema import EvaluationDataset, SingleTurnSample
    from ragas.metrics import AnswerCorrectness, Faithfulness
    from ragas.run_config import RunConfig

    from evaluation.ragas_runner import RAGASRunner

    runner = RAGASRunner(judge_model="qwen2.5:7b")
    embeddings = runner._build_embeddings()
    inputs = {i["query_id"]: i for i in json.loads((HERE / "inputs.json").read_text())}
    answers = json.loads((HERE / f"gen_{slug(model)}.json").read_text())
    out = []
    for a in answers:
        item = inputs[a["query_id"]]
        llm = runner._build_llm()
        metrics = [Faithfulness(llm=llm), AnswerCorrectness(llm=llm, embeddings=embeddings)]
        sample = SingleTurnSample(
            user_input=item["query"],
            response=a["answer"],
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
        ).to_pandas()  # type: ignore[union-attr]  # no executor requested
        row = df.iloc[0].to_dict()

        def clean(v):
            try:
                f = float(v)
                return None if f != f else round(f, 4)
            except (TypeError, ValueError):
                return None

        rec = {
            "query_id": a["query_id"],
            "answer_faithfulness": clean(row.get("faithfulness")),
            "answer_correctness": clean(row.get("answer_correctness")),
        }
        out.append(rec)
        print(f"score {model} {a['query_id']}: {rec}", flush=True)
    (HERE / f"genscore_{slug(model)}.json").write_text(json.dumps(out, indent=1))


def summary() -> None:
    ref = {r["query_id"]: r for r in json.loads((HERE / "eval_reference_7b_gpu.json").read_text())}
    print(
        f"{'generator':16s} {'median s':>8s} {'p90 s':>6s} {'prompt s':>8s} {'tokens':>6s} "
        f"{'faithfulness':>12s} {'correctness':>11s} {'missing':>7s} {'not found':>9s}"
    )
    ids = list(ref)
    f = [ref[i]["answer_faithfulness"] for i in ids if ref[i]["answer_faithfulness"] is not None]
    c = [ref[i]["answer_correctness"] for i in ids if ref[i]["answer_correctness"] is not None]
    print(
        f"{'llama3 8B (GPU)':16s} {'':>8s} {'':>6s} {'':>8s} {'':>6s} "
        f"{statistics.mean(f):12.3f} {statistics.mean(c):11.3f}"
    )
    for p in sorted(HERE.glob("gen_*.json")):
        gens = json.loads(p.read_text())
        sp = HERE / p.name.replace("gen_", "genscore_")
        scores = json.loads(sp.read_text()) if sp.exists() else []
        secs = sorted(g["seconds"] for g in gens)
        f = [s["answer_faithfulness"] for s in scores if s["answer_faithfulness"] is not None]
        c = [s["answer_correctness"] for s in scores if s["answer_correctness"] is not None]
        missing = sum(
            1 for s in scores for k in ("answer_faithfulness", "answer_correctness") if s[k] is None
        )
        nf = sum(1 for g in gens if "not found" in g["answer"].lower())
        print(
            f"{p.stem[4:]:16s} {statistics.median(secs):8.1f} {secs[int(0.9 * len(secs)) - 1]:6.1f} "
            f"{statistics.median(g['prompt_s'] for g in gens):8.1f} "
            f"{statistics.median(g['completion_tokens'] for g in gens):6.0f} "
            f"{(statistics.mean(f) if f else float('nan')):12.3f} "
            f"{(statistics.mean(c) if c else float('nan')):11.3f} {missing:7d} {nf:9d}"
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["generate", "score", "summary"])
    ap.add_argument("--model")
    a = ap.parse_args()
    {"generate": lambda: generate(a.model), "score": lambda: score(a.model), "summary": summary}[
        a.cmd
    ]()


if __name__ == "__main__":
    main()
