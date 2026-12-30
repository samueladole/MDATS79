"""
RAGScope — Oncology Benchmark Analysis
========================================
Analyses the oncology benchmark run, with breast cancer as a subgroup:

    * Retrieval against the gold passages: whether any relevant passage is in
      the top five (hit@5), counting only questions with a relevant passage
      left in the corpus. This needs no judge.
    * Scores per condition and subgroup, and breast cancer against other
      oncology questions of the same types (a bootstrap 95% interval, the
      oncology means weighted to the breast-cancer mix of question types).
    * Paired Wilcoxon tests within each subgroup: hybrid against dense, and
      llama3 against mistral.
    * With ``--second-judge``, the same for a second judge's scores, and how
      far the two judges agree answer by answer.

Breast questions about breastfeeding are reported as their own subgroup (see
``data.loaders.bioasq.analysis_subgroup``).

The retrieved passages come from the telemetry snapshots in ``--contexts``,
one sub-folder per condition, as for ``experiments/rescore.py``. The ChromaDB
collection must be the one the run used, to tell which gold passages it holds.

Usage
-----
    uv run python experiments/analyse_oncology.py \\
        --input experiments/results/oncology_benchmark_rescored.csv \\
        --second-judge experiments/results/oncology_benchmark_small_judge.csv \\
        --contexts experiments/results/oncology_contexts \\
        --hits-output experiments/results/oncology_retrieval_hits.csv
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import typer
from scipy.stats import spearmanr, wilcoxon

from data.loaders.bioasq import analysis_subgroup, load_oncology_queries

KEYS = ["query_id", "llm_model", "retrieval_strategy"]
METRICS = ["context_relevance", "answer_faithfulness", "answer_correctness", "hallucination_risk"]
#: Question types breast cancer has; the comparison with oncology uses only these.
MATCHED_TYPES = ["yesno", "single_relevant", "multi_relevant"]
PAIRS = [("retrieval_strategy", "hybrid", "dense"), ("llm_model", "llama3", "mistral")]
BOOTSTRAP_RESAMPLES = 10_000

app = typer.Typer(add_completion=False)


def load_scores(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"query_id": str})
    df["group"] = [
        analysis_subgroup(q, s) for q, s in zip(df["query"], df["subgroup"], strict=True)
    ]
    df["condition"] = df["llm_model"] + "_" + df["retrieval_strategy"]
    return df


def retrieval_hits(df: pd.DataFrame, contexts_dir: Path) -> pd.DataFrame:
    """One row per question and retrieval strategy: gold passages, indexed and found."""
    from pipeline.vectorstore import VectorStore

    gold = {q["id"]: set(q["relevant_passage_ids"]) for q in load_oncology_queries()}
    if set(gold) != set(df["query_id"]):
        raise ValueError("The scores CSV holds different questions from the oncology benchmark.")
    all_gold = sorted(set().union(*gold.values()))
    # Each indexed passage has a first chunk, so this tells which passages survived cleaning.
    found = VectorStore().get_by_ids([f"{p}::chunk_0" for p in all_gold])
    indexed = {p for p in all_gold if f"{p}::chunk_0" in found}

    rows = []
    # Retrieval does not depend on the generator, so one model's records suffice.
    for _, r in df[df["llm_model"] == df["llm_model"].iloc[0]].iterrows():
        path = contexts_dir / f"{r['condition']}" / f"{r['query_id']}.json"
        retrieved = [
            c["chunk_id"].split("::")[0] for c in json.loads(path.read_text())["retrieved_chunks"]
        ]
        relevant = gold[r["query_id"]]
        ranks = [i for i, p in enumerate(retrieved, 1) if p in relevant]
        rows.append(
            {
                "query_id": r["query_id"],
                "group": r["group"],
                "query_type": r["query_type"],
                "retrieval_strategy": r["retrieval_strategy"],
                "n_gold": len(relevant),
                "n_gold_indexed": len(relevant & indexed),
                "hit_at_5": bool(ranks),
                "first_rank": ranks[0] if ranks else None,
                "context_relevance": r["context_relevance"],
                "answer_correctness": r["answer_correctness"],
            }
        )
    return pd.DataFrame(rows)


def report_hits(hits: pd.DataFrame) -> None:
    unanswerable = hits[hits["n_gold_indexed"] == 0].drop_duplicates("query_id")
    print("Questions with no relevant passage in the corpus:")
    print(unanswerable.groupby(["group", "query_type"]).size().to_string(), "\n")
    answerable = hits[hits["n_gold_indexed"] > 0]
    agg = {"questions": ("query_id", "nunique"), "hit_at_5": ("hit_at_5", "mean")}
    print("hit@5, questions with a relevant passage in the corpus:")
    print(answerable.groupby(["group", "retrieval_strategy"]).agg(**agg).round(2).to_string())
    print(
        answerable.groupby(["query_type", "group", "retrieval_strategy"])
        .agg(**agg)
        .round(2)
        .to_string()
    )
    print(
        "\nJudge scores by whether retrieval found a relevant passage (all answerable questions):"
    )
    cols = ["context_relevance", "answer_correctness"]
    print(answerable.groupby("hit_at_5")[cols].mean().round(3).to_string(), "\n")


def _matched_difference(questions: pd.DataFrame, weights: pd.Series) -> pd.Series:
    breast = questions[questions["group"] == "breast"][METRICS].mean()
    oncology = questions[questions["group"] == "oncology"].groupby("query_type")[METRICS].mean()
    return breast - oncology.mul(weights, axis=0).sum()


def report_scores(df: pd.DataFrame, judge: str) -> None:
    print(f"===== Judge: {judge} =====")
    print(df.groupby(["condition", "group"])[METRICS].mean().round(3).unstack("group").to_string())
    print(df.groupby("group")[METRICS].mean().round(3).to_string(), "\n")

    # Breast cancer against oncology questions of the same types, per question.
    matched = df[df["query_type"].isin(MATCHED_TYPES) & df["group"].isin(["breast", "oncology"])]
    questions = matched.groupby(["query_id", "group", "query_type"])[METRICS].mean().reset_index()
    weights = questions[questions["group"] == "breast"]["query_type"].value_counts(normalize=True)
    point = _matched_difference(questions, weights)
    rng = np.random.default_rng(0)
    strata = [g for _, g in questions.groupby(["group", "query_type"])]
    boots = pd.DataFrame(
        [
            _matched_difference(
                pd.concat(
                    s.sample(len(s), replace=True, random_state=rng.integers(2**32)) for s in strata
                ),
                weights,
            )
            for _ in range(BOOTSTRAP_RESAMPLES)
        ]
    )
    print("Breast cancer minus type-matched oncology, 95% bootstrap interval:")
    for m in METRICS:
        lo, hi = boots[m].quantile([0.025, 0.975])
        print(f"  {m:22s} {point[m]:+.3f}  [{lo:+.3f}, {hi:+.3f}]")

    print("\nPaired differences per question (Wilcoxon signed-rank):")
    for group in ["breast", "oncology"]:
        sub = df[df["group"] == group]
        for factor, a, b in PAIRS:
            for m in ["answer_faithfulness", "answer_correctness", "hallucination_risk"]:
                wide = sub.groupby(["query_id", factor])[m].mean().unstack(factor)
                d = (wide[a] - wide[b]).dropna()
                nonzero = d[d != 0]
                p = wilcoxon(nonzero).pvalue if len(nonzero) else float("nan")
                print(f"  {group:8s} {a} - {b:8s} {m:20s} n={len(d):3d} {d.mean():+.3f}  p={p:.3f}")
    print()


def report_agreement(first: pd.DataFrame, second: pd.DataFrame) -> None:
    both = first.merge(second[KEYS + METRICS], on=KEYS, suffixes=("_1", "_2"))
    print("===== Judge agreement, answer by answer =====")
    for m in METRICS:
        pair = both[[f"{m}_1", f"{m}_2"]].dropna()
        a, b = pair.iloc[:, 0], pair.iloc[:, 1]
        rho = spearmanr(a, b).statistic
        print(
            f"  {m:22s} n={len(pair)}  means {a.mean():.3f} / {b.mean():.3f}  "
            f"Spearman {rho:.2f}  mean abs diff {(a - b).abs().mean():.3f}"
        )
    print()


@app.command()
def main(
    input_csv: str = typer.Option(..., "--input", help="Scored oncology benchmark CSV."),
    contexts: str = typer.Option(
        ..., help="Folder of telemetry records, one sub-folder per condition."
    ),
    second_judge: str = typer.Option("", help="The same answers scored by a second judge."),
    hits_output: str = typer.Option("", help="CSV to write the per-question retrieval results to."),
) -> None:
    df = load_scores(input_csv)
    counts = df.drop_duplicates("query_id")["group"].value_counts()
    print("Questions per group:", counts.to_dict(), "\n")

    hits = retrieval_hits(df, Path(contexts))
    report_hits(hits)
    if hits_output:
        hits.to_csv(hits_output, index=False)

    report_scores(df, df["judge_model"].iloc[0] if "judge_model" in df else "first")
    if second_judge:
        other = load_scores(second_judge)
        report_scores(other, other["judge_model"].iloc[0] if "judge_model" in other else "second")
        report_agreement(df, other)


if __name__ == "__main__":
    app()
