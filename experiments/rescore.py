"""
RAGScope — Rescore benchmark answers
=====================================
Scores answers from a benchmark CSV again, without regenerating them. Two uses:

* ``--missing-only``: fill in answers whose scoring failed (usually the
  per-metric timeout), with the same judge. A longer RAGAS_TIMEOUT_SECONDS
  lets them finish; the timeout does not change a score.
* ``--judge`` / ``--relevance-judge``: score every answer with other judges,
  for a judge-agreement analysis. The output keeps the input's columns, so the
  two CSVs can be joined on query_id, llm_model and retrieval_strategy.

The judge sees exactly the passages the original scoring saw. Telemetry records
store each passage's chunk ID (and only its first 500 characters), so the full
text comes from the vector store, checked against that stored prefix.
``--contexts`` is a folder of telemetry records, one sub-folder per condition
(``llama3_dense/1608.json``), because the telemetry store names records by
query ID alone and each condition overwrites the last.

Progress is saved after every answer; running the same command again continues.

Usage
-----
    RAGAS_TIMEOUT_SECONDS=600 uv run python experiments/rescore.py \\
        --input experiments/results/oncology_benchmark.csv \\
        --contexts experiments/results/oncology_contexts \\
        --output experiments/results/oncology_benchmark_rescored.csv --missing-only
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import typer
from loguru import logger

from evaluation.hallucination_score import compute_hallucination_risk

SCORES = ["context_relevance", "answer_faithfulness", "answer_correctness"]

app = typer.Typer(add_completion=False)


def _key(row) -> str:
    return f"{row['query_id']}|{row['llm_model']}|{row['retrieval_strategy']}"


def load_contexts(contexts_dir: Path, row, vector_store) -> list[str]:
    """The full passages this answer was scored on, in their original order."""
    path = (
        contexts_dir / f"{row['llm_model']}_{row['retrieval_strategy']}" / f"{row['query_id']}.json"
    )
    record = json.loads(path.read_text())
    stored = record["retrieved_chunks"]
    found = vector_store.get_by_ids([c["chunk_id"] for c in stored])
    texts = []
    for c in stored:
        chunk = found.get(c["chunk_id"])
        if chunk is None or not chunk.text.startswith(c["text"]):
            raise ValueError(f"{path.name}: passage {c['chunk_id']} differs from the vector store.")
        texts.append(chunk.text)
    return texts


def rows_to_score(df: pd.DataFrame, missing_only: bool) -> pd.DataFrame:
    return df[df[SCORES].isna().any(axis=1)] if missing_only else df


@app.command()
def main(
    input_csv: str = typer.Option(..., "--input", help="Benchmark CSV from run_2x2_factorial.py."),
    contexts: str = typer.Option(
        ..., help="Folder of telemetry records, one sub-folder per condition."
    ),
    output: str = typer.Option(..., help="CSV to write: the input with the new scores."),
    missing_only: bool = typer.Option(
        False, "--missing-only", help="Rescore only answers with a missing score."
    ),
    judge: str = typer.Option("", help="Judge model. Defaults to RAGAS_JUDGE_MODEL."),
    relevance_judge: str = typer.Option(
        "", help="Context-relevance judge. Defaults to RAGAS_RELEVANCE_JUDGE_MODEL, else the judge."
    ),
) -> None:
    contexts_dir, output_csv = Path(contexts), Path(output)
    logger.remove()
    logger.add(sys.stderr, level="INFO", format="{time:HH:mm:ss} | {level:<8} | {message}")

    from evaluation.ragas_runner import RAGASRunner
    from pipeline.vectorstore import VectorStore

    df = pd.read_csv(input_csv, dtype={"query_id": str})
    todo = rows_to_score(df, missing_only)
    progress_path = output_csv.with_suffix(".progress.json")
    done: dict[str, dict] = json.loads(progress_path.read_text()) if progress_path.exists() else {}

    runner = RAGASRunner(judge_model=judge or None, relevance_judge_model=relevance_judge or None)
    store = VectorStore()
    logger.info(
        f"Rescoring {len(todo)} of {len(df)} answers with {runner.judge_model} "
        f"(relevance: {runner.relevance_judge_model}); {len(done)} already done."
    )

    for i, (_, row) in enumerate(todo.iterrows(), 1):
        key = _key(row)
        if key in done:
            continue
        scores = runner.evaluate(
            query=row["query"],
            answer=row["answer"],
            contexts=load_contexts(contexts_dir, row, store),
            ground_truth=row["ground_truth"] if isinstance(row["ground_truth"], str) else None,
        )
        done[key] = scores
        progress_path.write_text(json.dumps(done))
        logger.info(f"[{i}/{len(todo)}] {key}: {scores}")

    out = df.copy()
    out["judge_model"] = runner.judge_model
    out["relevance_judge_model"] = runner.relevance_judge_model
    out["rescored"] = False
    for idx, row in todo.iterrows():
        scores = done[_key(row)]
        for col in SCORES:
            out.at[idx, col] = scores[col]
        out.at[idx, "hallucination_risk"] = compute_hallucination_risk(
            scores["answer_faithfulness"], scores["context_relevance"]
        )
        out.at[idx, "rescored"] = True
    out.to_csv(output_csv, index=False)

    still = int(out.loc[todo.index, SCORES].isna().any(axis=1).sum())
    logger.info(f"Saved → {output_csv}. {len(todo)} rescored; {still} still have a missing score.")


if __name__ == "__main__":
    app()
