"""
RAGScope — Benchmark Runner
=============================
Loads the 200-query evaluation benchmark (60 BioASQ Phase A + 40 BioASQ
factoid + 100 BioASQ summary) and executes queries through the RAG
pipeline, collecting full telemetry and RAGAS scores for each query.

This module is used by ``experiments/run_2x2_factorial.py`` to produce
the dataset for Phase 8 analysis.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

from loguru import logger
from tqdm import tqdm

from config.settings import settings
from data.loaders import bioasq as bioasq_loader


def load_benchmark(seed: int | None = None) -> list[dict]:
    """
    Load the full 200-query evaluation benchmark.

    Each record has at minimum:
        ``id``, ``query``, ``answers``, ``query_type``, ``dataset``

    Returns
    -------
    list[dict]  Shuffled, 200-item benchmark query list.
    """
    import random

    seed = seed if seed is not None else settings.experiment_random_seed
    logger.info("Loading benchmark queries …")

    phase_a_queries = bioasq_loader.load_phase_a_queries(sample_size=60, seed=seed)
    factoid_queries = bioasq_loader.load_factoid_queries(sample_size=40, seed=seed)
    summary_queries = bioasq_loader.load_summary_queries(sample_size=100, seed=seed)

    benchmark = phase_a_queries + factoid_queries + summary_queries
    rng = random.Random(seed)
    rng.shuffle(benchmark)

    logger.info(
        f"Benchmark assembled: {len(phase_a_queries)} Phase A + "
        f"{len(factoid_queries)} factoid + {len(summary_queries)} summary = "
        f"{len(benchmark)} total queries."
    )
    return benchmark


def load_oncology_benchmark(seed: int | None = None) -> list[dict]:
    """
    The 200-question oncology benchmark, with breast cancer as a subgroup.

    See ``data.loaders.bioasq.load_oncology_queries`` for how it is drawn.
    """
    seed = seed if seed is not None else settings.experiment_random_seed
    return bioasq_loader.load_oncology_queries(seed=seed)


BENCHMARKS = {"published": load_benchmark, "oncology": load_oncology_benchmark}


def run_benchmark(
    pipeline,
    queries: list[dict],
    checkpoint_path: Path | None = None,
    resume: bool = False,
) -> list[dict]:
    """
    Execute all benchmark queries through ``pipeline`` and collect results.

    Parameters
    ----------
    pipeline         : An initialised ``RAGPipeline`` instance.
    queries          : Query list from ``load_benchmark()``.
    checkpoint_path  : Optional path where every completed record is saved
                       after each query. Enables ``--resume``.
    resume           : If True, keep the records in the checkpoint and run
                       only the queries it lacks.

    Returns
    -------
    list[dict]
        List of telemetry record dicts, one per query.
    """
    import orjson

    results: list[dict] = []
    if resume and checkpoint_path and checkpoint_path.exists():
        saved = orjson.loads(checkpoint_path.read_bytes())
        if saved and not isinstance(saved[0], dict):
            # Older checkpoints held only query IDs, so their answers are lost.
            logger.warning("Checkpoint holds IDs only, not results; rerunning those queries.")
        else:
            results = saved
            logger.info(f"Resuming: {len(results)} queries already completed.")
    completed_ids = {r["query_id"] for r in results}

    failed: list[str] = []

    for q in tqdm(queries, desc="Benchmark", unit="query", file=sys.stdout):
        qid = q["id"]
        if qid in completed_ids:
            continue

        ground_truth = (q.get("answers") or [None])[0]

        try:
            result = pipeline.query(
                query_text=q["query"],
                ground_truth=ground_truth,
                query_id=qid,
                query_type=q.get("query_type", "unknown"),
            )

            record = {
                "query_id": qid,
                "query": q["query"],
                "dataset": q.get("dataset", ""),
                "query_type": q.get("query_type", ""),
                "subgroup": q.get("subgroup", ""),
                "ground_truth": ground_truth or "",
                "answer": result.answer,
                "context_relevance": result.context_relevance,
                "answer_faithfulness": result.answer_faithfulness,
                "answer_correctness": result.answer_correctness,
                "hallucination_risk": result.hallucination_risk,
                "retrieval_ms": result.retrieval_telemetry.get("retrieval_ms", 0),
                "generation_ms": result.generation_response.generation_ms,
                "evaluation_ms": result.evaluation_ms,
                "e2e_ms": result.e2e_ms,
                "prompt_tokens": result.token_usage.prompt_tokens,
                "completion_tokens": result.token_usage.completion_tokens,
                "total_tokens": result.token_usage.total_tokens,
                "estimated_cost_usd": result.token_usage.estimated_cost_usd,
                "chunks_retrieved": len(result.retrieved_chunks),
                "top_chunk_score": result.retrieved_chunks[0].score
                if result.retrieved_chunks
                else 0.0,
                "llm_model": pipeline.llm_model,
                "retrieval_strategy": pipeline.retrieval_strategy,
            }
            results.append(record)
            completed_ids.add(qid)

            # Save every result so far after each query
            if checkpoint_path:
                checkpoint_path.write_bytes(
                    orjson.dumps(results, option=orjson.OPT_SERIALIZE_NUMPY)
                )

        except Exception as exc:
            logger.error(f"Query {qid} failed: {exc}")
            failed.append(qid)
            time.sleep(1)  # brief pause before retrying next query

    if failed:
        logger.warning(f"{len(failed)} queries failed: {failed}")

    logger.info(f"Benchmark complete: {len(results)} results collected.")
    return results
