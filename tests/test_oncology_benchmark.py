"""The oncology benchmark's selection, and resuming an interrupted benchmark
without losing finished results."""

from __future__ import annotations

from collections import Counter
from types import SimpleNamespace

import orjson
import pytest

from data.loaders import bioasq
from evaluation.benchmark import run_benchmark


def _row(i: int, question: str, answer: str, n_relevant: int) -> dict:
    return {
        "id": str(i),
        "question": question,
        "answer": answer,
        "relevant_passage_ids": str(list(range(n_relevant))),
    }


LONG = "This is a long answer with well over six words in it."


def _fake_pool() -> list[dict]:
    """Enough oncology questions for every quota, plus breast ones and noise."""
    rows, i = [], 0

    def add(n, question, answer, n_relevant):
        nonlocal i
        for _ in range(n):
            rows.append(_row(i, f"{question} {i}?", answer, n_relevant))
            i += 1

    add(12, "Which drug treats lymphoma", "Rituximab", 2)
    add(70, "Is TP53 mutated in glioma", "Yes, " + LONG, 2)
    add(35, "Describe tumour suppressors in sarcoma", LONG, 1)
    add(110, "Describe metastasis in melanoma", LONG, 3)
    # Breast questions, two of which name no cancer term.
    add(3, "Is HER2 amplified in breast cancer", "Yes, " + LONG, 2)
    add(2, "What does BRCA1 do", LONG, 1)
    add(2, "How does tamoxifen act", LONG, 4)
    # Not oncology at all.
    add(50, "What causes asthma", LONG, 2)
    return rows


@pytest.fixture
def fake_dataset(monkeypatch):
    rows = _fake_pool()
    monkeypatch.setattr(bioasq, "load_dataset", lambda *a, **k: {"test": rows})
    return rows


def test_oncology_benchmark_meets_every_quota(fake_dataset):
    qs = bioasq.load_oncology_queries(seed=42)
    assert len(qs) == 200 == len({q["id"] for q in qs})
    assert Counter(q["query_type"] for q in qs) == {
        "factoid": 10,
        "yesno": 65,
        "single_relevant": 30,
        "multi_relevant": 30,
        "summary": 65,
    }
    assert not any("asthma" in q["query"] for q in qs)


def test_every_breast_question_is_included(fake_dataset):
    qs = bioasq.load_oncology_queries(seed=42)
    breast = [q for q in qs if q["subgroup"] == "breast"]
    assert len(breast) == 7
    assert {q["query_type"] for q in breast} == {"yesno", "single_relevant", "multi_relevant"}


def test_oncology_benchmark_is_reproducible(fake_dataset):
    first = [q["id"] for q in bioasq.load_oncology_queries(seed=42)]
    assert first == [q["id"] for q in bioasq.load_oncology_queries(seed=42)]
    assert first != [q["id"] for q in bioasq.load_oncology_queries(seed=7)]


def test_too_small_a_pool_fails_loudly(monkeypatch):
    rows = [r for r in _fake_pool() if "lymphoma" not in r["question"]]
    monkeypatch.setattr(bioasq, "load_dataset", lambda *a, **k: {"test": rows})
    with pytest.raises(ValueError, match="factoid"):
        bioasq.load_oncology_queries(seed=42)


# ── Resuming ─────────────────────────────────────────────────────────────────


class _Pipeline:
    llm_model, retrieval_strategy = "llama3", "dense"

    def __init__(self):
        self.asked: list[str] = []

    def query(self, query_text, ground_truth, query_id, query_type):
        self.asked.append(query_id)
        return SimpleNamespace(
            answer=f"answer {query_id}",
            context_relevance=0.5,
            answer_faithfulness=0.5,
            answer_correctness=0.5,
            hallucination_risk=0.5,
            retrieval_telemetry={"retrieval_ms": 1},
            generation_response=SimpleNamespace(generation_ms=1),
            evaluation_ms=1,
            e2e_ms=3,
            token_usage=SimpleNamespace(
                prompt_tokens=1, completion_tokens=1, total_tokens=2, estimated_cost_usd=0.0
            ),
            retrieved_chunks=[],
        )


def _queries(n: int) -> list[dict]:
    return [{"id": f"q{i}", "query": f"question {i}", "answers": ["a"]} for i in range(n)]


def test_resume_keeps_finished_results_and_runs_only_the_rest(tmp_path):
    checkpoint = tmp_path / "checkpoint.json"
    run_benchmark(_Pipeline(), _queries(2), checkpoint_path=checkpoint)
    assert len(orjson.loads(checkpoint.read_bytes())) == 2

    pipeline = _Pipeline()
    results = run_benchmark(pipeline, _queries(3), checkpoint_path=checkpoint, resume=True)
    assert pipeline.asked == ["q2"]
    assert [r["query_id"] for r in results] == ["q0", "q1", "q2"]
    assert results[0]["answer"] == "answer q0"


def test_old_id_only_checkpoint_reruns_those_queries(tmp_path):
    checkpoint = tmp_path / "checkpoint.json"
    checkpoint.write_bytes(orjson.dumps(["q0"]))
    pipeline = _Pipeline()
    results = run_benchmark(pipeline, _queries(2), checkpoint_path=checkpoint, resume=True)
    assert pipeline.asked == ["q0", "q1"]
    assert len(results) == 2


@pytest.mark.parametrize(
    "query, subgroup, expected",
    [
        ("Can breastfeeding confer protection from type I diabetes?", "breast", "breastfeeding"),
        ("What is the origin of human breast milk bacteria?", "breast", "breastfeeding"),
        ("Is codeine safe for breast-fed infants?", "breast", "breastfeeding"),
        ("Which drugs reach nursing mothers' infants?", "breast", "breastfeeding"),
        ("Is sacituzumab govitecan effective for breast cancer?", "breast", "breast"),
        ("List the proteins defining the triple negative breast cancer.", "breast", "breast"),
        # Only "breast" questions are relabelled.
        ("Does lactate dehydrogenase predict lymphoma outcome?", "oncology", "oncology"),
    ],
)
def test_analysis_subgroup_separates_lactation_questions(query, subgroup, expected):
    assert bioasq.analysis_subgroup(query, subgroup) == expected
