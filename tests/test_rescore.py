"""experiments/rescore.py: fill in missing scores, or score everything with
another judge, using the full passages the original scoring saw."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pandas as pd
import pytest
from typer.testing import CliRunner

from experiments import rescore

PASSAGES = {"c1": "Gemcitabine is active in ovarian cancer. " * 20, "c2": "Second passage."}


class FakeStore:
    def get_by_ids(self, ids):
        return {i: SimpleNamespace(text=PASSAGES[i]) for i in ids if i in PASSAGES}


class FakeRunner:
    calls: list[dict] = []

    def __init__(self, judge_model=None, relevance_judge_model=None):
        self.judge_model = judge_model or "qwen2.5:7b"
        self.relevance_judge_model = relevance_judge_model or self.judge_model

    def evaluate(self, query, answer, contexts, ground_truth=None):
        FakeRunner.calls.append({"query": query, "contexts": contexts, "judge": self.judge_model})
        return {"context_relevance": 0.5, "answer_faithfulness": 1.0, "answer_correctness": 0.25}


@pytest.fixture
def setup(tmp_path, monkeypatch):
    import evaluation.ragas_runner as rr
    import pipeline.vectorstore as vsm

    monkeypatch.setattr(rr, "RAGASRunner", FakeRunner)
    monkeypatch.setattr(vsm, "VectorStore", FakeStore)
    FakeRunner.calls = []

    rows = [
        {
            "query_id": "1608",
            "query": "q1",
            "answer": "a1",
            "ground_truth": "g1",
            "llm_model": "llama3",
            "retrieval_strategy": "dense",
            "context_relevance": None,
            "answer_faithfulness": None,
            "answer_correctness": None,
            "hallucination_risk": None,
        },
        {
            "query_id": "42",
            "query": "q2",
            "answer": "a2",
            "ground_truth": "g2",
            "llm_model": "llama3",
            "retrieval_strategy": "dense",
            "context_relevance": 1.0,
            "answer_faithfulness": 0.0,
            "answer_correctness": 0.9,
            "hallucination_risk": 0.6,
        },
    ]
    csv = tmp_path / "bench.csv"
    pd.DataFrame(rows).to_csv(csv, index=False)

    ctx = tmp_path / "contexts" / "llama3_dense"
    ctx.mkdir(parents=True)
    for qid in ("1608", "42"):
        chunks = [{"chunk_id": cid, "text": PASSAGES[cid][:500]} for cid in ("c1", "c2")]
        (ctx / f"{qid}.json").write_text(json.dumps({"retrieved_chunks": chunks}))
    return tmp_path, csv


def _run(tmp_path, csv, *extra):
    out = tmp_path / "out.csv"
    result = CliRunner().invoke(
        rescore.app,
        [
            "--input",
            str(csv),
            "--contexts",
            str(tmp_path / "contexts"),
            "--output",
            str(out),
            *extra,
        ],
    )
    assert result.exit_code == 0, result.output
    return pd.read_csv(out, dtype={"query_id": str}).set_index("query_id")


def test_missing_only_fills_just_the_missing_answer(setup):
    tmp_path, csv = setup
    out = _run(tmp_path, csv, "--missing-only")
    assert [c["query"] for c in FakeRunner.calls] == ["q1"]
    assert out.loc["1608", "answer_correctness"] == 0.25
    assert out.loc["1608", "hallucination_risk"] == pytest.approx(1 - (0.6 * 1.0 + 0.4 * 0.5))
    assert bool(out.loc["1608", "rescored"]) and not bool(out.loc["42", "rescored"])
    assert out.loc["42", "answer_correctness"] == 0.9  # untouched


def test_judge_sees_full_passages_not_the_telemetry_preview(setup):
    tmp_path, csv = setup
    _run(tmp_path, csv, "--missing-only")
    assert FakeRunner.calls[0]["contexts"] == [PASSAGES["c1"], PASSAGES["c2"]]
    assert len(FakeRunner.calls[0]["contexts"][0]) > 500


def test_other_judge_rescores_everything(setup):
    tmp_path, csv = setup
    out = _run(tmp_path, csv, "--judge", "qwen2.5:1.5b", "--relevance-judge", "llama3.2:3b")
    assert len(FakeRunner.calls) == 2 and {c["judge"] for c in FakeRunner.calls} == {"qwen2.5:1.5b"}
    assert set(out["relevance_judge_model"]) == {"llama3.2:3b"}
    assert out.loc["42", "answer_correctness"] == 0.25


def test_rerun_continues_from_saved_progress(setup):
    tmp_path, csv = setup
    _run(tmp_path, csv)
    FakeRunner.calls = []
    _run(tmp_path, csv)
    assert FakeRunner.calls == []


def test_mismatched_passage_is_refused(setup):
    tmp_path, csv = setup
    PASSAGES["c2"], saved = "Changed text.", PASSAGES["c2"]
    try:
        result = CliRunner().invoke(
            rescore.app,
            [
                "--input",
                str(csv),
                "--contexts",
                str(tmp_path / "contexts"),
                "--output",
                str(tmp_path / "o.csv"),
                "--missing-only",
            ],
        )
        assert result.exit_code != 0 and "differs" in str(result.exception)
    finally:
        PASSAGES["c2"] = saved
