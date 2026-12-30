"""CPU profile: OLLAMA_NUM_GPU reaches the generator and judge, a crashed Ollama
model process is retried, context relevance can have its own judge, and judge
calls can be sent one at a time."""

from __future__ import annotations

import pytest

from config.settings import settings
from evaluation.ragas_runner import RAGASRunner
from pipeline.generation import OllamaClient


def _payload(monkeypatch) -> dict:
    client = OllamaClient("qwen2.5:1.5b")
    sent = {}

    def fake_call(payload):
        sent.update(payload)
        return {"response": "ok", "eval_count": 1, "prompt_eval_count": 1}

    monkeypatch.setattr(client, "_call_ollama", fake_call)
    client.generate("q", ["passage"])
    return sent


def test_generator_leaves_placement_to_ollama_by_default(monkeypatch):
    monkeypatch.setattr(settings, "ollama_num_gpu", None)
    assert "num_gpu" not in _payload(monkeypatch)["options"]


@pytest.mark.parametrize("value", [0, 99])
def test_generator_sends_num_gpu_when_set(monkeypatch, value):
    monkeypatch.setattr(settings, "ollama_num_gpu", value)
    assert _payload(monkeypatch)["options"]["num_gpu"] == value


@pytest.mark.parametrize("value", [None, 0])
def test_judge_uses_the_same_setting(monkeypatch, value):
    monkeypatch.setattr(settings, "ollama_num_gpu", value)
    monkeypatch.setattr(RAGASRunner, "_build_embeddings", lambda self: None)
    judge = RAGASRunner(judge_model="qwen2.5:1.5b")._build_llm()
    assert judge.langchain_llm.num_gpu == value


# ── Retrying when Ollama's model process dies ────────────────────────────────


def _client_with(monkeypatch, statuses: list[int]):
    """An OllamaClient whose server answers with ``statuses`` in turn."""
    import httpx
    from tenacity import wait_none

    from pipeline.generation.llm_client import BaseLLMClient

    monkeypatch.setattr(BaseLLMClient._call_ollama.retry, "wait", wait_none())  # type: ignore[attr-defined]
    calls = {"n": 0}

    def handler(request):
        status = statuses[min(calls["n"], len(statuses) - 1)]
        calls["n"] += 1
        body = {"response": "ok", "eval_count": 1, "prompt_eval_count": 1} if status == 200 else {}
        return httpx.Response(status, json=body)

    client = OllamaClient("llama3.2:3b")
    client._client = httpx.Client(transport=httpx.MockTransport(handler))
    return client, calls


def test_server_error_is_retried(monkeypatch):
    client, calls = _client_with(monkeypatch, [500, 200])
    assert client.generate("q", ["passage"]).text == "ok"
    assert calls["n"] == 2


def test_missing_model_is_not_retried(monkeypatch):
    import httpx

    client, calls = _client_with(monkeypatch, [404])
    with pytest.raises(httpx.HTTPStatusError):
        client.generate("q", ["passage"])
    assert calls["n"] == 1


def test_repeated_server_errors_give_up(monkeypatch):
    import httpx

    client, calls = _client_with(monkeypatch, [500])
    with pytest.raises(httpx.HTTPStatusError):
        client.generate("q", ["passage"])
    assert calls["n"] == 3


# ── A separate judge for context relevance ───────────────────────────────────


def _judges(monkeypatch, setting, **runner_kwargs) -> dict[str, str]:
    """Run RAGASRunner.evaluate with RAGAS stubbed out; return each metric's judge."""
    import ragas

    monkeypatch.setattr(settings, "ragas_relevance_judge_model", setting)
    monkeypatch.setattr(RAGASRunner, "_build_embeddings", lambda self: None)
    seen = {}

    def fake_evaluate(dataset, metrics, **kwargs):
        seen.update({type(m).__name__: m.llm.langchain_llm.model for m in metrics})
        raise RuntimeError("stop after capturing the metrics")

    monkeypatch.setattr(ragas, "evaluate", fake_evaluate)
    runner = RAGASRunner(judge_model="qwen2.5:1.5b", **runner_kwargs)
    runner.evaluate("q", "a", ["passage"], ground_truth="reference")
    return seen


def test_one_judge_scores_everything_when_unset(monkeypatch):
    assert set(_judges(monkeypatch, None).values()) == {"qwen2.5:1.5b"}


def test_relevance_judge_scores_only_context_relevance(monkeypatch):
    assert _judges(monkeypatch, "llama3.2:3b") == {
        "ContextRelevance": "llama3.2:3b",
        "Faithfulness": "qwen2.5:1.5b",
        "AnswerCorrectness": "qwen2.5:1.5b",
    }


def test_relevance_judge_argument_overrides_setting(monkeypatch):
    judges = _judges(monkeypatch, "llama3.2:3b", relevance_judge_model="qwen2.5:3b")
    assert judges["ContextRelevance"] == "qwen2.5:3b"


# ── Judge calls one at a time ────────────────────────────────────────────────


@pytest.mark.parametrize("value, expected", [(None, 16), (1, 1)])
def test_max_workers_reaches_ragas(monkeypatch, value, expected):
    """Unset keeps RAGAS's default of 16; the CPU profile's 1 is passed through."""
    import ragas

    monkeypatch.setattr(settings, "ragas_max_workers", value)
    monkeypatch.setattr(RAGASRunner, "_build_embeddings", lambda self: None)
    seen = {}

    def fake_evaluate(dataset, metrics, run_config, **kwargs):
        seen["max_workers"] = run_config.max_workers
        raise RuntimeError("stop after capturing the run config")

    monkeypatch.setattr(ragas, "evaluate", fake_evaluate)
    RAGASRunner(judge_model="qwen2.5:1.5b").evaluate("q", "a", ["passage"])
    assert seen["max_workers"] == expected
