"""Built-in defaults are the CPU profile, the research profile pins its own
values, and GPU detection says what to set without changing anything."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from config import hardware
from config.hardware import GpuInfo, judge_comparability_warning, setup_advice
from config.settings import Settings

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def clean_env(monkeypatch):
    """Remove every setting from the environment so only the files count."""
    for f in Settings.model_fields:
        monkeypatch.delenv(f.upper(), raising=False)


def test_built_in_defaults_are_the_cpu_profile(clean_env):
    """Every field, so .env.example and the code defaults cannot drift apart."""
    defaults = Settings(_env_file=None).model_dump()
    assert defaults == Settings(_env_file=ROOT / ".env.example").model_dump()


def test_research_profile_sets_every_value_it_needs(clean_env):
    cfg = Settings(_env_file=ROOT / ".env.research.example")
    assert cfg.generator_model_list == ["llama3", "mistral"]
    assert cfg.default_llm == "llama3"
    assert cfg.ragas_judge_model == "qwen2.5:7b"
    assert cfg.ragas_relevance_judge_model == "qwen2.5:7b"
    assert (cfg.ragas_timeout_seconds, cfg.ollama_timeout_seconds) == (180, 120)
    assert cfg.ragas_max_workers == 16
    assert cfg.chroma_mode == "http"
    assert cfg.embedding_device == "cpu"
    assert judge_comparability_warning(cfg) is None


# ── Advice ───────────────────────────────────────────────────────────────────

MAC = GpuInfo(name="Apple silicon GPU (Metal)", embedding_device="mps")


@pytest.fixture
def cpu_profile(clean_env) -> Settings:
    return Settings(_env_file=ROOT / ".env.example")  # type: ignore[call-arg]  # pydantic-settings init option


@pytest.fixture
def research(clean_env) -> Settings:
    return Settings(_env_file=ROOT / ".env.research.example")  # type: ignore[call-arg]  # pydantic-settings init option


def test_gpu_with_cpu_profile_suggests_the_research_configuration(cpu_profile):
    advice = " ".join(setup_advice(cpu_profile, MAC))
    assert "cp .env.research.example .env" in advice
    assert "ollama pull llama3 mistral qwen2.5:7b" in advice
    assert "EMBEDDING_DEVICE=mps" in advice


def test_gpu_with_research_profile_needs_nothing_but_the_embedding_tip(research):
    assert setup_advice(research, GpuInfo("RTX 4090", None)) == []
    (tip,) = setup_advice(research, GpuInfo("RTX 4090", "cuda"))
    assert "EMBEDDING_DEVICE=cuda" in tip


def test_num_gpu_zero_on_a_gpu_machine_is_pointed_out(research):
    cfg = research.model_copy(update={"ollama_num_gpu": 0})
    assert any("OLLAMA_NUM_GPU=0" in line for line in setup_advice(cfg, MAC))


def test_no_gpu_with_cpu_profile_needs_nothing(cpu_profile):
    assert setup_advice(cpu_profile, None) == []


def test_no_gpu_with_research_models_suggests_the_cpu_profile(research):
    (line,) = setup_advice(research, None)
    assert "cp .env.example .env" in line


def test_small_judge_is_flagged_as_not_comparable(cpu_profile):
    assert "not directly comparable" in judge_comparability_warning(cpu_profile)


def test_small_relevance_judge_alone_is_flagged(research):
    cfg = research.model_copy(update={"ragas_relevance_judge_model": "llama3.2:3b"})
    assert judge_comparability_warning(cfg) is not None


def test_no_advice_inside_a_container(monkeypatch):
    monkeypatch.setattr(hardware, "in_container", lambda: True)
    assert hardware.current_advice() == []


# ── Detection ────────────────────────────────────────────────────────────────


@pytest.fixture
def fresh_detect():
    hardware.detect_gpu.cache_clear()
    yield
    hardware.detect_gpu.cache_clear()


def _machine(monkeypatch, *, plat, machine, smi=None, torch_ok=()):
    monkeypatch.setattr(hardware.sys, "platform", plat)
    monkeypatch.setattr(hardware.platform, "machine", lambda: machine)
    monkeypatch.setattr(hardware.shutil, "which", lambda _: "/usr/bin/nvidia-smi" if smi else None)
    monkeypatch.setattr(hardware, "_torch_device", lambda kind: kind in torch_ok)

    def fake_run(cmd, **kwargs):
        return subprocess.CompletedProcess(cmd, 0, stdout=smi or "")

    monkeypatch.setattr(hardware.subprocess, "run", fake_run)


def test_detects_apple_silicon(monkeypatch, fresh_detect):
    _machine(monkeypatch, plat="darwin", machine="arm64", torch_ok=("mps",))
    assert hardware.detect_gpu() == MAC


def test_detects_nvidia_from_nvidia_smi(monkeypatch, fresh_detect):
    _machine(monkeypatch, plat="linux", machine="x86_64", smi="NVIDIA A100\n")
    assert hardware.detect_gpu() == GpuInfo("NVIDIA A100", None)


def test_nvidia_with_cuda_torch_suggests_cuda_embeddings(monkeypatch, fresh_detect):
    _machine(monkeypatch, plat="linux", machine="x86_64", smi="RTX 4090\n", torch_ok=("cuda",))
    assert hardware.detect_gpu() == GpuInfo("RTX 4090", "cuda")


def test_intel_mac_or_plain_cpu_has_no_gpu(monkeypatch, fresh_detect):
    _machine(monkeypatch, plat="darwin", machine="x86_64")
    assert hardware.detect_gpu() is None


def test_failing_nvidia_smi_counts_as_no_gpu(monkeypatch, fresh_detect):
    _machine(monkeypatch, plat="linux", machine="x86_64", smi="x")

    def broken(cmd, **kwargs):
        raise subprocess.CalledProcessError(9, cmd)

    monkeypatch.setattr(hardware.subprocess, "run", broken)
    assert hardware.detect_gpu() is None


# ── Embedding device ─────────────────────────────────────────────────────────


@pytest.fixture
def fake_sentence_transformer(monkeypatch):
    """Record the device the embedder asks for, without loading a model."""
    from pipeline import embeddings

    seen = {}

    class FakeModel:
        def __init__(self, name, device):
            seen["device"] = device

        def get_sentence_embedding_dimension(self):
            return 384

    monkeypatch.setattr(embeddings, "SentenceTransformer", FakeModel)
    monkeypatch.setattr(embeddings, "_generator", None)
    return seen


@pytest.mark.parametrize("device", ["cpu", "mps"])
def test_shared_embedder_follows_the_setting(monkeypatch, fake_sentence_transformer, device):
    from pipeline import embeddings

    monkeypatch.setattr(embeddings.settings, "embedding_device", device)
    monkeypatch.setattr(embeddings, "_device_available", lambda d: True)
    assert embeddings.get_embedding_generator().device == device
    assert fake_sentence_transformer["device"] == device


def test_unavailable_gpu_falls_back_to_the_cpu(monkeypatch, fake_sentence_transformer):
    from pipeline import embeddings

    monkeypatch.setattr(embeddings.settings, "embedding_device", "cuda")
    monkeypatch.setattr(embeddings, "_device_available", lambda d: d == "cpu")
    assert embeddings.EmbeddingGenerator().device == "cpu"
    assert fake_sentence_transformer["device"] == "cpu"
