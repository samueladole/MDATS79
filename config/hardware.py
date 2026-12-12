"""
RAGScope — GPU detection and setup advice
==========================================
RAGScope's built-in defaults are the CPU profile (.env.example), so a fresh
clone runs on any laptop. This module checks whether the machine has a GPU and,
if it does, says which settings would use it. It never changes a setting.

Run it on its own to see the advice:

    uv run python -m config.hardware

The dashboard home page, the benchmark runner and ingestion show the same
advice when they start.
"""

from __future__ import annotations

import platform
import shutil
import subprocess
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from loguru import logger

from config.settings import Settings, settings

#: The models the published results used (.env.research.example).
RESEARCH_GENERATORS: tuple[str, ...] = ("llama3", "mistral")
RESEARCH_JUDGE = "qwen2.5:7b"


@dataclass(frozen=True)
class GpuInfo:
    """A GPU this machine has.

    ``embedding_device`` is the EMBEDDING_DEVICE value that would use it, or
    None when PyTorch here cannot (Ollama can still use the GPU).
    """

    name: str
    embedding_device: str | None


def in_container() -> bool:
    """True inside Docker, where detection would see the container, not the host."""
    return Path("/.dockerenv").exists()


def _torch_device(kind: str) -> bool:
    """Whether PyTorch can use ``kind`` ('mps' or 'cuda'). False if torch is missing."""
    try:
        import torch
    except ImportError:
        return False
    if kind == "mps":
        return bool(torch.backends.mps.is_available())
    return bool(torch.cuda.is_available())


def _nvidia_gpu_name() -> str | None:
    """The first NVIDIA GPU's name from nvidia-smi, or None."""
    if shutil.which("nvidia-smi") is None:
        return None
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    names = [line.strip() for line in out.splitlines() if line.strip()]
    return names[0] if names else None


@lru_cache(maxsize=1)
def detect_gpu() -> GpuInfo | None:
    """Find a GPU that Ollama can run models on: Apple silicon or NVIDIA."""
    if sys.platform == "darwin" and platform.machine() == "arm64":
        return GpuInfo(
            name="Apple silicon GPU (Metal)",
            embedding_device="mps" if _torch_device("mps") else None,
        )
    name = _nvidia_gpu_name()
    cuda = _torch_device("cuda")
    if name or cuda:
        return GpuInfo(name=name or "NVIDIA GPU", embedding_device="cuda" if cuda else None)
    return None


def uses_research_models(cfg: Settings) -> bool:
    """True if any generator or the judge is one of the published 7-8B models."""
    models = set(cfg.generator_model_list) | {cfg.ragas_judge_model}
    return bool(models & {*RESEARCH_GENERATORS, RESEARCH_JUDGE})


def setup_advice(cfg: Settings, gpu: GpuInfo | None) -> list[str]:
    """What to change in .env for this machine. Empty when nothing needs changing."""
    advice: list[str] = []
    if gpu is not None:
        if cfg.ollama_num_gpu == 0:
            advice.append(
                f"Found a GPU ({gpu.name}), but OLLAMA_NUM_GPU=0 keeps every model "
                "on the CPU. Remove that line from .env to let Ollama use the GPU."
            )
        if cfg.ragas_judge_model != RESEARCH_JUDGE:
            advice.append(
                f"Found a GPU ({gpu.name}). RAGScope is using the small CPU models. "
                "To run the research configuration instead: "
                "`cp .env.research.example .env`, then "
                "`ollama pull llama3 mistral qwen2.5:7b`."
            )
        if cfg.embedding_device == "cpu" and gpu.embedding_device:
            advice.append(
                f"Set EMBEDDING_DEVICE={gpu.embedding_device} in .env to embed your "
                "own documents faster. Keep cpu to rebuild the published index "
                "exactly as it was built."
            )
    elif uses_research_models(cfg):
        advice.append(
            "No GPU found, and .env uses the research models (llama3, mistral, "
            "qwen2.5:7b), which are slow on a CPU. For the small CPU models: "
            "`cp .env.example .env`."
        )
    return advice


def judge_comparability_warning(cfg: Settings) -> str | None:
    """A warning when the judges differ from the published run's, else None."""
    relevance = cfg.ragas_relevance_judge_model or cfg.ragas_judge_model
    if cfg.ragas_judge_model == RESEARCH_JUDGE and relevance == RESEARCH_JUDGE:
        return None
    return (
        f"Judge is {cfg.ragas_judge_model} (relevance: {relevance}). The published "
        f"results used {RESEARCH_JUDGE} for both, so these scores are not directly "
        "comparable with them. `cp .env.research.example .env` sets the published judge."
    )


def current_advice() -> list[str]:
    """Advice for this machine and the loaded settings. Empty inside a container."""
    if in_container():
        return []
    return setup_advice(settings, detect_gpu())


def log_setup_advice() -> None:
    """Log the advice as warnings, one per line."""
    for line in current_advice():
        logger.warning(line)


if __name__ == "__main__":
    if in_container():
        print("Running in a container: GPU detection would see the container, not the host.")
        raise SystemExit(0)
    found = detect_gpu()
    print(f"GPU: {found.name if found else 'none found'}")
    print(f"Generators: {settings.generator_models}; judge: {settings.ragas_judge_model}")
    lines = setup_advice(settings, found)
    if not lines:
        print("Nothing to change.")
    for line in lines:
        print(f"- {line}")
