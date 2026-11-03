# Copyright IBM Corp. 2026
#
# SPDX-License-Identifier: Apache-2.0

"""Whether the demo server runs locally (``p2a-serve --local``, every model on this machine) or on a
SLURM cluster, and with which engine. Its own module, so ``backend.py`` can read it without importing
``local.py``, which builds on it.

``ENGINE`` is ``mlx`` (Apple silicon, models at 4 bits through MLX) or ``vllm`` (one machine with an
NVIDIA GPU of 80 GB or more, BF16 models through vLLM, without SLURM)."""

import shutil
import subprocess

LOCAL = False
ENGINE = "mlx"


def detect_engine():
    """``vllm`` when this machine has an NVIDIA GPU and vLLM is installed (in ./env or on PATH), else ``mlx``."""
    from prompt2adapter.stages.paths import ROOT

    if ((ROOT / "env" / "bin" / "vllm").exists() or shutil.which("vllm")) and shutil.which("nvidia-smi"):
        try:
            out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=20).stdout
        except (OSError, subprocess.TimeoutExpired):
            out = ""
        if out.strip():
            return "vllm"
    return "mlx"


def available(model):
    """Whether ``model`` can run on this machine: an MLX build for ``mlx``, the cached weights for ``vllm``."""
    from prompt2adapter.serve import local

    if ENGINE == "vllm":
        from prompt2adapter.serve import backend

        return backend.cached(model)
    from prompt2adapter.pipeline import backends

    return model in backends.MLX_MODELS and local.model_gb(model) is not None
