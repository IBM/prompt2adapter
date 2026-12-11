#!/usr/bin/env bash

# Copyright IBM Corp. 2026
#
# SPDX-License-Identifier: Apache-2.0

# Build ./env_mlx, the environment for Apple silicon: this package with its mlx extra (every model
# at 4 bits through MLX on the GPU, LoRA training with mlx-lm). It has no vLLM and no CUDA, which do
# not exist on macOS. On Linux it builds for MLX's CPU backend, to check the same code.
#
# On Linux, MLX's newest CPU wheel needs glibc 2.35; on an older system mlx 0.26.3 is the newest
# that installs, and mlx-lm is held at 0.26.4 to match its API.
#
# On macOS it installs against requirements/requirements-mlx.txt, the exact versions the demo was run
# with, as build_env.sh does with requirements-cuda.txt.
#
#   ./build_env_mlx.sh            build ./env_mlx if missing, then check it imports
#   ./build_env_mlx.sh --clean    rebuild from scratch

set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV="$REPO_ROOT/env_mlx"
UV="${UV:-uv}"
PYTHON_VERSION=3.12

if [ "${1:-}" = "--clean" ] && [ -d "$ENV" ]; then
    rm -rf "$ENV"
fi

if [ ! -d "$ENV" ]; then
    "$UV" venv --managed-python --python "cpython-${PYTHON_VERSION}" "$ENV"
    pins=()
    if [ "$(uname -s)" = "Linux" ]; then
        glibc=$(getconf GNU_LIBC_VERSION 2>/dev/null | awk '{print $2}')
        if [ "$(printf '%s\n' "$glibc" 2.35 | sort -V | head -1)" != "2.35" ]; then
            pins=("mlx==0.26.3" "mlx-lm==0.26.4")
        else
            pins=("mlx[cpu]")
        fi
    fi
    if [ ${#pins[@]} -gt 0 ]; then
        "$UV" pip install --python "$ENV/bin/python" "${pins[@]}"
    fi
    constraints=()
    if [ "$(uname -s)" = "Darwin" ]; then
        constraints=(--constraint "$REPO_ROOT/requirements/requirements-mlx.txt")
    fi
    "$UV" pip install --python "$ENV/bin/python" "${constraints[@]}" -e "${REPO_ROOT}[mlx]"
fi

"$ENV/bin/python" - <<'PYCHECK'
import importlib.metadata as m
import mlx.core as mx
import mlx_lm
from prompt2adapter.pipeline import backends, mlx_train
print(f"  mlx {m.version('mlx')}, mlx-lm {m.version('mlx-lm')}, device {mx.default_device()}")
PYCHECK
