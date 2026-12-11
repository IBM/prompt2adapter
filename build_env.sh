#!/bin/bash

# Copyright IBM Corp. 2026
#
# SPDX-License-Identifier: Apache-2.0

# Build ./env, the environment for a SLURM cluster or one NVIDIA GPU: this package, editable, with
# its cuda extra (vLLM, transformers, peft, trl), against requirements/requirements-cuda.txt, the
# exact versions the demo was run with.
#
# uv creates the environment with a managed CPython, so no system Python of a particular version
# is needed. uv is taken from PATH; override with UV=/path/to/uv.
#
#   ./build_env.sh           build ./env if it is missing, then check it imports
#   ./build_env.sh --clean   rebuild from scratch
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")" && pwd)"
ENV="${P2A_ENV:-${REPO_ROOT}/env}"
PYTHON_VERSION=3.12
UV="${UV:-uv}"

if [ "${1:-}" = --clean ] && [ -d "$ENV" ]; then
    rm -rf "$ENV"
fi

if [ ! -d "$ENV" ]; then
    echo "Creating ${ENV}..."
    "$UV" venv --managed-python --python "cpython-${PYTHON_VERSION}" "$ENV"
    "$UV" pip install --python "$ENV/bin/python" --torch-backend cu126 \
        --constraint "$REPO_ROOT/requirements/requirements-cuda.txt" -e "${REPO_ROOT}[cuda]"
fi

# Link the environment's own CUDA wheels into one toolkit tree at <env>/cuda, which CUDA_HOME names
# for flashinfer's kernel compile (src/prompt2adapter/stages/envrun.py has why). The wheels put each
# component in its own directory under site-packages/nvidia; CUDA_HOME can name only one root.
link_env_cuda() {
    local env="$1" nv tree component f name dest
    nv=$("$env/bin/python" -c 'import nvidia, os; print(os.path.dirname(nvidia.__file__) if nvidia.__file__ else list(nvidia.__path__)[0])')
    tree="$env/cuda"
    if [ ! -x "$nv/cu13/bin/nvcc" ]; then
        echo "ERROR: no nvcc at $nv/cu13/bin; the environment's CUDA wheels are not the expected ones" >&2
        return 1
    fi
    rm -rf "$tree"
    mkdir -p "$tree/include" "$tree/lib64"
    ln -s "$nv/cu13/bin" "$tree/bin"
    ln -s "$nv/cu13/nvvm" "$tree/nvvm"
    ln -s lib64 "$tree/lib"
    for component in cu13 curand cublas cusparse cusolver cufft nvjitlink; do
        for f in "$nv/$component"/include/* "$nv/$component"/lib/*; do
            name=$(basename "$f")
            case "$name" in __init__.py|__pycache__|'*') continue ;; esac
            case "$f" in */include/*) dest="$tree/include/$name" ;; *) dest="$tree/lib64/$name" ;; esac
            [ -e "$dest" ] || ln -s "$f" "$dest"
        done
    done
    for f in libcudart.so.13 libcurand.so.10 libnvrtc.so.13; do
        [ -e "$tree/lib64/$f" ] && ln -sf "$f" "$tree/lib64/${f%%.so.*}.so"
    done
    [ -f "$tree/include/curand.h" ] || { echo "ERROR: $tree has no curand.h" >&2; return 1; }
    echo "  cuda: $tree ($("$tree/bin/nvcc" --version | tail -1))"
}
[ -x "$ENV/cuda/bin/nvcc" ] || link_env_cuda "$ENV"

# Import the version sensitive core: these packages can install cleanly and then fail to import on
# an ABI mismatch.
"$ENV/bin/python" - <<'PYCHECK'
import importlib
import sys

for module in ("torch", "transformers", "peft", "trl", "datasets", "vllm", "fastapi", "prompt2adapter"):
    try:
        imported = importlib.import_module(module)
    except Exception as exc:  # noqa: BLE001 - any import failure fails the build
        sys.exit(f"ERROR: {module} is installed but failed to import: {exc}")
    print(f"  {module}: {getattr(imported, '__version__', 'n/a')}")
PYCHECK
"$UV" pip check --python "$ENV/bin/python"
