# Copyright IBM Corp. 2026
#
# SPDX-License-Identifier: Apache-2.0

"""The environment a GPU job runs in: the virtual environment's own libraries and CUDA toolkit.

flashinfer compiles vLLM's sampling kernels at start against the toolkit ``CUDA_HOME`` names, which
must match the CUDA the environment's wheels were built for and be 12.8 or later. A machine's system
CUDA may be older, so the environment's own toolkit is used: its nvidia wheels split the toolkit one
component per directory, and ``build_env.sh`` links them into one tree at ``<env>/cuda``. The
environment's ``lib`` goes first on ``LD_LIBRARY_PATH``, so its libstdc++ is found before the
system's.
"""

import os
from pathlib import Path


def cuda_home(env_dir):
    """The environment's linked CUDA tree when it has a usable nvcc and headers, else None."""
    path = Path(env_dir).resolve() / "cuda"
    return str(path) if (path / "bin" / "nvcc").is_file() and (path / "include" / "curand.h").is_file() else None


def environ(env_dir, base=None):
    """An environment mapping with the venv's lib on LD_LIBRARY_PATH and its own CUDA_HOME."""
    env = dict(base if base is not None else os.environ)
    lib = str(Path(env_dir).resolve() / "lib")
    existing = env.get("LD_LIBRARY_PATH", "")
    env["LD_LIBRARY_PATH"] = f"{lib}:{existing}" if existing else lib
    cuda = cuda_home(env_dir)
    if cuda:
        env["CUDA_HOME"] = cuda
    return env
