#!/usr/bin/env python3

# Copyright IBM Corp. 2026
#
# SPDX-License-Identifier: Apache-2.0

"""Convert the teachers that have no official MLX build to 4 bit MLX, from their official weights.

Qwen3.8-27B and Gemma 4 31B have no MLX build from their makers, and community conversions can be
replaced under the same name. This converts the official checkpoint at a pinned revision with mlx-lm, and writes a ``provenance.json``
beside the weights naming the source repository, its revision and the mlx and mlx-lm versions, so
a laptop teacher can be traced to exactly what it was converted from. The output directories are
the ones ``prompt2adapter.pipeline.backends.MLX_MODELS`` resolves ``converted:<name>`` to.

Run on the laptop (mlx-lm converts on Apple silicon; it needs the full precision weights, about 56
GB for Qwen3.8-27B and 62 GB for Gemma 4 31B, downloaded once):

    python scripts/convert_mlx.py            # both
    python scripts/convert_mlx.py --only Qwen3.8-27B-q4
"""

import argparse
import importlib.metadata
import json
import os
import sys
from pathlib import Path

# name -> (official repository, the revision the H200 teachers ran, quantization bits)
CONVERSIONS = {
    "Qwen3.8-27B-q4": ("Qwen/Qwen3.8-27B", "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0", 4),
    "gemma-4-31B-it-q4": ("google/gemma-4-31B-it", "842da3794eaa0b77d5f08bae87a17459d91ff475", 4),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", choices=sorted(CONVERSIONS))
    ap.add_argument("--out", default=os.environ.get("P2A_MLX_MODELS", os.path.expanduser("~/.cache/prompt2adapter/mlx")))
    a = ap.parse_args()
    from mlx_lm import convert
    from huggingface_hub import snapshot_download

    for name, (repo, revision, bits) in CONVERSIONS.items():
        if a.only and name != a.only:
            continue
        dest = Path(a.out) / name
        if (dest / "provenance.json").exists():
            print(f"{name}: already converted at {dest}")
            continue
        source = snapshot_download(repo, revision=revision)
        resolved = Path(source).name
        print(f"{name}: converting {repo}@{resolved} to {bits} bit MLX at {dest}", flush=True)
        convert(source, mlx_path=str(dest), quantize=True, q_bits=bits)
        (dest / "provenance.json").write_text(json.dumps({
            "source": repo, "revision": resolved, "q_bits": bits,
            "mlx": importlib.metadata.version("mlx"), "mlx_lm": importlib.metadata.version("mlx-lm"),
            "python": sys.version.split()[0],
        }, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
