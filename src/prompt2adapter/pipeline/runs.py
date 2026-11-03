# Copyright IBM Corp. 2026
#
# SPDX-License-Identifier: Apache-2.0

"""The run directory and the small I/O every step shares."""

import json
import os
from pathlib import Path

from prompt2adapter.stages.paths import REPO_ROOT

RUNS = Path(REPO_ROOT) / "runs"


def run_dir(value):
    """A run directory from a path, or from ``<task>/<run>`` under runs/."""
    path = Path(value)
    if not path.is_absolute() and not path.exists():
        path = RUNS / value
    return path.resolve()


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")
