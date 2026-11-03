# Copyright IBM Corp. 2026
#
# SPDX-License-Identifier: Apache-2.0

"""Stage one of the transform: the exported rows as prompt and completion folds.

``pipeline/export.py`` writes the rows already in prompt and completion form, so this stage only
reads them and splits them. With ``validation_file`` set (the run's dev rows, labeled by a person),
that file is the test fold and every training row trains; otherwise ``test_size`` of the rows is
held out. Stage one loads no model.
"""

import json
import os

import datasets
import yaml

SEED = 42
TEST_SIZE = 0.1
MAX_ROWS = 400_000


def load_config(path):
    """A transform config, with ``dataset_path`` made absolute against the current directory."""
    with open(path, encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    cfg["dataset_path"] = os.path.abspath(cfg["dataset_path"])
    return cfg


def _rows(cfg, filename):
    with open(os.path.join(cfg["dataset_path"], filename), encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()][:MAX_ROWS]
    columns = {"prompt": [r["prompt"] for r in rows], "completion": [r["completion"] for r in rows]}
    if cfg.get("chat_template_kwargs"):
        columns["chat_template_kwargs"] = [cfg["chat_template_kwargs"] for _ in rows]
    return datasets.Dataset.from_dict(columns)


def build_folds(cfg):
    """``{"train": ..., "test": ...}``: the validation file as the test fold, or a held out split."""
    seed = int(cfg.get("transform_seed", SEED))
    train = _rows(cfg, cfg.get("rows_file", "rows.jsonl"))
    if cfg.get("validation_file"):
        return datasets.DatasetDict({"train": train.shuffle(seed=seed), "test": _rows(cfg, cfg["validation_file"])})
    return train.shuffle(seed=seed).train_test_split(test_size=float(cfg.get("test_size", TEST_SIZE)), seed=seed)
