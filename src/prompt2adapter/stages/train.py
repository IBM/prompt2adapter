# Copyright IBM Corp. 2026
#
# SPDX-License-Identifier: Apache-2.0

"""Train one LoRA or aLoRA adapter from the Parquet ``stages.transform`` wrote.

    python -m prompt2adapter.stages.train --config <run>/train/<task>/<base>/<kind>/train.yaml
    python -m prompt2adapter.stages.train --config <path> --print-resolved

The config (written by ``pipeline/export.py``) names the base model, the data, the checkpoint
directory and ``lora_config``. The training loop is ``training/trainer.py``.
"""

import argparse
import json
import logging
import os
import sys

import yaml

from prompt2adapter.stages.training import trainer


def load_config(config_path, overrides=None):
    with open(config_path) as handle:
        cfg = yaml.safe_load(handle)
    if not isinstance(cfg, dict):
        raise SystemExit(f"{config_path}: expected a mapping at the top level")
    cfg.update(overrides or {})
    return cfg


def check(cfg, resume_from):
    """Every required key present, and the checkpoint directory empty unless resuming from it."""
    missing = [p for p in trainer.REQUIRED_CONFIG_PARAMS if trainer.config(cfg, p) is None]
    if missing:
        raise SystemExit(f"missing required configuration parameter(s): {', '.join(sorted(missing))}")
    if resume_from:
        if not os.path.exists(os.path.join(resume_from, "trainer_state.json")):
            raise SystemExit(f"{resume_from} has no trainer_state.json, so it is not a checkpoint to resume from")
        return
    path = cfg.get("checkpoint_save_path")
    if path and os.path.isdir(path) and os.listdir(path):
        raise SystemExit(f"checkpoint_save_path {path!r} already exists and is not empty")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="train.yaml written by p2a-export")
    parser.add_argument("--set", action="append", metavar="KEY=VALUE", dest="overrides",
                        help="Override one config key in memory, the value read as YAML; repeatable")
    parser.add_argument("--print-resolved", action="store_true", help="Print the resolved TrainingArguments and exit")
    parser.add_argument("--resume-from", metavar="CHECKPOINT", help="Continue a stopped run from one of its checkpoints")
    args = parser.parse_args(argv)
    overrides = {}
    for pair in args.overrides or []:
        key, sep, raw = pair.partition("=")
        if not sep:
            parser.error(f"--set expects key=value, got {pair!r}")
        overrides[key.strip()] = yaml.safe_load(raw)
    cfg = load_config(args.config, overrides)
    if args.print_resolved:
        print(json.dumps({"resolved": trainer.resolve_training_arguments(cfg), "lora_config": cfg.get("lora_config")},
                         indent=2, sort_keys=True, default=str))
        return 0
    resume_from = os.path.abspath(args.resume_from) if args.resume_from else None
    check(cfg, resume_from)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.info("Task: %s | model: %s | config: %s", cfg.get("intrinsic"), trainer.config(cfg, "model_name"), args.config)
    trainer.train_adapter(cfg, resume_from=resume_from)
    return 0


if __name__ == "__main__":
    sys.exit(main())
