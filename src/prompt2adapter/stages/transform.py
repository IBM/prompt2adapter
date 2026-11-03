# Copyright IBM Corp. 2026
#
# SPDX-License-Identifier: Apache-2.0

"""Turn an exported run's rows into training Parquet.

    python -m prompt2adapter.stages.transform --config <run>/train/<task>/<base>/<kind>/transform.yaml

Stage one (``transformation/transforms.py``) reads the rows and splits them into folds. Stage two
(``transformation/parquet.py``) tokenizes them through trl's SFTTrainer pipeline and writes
``train.parquet`` and ``test.parquet`` to the config's ``output_path``. Stage two loads the model, so
it wants a GPU.
"""

import argparse
import os
import sys

from prompt2adapter.stages.transformation import transforms


def run(config_path, save_path=None):
    cfg = transforms.load_config(config_path)
    out = save_path or cfg.get("output_path")
    if not out:
        raise SystemExit("no output directory: pass --save-path or set output_path in the config")
    os.makedirs(out, exist_ok=True)
    model = cfg["model_name_or_path"]
    print(f"Task: {cfg.get('intrinsic')} | model: {model}\nRows: {cfg['dataset_path']}\nOutput: {out}")
    print("Stage one: building folds.")
    folds = transforms.build_folds(cfg)

    from prompt2adapter.stages.transformation import parquet

    print("Stage two: tokenizing and writing Parquet.")
    parquet.write_folds(model, int(cfg.get("transform_max_length", 8192)), out, folds)
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="transform.yaml written by p2a-export")
    parser.add_argument("--save-path", help="Output directory; overrides the config's output_path")
    args = parser.parse_args(argv)
    return run(args.config, args.save_path)


if __name__ == "__main__":
    sys.exit(main())
