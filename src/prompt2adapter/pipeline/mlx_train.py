# Copyright IBM Corp. 2026
#
# SPDX-License-Identifier: Apache-2.0

"""LoRA training on MLX, for an Apple silicon Mac.

``prepare`` writes, into ``train/<task>/<base>/mlx_lora/``:

    data/train.jsonl, data/valid.jsonl   {"messages": [the prompt message, the label]} per row
    lora.yaml                            the settings, in mlx-lm's LoRA config keys

``train`` runs mlx-lm's own training loop (``mlx_lm.tuner.train``) in this process. It tokenizes
each row itself, with the same chat template call the MLX backend uses to predict
(``backends.MlxBackend.prompt_ids``), and hands mlx-lm the token ids with the prompt's length, so
only the label is in the loss, as on CUDA, and training and prediction see identical prompt
tokens. Tokenizing here rather than in mlx-lm also keeps the training independent of how a given
mlx-lm and transformers pair applies chat templates. The data is the same prompt and completion
the CUDA trainer gets (``export.training_rows``). The base is the MLX build
``backends.MLX_MODELS`` names. The adapter is a LoRA only: mlx-lm has no aLoRA and no shadow
residual, which stay on the vLLM and CUDA path.

The settings follow the CUDA LoRA leaf (``export.stage_configs``) where mlx-lm has the same
setting: rank 32, alpha 64 (mlx-lm's ``scale`` is alpha over rank, 2.0), dropout 0.05, learning
rate 1e-4, about 5 epochs, and every layer. mlx-lm counts training in iterations of a batch, so
``iters`` is 5 epochs of rows over ``batch_size``.

    python -m prompt2adapter.pipeline.mlx_train prepare --run RUN --base granite-4.2-8b
    python -m prompt2adapter.pipeline.mlx_train train   --run RUN --base granite-4.2-8b
"""

import argparse
import json
import math
import random
from pathlib import Path

import yaml

from prompt2adapter.pipeline import backends, bases as bases_mod, runs

EPOCHS = 5
BATCH = 4
VALID_FRACTION = 0.1
LEARNING_RATE = 1.0e-4


def leaf(run, task, base):
    return run / "train" / task / base.name / "mlx_lora"


def prepare(run, base, rows, task, seed=42, epochs=EPOCHS, batch_size=BATCH, num_layers=-1, learning_rate=LEARNING_RATE,
            validation=None, out=None):
    """``validation``, when given, is the fold mlx-lm evaluates on (``p2a-export rows`` writes the
    rows the person labeled as ``train/validation.jsonl``), and every row in ``rows`` trains; without
    it a tenth of ``rows`` is held out. ``out`` is the leaf directory, ``leaf()`` by default; the demo's
    local Train step uses its LoRA kind's directory, so its pages find the adapter and progress there."""
    root = Path(out) if out else leaf(run, task, base)
    shuffled = list(rows)
    random.Random(seed).shuffle(shuffled)
    if validation:
        folds = {"valid": list(validation), "train": shuffled}
    else:
        # mlx-lm's batch iterator needs at least one full batch in each fold.
        n_valid = max(batch_size, round(len(shuffled) * VALID_FRACTION))
        folds = {"valid": shuffled[:n_valid], "train": shuffled[n_valid:]}
    for name, part in folds.items():
        runs.write_jsonl(root / "data" / f"{name}.jsonl", [{"messages": r["prompt"] + r["completion"]} for r in part])
    rank, alpha = 32, 64
    config = {
        "model": backends.mlx_path(base.model),
        "train": True,
        "fine_tune_type": "lora",
        "data": str(root / "data"),
        "adapter_path": str(root / "adapter") if not out else str(root / "checkpoints" / "final"),
        "seed": 0,
        # -1 is every layer, as target_modules: all-linear does on CUDA.
        "num_layers": num_layers,
        "batch_size": batch_size,
        "iters": max(1, math.ceil(epochs * len(folds["train"]) / batch_size)),
        "val_batches": -1,
        "learning_rate": learning_rate,
        "steps_per_report": 10,
        "steps_per_eval": max(1, math.ceil(len(folds["train"]) / batch_size)),
        "save_every": max(1, math.ceil(len(folds["train"]) / batch_size)),
        "max_seq_length": 8192,
        "grad_checkpoint": True,
        "mask_prompt": True,
        "lora_parameters": {"rank": rank, "scale": alpha / rank, "dropout": 0.05},
    }
    root.mkdir(parents=True, exist_ok=True)
    (root / "lora.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    return {"leaf": str(root), "train": len(folds["train"]), "valid": len(folds["valid"]), "iters": config["iters"],
            "model": config["model"]}


class _Tokenized:
    """Rows as mlx-lm's batch iterator reads them: (token ids, prompt length) per item."""

    def __init__(self, items):
        self.items = items

    def __getitem__(self, idx):
        return self.items[idx]

    def __len__(self):
        return len(self.items)


def _tokenize(llm, rows, template_kwargs):
    items = []
    for r in rows:
        messages = r["messages"]
        prompt = llm.prompt_ids(messages[:-1], thinking=False, template_kwargs=template_kwargs)
        full = prompt + llm.tokenizer.encode(messages[-1]["content"], add_special_tokens=False)
        eos = getattr(llm.tokenizer, "eos_token_id", None)
        if eos is not None:
            full.append(eos)
        items.append((full, len(prompt)))
    return _Tokenized(items)


class _Progress:
    """mlx-lm's loss reports as ``progress.jsonl`` lines in the shape the CUDA trainer writes
    (``stages/training/utils.ProgressLogCallback``): step, max_steps, epoch, elapsed, loss or
    eval_loss, then an ``end`` event, so the demo's Train card reads an MLX run as it reads a CUDA one."""

    def __init__(self, path, iters, steps_per_epoch, epochs):
        import time

        self.path, self.iters, self.per_epoch, self.epochs = Path(path), iters, steps_per_epoch, epochs
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text("")
        self.started = time.time()
        self.write("begin", 0)

    def write(self, event, step, **values):
        import time

        record = {"event": event, "time": time.time(), "elapsed": time.time() - self.started, "step": step,
                  "max_steps": self.iters, "epoch": round(step / self.per_epoch, 3), "num_train_epochs": self.epochs,
                  **values}
        with open(self.path, "a") as f:
            f.write(json.dumps(record) + "\n")

    def on_train_loss_report(self, info):
        self.write("log", info["iteration"], loss=float(info["train_loss"]), learning_rate=float(info["learning_rate"]))

    def on_val_loss_report(self, info):
        self.write("log", max(0, info["iteration"]), eval_loss=float(info["val_loss"]))


def train(run, base, task, out=None):
    """Train the LoRA leaf ``prepare`` wrote; returns 0 on success."""
    import mlx.optimizers as optim
    from mlx_lm.tuner.trainer import TrainingArgs
    from mlx_lm.tuner.trainer import train as mlx_lm_train
    from mlx_lm.tuner.utils import linear_to_lora_layers

    root = Path(out) if out else leaf(run, task, base)
    config = yaml.safe_load((root / "lora.yaml").read_text()) if (root / "lora.yaml").exists() else None
    if config is None:
        raise SystemExit(f"{root / 'lora.yaml'}: run prepare first")
    import mlx.core as mx

    mx.random.seed(config["seed"])
    llm = backends.MlxBackend(config["model"], model_is_path=True)
    model = llm.model
    model.freeze()
    layers = len(model.layers) if config["num_layers"] < 0 else config["num_layers"]
    linear_to_lora_layers(model, layers, config["lora_parameters"])
    data = {name: _tokenize(llm, runs.read_jsonl(Path(config["data"]) / f"{name}.jsonl"), base.template_kwargs)
            for name in ("train", "valid")}
    adapter = Path(config["adapter_path"])
    adapter.mkdir(parents=True, exist_ok=True)
    # The adapter config mlx-lm's loader reads back (mlx_lm.tuner.utils.load_adapters).
    (adapter / "adapter_config.json").write_text(json.dumps({**config, "num_layers": layers,
                                                             "fine_tune_type": "lora"}, indent=2))
    args = TrainingArgs(batch_size=config["batch_size"], iters=config["iters"], val_batches=config["val_batches"],
                        steps_per_report=config["steps_per_report"], steps_per_eval=config["steps_per_eval"],
                        steps_per_save=config["save_every"], adapter_file=adapter / "adapters.safetensors",
                        max_seq_length=config["max_seq_length"], grad_checkpoint=config["grad_checkpoint"])
    per_epoch = max(1, math.ceil(len(data["train"]) / config["batch_size"]))
    progress = _Progress(root / "checkpoints" / "progress.jsonl", config["iters"], per_epoch,
                         round(config["iters"] / per_epoch, 2)) if out else None
    mlx_lm_train(model=model, optimizer=optim.Adam(learning_rate=config["learning_rate"]),
                 train_dataset=data["train"], val_dataset=data["valid"], args=args, training_callback=progress)
    if progress:
        progress.write("end", config["iters"])
        # mlx-lm saves the adapter at every epoch as well, about 400 MB each; the last is the one kept.
        for f in adapter.glob("*_adapters.safetensors"):
            f.unlink()
    return 0 if (adapter / "adapters.safetensors").exists() else 1


def main(argv=None):
    from prompt2adapter.pipeline import contract as contract_mod

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("phase", choices=("prepare", "train"))
    ap.add_argument("--run", required=True, type=runs.run_dir)
    ap.add_argument("--base", required=True, choices=sorted(bases_mod.BASES))
    ap.add_argument("--epochs", type=float, default=EPOCHS)
    ap.add_argument("--batch-size", type=int, default=BATCH)
    ap.add_argument("--learning-rate", type=float, default=LEARNING_RATE,
                    help="1e-4 as on CUDA; on 200 rows with the 4 bit 8B it collapsed to one label, and 1e-5 trained")
    ap.add_argument("--out", help="the leaf directory (default train/<task>/<base>/mlx_lora); with it, progress.jsonl "
                                  "is written and the adapter saved as checkpoints/final, for the demo's Train step")
    a = ap.parse_args(argv)
    c = contract_mod.load(a.run / "contract.yaml")
    base = bases_mod.BASES[a.base]
    if a.phase == "prepare":
        rows = runs.read_jsonl(a.run / "train" / "rows.jsonl")
        vpath = a.run / "train" / "validation.jsonl"
        print(json.dumps(prepare(a.run, base, rows, c.name, epochs=a.epochs, batch_size=a.batch_size,
                                 learning_rate=a.learning_rate,
                                 validation=runs.read_jsonl(vpath) if vpath.exists() else None, out=a.out)))
        return 0
    return train(a.run, base, c.name, out=a.out)


if __name__ == "__main__":
    raise SystemExit(main())
