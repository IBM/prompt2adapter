# Copyright IBM Corp. 2026
#
# SPDX-License-Identifier: Apache-2.0

"""the training rows, and the stage configs that train each adapter kind on each base.

Training rows are the filtered generated rows, with a person's label wherever the annotation page
gave one (``labels.json``), dropping rows a person marked ``none_fit`` or ``unclear``. Each row
becomes the prompt and completion the trainer reads: the prompt is the same single user
message the prompted baseline and the teachers see (``contract.prompt_text``), so the adapter is
trained on exactly what it is scored on, and the completion is the label alone, as the contract's
``adapter_output: label`` says.

    python -m prompt2adapter.pipeline.export rows    --run RUN
    python -m prompt2adapter.pipeline.export configs --run RUN --base granite-4.2-8b

``rows`` writes ``train/rows.jsonl`` and ``train/rows_summary.json``. ``configs`` writes, for each
kind the base supports, ``train/<task>/<base>/<kind>/transform.yaml`` and ``train.yaml``, with this
run's data paths, for ``stages.transform`` and ``stages.train``. The LoRA and aLoRA settings are r 16,
alpha 32, learning rate 5e-5, 32 rows a step and 5 epochs, with early stopping on the validation
fold: a demo run trains on hundreds of rows, not thousands.
"""

import argparse
import collections
import json

import yaml

from prompt2adapter.pipeline import bases as bases_mod
from prompt2adapter.pipeline import contract as contract_mod
from prompt2adapter.pipeline import render, runs

DROP_LABELS = ("none_fit", "unclear")


def training_rows(c, filtered, person_labels, certified=None):
    """Training rows. With ``certified`` (the ids in strata the sequential test accepted), a row
    trains only if it is certified or a person labeled it; everything else, the split stratum
    included, is left out (docs/design.md, "Certification")."""
    rows, counts = [], collections.Counter()
    for r in filtered:
        person = person_labels.get(r["id"])
        if certified is not None and r["id"] not in certified and (person is None or person["label"] is None):
            counts["not_certified"] += 1
            continue
        if person is not None and person["label"] is not None:
            if person["label"] in DROP_LABELS:
                counts[f"dropped_{person['label']}"] += 1
                continue
            label, source = person["label"], "person"
            counts["changed_by_person" if label != r["label"] else "confirmed_by_person"] += 1
        else:
            label, source = r["label"], r.get("label_source", "teacher_majority")
        counts[source] += 1
        rows.append({"id": r["id"], "label": label, "label_source": source,
                     "prompt": [{"role": "user", "content": c.prompt_text(render.render(c, r))}],
                     "completion": [{"role": "assistant", "content": label}]})
    return rows, counts


# Early stopping and the best checkpoint are chosen on the validation fold. Holding out a tenth of a
# small run's rows left 8 rows (80 generated), and the chosen checkpoint, and so the score, moved by
# more than 10 points between two runs of the same rows (75.1 against 86.5 balanced). A user has only a
# handful of labeled rows, not a large labeled dev set, so the fold is the rows the person labeled (the examples and seeds, and the definition and certify
# labels) when there are at least VALIDATION_MIN_ROWS of them; otherwise a stratified tenth of the
# training rows, never fewer than VALIDATION_MIN_ROWS, held out from training. Capped, since every
# evaluation pass reads all of it.
VALIDATION_MIN_ROWS = 20
VALIDATION_MAX_ROWS = 400


def _row(c, r, source):
    return {"id": r["id"], "label": r["label"], "label_source": source,
            "prompt": [{"role": "user", "content": c.prompt_text(render.render(c, r))}],
            "completion": [{"role": "assistant", "content": r["label"]}]}


def _stratified(rows, n, seed):
    """``n`` rows stratified by label, every label kept where it can be."""
    import random

    by_label = collections.defaultdict(list)
    for r in sorted(rows, key=lambda r: r["id"]):
        by_label[r["label"]].append(r)
    rng = random.Random(seed)
    picked = []
    for label, group in sorted(by_label.items()):
        rng.shuffle(group)
        picked += group[:max(1, round(n * len(group) / len(rows)))]
    return picked[:n]


def validation_split(c, run, training, min_rows=VALIDATION_MIN_ROWS, max_rows=VALIDATION_MAX_ROWS, seed=0):
    """``(validation, training, how)``: the validation fold, the training rows left to train, and
    which fold was used: ``"person"`` (the rows the person labeled) or ``"held_out"`` (a stratified
    tenth of the training rows, with a floor of ``min_rows``). Rows in both are kept out of training.

    In a demo run with a seed box, the generated rows the person marked good, relabeled or edited
    are training rows, not validation: the fold is the seeds and the rows labeled in certification,
    and a held out fold is drawn from rows on teacher labels first."""
    from prompt2adapter.serve import loop
    from prompt2adapter.serve import review as review_mod

    reviewed = (run / "seeds.jsonl").exists()
    labeled = [r for r in loop.labeled_rows(run) if r.get("label") in c.label_names
               and not (reviewed and r.get("label_from") in review_mod.PERSON_STATES)]
    if len(labeled) >= min_rows:
        picked = _stratified(labeled, max_rows, seed) if len(labeled) > max_rows else labeled
        ids = {r["id"] for r in picked}
        return ([_row(c, r, "person") for r in picked], [r for r in training if r["id"] not in ids], "person")
    n = min(max(min_rows, round(len(training) / 10)), max(0, len(training) - 1))
    pool = training
    if reviewed:
        teacher = [r for r in training if r.get("label_source") != "person"]
        pool = teacher if len(teacher) >= n else training
    held = _stratified(pool, n, seed) if n else []
    ids = {r["id"] for r in held}
    return ([{**r, "label_source": "held_out"} for r in held], [r for r in training if r["id"] not in ids], "held_out")


def stage_configs(c, base, kind, run, rows_path, n_rows=None):
    """The transform and train configs the stages read, for one base and kind, under
    ``<run>/train/<task>/<base>/<kind>/``."""
    root = run / "train" / c.name / base.name / kind
    parquet_dir = root / "data"
    transform = {
        "intrinsic": c.name,
        "transform": "prompt2adapter_rows",
        "model_name_or_path": base.load_path,
        "dataset_path": str(rows_path.parent),
        "rows_file": rows_path.name,
        "transform_max_length": 8192,
        "output_path": str(parquet_dir),
        "subsample": 1_000_000,
        "transform_seed": 42,
        "test_size": 0.1,
    }
    if (rows_path.parent / "validation.jsonl").exists():
        # The run's dev rows are the validation fold; every training row trains.
        transform["validation_file"] = "validation.jsonl"
    if base.template_kwargs:
        transform["chat_template_kwargs"] = base.template_kwargs
    # r 32, alpha 64 and learning rate 1e-4 overfit a run of a few hundred generated rows; these settings
    # gave about a point more accuracy on civil_comments, and as much on 200 human labeled rows.
    lora = {"r": 16, "lora_alpha": 32, "lora_dropout": 0.05, "bias": "none", "task_type": "CAUSAL_LM",
            "target_modules": "all-linear"}
    if kind == "alora":
        lora["alora_invocation_tokens"] = base.alora_invocation
    train = {
        "intrinsic": c.name,
        "adapter": kind,
        "model_name_or_path": base.load_path,
        "training_data_path": str(parquet_dir / "train.parquet"),
        "test_data_path": str(parquet_dir / "test.parquet"),
        "checkpoint_save_path": str(root / "checkpoints"),
        "gpus_per_node": 1,
        "learning_rate": 5.0e-5,
        "num_train_epochs": 5,
        "per_device_train_batch_size": 1,
        "per_device_eval_batch_size": 1,
        "gradient_accumulation_steps": 32,
        "train_max_length": 8192,
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "eval_strategy": "epoch",
        "save_strategy": "epoch",
        "load_best_model_at_end": True,
        "metric_for_best_model": "eval_loss",
        "greater_is_better": False,
        "early_stopping_enabled": True,
        "lr_scheduler_type": "cosine",
        "warmup_steps": 0.05,
        "weight_decay": 0.01,
        # A small run logs every step, so its loss curve has points; a large one every 10.
        "logging_steps": 10,
        "train_seed": 0,
        "lora_config": lora,
    }
    if n_rows is not None:
        held_out = 0 if "validation_file" in transform else transform["test_size"]
        steps = max(1, (int(n_rows * (1 - held_out)) // train["gradient_accumulation_steps"]) * train["num_train_epochs"])
        train["logging_steps"] = max(1, min(10, steps // 50))
    if kind == "alora":
        # PEFT's aLoRA activation hooks fail an evaluation pass under gradient checkpointing ("Multiple
        # invocations of PEFT forward hooks before .backward()"). With gradient checkpointing off, aLoRA
        # evaluates each epoch, keeps its best epoch and stops early like LoRA; on Granite 4.2 8B it
        # peaks near 29 GB, so the memory checkpointing saves is not needed.
        train["gradient_checkpointing"] = False
        train.pop("gradient_checkpointing_kwargs", None)
    return root, transform, train


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("phase", choices=("rows", "configs"))
    ap.add_argument("--run", required=True, type=runs.run_dir)
    ap.add_argument("--base", choices=sorted(bases_mod.BASES))
    a = ap.parse_args(argv)
    c = contract_mod.load(a.run / "contract.yaml")
    rows_path = a.run / "train" / "rows.jsonl"
    if a.phase == "rows":
        from prompt2adapter.stages.annotation import tasks

        person = tasks.person_labels(a.run)
        certified = None
        if (a.run / "certify.json").exists():
            from prompt2adapter.stages.annotation import certify

            certified = certify.accepted_ids(a.run)
        rows, counts = training_rows(c, runs.read_jsonl(a.run / "filtered.jsonl"), person, certified)
        validation, rows, how = validation_split(c, a.run, rows)
        runs.write_jsonl(rows_path, rows)
        if validation:
            runs.write_jsonl(rows_path.parent / "validation.jsonl", validation)
        summary = {"rows": len(rows), "labels": dict(collections.Counter(r["label"] for r in rows)),
                   "sources": dict(counts), "validation_rows": len(validation), "validation_from": how,
                   "validation_labels": dict(collections.Counter(r["label"] for r in validation))}
        runs.write_json(a.run / "train" / "rows_summary.json", summary)
        print(json.dumps(summary))
        return 0
    if not a.base:
        ap.error("configs needs --base")
    base = bases_mod.BASES[a.base]
    written = []
    for kind in base.kinds:
        root, transform, train = stage_configs(c, base, kind, a.run, rows_path, n_rows=sum(1 for _ in open(rows_path)))
        root.mkdir(parents=True, exist_ok=True)
        (root / "transform.yaml").write_text(yaml.safe_dump(transform, sort_keys=False))
        (root / "train.yaml").write_text(yaml.safe_dump(train, sort_keys=False))
        written.append(str(root))
    print(json.dumps({"base": a.base, "written": written}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
