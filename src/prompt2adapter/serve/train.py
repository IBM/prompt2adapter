# Copyright IBM Corp. 2026
#
# SPDX-License-Identifier: Apache-2.0

"""The demo's Train step: a run's training rows, and its adapters trained on the student. Scoring
them on test is the Evaluate step's (``serve/evaluate.py``).

For a run (``runs/<task>/<name>``) and the student chosen in the Generate step:

- ``rows_summary(run)``: what would train, without writing anything. When the run has certified
  (``certify.json``), only rows in strata the sequential test accepted and rows a person labeled;
  otherwise every filtered row with the teachers' majority label, which the page marks as
  uncertified and asks the person to confirm.
- ``prepare(run, base)``: ``p2a-export rows`` and ``p2a-export configs`` for that student.
- ``submit(run, base, kind)``: one GPU job per adapter kind that runs ``stages.transform``, then
  ``stages.train``: a SLURM job placed by ``serve/cluster.py``, or a process on this machine in local
  mode.
- ``status(run, base)``: each kind's job state and its training progress, read from
  ``progress.jsonl``, one line per logging step (``stages/training/utils.ProgressLogCallback``),
  cached for ``CACHE_SECONDS`` so the page can poll every few seconds.

Each finished adapter is added to ``<run>/adapters.json``, which Evaluate and Compare read.

LoRA and aLoRA train on every student on CUDA; on MLX, LoRA only.
"""

import collections
import json
import shlex
import sys
import time
from pathlib import Path

from prompt2adapter.pipeline import bases as bases_mod
from prompt2adapter.pipeline import contract as contract_mod
from prompt2adapter.pipeline import runs
from prompt2adapter.serve import cluster
from prompt2adapter.stages.paths import ROOT

CACHE_SECONDS = 5
JOB_PREFIX = "p2a_train"
_cache = {}


def _base(name_or_model):
    """A pipeline base from its short name or its model id."""
    if name_or_model in bases_mod.BASES:
        return bases_mod.BASES[name_or_model]
    for b in bases_mod.BASES.values():
        if b.model == name_or_model:
            return b
    raise ValueError(f"{name_or_model} is not a student (pipeline/bases.py)")


def run_path(task, name):
    """An existing run under runs/, by task and name, never a path outside runs/."""
    import re

    if not (re.match(r"^[a-z0-9_]{1,64}$", task or "") and re.match(r"^[A-Za-z0-9_.-]{1,64}$", name or "")):
        raise ValueError(f"no run {task}/{name}")
    run = (ROOT / "runs" / task / name).resolve()
    if run.parent.parent != (ROOT / "runs").resolve() or not (run / "contract.yaml").exists():
        raise ValueError(f"no run {task}/{name}")
    return run


def list_runs():
    """Every run with filtered rows, which the Train step can train from."""
    out = []
    for f in sorted((ROOT / "runs").glob("*/*/filtered.jsonl")):
        # A demo run records the student chosen when it was made (demo.json).
        demo = f.parent / "demo.json"
        student = json.loads(demo.read_text()).get("student") if demo.exists() else None
        out.append({"task": f.parent.parent.name, "name": f.parent.name, "student": student})
    return out


def kinds(base):
    """The adapter kinds a student trains: ``base.kinds`` on CUDA; LoRA only on MLX, since mlx-lm has no
    activated LoRA."""
    from prompt2adapter.serve import local

    return ("lora",) if local.on_mlx() else tuple(base.kinds)


def kind_dir(run, base, kind):
    c = contract_mod.load(run / "contract.yaml")
    return run / "train" / c.name / base.name / kind


def rows_summary(run):
    """Counts of what would train, by label and by source, and whether the labels are certified."""
    from prompt2adapter.pipeline import export
    from prompt2adapter.stages.annotation import certify, tasks

    c = contract_mod.load(run / "contract.yaml")
    filtered = runs.read_jsonl(run / "filtered.jsonl") if (run / "filtered.jsonl").exists() else []
    certified = certify.accepted_ids(run) if (run / "certify.json").exists() else None
    rows, counts = export.training_rows(c, filtered, tasks.person_labels(run), certified)
    validation, kept, how = export.validation_split(c, run, rows)
    by_label = {}
    for r in kept:
        by_label[r["label"]] = by_label.get(r["label"], 0) + 1
    out = {"rows": len(kept), "filtered": len(filtered), "labels": by_label, "sources": dict(counts),
           "certified": certified is not None, "validation_rows": len(validation), "validation_from": how}
    if (run / "review.json").exists():
        # A demo run: the rows that train and the validation fold, by where each label comes from,
        # as the review shows it. Seeds in the fold are counted as seeds.
        state = {r["id"]: (r.get("review_state"), r.get("accepted_by_mode")) for r in filtered}
        in_certify = {i for i, a in tasks.load_answers(run, "certify").items() if a.get("label")}

        def source(rid):
            if rid in in_certify:
                return "labeled in certification"
            s, mode = state.get(rid, ("seed", None))
            return f"accepted ({mode.replace('_', ' ')})" if s == "accepted" and mode else s

        out["by_review"] = dict(collections.Counter(source(r["id"]) for r in kept))
        out["validation_by_review"] = dict(collections.Counter(source(r["id"]) for r in validation))
    # Which model wrote each row that trains; a seed or a row from elsewhere has no writer.
    writers = {r["id"]: r.get("writer") for r in filtered}
    out["by_writer"] = dict(collections.Counter(writers.get(r["id"]) or "seed" for r in kept))
    out["validation_by_writer"] = dict(collections.Counter(writers.get(r["id"]) or "seed" for r in validation))
    if certified is not None:
        out["strata"] = certify.status(run)
    return out


def prepare(run, base):
    """Write the training rows and this student's configs; returns what was written."""
    from prompt2adapter.pipeline import export

    base = _base(base)
    export.main(["rows", "--run", str(run)])
    export.main(["configs", "--run", str(run), "--base", base.name])
    return {"rows": rows_summary(run), "kinds": list(kinds(base))}


def _job_file(run, base, kind):
    return kind_dir(run, base, kind) / "job.json"


# The learning rate of a LoRA trained on MLX: at 1e-4 the 4 bit Granite 8B collapsed to one label on 200
# civil_comments rows; at 1e-5 it trained.
MLX_LEARNING_RATE = 1.0e-5
# mlx-lm's batch iterator needs a full batch (pipeline/mlx_train.BATCH) in the training fold.
MLX_MIN_ROWS = 4


def _local_script(run, base):
    """The shell a local LoRA job runs: mlx-lm's LoRA on the student's MLX build, on the rows and
    validation fold ``p2a-export rows`` wrote, its adapter where ``best_checkpoint`` finds it."""
    d = kind_dir(run, base, "lora")
    repo, py = shlex.quote(str(ROOT)), shlex.quote(sys.executable)
    return (f"set -euo pipefail\ncd {repo}\n"
            f"echo \"=== transform $(date +%s)\"\n"
            f"{py} -m prompt2adapter.pipeline.mlx_train prepare --run {shlex.quote(str(run))} --base {base.name} "
            f"--learning-rate {MLX_LEARNING_RATE} --out {shlex.quote(str(d))}\n"
            f"echo \"=== train $(date +%s)\"\n"
            f"{py} -m prompt2adapter.pipeline.mlx_train train --run {shlex.quote(str(run))} --base {base.name} "
            f"--out {shlex.quote(str(d))}\n"
            f"echo \"=== adapter {shlex.quote(str(d / 'checkpoints' / 'final'))}\"\n"
            f"echo \"=== done $(date +%s)\"\n")


def _script(run, base, kind):
    """The shell a training job runs: transform, then train."""
    from prompt2adapter.serve import local

    if local.on_mlx():
        return _local_script(run, base)
    d = kind_dir(run, base, kind)
    repo = shlex.quote(str(ROOT))
    return (f"set -euo pipefail\ncd {repo}\n"
            f"echo \"=== transform $(date +%s)\"\n"
            f"env/bin/python -m prompt2adapter.stages.transform --config {d}/transform.yaml\n"
            f"echo \"=== train $(date +%s)\"\n"
            f"env/bin/python -m prompt2adapter.stages.train --config {d}/train.yaml\n"
            f"ADAPTER=$(env/bin/python -m prompt2adapter.serve.train --best {d})\n"
            f"echo \"=== adapter $ADAPTER\"\n"
            f"echo \"=== done $(date +%s)\"\n")


def submit(run, base, kind):
    """Queue one adapter kind's job: transform, then train. Refuses while one is running."""
    base = _base(base)
    if kind not in kinds(base):
        raise ValueError(f"{base.name} does not train {kind} here (pipeline/bases.py; locally, LoRA only)")
    d = kind_dir(run, base, kind)
    if not (d / "train.yaml").exists():
        prepare(run, base.name)
    current = job_state(run, base, kind)
    if current["state"] in ("pending", "running"):
        return current
    from prompt2adapter.serve import local

    if local.ENABLED:
        return _submit_local(run, base, kind)
    script = _clean_start(run, base, kind)
    c = contract_mod.load(run / "contract.yaml")
    name = f"{JOB_PREFIX}_{c.name}_{base.name}_{kind}"
    record = cluster.submit_job(script, name, ROOT / "logs" / "train" / f"{name}_%j.log")
    _job_file(run, base, kind).write_text(json.dumps({**record, "kind": kind, "base": base.name}, indent=1))
    _cache.clear()
    return job_state(run, base, kind)


def _clean_start(run, base, kind):
    """Start a kind afresh: keep its last adapter as a version (``keep_version``), so its scores stay
    beside the new one's, clear its checkpoints and predictions, and write the job script."""
    import shutil

    d = kind_dir(run, base, kind)
    keep_version(run, base, kind)
    shutil.rmtree(d / "checkpoints", ignore_errors=True)
    (run / "predictions" / "test" / f"{base.name}.{kind}.jsonl").unlink(missing_ok=True)
    adapters = run / "adapters.json"
    if adapters.exists():
        kept = [a for a in json.loads(adapters.read_text()) if a.get("name") != f"{base.name}.{kind}"]
        adapters.write_text(json.dumps(kept, indent=1))
    script = d / "job.sh"
    script.parent.mkdir(parents=True, exist_ok=True)
    script.write_text(_script(run, base, kind))
    return script


def _submit_local(run, base, kind):
    """``submit`` in local mode: the same clean start and kept version, then the job as a process on
    this machine. The model servers are stopped first when the student and its training do not fit
    beside them."""
    from prompt2adapter.serve import local

    rows = rows_summary(run)["rows"]
    if local.on_mlx() and rows < MLX_MIN_ROWS:
        raise ValueError(f"{rows} {'row' if rows == 1 else 'rows'} would train after the validation fold; mlx-lm trains "
                         f"in batches of {MLX_MIN_ROWS}, so generate or review more first")
    script = _clean_start(run, base, kind)
    c = contract_mod.load(run / "contract.yaml")
    log = ROOT / "logs" / "train" / f"{JOB_PREFIX}_{c.name}_{base.name}_{kind}_local_{int(time.time())}.log"
    # Training an 8B at 4 bits on MLX peaks near 6 GB; twice the weights is kept. On a local GPU the
    # trainer needs the whole GPU (BF16 weights, optimizer state, activations), so every model server
    # is stopped for it.
    need = local.memory_gb() if local.vllm_engine() else 2 * (local.model_gb(base.model) or 5)
    job_id, stopped = local.run_job(script, log, need_gb=need)
    _job_file(run, base, kind).write_text(json.dumps({
        "job_id": job_id, "kind": kind, "base": base.name, "queue": local.where(), "local": True,
        "stopped_models": stopped, "submitted": time.time(), "log": str(log)}, indent=1))
    _cache.clear()
    return job_state(run, base, kind)


def versions(run, base, kind):
    """The earlier versions of a kind, oldest first: {version, trained, rows, path} each."""
    root = kind_dir(run, base, kind).parent / f"{kind}_versions"
    out = []
    for d in sorted(root.glob("v*"), key=lambda p: int(p.name[1:]) if p.name[1:].isdigit() else 0):
        meta = d / "version.json"
        if meta.exists():
            out.append({**json.loads(meta.read_text()), "path": str(d)})
    return out


def keep_version(run, base, kind):
    """Keep the kind's current adapter as a numbered version before it is trained again: its best
    checkpoint, what it trained on (the rows' summary), and its test predictions, renamed
    ``<base>.<kind>@v<N>`` so Evaluate scores it beside the new one. Other checkpoints are not kept.
    Returns the version number, or None when there was nothing trained to keep."""
    import shutil

    d = kind_dir(run, base, kind)
    try:
        best = Path(best_checkpoint(d))
    except SystemExit:
        return None
    n = len(versions(run, base, kind)) + 1
    dest = d.parent / f"{kind}_versions" / f"v{n}"
    dest.mkdir(parents=True)
    shutil.copytree(best, dest / "adapter")
    for f in ("checkpoints/progress.jsonl", "train.yaml"):
        if (d / f).exists():
            shutil.copy2(d / f, dest / Path(f).name)
    summary = run / "train" / "rows_summary.json"
    trained = json.loads(summary.read_text()) if summary.exists() else None
    preds = run / "predictions" / "test"
    moved = []
    for suffix in (".jsonl", ".pass.json"):
        src = preds / f"{base.name}.{kind}{suffix}"
        if src.exists():
            target = preds / f"{base.name}.{kind}@v{n}{suffix}"
            src.rename(target)
            moved.append(target.name)
    (dest / "version.json").write_text(json.dumps({
        "version": n, "kind": kind, "base": base.name, "kept": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "trained_on": trained, "predictions": moved,
        "trained": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime((d / "checkpoints").stat().st_mtime))}, indent=1))
    return n


def cancel(run, base, kind):
    base = _base(base)
    if kind not in kinds(base):
        raise ValueError(f"{base.name} has no {kind} adapter")
    path = _job_file(run, base, kind)
    if path.exists():
        cluster.cancel_job(json.loads(path.read_text())["job_id"])
    _cache.clear()
    return job_state(run, base, kind)


def progress(d):
    """The training progress a job has written: the latest step and losses, and the loss curve."""
    path = d / "checkpoints" / "progress.jsonl"
    if not path.exists():
        return None
    lines = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    if not lines:
        return None
    last = lines[-1]
    train = [{"step": l["step"], "loss": l["loss"]} for l in lines if "loss" in l]
    evals = [{"step": l["step"], "loss": l["eval_loss"]} for l in lines if "eval_loss" in l]
    step, total, elapsed = last.get("step", 0), last.get("max_steps") or 0, last.get("elapsed", 0)
    finished = last.get("event") == "end"
    rate = elapsed / step if step else None
    return {"step": step, "max_steps": total, "epoch": last.get("epoch"), "epochs": last.get("num_train_epochs"),
            "elapsed": elapsed, "remaining": 0 if finished else (rate * (total - step) if rate and total else None),
            # Early stopping ends a run before its last step; the page says so.
            "stopped_early": finished and bool(total) and step < total,
            "loss": train[-1]["loss"] if train else None, "eval_loss": evals[-1]["loss"] if evals else None,
            "train_curve": train, "eval_curve": evals, "finished": finished}


def _progress_mtime(d):
    path = d / "checkpoints" / "progress.jsonl"
    return path.stat().st_mtime if path.exists() else 0


def _stage_of(log):
    """Which part of the job is running, from the markers the job script prints."""
    try:
        text = Path(log).read_text(errors="replace")
    except OSError:
        return None, []
    marks = [l[4:].split() for l in text.splitlines() if l.startswith("=== ")]
    tail = [l for l in text.splitlines() if l.strip()][-6:]
    return (marks[-1][0] if marks else None), tail


def _stage_started(log):
    """When the running stage began: the time its marker carries (``=== train 1793130000``)."""
    try:
        lines = [l for l in Path(log).read_text(errors="replace").splitlines() if l.startswith("=== ")]
    except OSError:
        return None
    if not lines:
        return None
    parts = lines[-1].split()
    return int(parts[2]) if len(parts) > 2 and parts[2].isdigit() else None


def job_state(run, base, kind):
    """One kind's job: queued with its estimated start, transforming, training (with progress),
    predicting, done, or failed with the log's last lines."""
    base = _base(base) if isinstance(base, str) else base
    d = kind_dir(run, base, kind)
    path = _job_file(run, base, kind)
    if not path.exists():
        return {"kind": kind, "state": "not started"}
    job = json.loads(path.read_text())
    key = ("state", str(d))
    hit = _cache.get(key)
    if hit and time.time() - hit[0] < CACHE_SECONDS:
        return hit[1]
    out = {"kind": kind, **{k: job.get(k) for k in ("job_id", "queue", "account", "estimated_start", "log", "submitted")}}
    queued = cluster.job_queue_state(job["job_id"], job["log"])
    stage, tail = _stage_of(job["log"])
    out["progress"] = progress(d)
    if job.get("local"):
        from prompt2adapter.serve import local

        out["stopped_models"] = local.stopped_for(job["log"])
    out["settings"] = settings(run, base, kind)
    out["versions"] = [{**{k: v.get(k) for k in ("version", "trained", "trained_on")}, "adapter_path": str(Path(v["path"]).resolve() / "adapter")}
                       for v in versions(run, base, kind)]
    if queued and queued[0] == "PENDING":
        out.update(state="pending", reason=queued[2])
    elif queued:
        out.update(state="running", node=queued[1], stage_started=_stage_started(job["log"]),
                   stage={"transform": "transforming", "train": "training", "adapter": "finishing",
                          "done": "finishing"}.get(stage, "starting"))
    pred = run / "predictions" / "test" / f"{base.name}.{kind}.jsonl"
    out["predictions"] = pred.exists()
    # Progress written before this job was submitted belongs to an earlier run of the kind.
    if out["progress"] and job.get("submitted") and _progress_mtime(d) < job["submitted"]:
        out["progress"] = None
    if not queued:
        final = cluster.job_final_state(job["job_id"], job["log"]) or ("COMPLETED" if stage == "done" else "")
        out["slurm_state"] = final
        # Done when this page's job said so. A job the page did not submit (no "submitted" time,
        # such as one run by hand) counts as done when its training finished; a page job that failed
        # is failed, whatever earlier files remain.
        trained = bool(out["progress"] and out["progress"]["finished"])
        page_job = bool(job.get("submitted"))
        if (final == "COMPLETED" and stage == "done") or (not page_job and trained):
            out["state"] = "done"
            _record_adapter(run, base, kind)
            # Where the adapter is on disk, for the card's Copy path button: the path adapters.json
            # records, which Evaluate and Compare use, else the best checkpoint found now.
            out["adapter_path"] = _recorded_path(run, base, kind)
        else:
            out["state"] = "failed"
            out["log_tail"] = tail
    _cache[key] = (time.time(), out)
    return out


def settings(run, base, kind):
    """What one training step is for a kind, from its train.yaml: rows per step (batch times gradient
    accumulation), epochs, and when the validation fold is scored. None before the configs exist."""
    import yaml

    from prompt2adapter.serve import local

    path = kind_dir(run, base, kind) / "train.yaml"
    mlx = kind_dir(run, base, kind) / "lora.yaml"
    if local.on_mlx() and not mlx.exists():
        # Not yet prepared on this machine; the CUDA configs beside it are not what trains here.
        return None
    if local.on_mlx() or (not path.exists() and mlx.exists()):
        # A local LoRA, trained with mlx-lm (pipeline/mlx_train.py): no gradient accumulation, the
        # validation fold scored once per epoch, no early stopping.
        t = yaml.safe_load(mlx.read_text())
        epochs = round(t["iters"] / max(1, t["steps_per_eval"]), 2)
        return {"rows_per_step": t["batch_size"], "batch": t["batch_size"], "accumulation": 1, "epochs": epochs,
                "evaluates": "epoch", "early_stopping": False, "patience": None}
    if not path.exists():
        return None
    t = yaml.safe_load(path.read_text())
    batch, accum = t["per_device_train_batch_size"], t["gradient_accumulation_steps"]
    epochs, evaluates = t["num_train_epochs"], t.get("eval_strategy")
    patience = t.get("early_stopping_patience") if t.get("early_stopping_enabled") else None
    return {"rows_per_step": batch * accum, "batch": batch, "accumulation": accum, "epochs": epochs,
            "evaluates": evaluates if evaluates not in (None, "no") else None, "early_stopping": patience is not None or
            bool(t.get("early_stopping_enabled")), "patience": patience}


def status(run, base):
    base = _base(base)
    from prompt2adapter.serve import local

    return {"base": base.name, "now": time.time(), "kinds": [job_state(run, base, k) for k in kinds(base)],
            "local": local.ENABLED,
            "rows": rows_summary(run) if (run / "filtered.jsonl").exists() else None,
            "prepared": (run / "train" / "rows.jsonl").exists()}


def best_checkpoint(d):
    """The checkpoint the trainer chose (load_best_model_at_end, saved as ``best_model``), else the
    one trainer_state.json names, else the last one."""
    ck = Path(d) / "checkpoints"
    if (ck / "best_model" / "adapter_config.json").exists():
        return str(ck / "best_model")
    states = sorted(ck.glob("checkpoint-*/trainer_state.json"), key=lambda p: int(p.parent.name.split("-")[1]))
    if states:
        best = json.loads(states[-1].read_text()).get("best_model_checkpoint")
        if best and Path(best).exists():
            return best
        return str(states[-1].parent)
    for sub in ("final", "best"):
        if (ck / sub / "adapter_config.json").exists():
            return str(ck / sub)
    found = sorted(ck.glob("**/adapter_config.json"))
    if found:
        return str(found[-1].parent)
    raise SystemExit(f"no adapter under {ck}")


def _recorded_path(run, base, kind):
    """The adapter's path as the run's adapters.json records it, else its best checkpoint, else None."""
    file = run / "adapters.json"
    if file.exists():
        name = f"{base.name}.{kind}"
        entry = next((a for a in json.loads(file.read_text()) if a.get("name") == name), None)
        if entry and entry.get("path"):
            return entry["path"]
    try:
        return str(Path(best_checkpoint(kind_dir(run, base, kind))).resolve())
    except SystemExit:
        return None


def _record_adapter(run, base, kind):
    """Add a finished adapter to the run's adapters.json, which Compare reads."""
    d = kind_dir(run, base, kind)
    try:
        path = best_checkpoint(d)
    except SystemExit:
        return
    file = run / "adapters.json"
    items = json.loads(file.read_text()) if file.exists() else []
    name = f"{base.name}.{kind}"
    items = [a for a in items if a.get("name") != name]
    entry = {"name": name, "base": base.name, "kind": kind, "path": str(Path(path).resolve()),
             "prompt_format": "contract"}
    if (Path(path) / "adapters.safetensors").exists():
        # Trained with mlx-lm (local mode): it loads on the MLX build, not on vLLM.
        entry["serving"] = "mlx"
    items.append(entry)
    file.write_text(json.dumps(items, indent=1))


def main(argv=None):
    """``--best DIR`` prints a kind directory's best checkpoint, for the job script."""
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--best")
    a = ap.parse_args(argv)
    if a.best:
        print(best_checkpoint(a.best))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
