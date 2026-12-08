# Copyright IBM Corp. 2026
#
# SPDX-License-Identifier: Apache-2.0

"""The demo's Evaluate step: every system on the run's test set, one GPU job each.

The systems are the prompted student with thinking on (the headline baseline), the prompted student
with thinking off, and each adapter the Train step finished (``<run>/adapters.json``). Each job runs
``p2a-predict`` on ``splits/test.jsonl`` and writes ``<run>/predictions/test/<student>.<name>.jsonl``,
whose rows record output tokens and seconds per decision; Compare scores them, with the headline
metrics beside tokens and seconds, which is the tradeoff between prompting and an adapter.

The test set is chosen in the same step (``serve/testset.py``), after training, so a test row is not
kept out of training. Instead each test row is compared with the run's training rows and seeds
(``overlap``): rows at or above ``filters.TEST_NEAR`` are flagged ``train_overlap``, and the report
scores both every row and the rows without overlap.

Jobs go where the Train step's go (``serve/cluster.py`` on SLURM, a process in local mode), and their
state, stage and elapsed time read as the Train step reads its own (``serve/train.py``).

A reference model of the user's own (for example a decision model, for research comparison) can be
scored beside these by writing its predictions to ``<run>/predictions/test/<student>.<name>.jsonl``
in the same format (``pipeline/predict.py``); the report and the Evaluate table include every
prediction file there. Use such a model under its own licence.
"""

import json
import re
import shlex
import sys
import time
from pathlib import Path

from prompt2adapter.pipeline import contract as contract_mod
from prompt2adapter.pipeline import render, runs
from prompt2adapter.serve import cluster
from prompt2adapter.serve import seeds as seeds_mod
from prompt2adapter.serve import testset as testset_mod
from prompt2adapter.serve import train as train_mod
from prompt2adapter.stages.paths import ROOT

JOB_PREFIX = "p2a_eval"
# What each system usually takes on one H200 for a test set of 500 to 2,500 rows, once its job has a
# GPU: the prompted student thinks on every row, an adapter answers in a few tokens.
USUAL = {"prompt_thinking": "usually 6 to 20 minutes, the model thinks on every row",
         "prompt": "usually 4 to 6 minutes", "adapter": "usually 4 to 6 minutes, most of it loading",
         # aLoRA is scored through transformers, one row at a time, after a model load of several minutes.
         "alora": "usually 15 to 25 minutes: several to load, then one row at a time through transformers"}


def systems(run, base):
    """The systems to evaluate for a student: the two prompted ones, then each finished adapter."""
    out = [{"name": "prompt_thinking", "title": "prompted, thinking on", "thinking": True, "adapter": None},
           {"name": "prompt", "title": "prompted, thinking off", "thinking": False, "adapter": None}]
    path = run / "adapters.json"
    for a in json.loads(path.read_text()) if path.exists() else []:
        if a.get("base") != base.name:
            continue
        kind = a.get("kind") or a["name"].split(".")[-1]
        out.append({"name": kind if a["name"] == f"{base.name}.{kind}" else a["name"], "title": f"{kind} adapter",
                    "thinking": False, "adapter": a["path"], "kind": kind, "prompt_format": a.get("prompt_format", "contract"),
                    "serving": a.get("serving")})
    return out


def _dir(run, base):
    d = run / "evaluate" / base.name
    d.mkdir(parents=True, exist_ok=True)
    return d


def _job_file(run, base, name):
    return _dir(run, base) / f"{name}.job.json"


def _pred(run, base, name):
    return run / "predictions" / "test" / f"{base.name}.{name}.jsonl"


def _script(run, base, system):
    """The shell a job runs: predict on test with one system."""
    repo = shlex.quote(str(ROOT))
    args = [f"--run {shlex.quote(str(Path(run).resolve()))}", f"--base {base.name}", f"--name {system['name']}"]
    if system["thinking"]:
        args.append("--thinking")
    if not system["adapter"]:
        args.append("--prompt-format baseline")
    if system["adapter"]:
        args += [f"--adapter {shlex.quote(system['adapter'])}", f"--prompt-format {system.get('prompt_format', 'contract')}"]
    from prompt2adapter.serve import local

    if local.on_mlx():
        # On this machine: the student's MLX build, from the environment the server runs in.
        return (f"set -euo pipefail\ncd {repo}\n"
                f"echo \"=== predict $(date +%s)\"\n"
                f"{shlex.quote(sys.executable)} -m prompt2adapter.pipeline.predict {' '.join(args)} --backend mlx\n"
                f"echo \"=== done $(date +%s)\"\n")
    return (f"set -euo pipefail\ncd {repo}\n"
            f"echo \"=== predict $(date +%s)\"\n"
            f"env/bin/python -m prompt2adapter.pipeline.predict {' '.join(args)}\n"
            f"echo \"=== done $(date +%s)\"\n")


def submit(run, base_name, name):
    """Queue one system's job on the run's test set. Refuses without a test set.

    A submission takes some seconds before its job is recorded (the overlap check, then placement), so
    a lock per system makes a second press of Run wait and then find the first's job."""
    import fcntl

    base = train_mod._base(base_name)
    if name not in {s["name"] for s in systems(run, base)}:
        raise ValueError(f"no system {name}")
    with open(_dir(run, base) / f"{name}.submit.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        train_mod._cache.clear()
        return _submit(run, base, name)


def _submit(run, base, name):
    system = next((s for s in systems(run, base) if s["name"] == name), None)
    if system is None:
        raise ValueError(f"no system {name} for {base.name} in this run")
    if not testset_mod.rows(run):
        raise ValueError("the run has no test set; choose one above first")
    current = job_state(run, base, system)
    if current["state"] in ("pending", "running"):
        return current
    mark_overlap(run)
    from prompt2adapter.serve import local

    if local.ENABLED:
        return _submit_local(run, base, system)
    _pred(run, base, name).unlink(missing_ok=True)
    script = _dir(run, base) / f"{name}.sh"
    script.write_text(_script(run, base, system))
    c = contract_mod.load(run / "contract.yaml")
    job_name = f"{JOB_PREFIX}_{c.name}_{base.name}_{name}"
    record = cluster.submit_job(script, job_name, ROOT / "logs" / "eval" / f"{job_name}_%j.log")
    _job_file(run, base, name).write_text(json.dumps({**record, "name": name, "base": base.name,
                                                      "test_rows": len(testset_mod.rows(run))}, indent=1))
    train_mod._cache.clear()
    return job_state(run, base, system)


def _submit_local(run, base, system):
    """``_submit`` in local mode: ``p2a-predict --backend mlx`` as a process on this machine."""
    from prompt2adapter.serve import local

    name = system["name"]
    _pred(run, base, name).unlink(missing_ok=True)
    script = _dir(run, base) / f"{name}.sh"
    script.write_text(_script(run, base, system))
    c = contract_mod.load(run / "contract.yaml")
    log = ROOT / "logs" / "eval" / f"{JOB_PREFIX}_{c.name}_{base.name}_{name}_local_{int(time.time())}.log"
    # On a local GPU the predict job loads vLLM with its own 0.9 share (or transformers), so it needs the GPU
    # to itself; on MLX, the student's 4 bit weights and a margin.
    need = local.memory_gb() if local.vllm_engine() else 1.5 * (local.model_gb(base.model) or 5)
    job_id, stopped = local.run_job(script, log, need_gb=need)
    _job_file(run, base, name).write_text(json.dumps({
        "job_id": job_id, "name": name, "base": base.name, "queue": local.where(), "local": True,
        "stopped_models": stopped, "submitted": time.time(), "log": str(log),
        "test_rows": len(testset_mod.rows(run))}, indent=1))
    train_mod._cache.clear()
    return job_state(run, base, system)


def cancel(run, base_name, name):
    base = train_mod._base(base_name)
    if name not in {s["name"] for s in systems(run, base)}:
        raise ValueError(f"no system {name}")
    path = _job_file(run, base, name)
    if path.exists():
        cluster.cancel_job(json.loads(path.read_text())["job_id"])
    train_mod._cache.clear()
    system = next((s for s in systems(run, base) if s["name"] == name), {"name": name})
    return job_state(run, base, system)


_PROGRESS = re.compile(r"Processed prompts:\s*(\d+)%\|[^|]*\|\s*(\d+)/(\d+) \[([0-9:]+)<([0-9:?]+)")


def _seconds(clock):
    """``01:16`` or ``1:02:03`` as seconds; None for vLLM's ``?``."""
    if "?" in clock:
        return None
    parts = [int(x) for x in clock.split(":")]
    return sum(v * 60 ** i for i, v in enumerate(reversed(parts)))


def progress(log):
    """How far a job's predictions are: vLLM's own progress line, the last one in the log. A job
    may make two passes (the labels, then the label probabilities, with thinking off); ``pass``
    counts them. None before vLLM has loaded the model and begun."""
    try:
        with open(log, "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - 262144))
            text = f.read().decode(errors="replace")
    except OSError:
        return None
    found = _PROGRESS.findall(text.replace("\r", "\n"))
    if not found:
        return None
    _, done, total, _, left = found[-1]
    # A new pass starts its count again, or counts other requests (one per label in the scoring pass).
    passes = 1 + sum(1 for a, b in zip(found, found[1:]) if int(b[1]) < int(a[1]) or b[2] != a[2])
    return {"done": int(done), "total": int(total), "remaining": _seconds(left), "pass": passes}


def job_state(run, base, system):
    """One system's job: not started, queued, running (with its stage's elapsed time), done or failed."""
    name = system["name"]
    out = {"name": name, "title": system.get("title", name), "adapter": bool(system.get("adapter")),
           "predictions": _pred(run, base, name).exists(),
           "usual": USUAL.get("alora" if system.get("kind") == "alora" else "adapter" if system.get("adapter") else name, "")}
    path = _job_file(run, base, name)
    if not path.exists():
        # Predictions written by hand (a reference model of the user's own) count as done.
        out["state"] = "done" if out["predictions"] else "not started"
        return out
    job = json.loads(path.read_text())
    out.update({k: job.get(k) for k in ("job_id", "queue", "estimated_start", "log", "submitted", "test_rows")})
    queued = cluster.job_queue_state(job["job_id"], job["log"])
    stage, tail = train_mod._stage_of(job["log"])
    if queued and queued[0] == "PENDING":
        out.update(state="pending", reason=queued[2])
    elif queued:
        out.update(state="running", node=queued[1], stage="predicting" if stage == "predict" else "starting",
                   stage_started=train_mod._stage_started(job["log"]), progress=progress(job["log"]))
    elif stage == "done" and out["predictions"]:
        out["state"] = "done"
    else:
        out.update(state="failed", log_tail=tail)
    return out


def status(run, base_name):
    from prompt2adapter.serve import baseline

    base = train_mod._base(base_name)
    c = contract_mod.load(run / "contract.yaml")
    current = baseline.load(run, c)
    out = []
    for s in systems(run, base):
        j = job_state(run, base, s)
        # A prompted system scored under another prompt than the one chosen now is out of date.
        if not s["adapter"] and j.get("predictions"):
            used = _used_prompt(run, base, s["name"])
            j["prompt_changed"] = used is not None and used.get("text") != current.get("text")
            j["prompt_unknown"] = used is None
        out.append(j)
    return {"base": base.name, "now": time.time(), "systems": out, "test": testset_mod.describe(run),
            "baseline_prompt": current,
            "versions": {k: len(train_mod.versions(run, base, k)) for k in base.kinds}}


def _used_prompt(run, base, name):
    path = _pred(run, base, name).with_suffix(".pass.json")
    try:
        return json.loads(path.read_text()).get("baseline_prompt")
    except (OSError, ValueError):
        return None


def training_rows(run):
    """What the run's adapters trained on, as inputs: the rows of ``filtered.jsonl`` that the export
    for training kept (``train/rows.jsonl`` holds rendered prompts, matched back by id), else every
    filtered row; and the seeds."""
    c = contract_mod.load(run / "contract.yaml")
    filtered = runs.read_jsonl(run / "filtered.jsonl") if (run / "filtered.jsonl").exists() else []
    exported = run / "train" / "rows.jsonl"
    if exported.exists():
        ids = {r["id"] for r in runs.read_jsonl(exported)}
        filtered = [r for r in filtered if r["id"] in ids]
    return c, filtered + seeds_mod.kept(run, c)


def mark_overlap(run):
    """Flag each test row whose input is close to a training row or a seed (``train_overlap``), so
    the report also scores the test without them. Returns how many are flagged."""
    from prompt2adapter.stages.generation import filters

    c, train = training_rows(run)
    test = testset_mod.rows(run)
    if not test:
        return 0
    if not train:
        flagged = [{**r, "train_overlap": False} for r in test]
    else:
        import numpy as np

        texts = [render.render(c, r) for r in test]
        held = [render.render(c, r) for r in train]
        vec = filters._vectorizer().fit(texts + held)
        g = filters._normalize_rows(vec.transform(texts))
        h = filters._normalize_rows(vec.transform(held))
        near = np.asarray((g @ h.T).max(axis=1).todense()).ravel()
        flagged = [{**r, "train_overlap": bool(s >= filters.TEST_NEAR), "train_similarity": round(float(s), 3)}
                   for r, s in zip(test, near)]
    runs.write_jsonl(run / "splits" / "test.jsonl", flagged)
    return sum(r["train_overlap"] for r in flagged)
