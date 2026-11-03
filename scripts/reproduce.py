#!/usr/bin/env python3

# Copyright IBM Corp. 2026
#
# SPDX-License-Identifier: Apache-2.0

"""Run the demo's steps end to end, as a person following docs/reproduce.md would, and record the scores.

It talks to a running demo server through the same API the page uses, so a run here is the same as
the clicks in docs/reproduce.md: a new run from the task's flow, its seeds, one generation round with
"trust the teachers", training, then each system scored on the task's recorded test.

    scripts/local.sh                                      # or scripts/demo.sh on a cluster
    env_mlx/bin/python scripts/reproduce.py --recipe quick --runs 1
    env/bin/python scripts/reproduce.py --recipe full --task answerability --runs 5

Recipes:
  quick  civil_comments only: 100 generated rows, LoRA, scored with the prompted student without
         thinking. About 10 minutes on a 64 GB Apple silicon Mac once the models are on disk.
  full   300 generated rows, LoRA and aLoRA (LoRA only on MLX), scored with the prompted student with
         and without thinking. For a cluster or one large GPU.

Each run's record is appended to results/reproduce/<recipe>_<task>.jsonl in the checkout, one JSON line
per run, and a run already recorded is not run again, so the command can be stopped and started again.
``--baseline-once`` scores the prompted student only in the first run of the recipe and task: it is
greedy, so the labels do not change between runs, and later runs are paired against that baseline.
"""

import argparse
import json
import os
import platform
import shutil
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FLOWS = {"civil_comments": "civil_comments", "answerability": "answerability"}
RECIPES = {
    "quick": {"rows": 100, "kinds": ("lora",), "systems": ("prompt",), "tasks": ("civil_comments",)},
    "full": {"rows": 300, "kinds": ("lora", "alora"), "systems": ("prompt", "prompt_thinking"),
             "tasks": ("civil_comments", "answerability")},
}
# Answerability's flow has no examples, so the run's seeds are the recorded split's 16 seeds, the file
# scripts/prepare_data.py writes.
SEED_FILES = {"answerability": ROOT / "demo" / "seed_sets" / "answerability_seeds.jsonl"}


class Server:
    def __init__(self, state):
        state = Path(state).expanduser()
        host, port = (state / "server").read_text().split()
        self.base, self.token = f"http://127.0.0.1:{port}", (state / "token").read_text().strip()

    def call(self, path, body=None, timeout=600):
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(self.base + path, data=data, method="GET" if body is None else "POST",
                                     headers={"Authorization": f"Bearer {self.token}", "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read() or b"null")
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"{path}: {e.code} {e.read().decode(errors='replace')[:500]}") from None


def say(text):
    print(f"[{time.strftime('%H:%M:%S')}] {text}", flush=True)


def wait(what, check, every=15, limit=6 * 3600):
    """Poll ``check`` until it returns a value that is not None; raise after ``limit`` seconds."""
    started = time.time()
    while time.time() - started < limit:
        out = check()
        if out is not None:
            return out
        time.sleep(every)
    raise RuntimeError(f"gave up waiting for {what} after {limit} seconds")


def start_teachers(s):
    status = s.call("/api/teachers")
    if status["one_at_a_time"]:
        return  # local mode: each teacher is loaded in turn by the job itself
    s.call("/api/teachers/start", {})
    say("waiting for the three teachers")
    wait("the teachers", lambda: True if s.call("/api/teachers")["ready"] else None, every=30)


def new_run(s, task, student, seeds=None):
    flows = {f["name"]: f for f in s.call("/api/flows")}
    flow = s.call(f"/api/flows/{FLOWS[task]}") if FLOWS[task] not in flows or "contract" not in flows[FLOWS[task]] else flows[FLOWS[task]]
    run = s.call("/api/runs", {"flow": flow, "student": student})
    say(f"new run {run['task']}/{run['name']}")
    if seeds or task in SEED_FILES:
        path = Path(seeds) if seeds else SEED_FILES[task]
        if not path.exists():
            raise SystemExit(f"{path} is missing: run scripts/prepare_data.py first")
        r = s.call(f"/api/runs/{run['task']}/{run['name']}/seeds",
                   {"text": path.read_text(), "filename": path.name, "source": "uploaded"})
        say(f"seeds: {len(r['added'])} added, {len(r['refused'])} refused")
    return run["task"], run["name"]


def generate(s, task, name, rows):
    # The server runs one generation at a time; another driver's round may hold it, so wait for it.
    while True:
        try:
            s.call(f"/api/runs/{task}/{name}/generate", {"n": rows, "mode": "trust"})
            break
        except RuntimeError as e:
            if " 409 " not in str(e) or "already running" not in str(e):
                raise
            time.sleep(20)
    say(f"generating {rows} rows, trust the teachers")

    def done():
        j = s.call(f"/api/runs/{task}/{name}/job")
        if j.get("running"):
            return None
        if j.get("error"):
            raise RuntimeError(f"generation failed: {j['error']}")
        return j
    wait("generation", done)
    summary = s.call(f"/api/runs/{task}/{name}")
    return summary["rows"], summary["trains"]


def train(s, task, name, student, kinds):
    for kind in kinds:
        s.call(f"/api/train/{task}/{name}/{kind}", {"student": student, "uncertified": True})
        say(f"training {kind}")

    def done():
        st = s.call(f"/api/train/{task}/{name}?student={urllib.parse.quote(student)}")
        states = {k["kind"]: k for k in st["kinds"] if k["kind"] in kinds}
        if any(k["state"] in ("pending", "running", "not started") for k in states.values()):
            return None
        return states
    states = wait("training", done, every=30)
    failed = [k for k, v in states.items() if v["state"] != "done"]
    if failed:
        raise RuntimeError(f"training failed for {', '.join(failed)}: {states[failed[0]].get('log_tail')}")
    rows = s.call(f"/api/train/{task}/{name}?student={urllib.parse.quote(student)}").get("rows") or {}
    out = {"rows": rows.get("rows"), "validation_rows": rows.get("validation_rows"), "validation_from": rows.get("validation_from"),
           "labels": rows.get("labels")}
    for k, st in states.items():
        out[k] = {"settings": st.get("settings") or {}, "node": st.get("node"),
                  "progress": {x: (st.get("progress") or {}).get(x) for x in ("step", "max_steps", "elapsed", "stopped_early", "eval_loss")}}
    return out


def evaluate(s, task, name, student, systems, before_scoring=None):
    """Add the recorded test set, then score each system on it. ``before_scoring`` runs between the
    two: predictions placed in the run freeze its test set, so they can only come after it."""
    r = s.call(f"/api/runs/{task}/{name}/test/recorded", {})
    say(f"test set: {r['added']} rows from the recorded split")
    if before_scoring:
        before_scoring()
    for system in systems:
        s.call(f"/api/evaluate/{task}/{name}/systems/{system}", {"student": student})
        say(f"scoring {system}")

    def done():
        st = s.call(f"/api/evaluate/{task}/{name}?student={urllib.parse.quote(student)}")
        mine = {x["name"]: x for x in st["systems"] if x["name"] in systems}
        if len(mine) < len(systems) or any(x["state"] in ("pending", "running") for x in mine.values()):
            return None
        return mine
    states = wait("scoring", done, every=30)
    failed = [k for k, v in states.items() if v["state"] != "done"]
    if failed:
        raise RuntimeError(f"scoring failed for {', '.join(failed)}: {states[failed[0]].get('log_tail')}")


def copy_baseline(src_run, dst_run, student_base, systems):
    """Reuse the first run's prompted student predictions: the same model, prompt and test rows, greedy."""
    src, dst = src_run / "predictions" / "test", dst_run / "predictions" / "test"
    dst.mkdir(parents=True, exist_ok=True)
    for system in systems:
        for suffix in (".jsonl", ".pass.json"):
            f = src / f"{student_base}.{system}{suffix}"
            if f.exists():
                shutil.copy2(f, dst / f.name)


def scores(s, task, name):
    t = s.call(f"/api/compare/runs/{task}/{name}?refresh=true", timeout=1800)
    out = {}
    for r in t["rows"]:
        if r["subset"] != "all":
            continue
        out[r["name"]] = {k: r.get(k) for k in ("n", "accuracy", "accuracy_ci", "weighted_f1", "weighted_f1_ci", "f1",
                                                "baseline", "diff", "diff_ci", "diff_headline", "diff_headline_ci",
                                                "mcnemar_p", "tokens", "seconds")}
    return {"headline_label": t["headline_label"], "systems": out, "test": t.get("test")}


def where(s):
    gpu_jobs = s.call("/api/teachers")["teachers"]
    gpus = sorted({t.get("gpu") for t in gpu_jobs.values() if t.get("gpu")})
    try:
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=20).stdout.strip().splitlines()
    except (OSError, subprocess.TimeoutExpired):
        gpu = []
    chip = ""
    if platform.system() == "Darwin":
        chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
        mem = int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout or 0) // 2 ** 30
        chip = f"{chip}, {mem} GB"
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True).stdout.strip()
    local_gpu = [g for g in gpu if "No devices" not in g]
    machine = chip or (local_gpu[0] if local_gpu else (f"SLURM jobs on {', '.join(gpus)}" if gpus else platform.machine()))
    return {"machine": machine, "os": f"{platform.system()} {platform.release()}",
            "commit": commit + ("+changes" if dirty else ""), "python": platform.python_version()}


def run_concurrently(s, a, task, recipe, kinds, student_base, mode):
    """Every missing run of a task: each generated in turn, then all trained and scored together."""
    import concurrent.futures

    log = a.out / f"{a.recipe}_{task}{'_' + a.tag if a.tag else ''}.jsonl"
    done = [json.loads(l) for l in log.read_text().splitlines() if l.strip()] if log.exists() else []
    todo = list(range(len(done) + 1, a.runs + 1))
    if not todo:
        return
    runs_made = []
    for k in todo:
        say(f"== {a.recipe} {task}, run {k} of {a.runs}: generate")
        started = time.time()
        t, name = new_run(s, task, a.student, a.seeds)
        rows, trains = generate(s, task, name, recipe["rows"])
        runs_made.append({"k": k, "t": t, "name": name, "rows": rows, "trains": trains, "started": started,
                          "generated": time.time()})
    first_dir = Path(a.baseline_from) if a.baseline_from else (Path(done[0]["run_dir"]) if (a.baseline_once and done) else None)

    def finish(r):
        t, name = r["t"], r["name"]
        training = train(s, t, name, a.student, kinds)
        trained = time.time()
        systems, before = list(recipe["systems"]), None
        here = Path(s.call(f"/api/runs/{t}/{name}")["path"])
        source = first_dir or (Path(runs_made[0]["dir"]) if a.baseline_once and r is not runs_made[0] else None)
        if source:
            before = lambda: copy_baseline(source, here, student_base, list(recipe["systems"]))
            systems = []
        adapters = [x["name"] for x in s.call(f"/api/evaluate/{t}/{name}?student={urllib.parse.quote(a.student)}")["systems"]
                    if x.get("adapter")]
        evaluate(s, t, name, a.student, systems + adapters, before_scoring=before)
        return {"recipe": a.recipe, "task": task, "run": r["k"], "name": f"{t}/{name}", "seeds_file": a.seeds,
                "run_dir": str(here), "engine": mode.get("engine") or "slurm", "local": mode.get("local", False),
                **where(s), "student": a.student, "generated_rows": recipe["rows"], "review": r["rows"],
                "trains": r["trains"], "training": training, "baseline_reused": bool(source), "concurrent": True,
                "seconds": {"generate": round(r["generated"] - r["started"]), "train": round(trained - r["generated"]),
                            "evaluate": round(time.time() - trained), "total": round(time.time() - r["started"])},
                "scores": scores(s, t, name), "finished": time.strftime("%Y-%m-%dT%H:%M:%S")}

    for r in runs_made:
        r["dir"] = s.call(f"/api/runs/{r['t']}/{r['name']}")["path"]
    # With --baseline-once and no earlier run, the first run scores the baseline and the rest wait for it.
    order = runs_made
    records = {}
    if a.baseline_once and not first_dir:
        say(f"run {runs_made[0]['k']}: training and scoring, with the baseline")
        records[runs_made[0]["k"]] = finish(runs_made[0])
        order = runs_made[1:]
    say(f"training and scoring {len(order)} runs at once")
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, len(order))) as pool:
        for rec in pool.map(finish, order):
            records[rec["run"]] = rec
            sc = rec["scores"]["systems"]
            say(f"run {rec['run']} scored: " + "; ".join(f"{n} accuracy {v['accuracy']}" for n, v in sc.items()))
    with open(log, "a") as f:
        for k in sorted(records):
            f.write(json.dumps(records[k]) + "\n")
    say(f"recorded runs {', '.join(str(k) for k in sorted(records))}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--recipe", choices=sorted(RECIPES), default="quick")
    ap.add_argument("--task", choices=sorted(FLOWS), help="default: every task the recipe covers")
    ap.add_argument("--runs", type=int, default=1, help="how many runs to have recorded for each task")
    ap.add_argument("--student", default="ibm-granite/granite-4.2-8b")
    ap.add_argument("--baseline-once", action="store_true",
                    help="score the prompted student only in the first run, and pair later runs against it")
    ap.add_argument("--state", default=os.environ.get("P2A_SERVE_STATE") or "",
                    help="the server's state directory (default: the local one, else the cluster one)")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "reproduce")
    ap.add_argument("--tag", default="", help="a suffix for the records' file name, to keep one set of runs apart from another")
    ap.add_argument("--seeds", help="a seed file (JSONL or CSV, as the seed box reads) uploaded in place of the task's own seeds")
    ap.add_argument("--baseline-from", help="with --concurrent, a finished run whose prompted student predictions every new run reuses")
    ap.add_argument("--concurrent", action="store_true",
                    help="generate every run first (the server writes one round at a time), then train and score them "
                         "all at once; on a cluster their jobs run side by side")
    a = ap.parse_args()
    recipe = RECIPES[a.recipe]
    tasks = [a.task] if a.task else list(recipe["tasks"])
    state = a.state or next((p for p in ("~/.prompt2adapter/serve/local", "~/.prompt2adapter/serve")
                             if (Path(p).expanduser() / "server").exists()), "")
    if not state:
        raise SystemExit("no demo server found: start one with scripts/local.sh or scripts/demo.sh first")
    s = Server(state)
    mode = s.call("/api/mode")
    kinds = ("lora",) if mode.get("engine") == "mlx" and mode.get("local") else recipe["kinds"]
    student_base = next(x["base"] for x in s.call("/api/students") if x["model"] == a.student)
    a.out.mkdir(parents=True, exist_ok=True)
    start_teachers(s)
    if a.concurrent:
        for task in tasks:
            run_concurrently(s, a, task, recipe, kinds, student_base, mode)
        say(f"done; records in {a.out}")
        return
    for task in tasks:
        log = a.out / f"{a.recipe}_{task}{'_' + a.tag if a.tag else ''}.jsonl"
        done = [json.loads(l) for l in log.read_text().splitlines() if l.strip()] if log.exists() else []
        while len(done) < a.runs:
            k = len(done) + 1
            say(f"== {a.recipe} {task}, run {k} of {a.runs}")
            started = time.time()
            t, name = new_run(s, task, a.student, a.seeds)
            rows, trains = generate(s, task, name, recipe["rows"])
            generated = time.time()
            training = train(s, t, name, a.student, kinds)
            trained = time.time()
            systems = list(recipe["systems"])
            reuse = a.baseline_once and done
            before = None
            if reuse:
                first, here = Path(done[0]["run_dir"]), Path(s.call(f"/api/runs/{t}/{name}")["path"])
                before = lambda first=first, here=here, baseline=systems: copy_baseline(first, here, student_base, baseline)
                systems = []
            adapters = [x["name"] for x in s.call(f"/api/evaluate/{t}/{name}?student={urllib.parse.quote(a.student)}")["systems"]
                        if x.get("adapter")]
            evaluate(s, t, name, a.student, systems + adapters, before_scoring=before)
            record = {"recipe": a.recipe, "task": task, "run": k, "name": f"{t}/{name}", "seeds_file": a.seeds,
                      "run_dir": s.call(f"/api/runs/{t}/{name}")["path"], "engine": mode.get("engine") or "slurm",
                      "local": mode.get("local", False), **where(s), "student": a.student, "generated_rows": recipe["rows"],
                      "review": rows, "trains": trains, "training": training, "baseline_reused": bool(reuse),
                      "seconds": {"generate": round(generated - started), "train": round(trained - generated),
                                  "evaluate": round(time.time() - trained), "total": round(time.time() - started)},
                      "scores": scores(s, t, name), "finished": time.strftime("%Y-%m-%dT%H:%M:%S")}
            with open(log, "a") as f:
                f.write(json.dumps(record) + "\n")
            done.append(record)
            sc = record["scores"]["systems"]
            say("recorded: " + "; ".join(f"{n} accuracy {v['accuracy']}" for n, v in sc.items())
                + f" ({record['seconds']['total']} s)")
    say(f"done; records in {a.out}")


if __name__ == "__main__":
    main()
