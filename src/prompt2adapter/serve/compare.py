# Copyright IBM Corp. 2026
#
# SPDX-License-Identifier: Apache-2.0

"""The scores table that Evaluate shows, and the Compare step: one instance, answered by each system.

- ``table(run)``: every prediction file under ``<run>/predictions/test``, scored as the report scores
  it (``pipeline/report.build``): accuracy and weighted F1 with intervals, F1 per label, each paired
  against the prompted student with thinking on (McNemar and the paired difference), and tokens and
  seconds per decision where the predictions recorded them. Evaluate's page reads it.

- ``StudentBackend``: a vLLM job serving the student with LoRA support on (``P2A_SERVE_LORA=1``), in
  its own state directory beside the teachers', so a student and the header's teacher run at once.
  Once it is ready, ``load_adapters`` registers each adapter with ``/v1/load_lora_adapter``.

- The Compare step: ``instance_rows`` gives a run's rows by source (what trained, the seeds, the test
  set), and ``answer`` sends one instance, picked or written on the page, to one system: a teacher on
  its own job, the student prompted with thinking on or off, or the student with an adapter, each in
  the prompt format it was trained on (``pipeline/predict.prompts_for``).

Adapters are found in ``<run>/adapters.json`` (name, path, prompt format, the student they were
trained on), which the Train step writes for adapters it trains.
"""

import json
import time
from dataclasses import dataclass
from pathlib import Path

import httpx

from prompt2adapter.pipeline import bases as bases_mod
from prompt2adapter.pipeline import contract as contract_mod
from prompt2adapter.pipeline import predict as predict_mod
from prompt2adapter.pipeline import render, report, runs
from prompt2adapter.serve import backend as backend_mod
from prompt2adapter.stages.paths import REPO_ROOT

# ──────────────────────────────────────────────────────────────────────────
# The table
# ──────────────────────────────────────────────────────────────────────────

def runs_with_predictions():
    """Every run that has test predictions, as {task, name, files}."""
    out = []
    for d in sorted((REPO_ROOT / "runs").glob("*/*/predictions/test")):
        files = sorted(p.name for p in d.glob("*.jsonl"))
        if files:
            run = d.parents[1]
            out.append({"task": run.parent.name, "name": run.name, "predictions": len(files)})
    return out


def _table_inputs(run):
    """What the table is computed from, with each file's size and modification time: the test set,
    every prediction file, and the contract. A change to any of them makes the cached table stale."""
    files = [run / "splits" / "test.jsonl", run / "contract.yaml", *sorted((run / "predictions" / "test").glob("*.jsonl"))]
    out = []
    for f in files:
        try:
            st = f.stat()
            out.append([str(f.relative_to(run) if f.is_relative_to(run) else f), st.st_size, st.st_mtime_ns])
        except OSError:
            pass
    return out


def cached_table(run, refresh=False):
    """The table, from ``<run>/evaluate/table_cache.json`` while its inputs are unchanged; computed
    and stored again when they change or when ``refresh`` asks. Scoring a large test with its
    bootstrap intervals takes tens of seconds, so the page reads this."""
    path = run / "evaluate" / "table_cache.json"
    inputs = _table_inputs(run)
    if not refresh and path.exists():
        try:
            cached = json.loads(path.read_text())
            if cached.get("inputs") == inputs:
                return {**cached["table"], "cached_at": cached["computed"], "from_cache": True}
        except ValueError:
            pass
    started = time.time()
    out = table(run)
    computed = time.strftime("%Y-%m-%dT%H:%M:%S")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"inputs": inputs, "computed": computed, "table": out}))
    return {**out, "cached_at": computed, "from_cache": False, "seconds": round(time.time() - started, 1)}


def table(run):
    """The report's results for a run, flattened for the page: one row per student and prediction."""
    c, results, counts = report.build(run)
    rows = []
    for base, by_subset in results.items():
        for subset, entry in by_subset.items():
            for name, s in entry.items():
                vs = s.get("against_prompt") or {}
                cost = s.get("cost") or {}
                rows.append({
                    "student": base, "subset": subset, "name": name, "n": s["n"],
                    "accuracy": s["accuracy"], "accuracy_ci": s["ci95"]["accuracy"],
                    "weighted_f1": s["weighted_f1"], "weighted_f1_ci": s["ci95"]["weighted_f1"],
                    "f1": s["f1"], "f1_ci": {l: s["ci95"].get(f"f1:{l}") for l in s["f1"]},
                    "balanced_accuracy": s["balanced_accuracy"], "recall": s["recall"],
                    "baseline": vs.get("baseline"),
                    "diff": (vs.get("accuracy") or {}).get("diff"),
                    "diff_ci": (vs.get("accuracy") or {}).get("ci95"),
                    "diff_f1": (vs.get("weighted_f1") or {}).get("diff"),
                    "diff_f1_ci": (vs.get("weighted_f1") or {}).get("ci95"),
                    "diff_headline": (vs.get(f"f1:{c.headline_label}") or {}).get("diff") if c.headline_label else None,
                    "diff_headline_ci": (vs.get(f"f1:{c.headline_label}") or {}).get("ci95") if c.headline_label else None,
                    "mcnemar_p": (vs.get("mcnemar") or {}).get("p"),
                    "tokens": cost.get("completion_tokens_mean"), "seconds": cost.get("seconds_mean"),
                    "cost_ratio": (vs.get("cost") or {}).get("completion_tokens_ratio"),
                })
    # Where the run's test came from (serve/testset.py): the task's recorded split, rows the person
    # uploaded, or rows a model wrote and the person labeled; and whether a writer is a teacher, whose
    # test shares the training data's style.
    from prompt2adapter.serve import loop as loop_mod
    from prompt2adapter.serve import testset as testset_mod
    from prompt2adapter.stages.generation import teachers as teachers_mod

    dirs = loop_mod.split_dirs(c.name)
    test = testset_mod.describe(run) or {}
    test["recorded_from"] = str(dirs[1].relative_to(REPO_ROOT)) if dirs else None
    test["teacher_writers"] = [w for w in test.get("writers", []) if w in teachers_mod.BY_MODEL]
    test["overlap"] = sum(1 for r in testset_mod.rows(run) if r.get("train_overlap"))
    return {"task": c.name, "labels": c.label_names, "headline_label": c.headline_label, "rows": rows,
            "test": test,
            "note": "Each row is paired against the prompted student with thinking on (prompt_thinking) where "
                    "the run has it, else without; tokens and seconds are means per decision."}


def adapters(run):
    """The adapters a run can serve, from its adapters.json."""
    path = run / "adapters.json"
    return json.loads(path.read_text()) if path.exists() else []


def servable(a):
    """Whether the student's vLLM job can serve an adapter side by side. vLLM refuses an activated
    LoRA, which is scored through transformers instead (pipeline/backends.TransformersBackend), so it
    appears in the table but not side by side."""
    from prompt2adapter.serve import local

    if local.on_mlx():
        return a.get("serving") == "mlx"
    if a.get("serving") in ("transformers_only", "mlx") or a.get("kind") == "alora":
        return False
    from prompt2adapter.pipeline import backends

    return not backends.is_alora(a["path"])


# ──────────────────────────────────────────────────────────────────────────
# The student, served with its adapters
# ──────────────────────────────────────────────────────────────────────────

@dataclass
class StudentBackend(backend_mod.Backend):
    """The student's vLLM job: LoRA support on (``P2A_SERVE_LORA=1``, which the job script turns into
    ``--enable-lora``), any model in the students list, in its own state directory."""

    lora: bool = True

    def allowed(self):
        return {m["model"] for m in backend_mod.students()}

    def load_adapters(self, items):
        """Register each adapter with the running job; returns {name: "loaded" or the error}."""
        out = {}
        for a in items:
            if not servable(a):
                out[a["name"]] = "not served by vLLM: scored through transformers, in the table only"
                continue
            r = httpx.post(f"{self.url}/v1/load_lora_adapter", timeout=600,
                           headers={"Authorization": f"Bearer {self.api_key}"},
                           json={"lora_name": a["name"], "lora_path": a["path"]})
            ok = r.status_code == 200 or "already" in r.text.lower()
            out[a["name"]] = "loaded" if ok else r.text[:300]
        (self.state / "adapters_loaded.json").write_text(json.dumps(
            {"job_id": (self.job() or {}).get("job_id"), "adapters": {k: v for k, v in out.items()}}))
        return out

    def loaded(self):
        path, job = self.state / "adapters_loaded.json", self.job()
        if not (path.exists() and job):
            return {}
        rec = json.loads(path.read_text())
        return rec["adapters"] if str(rec.get("job_id")) == str(job["job_id"]) else {}


def student_backend(state_root, model):
    from prompt2adapter.serve import local

    d = backend_mod.state_dir(Path(state_root) / "student")
    return local.LocalStudent(d, model) if local.ENABLED else StudentBackend(d, model)


def _label_of(c, text):
    return render.parse_label(text or "", c.label_names)


# ──────────────────────────────────────────────────────────────────────────
# Instances and the systems that answer one
# ──────────────────────────────────────────────────────────────────────────

INSTANCE_SOURCES = {"train": "the rows the adapters trained on", "seed": "your seeds (the run's dev)",
                    "test": "the test set"}


def instance_rows(run, source):
    """A run's rows of one source, with their labels: what trained (``train/rows.jsonl`` matched back to
    ``filtered.jsonl``, else every filtered row), the seeds, or the test set."""
    from prompt2adapter.serve import evaluate as evaluate_mod
    from prompt2adapter.serve import seeds as seeds_mod
    from prompt2adapter.serve import testset as testset_mod

    c = contract_mod.load(run / "contract.yaml")
    if source == "train":
        _, rows = evaluate_mod.training_rows(run)
        seeds = {r["id"] for r in seeds_mod.kept(run, c)}
        rows = [r for r in rows if r["id"] not in seeds]
    elif source == "seed":
        rows = seeds_mod.kept(run, c) if seeds_mod.path(run).exists() else (
            runs.read_jsonl(run / "splits" / "dev.jsonl") if (run / "splits" / "dev.jsonl").exists() else [])
    elif source == "test":
        rows = testset_mod.rows(run)
    else:
        raise ValueError(f"source is one of {', '.join(INSTANCE_SOURCES)}")
    return c, [{"id": r["id"], "label": r.get("label"), **{f: r[f] for f in c.input_fields if f in r}} for r in rows]


def test_scores(run):
    """What each system scored on the run's test set, from ``predictions/test/<base>.<system>.jsonl``:
    {row id: {system: {"prediction", "tokens"}}}, so the picker can find the rows a system got wrong.
    The system is named alone when one student was scored, else as ``<base>.<system>``."""
    found = {}
    files = sorted((run / "predictions" / "test").glob("*.jsonl")) if (run / "predictions" / "test").is_dir() else []
    bases = {f.stem.rsplit(".", 1)[0] for f in files if "." in f.stem}
    for f in files:
        if "." not in f.stem:
            continue
        base, system = f.stem.rsplit(".", 1)
        key = system if len(bases) == 1 else f.stem
        for r in runs.read_jsonl(f):
            if "id" in r and "prediction" in r:
                found.setdefault(r["id"], {})[key] = {"prediction": r["prediction"], "tokens": r.get("completion_tokens")}
    return found


def instance_list(run):
    """Every source's rows, for the picker: id, label and a short preview of the input, and for test
    rows what each scored system answered."""
    out = {}
    for source in INSTANCE_SOURCES:
        c, rows = instance_rows(run, source)
        # The preview is the question; the document count says which rows come without documents.
        out[source] = [{"id": r["id"], "label": r["label"], "documents": len(render.documents_of(r)) if c.render == "conversation" else None,
                        "preview": " ".join((render.turns_of(r)[-1]["content"] if c.render == "conversation" and render.turns_of(r)
                                             else render.render(c, r)).split())[:140]} for r in rows]
    scores = test_scores(run)
    for r in out.get("test", []):
        if r["id"] in scores:
            r["scored"] = scores[r["id"]]
    return out


def systems(run, student, teachers_):
    """What can answer an instance: the three teachers, the student prompted with thinking on and
    off, and each adapter the student's job can serve; each with whether it is ready."""
    out = [{"id": f"teacher:{t.model}", "kind": "teacher", "title": t.model.split("/")[-1], "subtitle": "teacher",
            "ready": teachers_.backends[t.model].healthy(), "needs": "the teacher's GPU job (Generate and annotate)"}
           for t in teachers_mod().SHORTLIST]
    up = student.healthy()
    out += [{"id": "prompt_thinking", "kind": "prompted", "title": f"{student.model.split('/')[-1]}, prompted",
             "subtitle": "thinking on", "ready": up, "needs": "the student's GPU job (above)"},
            {"id": "prompt", "kind": "prompted", "title": f"{student.model.split('/')[-1]}, prompted",
             "subtitle": "thinking off", "ready": up, "needs": "the student's GPU job (above)"}]
    for a in adapters(run):
        ok = servable(a)
        out.append({"id": f"adapter:{a['name']}", "kind": "adapter", "title": f"{student.model.split('/')[-1]} + adapter",
                    "subtitle": a["name"], "ready": up and ok,
                    "needs": "the student's GPU job (above)" if ok else "not served by vLLM: scored in Evaluate only"})
    return out


def teachers_mod():
    from prompt2adapter.stages.generation import teachers

    return teachers


async def answer(run, row, system, student, teachers_, think_tokens=8192):
    """One system's answer to one instance: its thinking, its label, output tokens and seconds."""
    c = contract_mod.load(run / "contract.yaml")
    if system.startswith("teacher:"):
        model = system.split(":", 1)[1]
        t = teachers_mod().BY_MODEL[model]
        b = teachers_.backends[model]
        url, key, served, template = b.url, b.api_key, b.location()["model"], {}
        messages = [{"role": "user", "content": c.prompt_text(render.render(c, row))}]
        thinking, fmt = t.thinking, "contract"
    else:
        base = next((x for x in bases_mod.BASES.values() if x.model == student.model), None)
        url, key, template = student.url, student.api_key, dict(base.template_kwargs or {}) if base else {}
        if system in ("prompt_thinking", "prompt"):
            served, fmt, thinking = student.location()["model"], "baseline", system == "prompt_thinking"
        else:
            name = system.split(":", 1)[1]
            a = next((x for x in adapters(run) if x["name"] == name), None)
            if a is None:
                raise ValueError(f"no adapter {name} in this run")
            if student.loaded().get(name) != "loaded":
                import asyncio

                await asyncio.to_thread(student.load_adapters, adapters(run))
            served, fmt, thinking = name, a.get("prompt_format", "contract"), False
        messages = predict_mod.prompts_for(c, [row], fmt, run)[0]
    body = {"model": served, "messages": messages, "temperature": 0.0,
            "chat_template_kwargs": {**template, "enable_thinking": thinking}}
    if thinking:
        body["max_tokens"] = think_tokens
    else:
        body["max_tokens"] = 32
        body["structured_outputs"] = {"choice": c.label_names}
    started = time.monotonic()
    async with httpx.AsyncClient(timeout=900) as client:
        r = await client.post(f"{url}/v1/chat/completions", json=body, headers={"Authorization": f"Bearer {key}"})
    seconds = round(time.monotonic() - started, 3)
    if r.status_code != 200:
        return {"system": system, "error": r.text[:500], "seconds": seconds}
    d = r.json()
    msg = d["choices"][0]["message"]
    text = msg.get("content") or ""
    return {"system": system, "thinking": thinking, "prompt_format": fmt, "reasoning": msg.get("reasoning") or "",
            "answer": text.strip(), "label": _label_of(c, text), "seconds": seconds,
            "completion_tokens": (d.get("usage") or {}).get("completion_tokens"),
            "prompt_tokens": (d.get("usage") or {}).get("prompt_tokens")}
