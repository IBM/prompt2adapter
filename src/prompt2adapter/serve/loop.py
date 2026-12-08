# Copyright IBM Corp. 2026
#
# SPDX-License-Identifier: Apache-2.0

"""The demo's Generate and annotate step: a seed box the person fills, three served teachers who
write and label rows from those seeds, and the person's review of each row as it arrives.

Nothing about a run is hidden from the person. Its seeds are exactly the seed box (``seeds.py``):
the task's examples when the run is made, then whatever the person uploads, pastes, writes or keeps
from the header's teacher. The split's own seed and dev rows are not copied in; the run holds the
recorded test only, which is never shown, written from or trained on. Dev, where the teachers are
measured, is the person's labeled rows: the seeds, and the generated rows they mark good or relabel.

A generation job writes ``n`` rows across the three teachers from the seeds, and each row is
labeled blind by all three as soon as it is written; it appears on the page once all three votes
are in, with a state the job's mode gives it (``review.py``): review all, review only problematic
rows, or trust the teachers. What trains is the person's rows and the rows a mode accepted.
Certification (``annotation/certify.py``) is optional, before training.

It drives the pipeline's own code, so a demo run is an ordinary run that ``p2a-annotate`` and
``p2a-export`` read: requests from ``writing.write_requests`` (which reads the run's
``seeds.jsonl``), records from ``writing.written_records``, votes joined by ``writing.join`` into
``generated/round_K/``, the filters of ``filters.run_filters``, and ``filtered.jsonl`` rebuilt from
the review state. The teachers are vLLM jobs the demo server keeps for the session (``Teachers``),
reached over HTTP; a job runs as a background task the page polls (``Job``).
"""

import asyncio
import collections
import hashlib
import json
import random
import re
import time
import traceback
from pathlib import Path

import httpx
import yaml

from prompt2adapter.pipeline import contract as contract_mod
from prompt2adapter.pipeline import render, runs, score
from prompt2adapter.serve import backend as backend_mod
from prompt2adapter.serve import review as review_mod
from prompt2adapter.serve import seeds as seeds_mod
from prompt2adapter.serve import testset as testset_mod
from prompt2adapter.stages.annotation import certify, tasks
from prompt2adapter.stages.generation import filters, prompts, teachers, writing
from prompt2adapter.stages.paths import REPO_ROOT

# Where each task's split is: (the rows with text, the recorded split whose ids they must match).
# A task is added here when its split script writes both; other example tasks follow the same layout.
# Answerability is the MTRAG human split, version 3, from MTRAG's Reference + RAG setting
# (docs/data/mtrag_answerability.md).
SPLITS = {"answerability": ("data/mtrag_answerability_v3/full", "data/mtrag_answerability_v3")}


def split_dirs(task):
    """The split directories for a task, from SPLITS or the layout data/<task>/full and data/<task>."""
    if task in SPLITS:
        return tuple(Path(REPO_ROOT) / p for p in SPLITS[task])
    full, recorded = Path(REPO_ROOT) / "data" / task / "full", Path(REPO_ROOT) / "data" / task
    return (full, recorded) if (full / "test.jsonl").exists() else None
ROUNDS = [10, 30, 100, 300]
CONCURRENCY = 16
# Requests one generation keeps in flight on each teacher: writes, and labels in their own slots, so
# rows are labeled as they are written. Together they fill a teacher's vLLM job, which takes 64 at a
# time (--max-num-seqs in scripts/slurm/vllm_serve.sbatch).
WRITE_CONCURRENCY = 48
LABEL_CONCURRENCY = 16
# Prompt settings a task needs beyond the defaults. Answerability is about documents, so every input
# has some; the defaults leave half without.
TASK_PROMPTS = {
    "answerability": {
        "documents_required": True,
        "documents": [{"weight": 1.0, "text": "Include 2 to 5 retrieved passages in the documents, written like the help, "
                                              "encyclopedia or forum text a search returns, some of which may be about a "
                                              "related but different topic. "}],
    },
}
# A thinking writer can spend 3,000 to 6,000 tokens thinking before it writes a test input, so demo
# runs give it this many, in their own prompts.yaml.
EXTRA_TOKENS_WHEN_THINKING = 10240


def input_schema(c, documents_required=False):
    """The JSON schema of one input, so a served writer's reply always parses: Qwen3.8 27B wrote
    malformed JSON (dropped keys, a missing quote) in 4 of its 10 writes in the first demo round.

    A conversation is a documents message, then up to MAX_PRIOR_EXCHANGES user and assistant
    exchanges, then the user's question, which the parser needs last. vLLM's grammars do not take
    ``contains``, so the order is spelled out as one schema per number of exchanges. With
    ``documents_required`` the documents hold at least one passage: told to include documents,
    Qwen3.8 27B still wrote 2 of 10 with none."""
    if c.render != "conversation":
        return {"type": "object", "properties": {f: {"type": "string"} for f in c.input_fields},
                "required": list(c.input_fields), "additionalProperties": False}

    def turn(role):
        return {"type": "object", "properties": {"role": {"const": role}, "content": {"type": "string"}},
                "required": ["role", "content"], "additionalProperties": False}

    docs = {"type": "object", "properties": {"role": {"const": "documents"},
                                             "content": {"type": "array", "items": {"type": "string"},
                                                         **({"minItems": 1} if documents_required else {})}},
            "required": ["role", "content"], "additionalProperties": False}
    shapes = []
    for k in range(MAX_PRIOR_EXCHANGES + 1):
        items = [docs] + [turn(r) for _ in range(k) for r in ("user", "assistant")] + [turn("user")]
        shapes.append({"type": "array", "prefixItems": items, "items": False, "minItems": len(items)})
    return {"type": "object", "properties": {"messages": {"anyOf": shapes}}, "required": ["messages"],
            "additionalProperties": False}


MAX_PRIOR_EXCHANGES = 4


# The definition task is offered when at least this share of a round's joined rows split.
SPLIT_SHARE_FOR_DEFINITION = 0.25


# ──────────────────────────────────────────────────────────────────────────
# Teachers
# ──────────────────────────────────────────────────────────────────────────

class Teachers:
    """One served vLLM job per teacher in the generation shortlist, each with its own state
    subdirectory under the server's, so each has its own job, port and API key. The jobs are the
    TeacherPool's, shared with the header's teacher; starting all three skips any already queued or
    running, since Backend.start returns a running job as it is."""

    def __init__(self, state, pool=None):
        self.state = Path(state)
        # The pool the header's teacher shares, so a model the header already serves is not loaded twice.
        self.pool = pool or backend_mod.TeacherPool(self.state)
        self.backends = {t.model: self.pool.get(t.model) for t in teachers.SHORTLIST}

    def status(self):
        """Each teacher's state. Asked side by side: each may call squeue, 3 seconds or more here."""
        import concurrent.futures

        with concurrent.futures.ThreadPoolExecutor(max_workers=len(self.backends)) as pool:
            return dict(zip(self.backends, pool.map(lambda b: b.status(), self.backends.values())))

    def ready(self):
        return all(s["state"] == "ready" for s in self.status().values())

    def start(self):
        import concurrent.futures

        def one(item):
            model, b = item
            try:
                return model, b.start(model)
            except (RuntimeError, ValueError) as e:
                return model, {"state": "failed", "error": str(e)}

        with concurrent.futures.ThreadPoolExecutor(max_workers=len(self.backends)) as pool:
            return dict(pool.map(one, self.backends.items()))

    def stop(self, keep=()):
        """Stop the loop's teachers, except the models in ``keep``: the header's teacher, which the
        header stops itself, since the task page and "Try the model" use it too."""
        return {model: b.stop() for model, b in self.backends.items() if model not in set(keep)}


def _timeout():
    """A request's timeout: 900 s for a vLLM job; none on this machine (``p2a-serve --local``), where
    the three teachers take turns on one GPU and a request may wait behind another's thinking batch."""
    from prompt2adapter.serve import mode

    return None if mode.LOCAL else 900


async def _chat(client, b, messages, **params):
    r = await client.post(f"{b.url}/v1/chat/completions", headers={"Authorization": f"Bearer {b.api_key}"},
                          json={"model": b.location()["model"], "messages": messages, **params})
    r.raise_for_status()
    return r.json()["choices"][0]["message"]


async def _gather(items, fn, progress=None):
    """Run ``fn`` over ``items`` with at most CONCURRENCY at once, in order."""
    sem = asyncio.Semaphore(CONCURRENCY)
    done = [0]

    async def one(x):
        async with sem:
            out = await fn(x)
            done[0] += 1
            if progress:
                progress(done[0])
            return out

    return await asyncio.gather(*(one(x) for x in items))


def _write_params(run, c, teacher):
    cfg = writing.run_prompts(run)
    g = cfg["sampling"]["generate"]
    # No temperature, top p or top k: each teacher writes with its own recommended settings (teacher.yaml).
    return cfg, {"max_tokens": g["max_tokens"] + (g["extra_tokens_when_thinking"] if teacher.thinking else 0),
                 "chat_template_kwargs": {"enable_thinking": teacher.thinking},
                 "structured_outputs": {"json": input_schema(c, documents_required=bool(cfg.get("documents_required")))}}


async def write_one(client, b, prompt, params, seed):
    """One written input, the reply's content; the schema constrains the answer only, so a thinking
    writer still thinks freely first, and its thoughts go to ``reasoning``."""
    try:
        m = await _chat(client, b, [{"role": "user", "content": prompt}], seed=seed, **params)
        return m.get("content") or ""
    except httpx.HTTPError as e:
        return f"(request failed: {e})"


async def write(client, run, c, teacher, b, n, round_number, seed, progress=None):
    """One teacher's share of a round, written by its served job; returns the records."""
    cfg, params = _write_params(run, c, teacher)
    requests, guidance = writing.write_requests(run, c, teacher, n, seed, round_number)
    replies = await _gather(list(enumerate(requests)), lambda ir: write_one(client, b, ir[1]["prompt"], params, seed + ir[0]),
                            progress)
    return writing.written_records(c, teacher, requests, replies, round_number, guidance, "vllm-served",
                                   str(cfg["version"]))


async def label_one(client, c, teacher, b, row):
    """One teacher's blind label for one row: constrained to the label names, or for a thinking
    teacher, its reply after thinking parsed for the last label (as ``backends.choose`` does)."""
    names, sampling = c.label_names, prompts.load()["sampling"]
    messages = [{"role": "user", "content": c.prompt_text(render.render(c, row))}]
    try:
        if teacher.thinking:
            m = await _chat(client, b, messages, temperature=0.0, max_tokens=sampling["label"]["max_tokens_when_thinking"],
                            chat_template_kwargs={"enable_thinking": True})
            lab = render.parse_label(m.get("content") or "", names)
        else:
            m = await _chat(client, b, messages, temperature=0.0, max_tokens=8,
                            chat_template_kwargs={"enable_thinking": False}, structured_outputs={"choice": names})
            lab = (m.get("content") or "").strip()
            lab = lab if lab in names else None
    except httpx.HTTPError:
        lab = None
    return {"id": row["id"], "teacher": teacher.model, "revision": teacher.revision, "thinking": teacher.thinking,
            "prompt_version": teachers.prompt_version(), "label": lab, "samples": []}


async def label(client, c, teacher, b, rows, progress=None):
    """One teacher's blind label for each row."""
    return await _gather(rows, lambda row: label_one(client, c, teacher, b, row), progress)


# ──────────────────────────────────────────────────────────────────────────
# Runs
# ──────────────────────────────────────────────────────────────────────────

# Rows one generation job may write, across the three teachers, and seeds one request to the
# header's teacher may write.
MAX_GENERATE = 300
# Seeds the header's teacher writes in one request: enough for a stratified handful, which the page
# says when it trims a larger number.
MAX_HEADER_SEEDS = 32


def run_root(task):
    return Path(REPO_ROOT) / "runs" / task


def list_runs(task=None):
    out = []
    for d in sorted((Path(REPO_ROOT) / "runs").glob("*/*/demo.json")):
        meta = json.loads(d.read_text())
        if task is None or meta.get("task") == task:
            out.append({**meta, "path": str(d.parent), "seed_box": (d.parent / "seeds.jsonl").exists()})
    return out


def run_path(task, name):
    """A demo run's directory under runs/, never a path outside it: the task is one lower case word, as
    in train.run_path, and the name is demo_<something>."""
    if not re.match(r"^[a-z0-9_]{1,64}$", task or ""):
        raise ValueError(f"a task is named in lower case letters, digits and '_', not {task!r}")
    if not re.match(r"^demo_[a-z0-9_-]{1,58}$", name or ""):
        raise ValueError("a demo run is named demo_<something>, lower case letters, digits, '-' and '_', "
                         "so it never shares a directory with a run made another way")
    return run_root(task) / name


def where_runs():
    """``local`` when every model runs on this machine (``p2a-serve --local``), else ``cluster``."""
    from prompt2adapter.serve import mode

    return "local" if mode.LOCAL else "cluster"


def next_name(task, where=None):
    """The next free demo run name for a task: ``demo_cluster_1``, ``demo_cluster_2``, ... on a cluster and
    ``demo_local_<n>`` on one machine, so a run's name says where it was made. Runs moved to the
    archive count, so a new run never takes the name of one removed from the page."""
    prefix = f"demo_{where or where_runs()}_"
    taken = {p.name for p in run_root(task).glob("demo_*")} if run_root(task).exists() else set()
    archive = Path(REPO_ROOT) / "runs" / "archive" / task
    taken |= {p.name.split(".")[0] for p in archive.glob("demo_*")} if archive.exists() else set()
    used = [int(m.group(1)) for name in taken if (m := re.match(r"^demo_(?:cluster_|local_)(\d+)$", name))]
    return f"{prefix}{max(used, default=0) + 1}"


def create_run(flow, name=None, student=None):
    """A new run from a flow: its contract and the flow's examples as the seed box's first rows. Its
    test set starts empty and is chosen in Evaluate (``serve/testset.py``): the task's
    recorded split, rows the person uploads, or rows a model writes and the person labels."""
    from prompt2adapter.serve import samples

    c = samples.contract_of(flow)
    name = name or next_name(c.name)
    run = run_path(c.name, name)
    if run.exists():
        raise ValueError(f"run {c.name}/{name} exists")
    run.mkdir(parents=True)
    c.save(run / "contract.yaml")
    seeds_mod.save(run, [])
    testset_mod.rebuild(run)
    added = seeds_mod.add(run, c, [(f"example {i + 1}", e, None) for i, e in enumerate(flow.get("examples") or [])],
                          "the task's examples")
    cfg = yaml.safe_load(Path(prompts.DEFAULT).read_text())
    cfg.update(TASK_PROMPTS.get(c.name, {}))
    cfg["sampling"]["generate"]["extra_tokens_when_thinking"] = EXTRA_TOKENS_WHEN_THINKING
    cfg["version"] = f"{cfg['version']}.{c.name}"
    (run / "prompts.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False, width=100, allow_unicode=True))
    from prompt2adapter.serve import mode

    # Where the run is made and on what: the cluster (vLLM jobs), or this machine on MLX or vLLM.
    backend = f"{mode.ENGINE}-local" if mode.LOCAL else "vllm-cluster"
    meta = {"task": c.name, "name": name, "title": flow.get("title") or c.name, "student": student,
            "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "next_round": 1, "backend": backend}
    if flow.get("wording"):
        # The contract fields a teacher drafted and the person accepted, so the run says which they are.
        meta["wording"] = dict(flow["wording"])
    runs.write_json(run / "demo.json", meta)
    if str(flow.get("baseline_prompt") or "").strip():
        # The flow's own baseline prompt, which the person may change in Evaluate (serve/baseline.py).
        from prompt2adapter.serve import baseline

        baseline.save(run, c, {"source": "flow", "text": flow["baseline_prompt"]})
    return {**summary(run), "refused_examples": added["refused"]}


def remove_run(run):
    """Take a demo run off the page by moving it to ``runs/archive/<task>/`` (kept, not deleted), as
    runs no longer current are kept there. Returns where it went."""
    import shutil

    run = Path(run)
    if not (run / "demo.json").exists():
        raise ValueError("only a demo run can be removed from the page")
    dest_dir = Path(REPO_ROOT) / "runs" / "archive" / run.parent.name
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / run.name
    if dest.exists():
        dest = dest_dir / f"{run.name}.removed_{time.strftime('%Y%m%dT%H%M%S')}"
    shutil.move(str(run), str(dest))
    return dest


def meta(run):
    return json.loads((run / "demo.json").read_text())


def set_meta(run, **changes):
    m = {**meta(run), **changes}
    runs.write_json(run / "demo.json", m)
    return m


def round_numbers(run):
    return sorted(int(p.name.split("_")[1]) for p in (run / "generated").glob("round_*") if (p / "joined.jsonl").exists())


def _contract_sha(run):
    return hashlib.sha256((run / "contract.yaml").read_bytes()).hexdigest()[:12]


def certification_started(run):
    return (run / "certify.json").exists()


def check_open(run):
    """Seeds and generation are frozen once certification starts: the test is of one process's labels."""
    if certification_started(run):
        raise ValueError("certification has started on this run, so its seeds and rows are frozen; "
                         "start a new run to change the seeds or generate more")


# ──────────────────────────────────────────────────────────────────────────
# The rows the person labeled, and the teachers against them
# ──────────────────────────────────────────────────────────────────────────

def labeled_rows(run):
    """Every row of the run with a person's label, in the input shape the teachers read: the kept
    seeds; the generated rows the person marked good, relabeled or edited (with the person's
    content); and rows labeled in certification. A user has these and nothing larger, so the
    teachers are measured on them and the validation fold is drawn from them."""
    c = contract_mod.load(run / "contract.yaml")
    out = {}
    for r in seeds_mod.kept(run, c):
        out[r["id"]] = {**r, "label_from": "seed"}
    # Rows labeled in the definition and certify tasks, as their batches showed them.
    shown = {}
    for task in ("definition", "certify"):
        d = tasks.task_dir(run, task)
        for f in sorted(d.glob("batch_*.rows.jsonl")) if d.exists() else ():
            shown.update({r["id"]: r for r in runs.read_jsonl(f)})
        for rid, a in tasks.load_answers(run, task).items():
            if rid in shown and a.get("label") in c.label_names:
                out[rid] = {**shown[rid], "label": a["label"], "label_from": task}
    rows = review_mod.generated_rows(run)
    for rid, e in review_mod.load(run)["rows"].items():
        if e["state"] in review_mod.PERSON_STATES and rid in rows and e.get("label") in c.label_names:
            out[rid] = {**rows[rid], **(e.get("input") or {}), "label": e["label"], "label_from": e["state"]}
    return list(out.values())


def seed_votes(run):
    p = run / "seed_votes.jsonl"
    return {v["id"]: v for v in runs.read_jsonl(p)} if p.exists() else {}


def agreement(run):
    """Each teacher's and the majority's agreement with the person, on the seeds and on the generated
    rows the person marked good or relabeled, or labeled in certification: accuracy, and F1 of the
    headline label (weighted F1 when the task names none), with 95% bootstrap intervals and the count.
    An edited row is left out, since the teachers voted on its earlier content. Seeds count once
    their votes are for their current content and the current definition."""
    c = contract_mod.load(run / "contract.yaml")
    sha = _contract_sha(run)
    sv = seed_votes(run)
    state = review_mod.load(run)["rows"]
    rows, votes, sources, unmeasured = [], {}, collections.Counter(), 0
    for r in labeled_rows(run):
        if r["label_from"] == "edited":
            continue
        if r["label_from"] in ("seed", "examples"):
            v = sv.get(r["id"])
            if not v or v["text_sha"] != seeds_mod.text_sha(c, r) or v["definition"] != sha:
                unmeasured += 1
                continue
            votes[r["id"]] = {"votes": v["votes"], "label": v["label"]}
        else:
            e = state.get(r["id"])
            if not e:
                continue
            votes[r["id"]] = {"votes": e["votes"], "label": e["majority"]}
        rows.append(r)
        sources["seeds" if r["label_from"] in ("seed", "examples") else r["label_from"] if r["label_from"] in ("certify", "definition") else "generated"] += 1
    headline = c.headline_label
    out = {"rows": len(rows), "sources": dict(sources), "unmeasured_seeds": unmeasured, "headline_label": headline,
           "labels": dict(collections.Counter(r["label"] for r in rows)),
           "votes_stale": meta(run).get("votes_under") not in (None, sha), "by": {}}
    if not rows:
        return out
    names = [t.model for t in teachers.SHORTLIST]
    gold = [{"id": r["id"], "label": r["label"]} for r in rows]
    for who in names + ["majority"]:
        preds = {r["id"]: (votes[r["id"]]["label"] if who == "majority" else votes[r["id"]]["votes"].get(who)) for r in rows}
        s = score.score(gold, preds, c.label_names, n_boot=500)
        key = f"f1:{headline}" if headline else "weighted_f1"
        out["by"][who] = {"accuracy": s["accuracy"], "accuracy_ci95": s["ci95"]["accuracy"],
                          "headline_f1": s["f1"].get(headline) if headline else s["weighted_f1"],
                          "headline_f1_ci95": s["ci95"].get(key), "n": s["n"]}
    return out


# ──────────────────────────────────────────────────────────────────────────
# Where a run stands
# ──────────────────────────────────────────────────────────────────────────

def summary(run):
    """Where a run stands, for the page."""
    run = Path(run)
    m = meta(run)
    c = contract_mod.load(run / "contract.yaml")
    rounds = []
    state = review_mod.load(run)["rows"]
    by_round = collections.defaultdict(list)
    for e in state.values():
        by_round[e["round"]].append(e)
    for k in sorted(by_round):
        es = by_round[k]
        rounds.append({"round": k, "mode": es[0]["mode"], "rows": len(es), "unanimous": sum(bool(e["unanimous"]) for e in es),
                       "written": sum(len(runs.read_jsonl(p)) for p in writing.round_dir(run, k).glob("written.*.jsonl"))})
    box = seeds_mod.load(run)
    sha = _contract_sha(run)
    return {
        **m, "path": str(run), "labels": c.label_names, "keys": {l.name: l.key for l in c.labels},
        "definitions": {l.name: l.definition for l in c.labels}, "render": c.render, "fields": c.input_fields,
        "headline_label": c.headline_label, "seed_box": seeds_mod.path(run).exists(),
        # The seed writer's default temperature, the generation prompt's, for the page's box.
        # The seed writer's temperature box: empty means the model's own, which is sent as nothing.
        "seed_temperature": writing.run_prompts(run)["sampling"]["generate"].get("temperature"),
        "seeds": {"kept": sum(1 for r in box if r.get("kept", True)), "waiting": sum(1 for r in box if not r.get("kept", True)),
                  "labels": dict(collections.Counter(r["label"] for r in box if r.get("kept", True)))},
        "rows": review_mod.counts(run), "rounds_done": rounds, "agreement": agreement(run),
        "interrupted": interrupted_rounds(run),
        "guidance": writing.load_guidance(run), "prompt_version": str(writing.run_prompts(run)["version"]),
        "definition": {"locked": bool(tasks.locked(run)), "changed_since_votes": m.get("votes_under") not in (None, sha),
                       "rules": json.loads((run / "definition_rules.json").read_text()) if (run / "definition_rules.json").exists() else []},
        "certify": certify.status(run) if certification_started(run) else None,
        "certify_open": (tasks.open_batch(run, "certify") or {}).get("batch"),
        "trains": review_mod.sources(run),
        "test": testset_mod.summary(run, recorded_available=split_dirs(c.name) is not None),
    }


# ──────────────────────────────────────────────────────────────────────────
# A background job: generation, relabeling or measuring the teachers on the seeds
# ──────────────────────────────────────────────────────────────────────────

class Job:
    """The one teacher job the server runs at a time."""

    def __init__(self):
        self.task = None
        self.state = {"running": False}

    def busy(self):
        return self.task is not None and not self.task.done()

    def progress(self, **changes):
        self.state.update(changes, updated=time.time())

    def start(self, coro_fn, **info):
        if self.busy():
            raise RuntimeError(f"{self.state.get('kind', 'a job')} is already running")
        running = asyncio.get_running_loop()
        self.state = {"running": True, "started": time.time(), **info, "log": [], "stopping": False}

        async def wrapped():
            try:
                result = await coro_fn(self)
                self.progress(running=False, done=True, result=result)
            except Exception as e:  # noqa: BLE001 - the page shows what went wrong
                self.progress(running=False, done=True, error=f"{type(e).__name__}: {e}",
                              trace=traceback.format_exc()[-2000:])

        self.task = running.create_task(wrapped())
        return self.state

    def log(self, line):
        self.state.setdefault("log", []).append(f"{time.strftime('%H:%M:%S')} {line}")

    def stop(self):
        """Ask the running job to stop: it sends no new request, lets those already sent finish, and
        ends as it would at its end (generation still joins and filters what was labeled)."""
        if not self.busy():
            return False
        self.state["stopping"] = True
        self.progress(stopping=True)
        return True

    def stopping(self):
        return bool(self.state.get("stopping"))


def record_timing(run, phase, started, teachers_n, **extra):
    """Append one line to the run's timing.jsonl: a phase's wall seconds while the teachers were held,
    which pipeline/metrics.build_cost turns into teacher GPU hours."""
    line = {"phase": phase, "started": round(started, 1), "seconds": round(time.time() - started, 1),
            "teachers": teachers_n, **extra}
    with open(run / "timing.jsonl", "a") as f:
        f.write(json.dumps(line) + "\n")


def _append(path, record):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def shares(total, n):
    """``total`` rows split across ``n`` teachers as evenly as they go."""
    return [total // n + (i < total % n) for i in range(n)]


def refresh_flags(run, c):
    """Run the filters over every generated row (the person's edits applied) and record each row's
    flags; then rebuild what trains. A pass costs seconds, so it runs once per job."""
    state = review_mod.load(run)["rows"]
    rows = review_mod.generated_rows(run)
    ordered = []
    for rid, e in sorted(state.items(), key=lambda kv: kv[1]["seq"]):
        if rid in rows and e["state"] != "removed":
            r = {**rows[rid], **(e.get("input") or {})}
            r["label"] = e.get("label") or e["majority"]
            ordered.append(r)
    test = testset_mod.rows(run)
    kept, dropped, counts = filters.run_filters(c, ordered, test, [])
    review_mod.apply_flags(run, {r["id"]: [r["dropped_by"]] for r in dropped})
    n = review_mod.rebuild(run, c)
    report = {"generated": len(ordered), "removed": dict(counts), "kept": filters.balance(c, kept),
              "thresholds": {"near": filters.NEAR, "test_near": filters.TEST_NEAR}, "trains": n}
    runs.write_json(run / "filtered" / "report.json", report)
    return report


async def _votes(client, c, teachers_, row, sems):
    async def one(t):
        async with sems[t.model]:
            return await label_one(client, c, t, teachers_.backends[t.model], row)

    return await asyncio.gather(*(one(t) for t in teachers.SHORTLIST))


async def generate(job, run, teachers_, total, mode, seed=0):
    """Write ``total`` rows across the three teachers from the seed box, and have all three label
    each as soon as it is written. Each row is recorded in the review state, with the state ``mode``
    gives it, once its three votes are in, so the page shows it then; the filters run at the end."""
    started = time.time()
    c = contract_mod.load(run / "contract.yaml")
    check_open(run)
    if mode not in review_mod.MODES:
        raise ValueError(f"no mode {mode!r}")
    if not seeds_mod.kept(run, c):
        raise ValueError("the seed box has no kept seeds; add some first")
    k = int(meta(run).get("next_round", 1))
    # The round's number is taken before anything is written, so a job that fails part way never
    # shares a directory with the next. Its mode is recorded too, so an interrupted round can be
    # resumed with it (resume_round).
    rounds_meta = {**meta(run).get("rounds", {}), str(k): {"mode": mode, "total": total, "started": time.time()}}
    set_meta(run, next_round=k + 1, rounds=rounds_meta)
    where = writing.round_dir(run, k)
    where.mkdir(parents=True, exist_ok=True)
    shortlist = list(teachers.SHORTLIST)
    # Writes and labels have their own slots on each teacher. Sharing them let queued writes take
    # every slot, so no row was labeled until nearly all were written, and a restart in that time
    # lost every label.
    sems = {t.model: asyncio.Semaphore(WRITE_CONCURRENCY) for t in shortlist}
    label_sems = {t.model: asyncio.Semaphore(LABEL_CONCURRENCY) for t in shortlist}
    done = collections.Counter()
    job.progress(phase="generate", round=k, total=total, written=0, labeled=0, failed=0)

    async with httpx.AsyncClient(timeout=_timeout()) as client:
        await measure_seeds(job, run, teachers_, client=client, quiet=True)

        async def one_teacher(t, n):
            cfg, params = _write_params(run, c, t)
            requests, guidance = writing.write_requests(run, c, t, n, seed, k)

            async def one(i, req):
                async with sems[t.model]:
                    if job.stopping():
                        done["skipped"] += 1
                        return
                    reply = await write_one(client, teachers_.backends[t.model], req["prompt"], params, seed + i)
                rec = writing.written_records(c, t, [req], [reply], k, guidance, "vllm-served", str(cfg["version"]), first=i)[0]
                _append(where / f"written.{t.slug}.jsonl", rec)
                done["written"] += 1
                if not rec["parsed"]:
                    done["failed"] += 1
                    job.progress(written=done["written"], failed=done["failed"])
                    return
                job.progress(written=done["written"])
                votes = await _votes(client, c, teachers_, rec, label_sems)
                _record_votes(run, where, rec, votes, mode, k)
                done["labeled"] += 1
                job.progress(labeled=done["labeled"])

            await asyncio.gather(*(one(i, r) for i, r in enumerate(requests)))

        await asyncio.gather(*(one_teacher(t, n) for t, n in zip(shortlist, shares(total, len(shortlist))) if n))
    job.progress(phase="filter")
    # The join and the filters take seconds; run off the event loop, so the page keeps its answers.
    joined = await asyncio.to_thread(writing.join, run, k)
    (where / "stream.jsonl").unlink(missing_ok=True)
    report = await asyncio.to_thread(refresh_flags, run, c)
    set_meta(run, votes_under=_contract_sha(run))
    record_timing(run, f"round_{k}", started, len(shortlist), size=total, rows=joined["rows"], mode=mode)
    stopped = f"Stopped after {done['written']} of {total} writes: " if job.stopping() else ""
    job.log(f"{stopped}{done['labeled']} rows labeled by all three, {done['failed']} writes unusable, "
            f"{sum(report['removed'].values())} flagged by the filters.")
    return {"round": k, "rows": done["labeled"], "failed": done["failed"], "flags": report["removed"],
            "stopped": job.stopping(), "not_written": done["skipped"]}


def _record_votes(run, where, rec, votes, mode, k):
    """A written row's three votes: appended to each teacher's votes file, and the row, joined, to the
    round's stream and the review, so the page shows it and a restart keeps it."""
    for v in votes:
        _append(where / f"votes.{v['teacher'].replace('/', '__')}.jsonl", v)
    joined = {**rec, **teachers.vote({v["teacher"]: v for v in votes}), "samples": {},
              "label_source": "teacher_majority"}
    _append(where / "stream.jsonl", joined)
    review_mod.add_row(run, joined, mode, k)


def interrupted_rounds(run, busy=False):
    """Rounds whose job ended before the round was joined (a restart, a crash): what each wrote and
    how much of it all three teachers labeled. Empty while a job runs on the run (``busy``)."""
    if busy or not (run / "generated").exists():
        return []
    out = []
    recorded = meta(run).get("rounds", {})
    for d in sorted((p for p in (run / "generated").glob("round_*") if p.is_dir()), key=lambda p: int(p.name.split("_")[1])):
        if (d / "joined.jsonl").exists():
            continue
        written = [r for p in d.glob("written.*.jsonl") for r in runs.read_jsonl(p)]
        if not written:
            continue
        parsed = {r["id"] for r in written if r["parsed"]}
        votes = collections.defaultdict(set)
        for p in d.glob("votes.*.jsonl"):
            for v in runs.read_jsonl(p):
                votes[v["id"]].add(v["teacher"])
        labeled = sum(1 for i in parsed if len(votes[i]) >= len(teachers.SHORTLIST))
        k = int(d.name.split("_")[1])
        out.append({"round": k, "written": len(written), "usable": len(parsed), "labeled": labeled,
                    "mode": (recorded.get(str(k)) or {}).get("mode"), "asked": (recorded.get(str(k)) or {}).get("total")})
    return out


async def resume_round(job, run, teachers_, k, mode):
    """Finish an interrupted round: every row written but not yet labeled by all three is labeled by
    the teachers that have not voted on it, then the round is joined and filtered as at a normal
    end. Rows are not written again; generate more for that."""
    started = time.time()
    c = contract_mod.load(run / "contract.yaml")
    check_open(run)
    if mode not in review_mod.MODES:
        raise ValueError(f"no mode {mode!r}")
    where = writing.round_dir(run, k)
    written = [r for p in sorted(where.glob("written.*.jsonl")) for r in runs.read_jsonl(p) if r["parsed"]]
    have = collections.defaultdict(dict)
    for p in where.glob("votes.*.jsonl"):
        for v in runs.read_jsonl(p):
            have[v["id"]][v["teacher"]] = v
    in_review = set(review_mod.load(run)["rows"])
    shortlist = list(teachers.SHORTLIST)
    todo = [r for r in written if len(have[r["id"]]) < len(shortlist) or r["id"] not in in_review]
    sems = {t.model: asyncio.Semaphore(CONCURRENCY) for t in shortlist}
    done = collections.Counter()
    job.progress(phase="generate", round=k, total=len(written), written=len(written),
                 labeled=len(written) - len(todo), failed=0)
    async with httpx.AsyncClient(timeout=_timeout()) as client:
        async def one(rec):
            if job.stopping():
                return
            missing = [t for t in shortlist if t.model not in have[rec["id"]]]

            async def label(t):
                async with sems[t.model]:
                    return await label_one(client, c, t, teachers_.backends[t.model], rec)

            new = await asyncio.gather(*(label(t) for t in missing))
            for v in new:
                _append(where / f"votes.{v['teacher'].replace('/', '__')}.jsonl", v)
            votes = {**have[rec["id"]], **{v["teacher"]: v for v in new}}
            joined = {**rec, **teachers.vote(votes), "samples": {}, "label_source": "teacher_majority"}
            _append(where / "stream.jsonl", joined)
            review_mod.add_row(run, joined, mode, k)
            done["labeled"] += 1
            job.progress(labeled=len(written) - len(todo) + done["labeled"])

        await asyncio.gather(*(one(r) for r in todo))
    job.progress(phase="filter")
    joined = await asyncio.to_thread(writing.join, run, k)
    (where / "stream.jsonl").unlink(missing_ok=True)
    report = await asyncio.to_thread(refresh_flags, run, c)
    set_meta(run, votes_under=_contract_sha(run))
    record_timing(run, f"round_{k}_resumed", started, len(shortlist), rows=joined["rows"], mode=mode)
    job.log(("Stopped. " if job.stopping() else "") + f"Round {k} resumed: {done['labeled']} rows labeled by all three, "
            f"{joined['rows']} in the round, {sum(report['removed'].values())} flagged by the filters.")
    return {"round": k, "rows": joined["rows"], "labeled": done["labeled"]}


async def measure_seeds(job, run, teachers_, client=None, quiet=False):
    """Have the three teachers label the seeds whose votes are missing or out of date (their content
    or the definition changed): tens of rows, seconds."""
    c = contract_mod.load(run / "contract.yaml")
    sha = _contract_sha(run)
    current = seed_votes(run)
    todo = [r for r in seeds_mod.kept(run, c)
            if not (r["id"] in current and current[r["id"]]["text_sha"] == seeds_mod.text_sha(c, r)
                    and current[r["id"]]["definition"] == sha)]
    if not todo:
        if not quiet:
            job.log("Every seed already has the three teachers' votes under the current definition, so there was nothing to measure.")
        return {"measured": 0}
    if not quiet:
        job.progress(phase="seeds labeled by all three", total=len(todo), labeled=0)
    sems = {t.model: asyncio.Semaphore(CONCURRENCY) for t in teachers.SHORTLIST}
    own = client is None
    client = client or httpx.AsyncClient(timeout=_timeout())
    finished = [0]

    async def one(r):
        votes = await _votes(client, c, teachers_, r, sems)
        finished[0] += 1
        if not quiet:
            job.progress(labeled=finished[0])
        return votes

    try:
        results = await asyncio.gather(*(one(r) for r in todo))
    finally:
        if own:
            await client.aclose()
    for r, votes in zip(todo, results):
        current[r["id"]] = {"id": r["id"], "text_sha": seeds_mod.text_sha(c, r), "definition": sha,
                            **teachers.vote({v["teacher"]: v for v in votes})}
    keep = {r["id"] for r in seeds_mod.load(run)}
    runs.write_jsonl(run / "seed_votes.jsonl", [v for i, v in sorted(current.items()) if i in keep])
    job.log(f"The three teachers labeled {len(todo)} {'seed' if len(todo) == 1 else 'seeds'}; "
            "the table above compares their labels with yours.")
    return {"measured": len(todo)}


async def relabel(job, run, teachers_):
    """After the definition changes: every generated row and every seed labeled again by all three."""
    started = time.time()
    c = contract_mod.load(run / "contract.yaml")
    check_open(run)
    shortlist = list(teachers.SHORTLIST)
    sems = {t.model: asyncio.Semaphore(CONCURRENCY) for t in shortlist}
    async with httpx.AsyncClient(timeout=_timeout()) as client:
        for k in round_numbers(run):
            where = writing.round_dir(run, k)
            rows = [r for p in sorted(where.glob("written.*.jsonl")) for r in runs.read_jsonl(p) if r["parsed"]]
            job.progress(phase=f"relabel round {k}", total=len(rows), labeled=0)
            done = [0]

            async def one(row):
                out = await _votes(client, c, teachers_, row, sems)
                done[0] += 1
                job.progress(labeled=done[0])
                return out

            results = await asyncio.gather(*(one(r) for r in rows))
            for t in shortlist:
                runs.write_jsonl(where / f"votes.{t.slug}.jsonl", [v for vs in results for v in vs if v["teacher"] == t.model])
            await asyncio.to_thread(writing.join, run, k)
            review_mod.update_votes(run, runs.read_jsonl(where / "joined.jsonl"))
        await measure_seeds(job, run, teachers_, client=client)
    await asyncio.to_thread(refresh_flags, run, c)
    set_meta(run, votes_under=_contract_sha(run))
    record_timing(run, "relabel", started, len(shortlist))
    job.log("Every row and seed was labeled again with the new definition.")
    return {"relabeled": True}


# ──────────────────────────────────────────────────────────────────────────
# Seeds from the header's teacher
# ──────────────────────────────────────────────────────────────────────────

# How far each run's request for seeds from the header's teacher is, for the page to show while it
# waits: {run path: {total, written, labeled, failed, started, done, result or error}}. One request
# per run at a time. The work runs as a task of the server's own (start_header_seeds), so leaving the
# page, which closes the browser's request, neither stops it nor loses its seeds; the page shows its
# progress again on return, and its result once it is done.
HEADER_SEED_PROGRESS = {}
_HEADER_SEED_TASKS = {}


# The range a person may set the seed writer's temperature in; the default is the generation prompt's.
SEED_TEMPERATURE_RANGE = (0.0, 2.0)


def start_header_seeds(backend, run, n, note="", thinking=False, seed=0, temperature=None):
    """Start header_seeds as a background task; refused while one runs on the run."""
    key = str(run)
    running = _HEADER_SEED_TASKS.get(key)
    if running is not None and not running.done():
        raise ValueError("the header's teacher is already writing seeds for this run")
    check_open(run)
    HEADER_SEED_PROGRESS[key] = {"total": max(1, min(int(n), MAX_HEADER_SEEDS)), "written": 0, "labeled": 0,
                                 "failed": 0, "started": time.time(), "thinking": thinking, "done": False}

    async def work():
        try:
            out = await header_seeds(backend, run, n, note, thinking, seed, temperature)
            HEADER_SEED_PROGRESS[key].update(done=True, result=out, finished=time.time())
        except Exception as e:  # noqa: BLE001 - the page shows what went wrong
            HEADER_SEED_PROGRESS[key].update(done=True, error=f"{type(e).__name__}: {e}", finished=time.time())

    _HEADER_SEED_TASKS[key] = asyncio.get_running_loop().create_task(work())
    return HEADER_SEED_PROGRESS[key]


async def header_seeds(backend, run, n, note="", thinking=False, seed=0, temperature=None):
    """``n`` seeds written by the header's teacher from the run's task and its kept seeds, each then
    labeled by the same teacher blind. They wait in the box (``kept: false``) until the person keeps
    them; returns what was added and what was refused. ``temperature`` is the writer's, the generation
    prompt's (``sampling.generate``) when None; the blind label is greedy either way."""
    check_open(run)
    c = contract_mod.load(run / "contract.yaml")
    cfg = writing.run_prompts(run)
    rng = random.Random(seed)
    shown_from = seeds_mod.kept(run, c)
    reqs = []
    for i in range(max(1, min(int(n), MAX_HEADER_SEEDS))):
        choice = prompts.draw_request(c, cfg, rng, i)
        shown = rng.sample(shown_from, min(cfg["seeds_per_request"], len(shown_from)))
        reqs.append({**choice, "prompt": prompts.generation_prompt(
            c, shown, choice["target"], choice["style"], choice["difficulty"], choice["documents"], cfg,
            render_row=lambda r: render.render(c, r), guidance=[note] if note.strip() else ())})
    g = cfg["sampling"]["generate"]
    lo, hi = SEED_TEMPERATURE_RANGE
    if temperature is not None and not lo <= float(temperature) <= hi:
        raise ValueError(f"temperature {temperature} is outside {lo} to {hi}")
    # The model's own sampling settings unless the person set a temperature in the box.
    params = {"max_tokens": g["max_tokens"] + (g["extra_tokens_when_thinking"] if thinking else 0),
              **({"temperature": float(temperature)} if temperature is not None else {}),
              "chat_template_kwargs": {"enable_thinking": thinking},
              "structured_outputs": {"json": input_schema(c, documents_required=bool(cfg.get("documents_required")))}}
    model = backend.location()["model"]
    as_teacher = teachers.Teacher(model, thinking=False, license="")
    progress = HEADER_SEED_PROGRESS.setdefault(str(run), {})
    progress.update({"total": len(reqs), "written": 0, "labeled": 0, "failed": 0,
                     "started": progress.get("started", time.time()), "thinking": thinking})

    async with httpx.AsyncClient(timeout=_timeout()) as client:
        async def one(i, req):
            text = await write_one(client, backend, req["prompt"], params, seed + i)
            progress["written"] += 1
            row = writing.parse_input(c, text)
            if row is None:
                progress["failed"] += 1
                return (f"sample {i + 1}", None, "the teacher's reply was not an input in the task's shape")
            if c.render == "conversation":
                row = {"messages": [m for m in row["messages"] if m["role"] == "documents"]
                                   + [m for m in row["messages"] if m["role"] != "documents"]}
            v = await label_one(client, c, as_teacher, backend, {"id": "sample", **row})
            progress["labeled"] += 1
            return (f"sample {i + 1}", {**row, "label": v["label"] or req["target"], "target": req["target"],
                                        "teacher_label": v["label"], "writer": model, "style": req["style"],
                                        "difficulty": req["difficulty"], "temperature": temperature}, None)

        items = await asyncio.gather(*(one(i, r) for i, r in enumerate(reqs)))
    return {"model": model, **seeds_mod.add(run, c, items, "header teacher")}


async def write_test(job, run, b, writer, n, seed=0):
    """``n`` test inputs written by ``writer`` (served by ``b``) from the task and the seeds, each
    recorded for the person to label (``testset.add_written``). Nobody labels them but the person, so
    no teacher votes; the label the writer was asked for is kept out of the page."""
    testset_mod.check_open(run)
    c = contract_mod.load(run / "contract.yaml")
    shown_from = seeds_mod.kept(run, c)
    if not shown_from:
        raise ValueError("the seed box has no kept seeds; the writer imitates them")
    cfg = writing.run_prompts(run)
    rng = random.Random(f"test:{seed}:{writer}")
    reqs = []
    for i in range(n):
        choice = prompts.draw_request(c, cfg, rng, i)
        shown = rng.sample(shown_from, min(cfg["seeds_per_request"], len(shown_from)))
        reqs.append({**choice, "prompt": prompts.generation_prompt(
            c, shown, choice["target"], choice["style"], choice["difficulty"], choice["documents"], cfg,
            render_row=lambda r: render.render(c, r))})
    g = cfg["sampling"]["generate"]
    # gpt-oss always reasons first, so it gets the thinking allowance; the teachers write as in a round.
    thinks = "gpt-oss" in writer or teachers.BY_MODEL.get(writer, teachers.Teacher(writer, thinking=False, license="")).thinking
    params = {"max_tokens": g["max_tokens"] + (g["extra_tokens_when_thinking"] if thinks else 0),
              "chat_template_kwargs": {"enable_thinking": thinks},
              "structured_outputs": {"json": input_schema(c, documents_required=bool(cfg.get("documents_required")))}}
    done = collections.Counter()
    job.progress(phase="write test", total=n, written=0, labeled=0, failed=0)
    sem = asyncio.Semaphore(CONCURRENCY)
    async with httpx.AsyncClient(timeout=_timeout()) as client:
        async def one(i, req):
            async with sem:
                if job.stopping():
                    return
                text = await write_one(client, b, req["prompt"], params, seed + i)
            row = writing.parse_input(c, text)
            done["written"] += 1
            if row is None:
                done["failed"] += 1
            else:
                if c.render == "conversation":
                    row = {"messages": [m for m in row["messages"] if m["role"] == "documents"]
                                       + [m for m in row["messages"] if m["role"] != "documents"]}
                rid = f"test:{writer.split('/')[-1]}:{seed}.{i}:{seeds_mod.text_sha(c, row)}"
                rec = {"id": rid, **row, "label": None, "target": req["target"], "writer": writer,
                       "style": req["style"], "difficulty": req["difficulty"], "test_source": testset_mod.WRITTEN,
                       "written": time.strftime("%Y-%m-%dT%H:%M:%S")}
                if testset_mod.add_written(run, c, rec):
                    done["labeled"] += 1
                else:
                    done["repeat"] += 1
            job.progress(written=done["written"], labeled=done["labeled"], failed=done["failed"])

        await asyncio.gather(*(one(i, r) for i, r in enumerate(reqs)))
    job.log(("Stopped. " if job.stopping() else "") + f"{short_model(writer)} wrote {done['labeled']} test {'row' if done['labeled'] == 1 else 'rows'} for you to label"
            + (f"; {done['failed']} replies were not usable" if done["failed"] else "")
            + (f"; {done['repeat']} repeated a seed or a test row" if done["repeat"] else "") + ".")
    return dict(done)


def short_model(model):
    return model.split("/")[-1]


# ──────────────────────────────────────────────────────────────────────────
# The person's actions on a generated row
# ──────────────────────────────────────────────────────────────────────────

def act(run, rid, action, label=None, new_input=None, rule=None):
    """good, relabel, edit, remove or restore one row; with ``rule``, also add it to the definition
    under the row's label (``tasks.apply_rules``). Returns the row's entry and any rule added.
    Refused once certification has started."""
    c = contract_mod.load(run / "contract.yaml")
    # Once certification starts, the strata it samples must not change under it.
    check_open(run)
    if new_input is not None:
        new_input, why = seeds_mod.clean_input(c, new_input)
        if new_input is None:
            raise ValueError(why)
    entry = review_mod.act(run, c, rid, action, label=label, new_input=new_input)
    added = []
    if rule and str(rule).strip():
        if tasks.locked(run):
            raise ValueError("the definition is locked, since certification has started; the label was saved, the rule was not")
        added = tasks.apply_rules(run, {rid: {"label": entry["label"] or entry["majority"], "rule": str(rule).strip()}})
    if action in ("edit", "restore"):
        # Changed content may be a duplicate or close to a test row, or stop being one; the filters
        # say, before it trains.
        refresh_flags(run, c)
        entry = review_mod.load(run)["rows"][rid]
    else:
        review_mod.rebuild(run, c)
    return {"row": entry, "rules_added": added}


# ──────────────────────────────────────────────────────────────────────────
# Certification, optional, before training
# ──────────────────────────────────────────────────────────────────────────

def page_batch(run, batch):
    """A certify batch as the page shows it: the rows' inputs, with no labels or votes."""
    if batch is None:
        return None
    c = contract_mod.load(run / "contract.yaml")
    rows = runs.read_jsonl(tasks.task_dir(run, "certify") / f"batch_{batch['batch']}.rows.jsonl")
    answers = tasks.load_answers(run, "certify")
    return {"task": "certify", "batch": batch["batch"], "ask": tasks.ASK["certify"], "options": tasks.options(c, "certify"),
            "render": c.render, "fields": c.input_fields,
            "rows": [{"id": r["id"], "stratum": r.get("stratum"), **{f: r[f] for f in c.input_fields if f in r}} for r in rows],
            "answers": {i: answers[i] for i in batch["rows"] if i in answers}}


def certify_batch(run, seed=0):
    """The open certify batch, or a new one: 5 random rows of each open stratum."""
    batch = tasks.open_batch(run, "certify")
    if batch is None:
        c = contract_mod.load(run / "contract.yaml")
        review_mod.rebuild(run, c)
        certify.draw(run, seed=seed)
        batch = tasks.open_batch(run, "certify")
    return page_batch(run, batch)


def certify_submit(run, answers):
    text = json.dumps({"prompt2adapter_task": "certify", "answers": answers})
    result = tasks.ingest(run, "certify", text)
    result["certify"] = certify.status(run)
    result["summary"] = summary(run)
    return result
