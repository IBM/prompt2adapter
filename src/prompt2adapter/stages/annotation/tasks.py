# Copyright IBM Corp. 2026
#
# SPDX-License-Identifier: Apache-2.0

"""The three annotation tasks a person does, each with its own page, its own row selection and its own
effect (docs/design.md):

1. ``definition``: settle the label definition. A few rows the teachers split on, grouped by the
   kind of split; the person gives the label and, where a rule would settle it, one sentence. Rules
   are added to the contract's label definitions, and the teachers relabel. Not allowed once the
   definition is locked.
2. ``review``: review a generation round's inputs. Rows drawn at random from the round, shown
   without labels; the person keeps each row or rejects it with one of a fixed set of reasons. The
   random draw makes the reject rate an estimate for the round's process, and generation grows only
   when its upper bound is low enough (``growth``). Reasons become guidance for the writers.
3. ``certify``: certify labels, once the process and the definition are frozen, with the
   sequential test in ``certify.py``. Starting it locks the definition.

Each task keeps its own rows and answers under ``annotate/<task>/``: ``batch_<k>.json`` lists a
batch's rows, and ``answers.json`` holds every answer, so the three never share a queue. A page is
built for one batch at a time, 5 rows.
"""

import collections
import json
import random

from scipy.stats import beta

from prompt2adapter.pipeline import contract as contract_mod
from prompt2adapter.pipeline import runs

TASKS = ("definition", "review", "certify")
BATCH = 5

# Review: why a person rejects an input. Keys are the page's; they must not clash with K, L, N, U, B.
REJECT_REASONS = {
    "off_task": ("o", "Off task: not a question this task is about."),
    "unanswerable": ("a", "Unanswerable: asks for something the conversation and documents cannot support."),
    "incoherent": ("i", "Incoherent: the conversation or question does not make sense."),
    "too_long": ("t", "Too long: the question asks several things, or is far longer than a person would type."),
    "unrealistic": ("r", "Unrealistic: no user would write this."),
}
KEEP = ("keep", "j", "Keep: a realistic input for this task.")

# Review's growth rule: generation grows only if the one sided upper bound on the process's reject
# rate, at this confidence, is at most this rate (Clopper and Pearson 1934). Reviews of the same
# process (same prompt version, guidance and seeds) accumulate across batches.
GROWTH_MAX_REJECT = 0.30
GROWTH_CONFIDENCE = 0.80


def task_dir(run, task):
    return run / "annotate" / task


def load_answers(run, task):
    path = task_dir(run, task) / "answers.json"
    return json.loads(path.read_text()) if path.exists() else {}


def save_answers(run, task, answers):
    runs.write_json(task_dir(run, task) / "answers.json", answers)


def batches(run, task):
    d = task_dir(run, task)
    found = sorted(d.glob("batch_*.json"), key=lambda p: int(p.stem.split("_")[1])) if d.exists() else []
    return [json.loads(p.read_text()) for p in found]


def open_batch(run, task):
    """The latest batch, if any of its rows is still unanswered."""
    answers = load_answers(run, task)
    for b in reversed(batches(run, task)):
        if any(i not in answers for i in b["rows"]):
            return b
        break
    return None


def write_batch(run, task, rows, **meta):
    d = task_dir(run, task)
    d.mkdir(parents=True, exist_ok=True)
    k = len(batches(run, task)) + 1
    batch = {"task": task, "batch": k, "rows": [r["id"] for r in rows], **meta}
    (d / f"batch_{k}.json").write_text(json.dumps(batch, indent=2))
    runs.write_jsonl(d / f"batch_{k}.rows.jsonl", rows)
    return batch


# ──────────────────────────────────────────────────────────────────────────
# The definition lock
# ──────────────────────────────────────────────────────────────────────────

def locked(run):
    path = run / "definition_lock.json"
    return json.loads(path.read_text()) if path.exists() else None


def lock(run, reason):
    """Lock the label definition: record the contract as it stands, so a later change is caught."""
    import hashlib

    text = (run / "contract.yaml").read_bytes()
    record = {"reason": reason, "contract_sha256": hashlib.sha256(text).hexdigest()}
    runs.write_json(run / "definition_lock.json", record)
    return record


def check_unchanged(run):
    """Raise if the contract changed since the definition was locked."""
    import hashlib

    record = locked(run)
    if record and hashlib.sha256((run / "contract.yaml").read_bytes()).hexdigest() != record["contract_sha256"]:
        raise SystemExit("the label definition is locked (certification has started) and contract.yaml has changed "
                         "since; restore it, or start a new run")


# ──────────────────────────────────────────────────────────────────────────
# Task 1: settle the definition
# ──────────────────────────────────────────────────────────────────────────

def split_kind(row):
    """Which way the teachers split: the sorted labels they gave, and whether documents were present."""
    labels = "/".join(sorted({str(v) for v in (row.get("votes") or {}).values()}))
    docs = any(m["role"] == "documents" and m.get("content") for m in row.get("messages", []))
    return f"{labels}, {'with' if docs else 'no'} documents"


def definition_batch(run, size=BATCH, seed=0):
    """Up to ``size`` split rows, one per kind of split where possible, not shown before."""
    if locked(run):
        raise SystemExit("the label definition is locked: certification has started")
    if open_batch(run, "definition"):
        return open_batch(run, "definition")
    rows = [r for r in runs.read_jsonl(run / "filtered.jsonl") if not r.get("unanimous")]
    seen = {i for b in batches(run, "definition") for i in b["rows"]}
    rows = [r for r in rows if r["id"] not in seen]
    rng = random.Random(f"{seed}:definition:{len(seen)}")
    rng.shuffle(rows)
    by_kind = collections.defaultdict(list)
    for r in rows:
        by_kind[split_kind(r)].append(r)
    picked = []
    while len(picked) < size and any(by_kind.values()):
        for kind in sorted(by_kind):
            if by_kind[kind] and len(picked) < size:
                picked.append({**by_kind[kind].pop(0), "split_kind": kind})
    if not picked:
        return None
    return write_batch(run, "definition", picked, kinds=sorted({r["split_kind"] for r in picked}))


def apply_rules(run, answers):
    """Add the person's rules to the contract's label definitions, each under the label it argues for.

    Returns the rules added. The contract keeps the original definitions; rules are appended as
    sentences, so the change is visible and each is attributed in ``definition_rules.json``."""
    import yaml

    c = contract_mod.load(run / "contract.yaml")
    raw = yaml.safe_load((run / "contract.yaml").read_text())
    log_path = run / "definition_rules.json"
    log = json.loads(log_path.read_text()) if log_path.exists() else []
    known = {(e["label"], e["rule"]) for e in log}
    added = []
    for rid, a in answers.items():
        rule = (a.get("rule") or "").strip()
        if not rule or a.get("label") not in c.label_names or (a["label"], rule) in known:
            continue
        for label in raw["labels"]:
            if label["name"] == a["label"]:
                label["definition"] = label["definition"].rstrip() + " " + rule.rstrip(".") + "."
        log.append({"label": a["label"], "rule": rule, "from_row": rid})
        known.add((a["label"], rule))
        added.append({"label": a["label"], "rule": rule})
    if added:
        (run / "contract.yaml").write_text(yaml.safe_dump(raw, sort_keys=False, width=100, allow_unicode=True))
        contract_mod.load(run / "contract.yaml")
        runs.write_json(log_path, log)
    return added


# ──────────────────────────────────────────────────────────────────────────
# Task 2: review inputs
# ──────────────────────────────────────────────────────────────────────────

def process_key(row):
    """What defines a generation process for the growth rule: the prompt version and how much
    guidance it carried. Reviews only accumulate within one process."""
    return f"prompt {row.get('prompt_version')}, guidance {row.get('guidance', 0)}"


def review_batch(run, generation_round, size=BATCH, seed=0):
    """``size`` rows drawn at random from a generation round, not reviewed before."""
    if open_batch(run, "review"):
        return open_batch(run, "review")
    rows = [r for r in runs.read_jsonl(run / "filtered.jsonl") if r.get("round") == generation_round]
    seen = {i for b in batches(run, "review") for i in b["rows"]}
    pool = sorted((r for r in rows if r["id"] not in seen), key=lambda r: r["id"])
    random.Random(f"{seed}:review:{generation_round}:{len(seen)}").shuffle(pool)
    picked = pool[:size]
    if not picked:
        return None
    return write_batch(run, "review", picked, generation_round=generation_round,
                       process=process_key(picked[0]))


def upper_bound(rejects, n, confidence=GROWTH_CONFIDENCE):
    return 1.0 if rejects >= n else float(beta.ppf(confidence, rejects + 1, n - rejects))


def growth(run):
    """Per generation process: rows reviewed, rejects by reason, the reject rate's upper bound, and
    whether generation may grow (bound at most GROWTH_MAX_REJECT), wait for more reviews, or must fix
    the process first (the bound cannot fall that low with more reviews unless rejects stop)."""
    answers = load_answers(run, "review")
    by_process = collections.defaultdict(lambda: {"reviewed": 0, "rejects": 0, "reasons": collections.Counter()})
    for b in batches(run, "review"):
        for rid in b["rows"]:
            a = answers.get(rid)
            if not a:
                continue
            p = by_process[b["process"]]
            p["reviewed"] += 1
            if a["verdict"] != "keep":
                p["rejects"] += 1
                p["reasons"][a["verdict"]] += 1
    out = {}
    for name, p in by_process.items():
        bound = upper_bound(p["rejects"], p["reviewed"])
        rate = p["rejects"] / p["reviewed"]
        decision = "grow" if bound <= GROWTH_MAX_REJECT else ("fix" if rate > GROWTH_MAX_REJECT else "review more")
        out[name] = {"reviewed": p["reviewed"], "rejects": p["rejects"], "reasons": dict(p["reasons"]),
                     "reject_rate": round(rate, 3), "upper_bound": round(bound, 3), "decision": decision}
    return out


GUIDANCE_FOR_REASON = {
    "off_task": "Write only inputs this task is about; every row needs a last user question the labels apply to.",
    "unanswerable": "Do not write questions that ask for something the conversation and documents cannot support.",
    "incoherent": "The conversation must make sense as a whole, and the last question must follow from it.",
    "too_long": "Keep the last question to one short question, the way a person types in a chat box.",
    "unrealistic": "Write inputs a real user would write, in their words, not test cases.",
}


def guidance_from_reviews(run):
    """One guidance line per reject reason the person used, with their notes on it."""
    answers = load_answers(run, "review")
    notes = collections.defaultdict(list)
    for a in answers.values():
        if a["verdict"] != "keep":
            if a.get("note"):
                notes[a["verdict"]].append(a["note"])
            else:
                notes.setdefault(a["verdict"], [])
    lines = []
    for reason in REJECT_REASONS:
        if reason in notes:
            extra = f" The reviewer noted: {'; '.join(notes[reason][:3])}." if notes[reason] else ""
            lines.append(GUIDANCE_FOR_REASON[reason] + extra)
    return lines


# ──────────────────────────────────────────────────────────────────────────
# Ingest
# ──────────────────────────────────────────────────────────────────────────

def ingest(run, task, text):
    """Merge a page's copied answers into the task's answers. Returns counts and problems."""
    d = json.loads(text)
    if d.get("prompt2adapter_task") != task:
        raise SystemExit(f"these answers are for task {d.get('prompt2adapter_task')!r}, not {task!r}")
    c = contract_mod.load(run / "contract.yaml")
    shown = {i for b in batches(run, task) for i in b["rows"]}
    answers = load_answers(run, task)
    problems, n = [], 0
    allowed = set(REJECT_REASONS) | {"keep"} if task == "review" else set(c.label_names) | {"none_fit", "unclear"}
    for rid, a in d.get("answers", {}).items():
        if rid not in shown:
            problems.append(f"{rid}: not a row of this task")
            continue
        value = a.get("verdict") if task == "review" else a.get("label")
        if value not in allowed:
            problems.append(f"{rid}: {value!r} is not one of {sorted(allowed)}")
            continue
        answers[rid] = {k: v for k, v in a.items() if v not in (None, "")}
        n += 1
    save_answers(run, task, answers)
    return {"task": task, "ingested": n, "answered": len(answers), "problems": problems}


# ──────────────────────────────────────────────────────────────────────────
# Pages
# ──────────────────────────────────────────────────────────────────────────

ASK = {
    "definition": ("The three teachers labeled each of these rows differently. Choose the label you think is right, "
                   "and if a rule would settle rows like this one, write it in one sentence (R). Rules are added to "
                   "the label definitions, and every row is relabeled with them."),
    "review": ("These rows are a random sample of the latest generation round, shown without labels. For each, keep "
               "it if it is a realistic input for this task (J), or reject it with the reason that fits. Do not judge "
               "the label. Your rejects decide whether the next round grows, and become guidance for the writers."),
    "certify": ("These rows are a random sample of rows all three teachers labeled the same way. Choose the label you "
                "think is right. Your labels test whether the teachers' labels can be trusted; do not look for errors, "
                "just label."),
}


def options(c, task):
    if task == "review":
        return ([{"name": KEEP[0], "key": KEEP[1], "def": KEEP[2]}]
                + [{"name": n, "key": k, "def": d, "other": True} for n, (k, d) in REJECT_REASONS.items()])
    # A label set without keys (too many labels for one key each) gets none on its extra options
    # either, so the page shows a list rather than a mix of keyed and unkeyed answers.
    keyed = all(l.key for l in c.labels)
    return ([{"name": l.name, "key": l.key or None, "def": l.definition} for l in c.labels]
            + [{"name": "none_fit", "key": "x" if keyed else None, "def": "None of the labels fits.", "other": True},
               {"name": "unclear", "key": "q" if keyed else None, "def": "Cannot tell from what is shown.", "other": True}])


def build_page(run, task, batch):
    from importlib import resources

    c = contract_mod.load(run / "contract.yaml")
    rows = runs.read_jsonl(task_dir(run, task) / f"batch_{batch['batch']}.rows.jsonl")
    keep = ["id"] + c.input_fields
    page_rows = []
    for r in rows:
        row = {k: r[k] for k in keep}
        if task == "definition":
            row["why"] = f"The teachers split: {r.get('split_kind', '')}."
        page_rows.append(row)
    names = {"definition": "Settle the Definition", "review": "Review Inputs", "certify": "Certify Labels"}
    data = {
        "run": f"{c.name}/{run.name}", "task": task, "batch": batch["batch"],
        "title": f"{names[task]}: {c.name.replace('_', ' ')}",
        "lede": f"Batch {batch['batch']}: {len(rows)} rows.", "ask": ASK[task],
        "instruction": c.instruction, "options": options(c, task),
        "render": c.render, "fields": c.input_fields, "rows": page_rows,
    }
    template = resources.files("prompt2adapter.stages.annotation").joinpath("templates", "annotation_task.html").read_text()
    payload = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    page = template.replace("__TITLE__", f"{names[task]} {c.name.replace('_', ' ').title()}").replace("__DATA__", payload)
    path = task_dir(run, task) / f"batch_{batch['batch']}.html"
    path.write_text(page)
    current = run / "annotate" / f"{task}.html"
    current.write_text(page)
    return {"task": task, "batch": batch["batch"], "rows": len(rows), "page": str(current)}


def person_labels(run):
    """Every label a person gave, from the definition and certify tasks, and in a demo run from the
    review of generated rows (``review.json``: rows marked good, relabeled or edited), in the shape
    training reads: {row id: {label, note, label_source}}. A run from before these tasks keeps its
    ``labels.json``."""
    out = {}
    legacy = run / "labels.json"
    if legacy.exists() and not (run / "annotate" / "definition").exists() and not (run / "annotate" / "certify").exists():
        return json.loads(legacy.read_text())
    for task in ("definition", "certify"):
        for rid, a in load_answers(run, task).items():
            if a.get("label"):
                out[rid] = {"label": a["label"], "note": a.get("note"), "label_source": "person", "task": task}
    review = run / "review.json"
    if review.exists():
        for rid, e in json.loads(review.read_text()).get("rows", {}).items():
            if e.get("state") in ("good", "relabeled", "edited") and e.get("label"):
                out[rid] = {"label": e["label"], "note": None, "label_source": "person", "task": f"review:{e['state']}"}
    return out
