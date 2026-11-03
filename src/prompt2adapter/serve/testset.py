# Copyright IBM Corp. 2026
#
# SPDX-License-Identifier: Apache-2.0

"""The test set of a demo run, chosen in the Evaluate step after training.

Every adapter and the prompted student are scored on it, so its labels are a person's: the run's
test is the rows the person brings or labels, from up to three places, recorded in each row's
``test_source``:

- **the task's recorded test split**, when the task has one (``loop.split_dirs``), copied in;
- **an upload or a paste**, JSONL or CSV in the task's input shape, as the seed box reads it;
- **rows written by a model and labeled by the person**: a test writer (``demo/serve_models.yaml``,
  ``test_writers``, or one of the teachers) writes inputs from the task and the seeds, and the person
  labels each one, seeing neither the label the writer was asked for nor any teacher's vote. A test
  written by a teacher shares the training data's style and flatters the adapters; Evaluate says so.

Files: ``test_base.jsonl`` (recorded and uploaded rows), ``test_written.jsonl`` (written rows, each
``pending``, ``labeled`` or ``removed``), and ``splits/test.jsonl``, rebuilt from the two, which every
reader of a run's test reads (predict, the report). A row with the same input as a seed is refused.
Since the test comes after training, rows close to the training data are not kept out of it: each
Evaluate job flags them (``evaluate.mark_overlap``), and the report scores the test with and
without them. The test is frozen once the run has predictions on it, since a changed test would
leave those scores on rows that are no longer the test.
"""

import collections
import json
import time

from prompt2adapter.pipeline import contract as contract_mod
from prompt2adapter.pipeline import render, runs
from prompt2adapter.serve import seeds as seeds_mod

RECORDED = "the task's recorded test split"
WRITTEN = "written by a model, labeled by you"
# A small test gives wide intervals; the page says so below this many rows of a label.
FEW_PER_LABEL = 30


def _base_path(run):
    return run / "test_base.jsonl"


def _written_path(run):
    return run / "test_written.jsonl"


def base_rows(run):
    return runs.read_jsonl(_base_path(run)) if _base_path(run).exists() else []


def written_rows(run):
    return runs.read_jsonl(_written_path(run)) if _written_path(run).exists() else []


def rows(run):
    path = run / "splits" / "test.jsonl"
    return runs.read_jsonl(path) if path.exists() else []


def frozen(run):
    """Whether the run has scored anything on its test, which then may not change."""
    d = run / "predictions" / "test"
    return d.exists() and any(d.glob("*.jsonl"))


def check_open(run):
    if frozen(run):
        raise ValueError("this run has predictions on its test set, so the test set is frozen; "
                         "start a new run to use another")


def rebuild(run):
    """``splits/test.jsonl`` from the base rows and the labeled written rows, and its counts."""
    c = contract_mod.load(run / "contract.yaml")
    out = base_rows(run) + [{k: v for k, v in r.items() if k not in ("state", "target")}
                            for r in written_rows(run) if r.get("state") == "labeled"]
    (run / "splits").mkdir(exist_ok=True)
    runs.write_jsonl(run / "splits" / "test.jsonl", out)
    counts_path = run / "splits" / "counts.json"
    counts = json.loads(counts_path.read_text()) if counts_path.exists() else {}
    counts["test"] = {"rows": len(out), "labels": dict(sorted(collections.Counter(r["label"] for r in out).items())),
                      "by_source": dict(collections.Counter(r.get("test_source", RECORDED) for r in out))}
    runs.write_json(counts_path, counts)
    return c, out


def _taken(run, c):
    """The normalized inputs a new test row may not repeat: the seeds and the test so far."""
    norm = seeds_mod._norm
    return ({norm(render.render(c, r)) for r in seeds_mod.load(run)},
            {norm(render.render(c, r)) for r in base_rows(run)}
            | {norm(render.render(c, r)) for r in written_rows(run) if r.get("state") != "removed"})


def use_recorded(run, full_dir, recorded_dir):
    """Add the task's recorded test split; rows already there from it are replaced."""
    from prompt2adapter.pipeline import splits

    check_open(run)
    c = contract_mod.load(run / "contract.yaml")
    before = base_rows(run)
    # splits.from_full writes <run>/splits/test.jsonl; it is read back and the file rebuilt below.
    splits.from_full(run, full_dir, recorded_dir, labeled_only=True, names=("test",))
    recorded = runs.read_jsonl(run / "splits" / "test.jsonl")
    seeds_taken, _ = _taken(run, c)
    kept = [{**r, "test_source": RECORDED} for r in recorded if seeds_mod._norm(render.render(c, r)) not in seeds_taken]
    others = [r for r in before if r.get("test_source") != RECORDED]
    runs.write_jsonl(_base_path(run), others + kept)
    rebuild(run)
    return {"added": len(kept), "refused": [{"where": "the recorded split", "reason": f"{len(recorded) - len(kept)} rows have the same input as a seed"}]
            if len(kept) < len(recorded) else []}


def add_rows(run, items, source):
    """Check and add uploaded or pasted rows, each ``(where, row or None, reason)``; returns
    ``{added, refused}`` as the seed box does."""
    check_open(run)
    c = contract_mod.load(run / "contract.yaml")
    seeds_taken, test_taken = _taken(run, c)
    current = base_rows(run)
    ids = {r["id"] for r in current} | {r["id"] for r in written_rows(run)}
    added, refused = [], []
    for where, row, why in items:
        if row is None:
            refused.append({"where": where, "reason": why})
            continue
        # check_row refuses a repeat of ``taken`` with "already a seed"; the two cases are told apart here.
        seed, why = seeds_mod.check_row(c, row, (set(), set()), set())
        if seed is None:
            refused.append({"where": where, "reason": why})
            continue
        key = seeds_mod._norm(render.render(c, seed))
        if key in seeds_taken:
            refused.append({"where": where, "reason": "the same input as a seed; a seed is never a test row"})
            continue
        # A test set may hold the same input twice when its rows say so with their own ids; a repeat
        # without an id is refused.
        if key in test_taken and not str(row.get("id") or "").strip():
            refused.append({"where": where, "reason": "already in the test set"})
            continue
        rid = seed["id"] if not seed["id"].startswith("seed:") else f"test:{seeds_mod.text_sha(c, seed)}"
        if rid in ids and key in test_taken:
            refused.append({"where": where, "reason": f"already in the test set, with the same id {rid}"})
            continue
        if rid in ids:
            rid = f"{rid}:{seeds_mod.text_sha(c, seed)}"
        row_out = {**seed, "id": rid, "test_source": source, "added": time.strftime("%Y-%m-%dT%H:%M:%S")}
        test_taken.add(key)
        ids.add(rid)
        current.append(row_out)
        added.append(row_out)
    runs.write_jsonl(_base_path(run), current)
    rebuild(run)
    return {"added": added, "refused": refused}


def clear(run, which):
    """Take out one source's rows: ``recorded``, ``uploaded`` (uploads and pastes) or ``written``."""
    check_open(run)
    if which == "written":
        runs.write_jsonl(_written_path(run), [])
    else:
        keep = (lambda r: r.get("test_source") != RECORDED) if which == "recorded" else (lambda r: r.get("test_source") == RECORDED)
        runs.write_jsonl(_base_path(run), [r for r in base_rows(run) if keep(r)])
    rebuild(run)


def remove_all(run):
    """Take out the whole test set, whatever its source. Scores already made on it no longer match
    the test, so they are moved to ``predictions/set_aside/<time>/``, not deleted; the evaluation
    job records go with them. Returns where they went, or None when there were none."""
    import shutil

    moved = None
    d = run / "predictions" / "test"
    if d.exists() and any(d.iterdir()):
        moved = run / "predictions" / "set_aside" / time.strftime("%Y%m%dT%H%M%S")
        moved.mkdir(parents=True)
        shutil.move(str(d), str(moved / "test"))
        if (run / "evaluate").exists():
            shutil.move(str(run / "evaluate"), str(moved / "evaluate"))
    runs.write_jsonl(_base_path(run), [])
    runs.write_jsonl(_written_path(run), [])
    rebuild(run)
    return moved


def add_written(run, c, rec):
    """Record one written row as pending, unless its input repeats a seed or a test row; returns
    whether it was kept."""
    seeds_taken, test_taken = _taken(run, c)
    key = seeds_mod._norm(render.render(c, rec))
    if key in seeds_taken or key in test_taken:
        return False
    with open(_written_path(run), "a", encoding="utf-8") as f:
        f.write(json.dumps({**rec, "state": "pending"}, ensure_ascii=False) + "\n")
    return True


def label_written(run, rid, label=None, remove=False):
    """The person's label for a written row, or its removal; returns the row."""
    check_open(run)
    c = contract_mod.load(run / "contract.yaml")
    current = written_rows(run)
    i = next((k for k, r in enumerate(current) if r["id"] == rid), None)
    if i is None:
        raise KeyError(f"no written test row {rid}")
    if remove:
        current[i] = {**current[i], "state": "removed", "label": None}
    else:
        if label not in c.label_names:
            raise ValueError(f"label {label!r} is not one of {', '.join(c.label_names)}")
        current[i] = {**current[i], "state": "labeled", "label": label, "labeled": time.strftime("%Y-%m-%dT%H:%M:%S")}
    runs.write_jsonl(_written_path(run), current)
    rebuild(run)
    return current[i]


def summary(run, recorded_available=None):
    """Where the test set stands, for the page. The label a writer was asked for is never sent."""
    c = contract_mod.load(run / "contract.yaml")
    test = rows(run)
    labels = collections.Counter(r["label"] for r in test)
    written = [{k: v for k, v in r.items() if k not in ("target", "raw")} for r in written_rows(run)]
    writers = sorted({r.get("writer") for r in written_rows(run) if r.get("state") == "labeled" and r.get("writer")})
    return {"rows": len(test), "labels": {l: labels.get(l, 0) for l in c.label_names},
            "by_source": dict(collections.Counter(r.get("test_source", RECORDED) for r in test)),
            "writers": writers, "written": written,
            "pending": sum(1 for r in written if r.get("state") == "pending"),
            "few": [l for l in c.label_names if labels.get(l, 0) < FEW_PER_LABEL] if test else [],
            "frozen": frozen(run), "recorded_available": recorded_available}


def describe(run):
    """A line for Compare and Train on where the run's test came from."""
    test = rows(run)
    if not test:
        return None
    by = collections.Counter(r.get("test_source", RECORDED) for r in test)
    writers = sorted({r.get("writer") for r in test if r.get("writer")})
    return {"rows": len(test), "labels": dict(sorted(collections.Counter(r["label"] for r in test).items())),
            "by_source": dict(by), "writers": writers}
