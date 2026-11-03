# Copyright IBM Corp. 2026
#
# SPDX-License-Identifier: Apache-2.0

"""Certify generated labels with a few human labels: one sequential test per stratum.

The method is docs/design.md. Once the generation process is frozen,
every generated row falls in a stratum by teacher agreement and majority label. Rows the teachers
split on are dropped from training without spending labels on them. Each unanimous stratum (one per
label) gets a sequential probability ratio test (Wald 1945) on its label error rate:

    H0: error rate <= P0 (10%)      accept the stratum: it trains on its teacher labels
    H1: error rate >= P1 (25%)      reject the stratum: it does not train

with both error probabilities at most ALPHA = BETA = 5%. A person labels rows drawn at random
within an open stratum, 5 at a time, at checkpoints; after each 5 the test is updated. Random
selection within the stratum is what makes the test valid, so certification rows are never chosen
by disagreement, and labels from the steering rounds do not count toward it. A row the person marks
``none_fit`` or ``unclear`` counts as an error, since the teacher label it would train on is wrong
for that row either way.

State lives in ``certify.json`` in the run: per stratum, the rows drawn so far in draw order.
``draw`` writes the next batch of the certify task (``tasks.py``): 5 random rows of each open
stratum, in ``annotate/certify/``, and only the person's answers there count toward the test.
Starting certification locks the label definition (``tasks.lock``), since a test of the labels'
error rate means nothing if what the labels mean changes underneath it.
"""

import collections
import json
import math
import random

from prompt2adapter.pipeline import runs

P0, P1 = 0.10, 0.25
ALPHA = BETA = 0.05
GROUP = 5
# Rows a stratum may take before the test is called inconclusive and the stratum is not trained on;
# at the 90th percentile of the worst case near 15% error the test stops by 140 (the method's table).
CAP = 200

_UPPER = math.log((1 - BETA) / ALPHA)
_LOWER = math.log(BETA / (1 - ALPHA))
_STEP_ERROR = math.log(P1 / P0)
_STEP_OK = math.log((1 - P1) / (1 - P0))


def stratum_of(row):
    """A row's stratum: ``unanimous:<label>``, or ``split`` for anything the teachers did not agree on.
    A row the person labeled in the demo's review (``reviewed_by_person``) is ``reviewed``: it trains on
    the person's label, so the test, which is about teacher labels, never draws it."""
    if row.get("reviewed_by_person"):
        return "reviewed"
    if row.get("unanimous") and row.get("label") is not None:
        return f"unanimous:{row['label']}"
    return "split"


def decide(errors, n):
    """The test's state after ``errors`` errors in ``n`` labels: accept, reject, inconclusive or open."""
    llr = errors * _STEP_ERROR + (n - errors) * _STEP_OK
    if llr <= _LOWER:
        return "accept", llr
    if llr >= _UPPER:
        return "reject", llr
    if n >= CAP:
        return "inconclusive", llr
    return "open", llr


def load(run):
    path = run / "certify.json"
    return json.loads(path.read_text()) if path.exists() else {"p0": P0, "p1": P1, "alpha": ALPHA, "beta": BETA,
                                                                 "group": GROUP, "strata": {}}


def _answers(run):
    from prompt2adapter.stages.annotation import tasks

    return tasks.load_answers(run, "certify")


def status(run, rows=None, labels=None):
    """Each stratum's size, labels so far, errors, and the test's decision."""
    state = load(run)
    rows = rows if rows is not None else runs.read_jsonl(run / "filtered.jsonl")
    labels = labels if labels is not None else _answers(run)
    by_id = {r["id"]: r for r in rows}
    sizes = collections.Counter(stratum_of(r) for r in rows)
    out = {}
    for name, size in sorted(sizes.items()):
        if name == "split":
            out[name] = {"rows": size, "decision": "dropped", "labeled": 0, "errors": 0}
            continue
        if name == "reviewed":
            out[name] = {"rows": size, "decision": "labeled by you", "labeled": size, "errors": 0}
            continue
        drawn = state["strata"].get(name, {}).get("drawn", [])
        done = [i for i in drawn if i in labels and labels[i].get("label") is not None]
        errors = sum(1 for i in done if labels[i]["label"] != by_id[i]["label"])
        decision, llr = decide(errors, len(done)) if done else ("open", 0.0)
        out[name] = {"rows": size, "drawn": len(drawn), "labeled": len(done), "errors": errors,
                     "error_rate": round(errors / len(done), 3) if done else None,
                     "log_likelihood_ratio": round(llr, 3), "decision": decision}
    return out


def draw(run, seed=0):
    """Write the certify task's next batch, GROUP random rows of every open stratum; returns the status.

    Only once every row drawn so far has an answer, so a person is never handed more than one batch
    at a time. The first draw locks the label definition."""
    from prompt2adapter.stages.annotation import tasks

    if not tasks.locked(run):
        tasks.lock(run, "certification started")
    tasks.check_unchanged(run)
    state = load(run)
    rows = runs.read_jsonl(run / "filtered.jsonl")
    labels = _answers(run)
    current = status(run, rows, labels)
    by_stratum = collections.defaultdict(list)
    for r in rows:
        by_stratum[stratum_of(r)].append(r)
    seen = {i for b in tasks.batches(run, "certify") for i in b["rows"]}
    added = []
    for name, s in current.items():
        if name == "split" or s["decision"] != "open":
            continue
        entry = state["strata"].setdefault(name, {"drawn": []})
        if any(i not in labels for i in entry["drawn"]):
            continue
        pool = sorted((r for r in by_stratum[name] if r["id"] not in seen), key=lambda r: r["id"])
        random.Random(f"{seed}:{name}:{len(entry['drawn'])}").shuffle(pool)
        for r in pool[:GROUP]:
            entry["drawn"].append(r["id"])
            added.append({**r, "stratum": name})
    if added:
        tasks.write_batch(run, "certify", added, strata=sorted({r["stratum"] for r in added}))
    runs.write_json(run / "certify.json", state)
    return {"added": len(added), "strata": status(run, rows, labels)}


def accepted_ids(run):
    """Rows that may train on teacher labels: those in an accepted stratum."""
    s = status(run)
    good = {name for name, v in s.items() if v["decision"] == "accept"}
    return {r["id"] for r in runs.read_jsonl(run / "filtered.jsonl") if stratum_of(r) in good}
